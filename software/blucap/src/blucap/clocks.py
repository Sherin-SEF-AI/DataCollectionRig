"""Clock access and system time-sync trust assessment.

The distinction between the two clocks is load-bearing for anyone consuming the
data:

* ``CLOCK_MONOTONIC`` is **authoritative for inter-camera synchronisation**. It
  never steps, so the spread between six cameras within one trigger slot is
  meaningful even if wall-clock time is wrong by an hour.
* ``CLOCK_REALTIME`` is what downstream tooling joins against other data
  sources, and its trustworthiness depends entirely on NTP having converged.

The engine therefore records the *trust level* of CLOCK_REALTIME explicitly --
at session start and every 60 s -- into the manifest and the metrics stream, so
that an annotation team can tell how far to trust absolute timestamps rather
than having to assume.

``chronyc`` is preferred when installed because it reports a real offset;
``timedatectl`` (systemd-timesyncd) is the fallback. Note that timesyncd does
not expose a numeric offset, so on such a host :attr:`ClockSyncState.offset_s`
is ``None`` and :attr:`ClockSyncState.offset_available` is ``False``. Reporting
"unknown" is correct; inventing a zero would not be.

GNSS is recorded, and does not discipline anything
--------------------------------------------------
A u-blox receiver may be attached (see :mod:`blucap.sensors.ublox`), but it is
a *recorded stream*, not a time source. Nothing here is ever set or slewed from
it. Without a PPS line, GNSS time reaches this host only inside a USB message,
carrying an unmeasured and strictly positive transport latency of order tens of
milliseconds -- far worse than the NTP discipline already in place, and a
mid-session step would invalidate the whole clock-trust record. What the engine
does instead is *measure* the relationship and publish it with its uncertainty;
see :mod:`blucap.sensors.timefit`.

Two traps worth naming, both found on this hardware
----------------------------------------------------
* ``/dev/pps0`` exists on this host and is **not** a hardware PPS. It is
  ``pps-ktimer``, the kernel's software 1 Hz test source::

      $ cat /sys/class/pps/pps0/name
      ktimer

  Binding a future PPS integration to it would produce a beautiful and entirely
  fictitious synchronisation. Any PPS source must be validated by reading
  ``/sys/class/pps/*/name`` and refusing ``ktimer``.

* ``CLOCK_MONOTONIC`` **is** slewed by the kernel's NTP frequency correction on
  Linux; only ``CLOCK_MONOTONIC_RAW`` is not. A drift measured against it is
  therefore "device versus disciplined host", not the device's crystal error.
  That is the correct quantity for aligning sensors against cameras, because
  the cameras are stamped on the very same clock and any host-side slew is
  common-mode and cancels. It is not a figure to quote as a hardware
  specification.
"""

from __future__ import annotations

import re
import shutil
import subprocess
import time
from dataclasses import dataclass
from enum import StrEnum
from typing import Any, Final

__all__ = [
    "mono_ns",
    "real_ns",
    "ClockTrust",
    "ClockSyncState",
    "ClockSyncProbe",
    "probe_clock_sync",
]

_PROBE_TIMEOUT_S: Final[float] = 3.0


@dataclass(frozen=True, slots=True)
class TscOffset:
    """Measured gap between the camera hardware clock and ``CLOCK_MONOTONIC``.

    The ISX031/Tegra VI path stamps each buffer from the Tegra TSC, whose epoch
    is SoC power-on -- bootloader included -- rather than kernel init. Measured
    on this rig the buffers run **+20.63 s ahead** of ``CLOCK_MONOTONIC``, and
    the value is fixed for a boot (three probes 25 s apart agreed to 25 ms).

    The trap this exists to close: the driver sets
    ``V4L2_BUF_FLAG_TIMESTAMP_MONOTONIC`` on those buffers and it is **wrong**.
    Anything that trusts the flag mis-aligns video against every other stream by
    20.6 s, and does so silently -- the video is fine, the frame counts are
    right, only the correlation is dead.

    Note this is *not* what ``pts_ns`` carries in ``hardware`` capture mode.
    GStreamer normalises the driver stamp to running time from stream start, so
    ``pts_ns`` is hardware-derived but zero-based. This offset is what a
    consumer needs to put a raw V4L2 timestamp on the session timeline, and what
    a future CAN integration needs, since ``mttcan`` stamps CAN frames from the
    same TSC.

    Attributes:
        low_ns: Lower bound on ``buffer_ts - mono``.
        high_ns: Upper bound. The interval is about one frame period wide
            because ``VIDIOC_DQBUF`` blocks until the next frame lands.
        samples: Buffers sampled.
        device: Node the probe ran on.
        timestamp_flag: What the driver *claims* the clock is, e.g.
            ``MONOTONIC``. Recorded precisely because it can disagree with the
            measurement.
        timestamp_source: ``SOF``, ``EOF`` or ``SOE`` -- which instant of the
            frame the stamp refers to. A fixed sub-frame bias either way.
        mono_ns: CLOCK_MONOTONIC at the end of the probe, so a start and a stop
            probe can be differenced to expose drift.
    """

    low_ns: int
    high_ns: int
    samples: int
    device: str
    timestamp_flag: str
    timestamp_source: str
    mono_ns: int

    @property
    def offset_ns(self) -> int:
        """Midpoint of the bracket -- the best single estimate."""
        return (self.low_ns + self.high_ns) // 2

    @property
    def uncertainty_ns(self) -> int:
        """Half-width of the bracket."""
        return (self.high_ns - self.low_ns) // 2

    def to_dict(self) -> dict[str, object]:
        """JSON-safe form for the manifest."""
        return {
            "offset_ns": self.offset_ns,
            "offset_s": round(self.offset_ns / 1e9, 6),
            "uncertainty_ms": round(self.uncertainty_ns / 1e6, 3),
            "low_ns": self.low_ns,
            "high_ns": self.high_ns,
            "samples": self.samples,
            "device": self.device,
            "timestamp_flag": self.timestamp_flag,
            "timestamp_source": self.timestamp_source,
            "mono_ns": self.mono_ns,
            "note": (
                "buffer_ts - CLOCK_MONOTONIC, measured by bracketing VIDIOC_DQBUF. "
                "The driver's MONOTONIC flag is incorrect on this platform; the "
                "stamps are Tegra TSC, epoch SoC power-on."
            ),
        }


def probe_tsc_offset(
    device: str, *, frames: int = 90, width: int = 1920, height: int = 1536
) -> TscOffset | None:
    """Measure ``buffer_timestamp - CLOCK_MONOTONIC`` on one camera.

    Streams briefly straight through ``VIDIOC_DQBUF`` rather than through
    GStreamer, because GStreamer rebases buffer timestamps to running time and
    the epoch -- the entire point of this measurement -- is lost in the process.

    Each dequeue is bracketed by a monotonic read either side, so the result is
    a bounded interval rather than a point estimate contaminated by scheduling.

    The device must be free: call before the capture pipelines are built and
    after they are torn down, never mid-session.

    Returns:
        The measurement, or None if the device is busy, unreadable, or delivered
        too few buffers to be meaningful.
    """
    import ctypes
    import fcntl
    import mmap

    _S_FMT, _REQBUFS, _QUERYBUF = 0xC0D05605, 0xC0145608, 0xC0585609
    _QBUF, _DQBUF, _STREAMON, _STREAMOFF = 0xC058560F, 0xC0585611, 0x40045612, 0x40045613
    _CAPTURE, _MEM_MMAP, _UYVY = 1, 1, 0x59565955

    class _Timeval(ctypes.Structure):
        _fields_ = [("tv_sec", ctypes.c_long), ("tv_usec", ctypes.c_long)]

    class _Timecode(ctypes.Structure):
        _fields_ = [
            ("type", ctypes.c_uint32), ("flags", ctypes.c_uint32),
            ("frames", ctypes.c_uint8), ("seconds", ctypes.c_uint8),
            ("minutes", ctypes.c_uint8), ("hours", ctypes.c_uint8),
            ("userbits", ctypes.c_uint8 * 4),
        ]

    class _M(ctypes.Union):
        _fields_ = [
            ("offset", ctypes.c_uint32), ("userptr", ctypes.c_ulong),
            ("planes", ctypes.c_void_p), ("fd", ctypes.c_int32),
        ]

    class _Buffer(ctypes.Structure):
        _fields_ = [
            ("index", ctypes.c_uint32), ("type", ctypes.c_uint32),
            ("bytesused", ctypes.c_uint32), ("flags", ctypes.c_uint32),
            ("field", ctypes.c_uint32), ("timestamp", _Timeval),
            ("timecode", _Timecode), ("sequence", ctypes.c_uint32),
            ("memory", ctypes.c_uint32), ("m", _M), ("length", ctypes.c_uint32),
            ("reserved2", ctypes.c_uint32), ("request_fd", ctypes.c_int32),
        ]

    class _PixFormat(ctypes.Structure):
        _fields_ = [
            ("width", ctypes.c_uint32), ("height", ctypes.c_uint32),
            ("pixelformat", ctypes.c_uint32), ("field", ctypes.c_uint32),
            ("bytesperline", ctypes.c_uint32), ("sizeimage", ctypes.c_uint32),
            ("colorspace", ctypes.c_uint32), ("priv", ctypes.c_uint32),
            ("flags", ctypes.c_uint32), ("ycbcr_enc", ctypes.c_uint32),
            ("quantization", ctypes.c_uint32), ("xfer_func", ctypes.c_uint32),
        ]

    class _Format(ctypes.Structure):
        _fields_ = [("type", ctypes.c_uint32), ("fmt", _PixFormat), ("pad", ctypes.c_uint8 * 156)]

    class _RequestBuffers(ctypes.Structure):
        _fields_ = [
            ("count", ctypes.c_uint32), ("type", ctypes.c_uint32),
            ("memory", ctypes.c_uint32), ("capabilities", ctypes.c_uint32),
            ("flags", ctypes.c_uint8), ("reserved", ctypes.c_uint8 * 3),
        ]

    handle = None
    maps: list[mmap.mmap] = []
    try:
        handle = open(device, "rb+", buffering=0)  # noqa: SIM115 -- closed in finally
        fmt = _Format()
        fmt.type = _CAPTURE
        fmt.fmt.width, fmt.fmt.height = width, height
        fmt.fmt.pixelformat, fmt.fmt.field = _UYVY, 1
        fcntl.ioctl(handle, _S_FMT, fmt)

        request = _RequestBuffers()
        request.count, request.type, request.memory = 4, _CAPTURE, _MEM_MMAP
        fcntl.ioctl(handle, _REQBUFS, request)

        for index in range(request.count):
            buf = _Buffer()
            buf.index, buf.type, buf.memory = index, _CAPTURE, _MEM_MMAP
            fcntl.ioctl(handle, _QUERYBUF, buf)
            maps.append(mmap.mmap(handle.fileno(), buf.length, offset=buf.m.offset))
            fcntl.ioctl(handle, _QBUF, buf)

        fcntl.ioctl(handle, _STREAMON, ctypes.c_int(_CAPTURE))
        low: list[int] = []
        high: list[int] = []
        flags = 0
        try:
            for _ in range(frames):
                buf = _Buffer()
                buf.type, buf.memory = _CAPTURE, _MEM_MMAP
                before = time.clock_gettime_ns(time.CLOCK_MONOTONIC)
                fcntl.ioctl(handle, _DQBUF, buf)
                after = time.clock_gettime_ns(time.CLOCK_MONOTONIC)
                stamp = buf.timestamp.tv_sec * 1_000_000_000 + buf.timestamp.tv_usec * 1000
                # Capture happened between `before` and `after`, so the offset is
                # bounded by the two differences.
                low.append(stamp - after)
                high.append(stamp - before)
                flags = buf.flags
                fcntl.ioctl(handle, _QBUF, buf)
        finally:
            fcntl.ioctl(handle, _STREAMOFF, ctypes.c_int(_CAPTURE))
    except (OSError, ValueError):
        return None
    finally:
        for region in maps:
            region.close()
        if handle is not None:
            handle.close()

    if len(low) < 10:
        return None
    return TscOffset(
        low_ns=max(low),
        high_ns=min(high),
        samples=len(low),
        device=device,
        timestamp_flag={0x2000: "MONOTONIC", 0x4000: "COPY"}.get(flags & 0xE000, "UNKNOWN"),
        timestamp_source={0x0: "SOF", 0x10000: "EOF", 0x20000: "SOE"}.get(flags & 0x70000, "UNKNOWN"),
        mono_ns=time.clock_gettime_ns(time.CLOCK_MONOTONIC),
    )


def mono_ns() -> int:
    """Current ``CLOCK_MONOTONIC`` value in nanoseconds.

    Authoritative for all inter-camera timing. Unaffected by NTP steps,
    suspend-resume adjustments or timezone changes.
    """
    return time.clock_gettime_ns(time.CLOCK_MONOTONIC)


def real_ns() -> int:
    """Current ``CLOCK_REALTIME`` value in nanoseconds since the Unix epoch.

    Subject to NTP steps. Trust it only as far as
    :class:`ClockSyncState` says to.
    """
    return time.clock_gettime_ns(time.CLOCK_REALTIME)


class ClockTrust(StrEnum):
    """How far a consumer should trust ``CLOCK_REALTIME`` in this session."""

    #: A time daemon reports the clock as synchronised to an upstream source.
    SYNCHRONIZED = "synchronized"
    #: A time daemon is present and explicitly reports "not synchronised".
    UNSYNCHRONIZED = "unsynchronized"
    #: No usable time daemon, or its output could not be interpreted.
    UNKNOWN = "unknown"


@dataclass(frozen=True, slots=True)
class ClockSyncState:
    """Snapshot of system clock synchronisation.

    Attributes:
        synchronized: True when the time daemon reports a converged clock.
        trust: Coarse trust level recorded in the manifest.
        offset_s: Estimated offset from true time in seconds, when the daemon
            reports one. ``None`` means "not reported", never "zero".
        offset_available: Whether ``offset_s`` carries information. Kept
            separate so a ``None`` offset is unambiguous downstream.
        source: The time source or daemon, e.g. ``chrony:time.example.net`` or
            ``systemd-timesyncd:162.159.200.123``.
        provider: Which tool produced this reading: ``chronyc``,
            ``timedatectl`` or ``none``.
        detail: Extra daemon-reported fields (stratum, jitter, root dispersion,
            leap status) preserved verbatim for diagnostics.
        sampled_real_ns: CLOCK_REALTIME at sampling time.
        sampled_mono_ns: CLOCK_MONOTONIC at sampling time.
    """

    synchronized: bool
    trust: ClockTrust
    offset_s: float | None
    offset_available: bool
    source: str
    provider: str
    detail: dict[str, Any]
    sampled_real_ns: int
    sampled_mono_ns: int

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe form embedded in the manifest and metrics samples."""
        return {
            "synchronized": self.synchronized,
            "trust": str(self.trust),
            "offset_s": self.offset_s,
            "offset_available": self.offset_available,
            "source": self.source,
            "provider": self.provider,
            "detail": self.detail,
            "sampled_real_ns": self.sampled_real_ns,
            "sampled_mono_ns": self.sampled_mono_ns,
        }

    @property
    def summary(self) -> str:
        """Short human string for CLI/GUI badges."""
        if not self.synchronized:
            return f"UNSYNCED ({self.provider})"
        if self.offset_available and self.offset_s is not None:
            return f"synced {self.offset_s * 1000:+.2f} ms ({self.source})"
        return f"synced, offset unknown ({self.source})"


def _run(command: list[str]) -> str | None:
    """Run a probe command, returning stdout or None on any failure.

    Clock probing must never raise into the engine's control path, so every
    failure mode -- missing binary, non-zero exit, timeout, undecodable output
    -- collapses to ``None``.
    """
    try:
        completed = subprocess.run(  # noqa: S603 -- fixed argv, no shell
            command,
            capture_output=True,
            text=True,
            timeout=_PROBE_TIMEOUT_S,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if completed.returncode != 0:
        return None
    return completed.stdout


_CHRONY_OFFSET_RE: Final[re.Pattern[str]] = re.compile(
    r"^Last offset\s*:\s*([+-]?[0-9.]+)\s+seconds", re.MULTILINE
)
_CHRONY_REF_RE: Final[re.Pattern[str]] = re.compile(r"^Reference ID\s*:\s*(\S+)(?:\s+\((.+?)\))?", re.MULTILINE)
_CHRONY_LEAP_RE: Final[re.Pattern[str]] = re.compile(r"^Leap status\s*:\s*(.+)$", re.MULTILINE)
_CHRONY_STRATUM_RE: Final[re.Pattern[str]] = re.compile(r"^Stratum\s*:\s*(\d+)", re.MULTILINE)
_CHRONY_RMS_RE: Final[re.Pattern[str]] = re.compile(r"^RMS offset\s*:\s*([0-9.]+)\s+seconds", re.MULTILINE)
_CHRONY_ROOTDISP_RE: Final[re.Pattern[str]] = re.compile(
    r"^Root dispersion\s*:\s*([0-9.]+)\s+seconds", re.MULTILINE
)


def _parse_chronyc(text: str, mono: int, real: int) -> ClockSyncState | None:
    """Parse ``chronyc tracking`` output.

    chrony reports an explicit offset, which makes it the preferred provider.
    A ``Leap status`` of ``Normal`` means the clock is synchronised; anything
    else (notably ``Not synchronised``) means it is not.
    """
    leap_match = _CHRONY_LEAP_RE.search(text)
    if leap_match is None:
        return None
    leap = leap_match.group(1).strip()
    synchronized = leap.lower() == "normal"

    offset: float | None = None
    offset_match = _CHRONY_OFFSET_RE.search(text)
    if offset_match is not None:
        try:
            offset = float(offset_match.group(1))
        except ValueError:
            offset = None

    ref_match = _CHRONY_REF_RE.search(text)
    if ref_match is not None:
        server = (ref_match.group(2) or ref_match.group(1)).strip()
    else:
        server = "unknown"

    detail: dict[str, Any] = {"leap_status": leap}
    if (stratum := _CHRONY_STRATUM_RE.search(text)) is not None:
        detail["stratum"] = int(stratum.group(1))
    if (rms := _CHRONY_RMS_RE.search(text)) is not None:
        detail["rms_offset_s"] = float(rms.group(1))
    if (disp := _CHRONY_ROOTDISP_RE.search(text)) is not None:
        detail["root_dispersion_s"] = float(disp.group(1))

    return ClockSyncState(
        synchronized=synchronized,
        trust=ClockTrust.SYNCHRONIZED if synchronized else ClockTrust.UNSYNCHRONIZED,
        offset_s=offset,
        offset_available=offset is not None,
        source=f"chrony:{server}",
        provider="chronyc",
        detail=detail,
        sampled_real_ns=real,
        sampled_mono_ns=mono,
    )


_TIMEDATECTL_KV_RE: Final[re.Pattern[str]] = re.compile(r"^([A-Za-z0-9_]+)=(.*)$", re.MULTILINE)
_NTP_FIELD_RE: Final[re.Pattern[str]] = re.compile(r"(\w+)=([^,}]+)")
_DURATION_RE: Final[re.Pattern[str]] = re.compile(r"([0-9.]+)(ms|us|s)")


def _parse_duration_seconds(text: str) -> float | None:
    """Parse a systemd duration fragment such as ``1.449ms`` into seconds."""
    match = _DURATION_RE.search(text.strip())
    if match is None:
        return None
    value = float(match.group(1))
    unit = match.group(2)
    return {"s": value, "ms": value / 1e3, "us": value / 1e6}[unit]


def _parse_timedatectl(show: str, timesync: str | None, mono: int, real: int) -> ClockSyncState:
    """Parse ``timedatectl show`` plus optional ``show-timesync --all``.

    systemd-timesyncd does not publish a numeric offset, so the returned state
    has ``offset_available=False``. Jitter and root dispersion from the last
    NTP message are preserved in ``detail`` as an indication of quality.
    """
    fields = {m.group(1): m.group(2).strip() for m in _TIMEDATECTL_KV_RE.finditer(show)}
    synchronized = fields.get("NTPSynchronized", "no").lower() == "yes"
    ntp_enabled = fields.get("NTP", "no").lower() == "yes"

    detail: dict[str, Any] = {
        "ntp_enabled": ntp_enabled,
        "ntp_synchronized": synchronized,
        "timezone": fields.get("Timezone"),
    }
    server = "unknown"

    if timesync:
        ts_fields = {m.group(1): m.group(2).strip() for m in _TIMEDATECTL_KV_RE.finditer(timesync)}
        server_name = ts_fields.get("ServerName") or ""
        server_addr = ts_fields.get("ServerAddress") or ""
        server = server_name or server_addr or "unknown"
        if server_name and server_addr:
            detail["server_address"] = server_addr
        message = ts_fields.get("NTPMessage")
        if message:
            ntp = {m.group(1): m.group(2).strip() for m in _NTP_FIELD_RE.finditer(message)}
            if "Stratum" in ntp:
                try:
                    detail["stratum"] = int(ntp["Stratum"])
                except ValueError:
                    pass
            for key, name in (("Jitter", "jitter_s"), ("RootDispersion", "root_dispersion_s"), ("RootDelay", "root_delay_s")):
                if key in ntp and (parsed := _parse_duration_seconds(ntp[key])) is not None:
                    detail[name] = parsed
            if "PacketCount" in ntp:
                try:
                    detail["packet_count"] = int(ntp["PacketCount"])
                except ValueError:
                    pass

    if synchronized:
        trust = ClockTrust.SYNCHRONIZED
    elif ntp_enabled:
        trust = ClockTrust.UNSYNCHRONIZED
    else:
        trust = ClockTrust.UNKNOWN

    return ClockSyncState(
        synchronized=synchronized,
        trust=trust,
        # systemd-timesyncd exposes no offset; do not fabricate one.
        offset_s=None,
        offset_available=False,
        source=f"systemd-timesyncd:{server}",
        provider="timedatectl",
        detail=detail,
        sampled_real_ns=real,
        sampled_mono_ns=mono,
    )


def probe_clock_sync() -> ClockSyncState:
    """Sample the system clock synchronisation state.

    Tries ``chronyc tracking`` first (it reports a real offset), then falls back
    to ``timedatectl``. If neither is usable the returned state has
    ``trust=UNKNOWN`` and ``synchronized=False``, which the manifest records
    verbatim so downstream users know absolute timestamps are unverified.

    Returns:
        The sampled :class:`ClockSyncState`. Never raises.
    """
    mono = mono_ns()
    real = real_ns()

    if shutil.which("chronyc") is not None:
        output = _run(["chronyc", "-n", "tracking"])
        if output:
            state = _parse_chronyc(output, mono, real)
            if state is not None:
                return state

    if shutil.which("timedatectl") is not None:
        show = _run(["timedatectl", "show"])
        if show:
            timesync = _run(["timedatectl", "show-timesync", "--all"])
            return _parse_timedatectl(show, timesync, mono, real)

    return ClockSyncState(
        synchronized=False,
        trust=ClockTrust.UNKNOWN,
        offset_s=None,
        offset_available=False,
        source="none",
        provider="none",
        detail={"reason": "neither chronyc nor timedatectl is available"},
        sampled_real_ns=real,
        sampled_mono_ns=mono,
    )


class ClockSyncProbe:
    """Rate-limited clock sync sampler with sync-loss edge detection.

    The engine samples at session start and every 60 s thereafter. Wrapping the
    raw probe here keeps the subprocess cost off the 2 s metrics path while
    still letting every metrics sample carry the most recent reading.
    """

    def __init__(self, interval_s: float = 60.0) -> None:
        """Create a probe.

        Args:
            interval_s: Minimum seconds between actual subprocess probes.
        """
        self._interval_ns = int(interval_s * 1e9)
        self._last_probe_mono: int | None = None
        self._state: ClockSyncState | None = None

    @property
    def state(self) -> ClockSyncState:
        """Most recent reading, probing once if none has been taken yet."""
        if self._state is None:
            return self.sample(force=True)
        return self._state

    def sample(self, *, force: bool = False) -> ClockSyncState:
        """Return the current state, re-probing if the interval has elapsed.

        Args:
            force: Probe now regardless of the interval.

        Returns:
            The current :class:`ClockSyncState`.
        """
        now = mono_ns()
        due = self._last_probe_mono is None or (now - self._last_probe_mono) >= self._interval_ns
        if force or due:
            self._state = probe_clock_sync()
            self._last_probe_mono = now
        assert self._state is not None
        return self._state

    def poll_transition(self) -> tuple[ClockSyncState, str | None]:
        """Sample and report a synchronisation edge.

        Returns:
            A tuple of the current state and a transition marker: ``"lost"``
            when the clock just became unsynchronised, ``"regained"`` when it
            just converged, or ``None`` when nothing changed. The engine maps
            these onto ``clock.sync_lost`` / ``clock.sync_regained`` events.
        """
        previous = self._state
        current = self.sample()
        if previous is None or previous.synchronized == current.synchronized:
            return current, None
        return current, "regained" if current.synchronized else "lost"
