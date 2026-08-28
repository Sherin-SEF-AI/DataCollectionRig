"""Disk, thermal and throttle watchdogs.

These are the conditions that end a session on their own authority, so each one
is implemented as a **pure evaluator with explicit edge detection**: it is fed a
measurement and returns a status plus whether that status is *new*. The engine
emits the events and performs the action. Two consequences matter:

* the thresholds are unit-testable without a running engine, and
* a sustained condition produces exactly one event rather than one every two
  seconds for the rest of a two-hour recording.

Policy summary:

======== ================================================= ======================
domain   condition                                         action
======== ================================================= ======================
disk     ``free < min_free_gb`` at start                    refuse to start
disk     ``free < warn_free_gb``                            ``disk.warn``
disk     ``free < autostop_free_gb``                        ``disk.critical`` + clean stop
thermal  ``temp >= warn_c``                                 ``thermal.warn``
thermal  ``temp >= critical_c``                             ``thermal.critical`` + clean stop
clocks   sustained frequency reduction under load           ``system.throttle``
======== ================================================= ======================

A clean stop finalises every segment and writes the reports; it is never a kill.
Losing the tail of a recording to a thermal event is bad, but losing the whole
session's index because the muxer was killed is worse.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Any, Final

from blucap.config import StorageConfig, ThermalConfig

__all__ = [
    "DiskStatus",
    "ThermalStatus",
    "ThrottleStatus",
    "DiskWatchdog",
    "ThermalWatchdog",
    "ThrottleDetector",
    "StallWatchdog",
    "StallDecision",
]

_GB: Final[float] = 1024.0**3


@dataclass(frozen=True, slots=True)
class DiskStatus:
    """Disk state at one sample.

    Attributes:
        level: ``ok``, ``warn`` or ``critical``.
        free_gb: Free space on the storage filesystem.
        write_mbps: Observed write rate in MB/s, measured from the growth of the
            session directory rather than assumed from the configured bitrate --
            a stalled encoder shows up here.
        est_minutes_left: Minutes of recording remaining at the observed write
            rate, down to ``autostop_free_gb``. None when the rate is unknown.
        changed: Whether the level differs from the previous sample.
        should_stop: Whether the engine must cleanly stop the session now.
    """

    level: str
    free_gb: float
    write_mbps: float | None
    est_minutes_left: float | None
    changed: bool
    should_stop: bool

    def to_dict(self) -> dict[str, Any]:
        """Detail payload for ``disk.warn`` / ``disk.critical`` events."""
        return {
            "free_gb": round(self.free_gb, 2),
            "write_MBps": round(self.write_mbps, 2) if self.write_mbps is not None else None,
            "est_minutes_left": round(self.est_minutes_left, 1) if self.est_minutes_left is not None else None,
            "level": self.level,
        }


class DiskWatchdog:
    """Tracks free space and estimated recording time remaining."""

    def __init__(self, config: StorageConfig, *, expected_bytes_per_second: float) -> None:
        """Create the watchdog.

        Args:
            config: Storage thresholds.
            expected_bytes_per_second: Configured aggregate write rate, used as
                the fallback estimate until a real rate has been measured.
        """
        self._config = config
        self._expected_bps = max(expected_bytes_per_second, 1.0)
        self._level = "ok"
        self._last_sample: tuple[int, int] | None = None  # (mono_ns, bytes_written)

    @property
    def level(self) -> str:
        """Most recent level."""
        return self._level

    def poll(self, *, now_mono_ns: int, free_gb: float, bytes_written: int | None = None) -> DiskStatus:
        """Evaluate disk state.

        Args:
            now_mono_ns: Current monotonic time.
            free_gb: Free space on the storage filesystem.
            bytes_written: Cumulative bytes in the session directory, used to
                measure the real write rate. None falls back to the configured
                expectation.

        Returns:
            The evaluated :class:`DiskStatus`.
        """
        write_mbps: float | None = None
        if bytes_written is not None:
            if self._last_sample is not None:
                previous_ns, previous_bytes = self._last_sample
                elapsed_s = (now_mono_ns - previous_ns) / 1e9
                if elapsed_s > 0.5 and bytes_written >= previous_bytes:
                    write_mbps = (bytes_written - previous_bytes) / elapsed_s / (1024.0 * 1024.0)
            self._last_sample = (now_mono_ns, bytes_written)

        rate_bps = write_mbps * 1024.0 * 1024.0 if write_mbps else self._expected_bps
        usable_gb = max(free_gb - self._config.autostop_free_gb, 0.0)
        est_minutes = (usable_gb * _GB / rate_bps) / 60.0 if rate_bps > 0 else None

        if free_gb <= self._config.autostop_free_gb:
            level = "critical"
        elif free_gb <= self._config.warn_free_gb:
            level = "warn"
        else:
            level = "ok"

        changed = level != self._level
        self._level = level
        return DiskStatus(
            level=level,
            free_gb=free_gb,
            write_mbps=write_mbps,
            est_minutes_left=est_minutes,
            changed=changed,
            should_stop=level == "critical",
        )


@dataclass(frozen=True, slots=True)
class ThermalStatus:
    """Thermal state at one sample.

    Attributes:
        level: ``ok``, ``warn`` or ``critical``.
        zone: Hottest zone name, or None when no zone could be read.
        temp_c: Temperature of that zone.
        threshold: Threshold that was crossed, if any.
        changed: Whether the level differs from the previous sample.
        should_stop: Whether the session must be cleanly stopped.
    """

    level: str
    zone: str | None
    temp_c: float | None
    threshold: float | None
    changed: bool
    should_stop: bool

    def to_dict(self) -> dict[str, Any]:
        """Detail payload for ``thermal.warn`` / ``thermal.critical`` events."""
        return {
            "zone": self.zone,
            "temp_c": round(self.temp_c, 2) if self.temp_c is not None else None,
            "threshold": self.threshold,
            "level": self.level,
        }


class ThermalWatchdog:
    """Watches the hottest thermal zone against warn and critical thresholds."""

    def __init__(self, config: ThermalConfig) -> None:
        """Create the watchdog.

        Args:
            config: Thermal thresholds and the optional zone allow-list.
        """
        self._config = config
        self._level = "ok"

    @property
    def level(self) -> str:
        """Most recent level."""
        return self._level

    def poll(self, thermal_c: dict[str, float]) -> ThermalStatus:
        """Evaluate the thermal state.

        Args:
            thermal_c: Zone name to temperature in Celsius. Zones that could not
                be read must simply be absent -- on the target rig the
                ``cv[0-2]-thermal`` zones exist but return an empty value, and a
                fabricated 0 C there would mask a genuine overheat elsewhere.

        Returns:
            The evaluated :class:`ThermalStatus`.
        """
        candidates = thermal_c
        if self._config.zones:
            allowed = set(self._config.zones)
            candidates = {name: value for name, value in thermal_c.items() if name in allowed}

        if not candidates:
            changed = self._level != "ok"
            self._level = "ok"
            return ThermalStatus(
                level="ok", zone=None, temp_c=None, threshold=None, changed=changed, should_stop=False
            )

        zone, temp = max(candidates.items(), key=lambda item: item[1])
        if temp >= self._config.critical_c:
            level, threshold = "critical", self._config.critical_c
        elif temp >= self._config.warn_c:
            level, threshold = "warn", self._config.warn_c
        else:
            level, threshold = "ok", None

        changed = level != self._level
        self._level = level
        return ThermalStatus(
            level=level,
            zone=zone,
            temp_c=temp,
            threshold=threshold,
            changed=changed,
            should_stop=level == "critical",
        )


@dataclass(frozen=True, slots=True)
class ThrottleStatus:
    """Clock throttling state.

    Attributes:
        throttled: Whether a sustained frequency reduction was observed.
        clocks: Which clock domains are reduced.
        reduction: Fractional reduction from the observed maximum, per domain.
        changed: Whether this differs from the previous sample.
    """

    throttled: bool
    clocks: list[str]
    reduction: dict[str, float]
    changed: bool

    def to_dict(self) -> dict[str, Any]:
        """Detail payload for ``system.throttle`` events."""
        return {"clocks": self.clocks, "reduction": {k: round(v, 3) for k, v in self.reduction.items()}}


class ThrottleDetector:
    """Detects sustained CPU/GPU clock reduction by comparison against peak.

    The Orin does not expose a simple "I am throttling" flag through tegrastats
    on this L4T, so throttling is inferred: remember the highest frequency each
    domain has been observed to reach, and treat a sustained drop well below it
    *while the system is loaded* as throttling. Requiring the drop to persist
    across several samples avoids reporting ordinary DVFS idling as a fault.
    """

    def __init__(self, *, reduction_threshold: float = 0.25, sustained_samples: int = 3) -> None:
        """Create the detector.

        Args:
            reduction_threshold: Fractional drop from the observed peak that
                counts as throttling.
            sustained_samples: Consecutive samples required before reporting.
        """
        self._threshold = reduction_threshold
        self._required = sustained_samples
        self._peaks: dict[str, float] = {}
        self._streak = 0
        self._throttled = False

    def poll(self, *, cpu_freqs_mhz: list[int], gpu_freq_mhz: int | None, busy: bool) -> ThrottleStatus:
        """Evaluate throttling.

        Args:
            cpu_freqs_mhz: Per-core CPU frequencies from the metrics provider.
            gpu_freq_mhz: GPU frequency, or None when the platform does not
                report one (which is the case on L4T R39).
            busy: Whether the system is under load. An idle system at low clocks
                is DVFS working correctly, not throttling.

        Returns:
            The evaluated :class:`ThrottleStatus`.
        """
        current: dict[str, float] = {}
        if cpu_freqs_mhz:
            current["cpu"] = float(max(cpu_freqs_mhz))
        if gpu_freq_mhz:
            current["gpu"] = float(gpu_freq_mhz)

        reductions: dict[str, float] = {}
        for domain, value in current.items():
            peak = self._peaks.get(domain, 0.0)
            if value > peak:
                self._peaks[domain] = value
                peak = value
            if peak > 0:
                reduction = (peak - value) / peak
                if reduction >= self._threshold:
                    reductions[domain] = reduction

        if reductions and busy:
            self._streak += 1
        else:
            self._streak = 0

        throttled = self._streak >= self._required
        changed = throttled != self._throttled
        self._throttled = throttled
        return ThrottleStatus(
            throttled=throttled,
            clocks=sorted(reductions) if throttled else [],
            reduction=reductions if throttled else {},
            changed=changed,
        )


@dataclass(frozen=True, slots=True)
class StallDecision:
    """What to do about a camera that has stopped delivering frames.

    Attributes:
        camera_id: The stalled camera.
        action: ``restart`` or ``disable``.
        ms_since_last_frame: How long the camera has been silent.
        restart_count: Restarts performed within the escalation window.
    """

    camera_id: str
    action: str
    ms_since_last_frame: float
    restart_count: int

    def to_dict(self) -> dict[str, Any]:
        """Detail payload for ``camera.stall`` events."""
        return {
            "ms_since_last_frame": round(self.ms_since_last_frame, 1),
            "action": self.action,
            "restart_count": self.restart_count,
        }


class StallWatchdog:
    """Escalating stall policy for one camera.

    First stall restarts the pipeline. A second stall inside
    ``restart_window_s`` disables the camera and lets the session continue in a
    DEGRADED state, because a camera that will not stay up is better excluded
    than allowed to restart in a loop -- restart storms cost CSI bandwidth and
    can disturb the cameras that are still healthy.
    """

    def __init__(self, camera_id: str, *, stall_ms: int, restart_window_s: int, max_restarts: int) -> None:
        """Create the watchdog.

        Args:
            camera_id: Camera this watchdog governs.
            stall_ms: Silence beyond this is a stall.
            restart_window_s: Escalation window.
            max_restarts: Restarts tolerated within the window.
        """
        self._camera_id = camera_id
        self._stall_ns = stall_ms * 1_000_000
        self._window_ns = restart_window_s * 1_000_000_000
        self._max_restarts = max_restarts
        self._restarts: deque[int] = deque()
        self._stall_active = False

    @property
    def restart_count(self) -> int:
        """Restarts recorded inside the current window."""
        return len(self._restarts)

    def _trim(self, now_mono_ns: int) -> None:
        """Forget restarts that have aged out of the escalation window."""
        cutoff = now_mono_ns - self._window_ns
        while self._restarts and self._restarts[0] < cutoff:
            self._restarts.popleft()

    def poll(self, *, now_mono_ns: int, last_frame_mono_ns: int | None) -> StallDecision | None:
        """Check for a stall.

        Args:
            now_mono_ns: Current monotonic time.
            last_frame_mono_ns: When this camera last delivered a frame, or None
                if it never has.

        Returns:
            A decision when a *new* stall is detected, else None. A camera that
            remains stalled does not produce a decision every poll; the decision
            is emitted once per stall episode.
        """
        if last_frame_mono_ns is None:
            return None
        silence_ns = now_mono_ns - last_frame_mono_ns
        if silence_ns < self._stall_ns:
            self._stall_active = False
            return None
        if self._stall_active:
            return None

        self._stall_active = True
        self._trim(now_mono_ns)
        if len(self._restarts) >= self._max_restarts:
            action = "disable"
        else:
            action = "restart"
            self._restarts.append(now_mono_ns)
        return StallDecision(
            camera_id=self._camera_id,
            action=action,
            ms_since_last_frame=silence_ns / 1e6,
            restart_count=len(self._restarts),
        )

    def note_frame(self) -> None:
        """Clear the stall latch once frames resume."""
        self._stall_active = False
