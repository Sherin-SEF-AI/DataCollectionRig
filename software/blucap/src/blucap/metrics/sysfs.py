"""Subprocess-free metrics from ``/sys`` and ``/proc``.

This is the graceful-degradation path. When ``tegrastats`` is missing, refuses
to run, dies, or starts emitting a format blucap does not understand, the
collector switches here so that a session still records CPU load, memory and
thermals. Losing GPU and power telemetry degrades the *observability* of a
recording; losing the recording itself is unacceptable, and this module is what
keeps those two outcomes separate.

What this path can and cannot measure
-------------------------------------
Readable without any helper process:

* ``/sys/class/thermal/thermal_zone*/{type,temp}`` -- thermal zones,
* ``/proc/stat`` -- CPU utilisation, as a delta between two samples,
* ``/proc/meminfo`` -- total and used RAM,
* ``/sys/devices/system/cpu/cpu*/cpufreq/scaling_cur_freq`` -- core clocks.

Not readable without ``tegrastats``: GR3D (GPU) utilisation, NVENC activity,
memory-controller utilisation and the power rails. Those fields stay ``None``
and the sample is marked ``degraded=True``. They are never estimated from CPU
load or from the configured bitrate -- a plausible-looking invented number is
worse than an admitted gap, because nobody ever audits a number that looks
right.

Verified quirk on this rig (L4T R39.2.0)
----------------------------------------
Nine thermal zones exist. Three of them -- ``cv0-thermal``, ``cv1-thermal``,
``cv2-thermal`` -- expose a ``temp`` file whose read returns an **empty
string**. A naive ``int(Path(...).read_text())`` raises ``ValueError`` on this
exact hardware. :func:`read_thermal_zones` therefore skips any zone whose
``temp`` is empty, unparseable or unreadable, and reports only the zones that
actually answered.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Final

from blucap.clocks import mono_ns, real_ns
from blucap.metrics.tegrastats import PROVIDER_SYSFS, SystemSnapshot

__all__ = [
    "SysfsProvider",
    "read_thermal_zones",
    "read_meminfo_mb",
    "read_cpu_frequencies_mhz",
    "CpuTimes",
    "read_cpu_times",
    "THERMAL_ROOT",
    "PROC_STAT",
    "PROC_MEMINFO",
    "CPU_ROOT",
]

_LOG: Final[logging.Logger] = logging.getLogger("blucap.metrics.sysfs")

#: Kernel interfaces this provider reads. Exposed as module constants so tests
#: can point them at a fixture tree instead of monkeypatching file I/O.
THERMAL_ROOT: Final[Path] = Path("/sys/class/thermal")
PROC_STAT: Final[Path] = Path("/proc/stat")
PROC_MEMINFO: Final[Path] = Path("/proc/meminfo")
CPU_ROOT: Final[Path] = Path("/sys/devices/system/cpu")

#: Thermal ``temp`` files are in millidegrees Celsius.
_MILLI_C: Final[float] = 1000.0

#: Guard band for a plausible junction temperature. Disabled Tegra sensors emit
#: sentinels such as ``-274000`` (below absolute zero); publishing those as
#: readings would poison the watchdog and any downstream chart.
_MIN_PLAUSIBLE_C: Final[float] = -100.0
_MAX_PLAUSIBLE_C: Final[float] = 250.0


def _read_text(path: Path) -> str | None:
    """Read a small pseudo-file, returning ``None`` on any failure.

    ``/sys`` and ``/proc`` reads can fail with ``ENODEV``, ``EIO`` or
    ``EACCES`` at any moment as devices come and go. None of that may reach the
    engine, so every failure collapses to "unavailable".

    Args:
        path: File to read.

    Returns:
        The stripped contents, or ``None`` if it could not be read.
    """
    try:
        return path.read_text(encoding="utf-8", errors="replace").strip()
    except (OSError, ValueError):
        return None


def read_thermal_zones(root: Path | None = None) -> dict[str, float]:
    """Read every readable thermal zone.

    A zone contributes a reading only when both its ``type`` and its ``temp``
    can be read and ``temp`` parses to a plausible temperature. On this rig
    that silently drops ``cv0-thermal``, ``cv1-thermal`` and ``cv2-thermal``,
    whose ``temp`` files read back empty -- which is the entire reason this
    function exists rather than a one-line comprehension.

    Args:
        root: Thermal class directory; defaults to :data:`THERMAL_ROOT`.

    Returns:
        Zone name (the kernel's ``type`` string, e.g. ``cpu-thermal``) to
        current temperature in degrees Celsius. Empty when nothing is readable.
    """
    base = root if root is not None else THERMAL_ROOT
    zones: dict[str, float] = {}
    try:
        entries = sorted(base.glob("thermal_zone*"))
    except OSError as exc:
        _LOG.debug("cannot enumerate thermal zones under %s: %s", base, exc)
        return zones

    for entry in entries:
        raw_temp = _read_text(entry / "temp")
        if not raw_temp:
            # Present but empty: the cv*-thermal zones on L4T R39 behave this
            # way. Skipping is correct; there is no reading to report.
            continue
        try:
            celsius = int(raw_temp) / _MILLI_C
        except ValueError:
            _LOG.debug("thermal zone %s reported a non-numeric temp %r", entry.name, raw_temp)
            continue
        if not _MIN_PLAUSIBLE_C < celsius < _MAX_PLAUSIBLE_C:
            continue
        name = _read_text(entry / "type") or entry.name
        zones[name] = celsius
    return zones


def read_meminfo_mb(path: Path | None = None) -> tuple[float | None, float | None]:
    """Read total and used RAM in MB (MiB) from ``/proc/meminfo``.

    Used memory is ``MemTotal - MemAvailable``. ``MemAvailable`` is the
    kernel's own estimate of what a new allocation could obtain, which is the
    number that matters for "will the encoder be able to allocate buffers" --
    unlike ``MemFree``, it accounts for reclaimable page cache.

    Args:
        path: File to read; defaults to :data:`PROC_MEMINFO`.

    Returns:
        ``(used_mb, total_mb)``. Either element is ``None`` when the
        corresponding field could not be read.
    """
    text = _read_text(path if path is not None else PROC_MEMINFO)
    if text is None:
        return None, None

    total_kb: float | None = None
    available_kb: float | None = None
    for line in text.splitlines():
        key, _, rest = line.partition(":")
        if key == "MemTotal":
            total_kb = _leading_float(rest)
        elif key == "MemAvailable":
            available_kb = _leading_float(rest)
        if total_kb is not None and available_kb is not None:
            break

    total_mb = total_kb / 1024.0 if total_kb is not None else None
    if total_kb is None or available_kb is None:
        return None, total_mb
    return max(0.0, (total_kb - available_kb) / 1024.0), total_mb


def _leading_float(text: str) -> float | None:
    """Parse the leading number of a ``/proc/meminfo`` value (``12345 kB``)."""
    parts = text.split()
    if not parts:
        return None
    try:
        return float(parts[0])
    except ValueError:
        return None


def read_cpu_frequencies_mhz(root: Path | None = None) -> list[int]:
    """Read per-core current clock in MHz.

    ``cpufreq`` is absent on some kernels and on cores parked by the governor;
    such cores contribute nothing rather than a zero, matching how the
    ``tegrastats`` parser treats an ``off`` core.

    Args:
        root: CPU device root; defaults to :data:`CPU_ROOT`.

    Returns:
        Frequencies in MHz ordered by CPU index. Empty when unavailable.
    """
    base = root if root is not None else CPU_ROOT
    try:
        entries = sorted(base.glob("cpu[0-9]*"), key=_cpu_index)
    except OSError as exc:
        _LOG.debug("cannot enumerate CPUs under %s: %s", base, exc)
        return []

    frequencies: list[int] = []
    for entry in entries:
        raw = _read_text(entry / "cpufreq" / "scaling_cur_freq")
        if not raw:
            continue
        try:
            frequencies.append(round(int(raw) / 1000))
        except ValueError:
            continue
    return frequencies


def _cpu_index(path: Path) -> int:
    """Sort key extracting the numeric index from a ``cpuN`` directory name.

    Without this, ``cpu10`` sorts before ``cpu2`` and the frequency list no
    longer lines up with the per-core utilisation list.
    """
    digits = path.name[3:]
    return int(digits) if digits.isdigit() else 1 << 30


@dataclass(frozen=True, slots=True)
class CpuTimes:
    """Cumulative jiffy counters for one CPU line of ``/proc/stat``.

    Attributes:
        total: Sum of the eight independent fields
            ``user nice system idle iowait irq softirq steal``. The trailing
            ``guest`` and ``guest_nice`` fields are deliberately excluded: the
            kernel already counts guest time inside ``user`` and ``nice``, so
            adding them would inflate the denominator and understate
            utilisation on any host that ever runs a guest.
        idle: ``idle`` plus ``iowait``; time the CPU had nothing to run.
    """

    total: int
    idle: int

    def utilisation_since(self, previous: CpuTimes) -> float | None:
        """Percentage of time busy between ``previous`` and this sample.

        Args:
            previous: The earlier sample of the same CPU.

        Returns:
            Utilisation in percent, or ``None`` when no time elapsed or the
            counters went backwards (CPU hotplug resets them), because there is
            no measurement to report in either case.
        """
        total_delta = self.total - previous.total
        idle_delta = self.idle - previous.idle
        if total_delta <= 0 or idle_delta < 0:
            return None
        busy = total_delta - idle_delta
        return max(0.0, min(100.0, 100.0 * busy / total_delta))


def read_cpu_times(path: Path | None = None) -> tuple[CpuTimes | None, list[CpuTimes]]:
    """Read the aggregate and per-core jiffy counters from ``/proc/stat``.

    Args:
        path: File to read; defaults to :data:`PROC_STAT`.

    Returns:
        ``(aggregate, per_core)``. The aggregate is ``None`` and the list empty
        when ``/proc/stat`` is unreadable.
    """
    text = _read_text(path if path is not None else PROC_STAT)
    if text is None:
        return None, []

    aggregate: CpuTimes | None = None
    per_core: list[CpuTimes] = []
    for line in text.splitlines():
        if not line.startswith("cpu"):
            continue
        parts = line.split()
        label = parts[0]
        try:
            values = [int(value) for value in parts[1:]]
        except ValueError:
            continue
        if len(values) < 5:
            continue
        # Field order: user nice system idle iowait irq softirq steal
        #              guest guest_nice
        # Only the first eight are independent; guest/guest_nice are already
        # included in user/nice and must not be added a second time.
        times = CpuTimes(total=sum(values[:8]), idle=values[3] + values[4])
        if label == "cpu":
            aggregate = times
        else:
            per_core.append(times)
    return aggregate, per_core


class SysfsProvider:
    """Metrics from kernel interfaces only, with no helper process.

    CPU utilisation is a *delta* between consecutive samples, which is the only
    correct way to compute it from ``/proc/stat``: the file holds cumulative
    counters since boot, so a single read describes average load since power-on
    and is useless for spotting a thermal-throttling event during a recording.

    The provider always reports itself :attr:`degraded`, because it structurally
    cannot measure GPU, encoder, memory-controller or power draw on this
    platform. It never reports itself :attr:`failed`: there is no process to
    lose, and a partially readable ``/proc`` still yields a useful sample. That
    is deliberate -- it makes this the terminal fallback, so the collector can
    never end up with nowhere left to fall back to.
    """

    def __init__(
        self,
        *,
        thermal_root: Path | None = None,
        proc_stat: Path | None = None,
        proc_meminfo: Path | None = None,
        cpu_root: Path | None = None,
    ) -> None:
        """Create the provider.

        Args:
            thermal_root: Override for :data:`THERMAL_ROOT`.
            proc_stat: Override for :data:`PROC_STAT`.
            proc_meminfo: Override for :data:`PROC_MEMINFO`.
            cpu_root: Override for :data:`CPU_ROOT`.
        """
        self._thermal_root = thermal_root
        self._proc_stat = proc_stat
        self._proc_meminfo = proc_meminfo
        self._cpu_root = cpu_root

        self._previous_aggregate: CpuTimes | None = None
        self._previous_per_core: list[CpuTimes] = []
        self._last_cpu_util_pct: float | None = None
        self._last_per_cpu_util_pct: list[float] = []
        self._started = False

    # ------------------------------------------------------------- identity

    @property
    def name(self) -> str:
        """Provider identifier written into every sample."""
        return PROVIDER_SYSFS

    @property
    def degraded(self) -> bool:
        """Always True: GPU, encoder, EMC and power cannot be read from sysfs."""
        return True

    @property
    def failed(self) -> bool:
        """Always False: this provider is the terminal fallback."""
        return False

    @property
    def failure_reason(self) -> str | None:
        """Always ``None``: this provider cannot fail as a whole."""
        return None

    # -------------------------------------------------------------- control

    def start(self) -> None:
        """Take the baseline CPU counters so the first delta is meaningful."""
        aggregate, per_core = read_cpu_times(self._proc_stat)
        self._previous_aggregate = aggregate
        self._previous_per_core = per_core
        self._started = True

    def stop(self) -> None:
        """Drop the baseline. Idempotent; there is nothing else to release."""
        self._previous_aggregate = None
        self._previous_per_core = []
        self._started = False

    def latest(self) -> SystemSnapshot | None:
        """Sample every readable interface and return a snapshot.

        Always returns a snapshot -- even a sample where every value is
        ``None`` records that the engine was alive and that nothing could be
        measured, which is itself a finding worth having in the record.

        Returns:
            The snapshot. Never ``None``, never raises.
        """
        try:
            return self._sample()
        except Exception as exc:  # noqa: BLE001 -- metrics may never raise
            _LOG.warning("sysfs metrics sample failed: %r", exc, exc_info=True)
            return SystemSnapshot(
                ts_mono_ns=mono_ns(),
                ts_real_ns=real_ns(),
                provider=PROVIDER_SYSFS,
                degraded=True,
            )

    # ------------------------------------------------------------ internals

    def _sample(self) -> SystemSnapshot:
        """Build one snapshot from the kernel interfaces."""
        if not self._started:
            # Sampling without start() would have no baseline and report no
            # CPU utilisation at all; take the baseline now instead.
            self.start()

        cpu_util, per_cpu = self._sample_cpu()
        used_mb, total_mb = read_meminfo_mb(self._proc_meminfo)
        return SystemSnapshot(
            ts_mono_ns=mono_ns(),
            ts_real_ns=real_ns(),
            cpu_util_pct=cpu_util,
            per_cpu_util_pct=per_cpu,
            cpu_freqs_mhz=read_cpu_frequencies_mhz(self._cpu_root),
            # No sysfs interface exposes these on L4T R39. Reporting None is
            # the whole point of this provider being marked degraded.
            gpu_util_pct=None,
            gpu_freq_mhz=None,
            encoder_util_pct=None,
            emc_util_pct=None,
            ram_used_mb=used_mb,
            ram_total_mb=total_mb,
            thermal_c=read_thermal_zones(self._thermal_root),
            power_mw={},
            provider=PROVIDER_SYSFS,
            degraded=True,
        )

    def _sample_cpu(self) -> tuple[float | None, list[float]]:
        """Compute CPU utilisation as a delta against the previous sample.

        When two samples land in the same jiffy the delta carries no
        information. Rather than report a meaningless 0 %, the previous
        computed value is repeated: it is a real measurement over a real
        interval, just not a fresh one.

        Returns:
            ``(aggregate_percent, per_core_percent)``.
        """
        aggregate, per_core = read_cpu_times(self._proc_stat)
        if aggregate is None:
            return self._last_cpu_util_pct, list(self._last_per_cpu_util_pct)

        overall: float | None = None
        if self._previous_aggregate is not None:
            overall = aggregate.utilisation_since(self._previous_aggregate)

        per_core_pct: list[float] = []
        if len(per_core) == len(self._previous_per_core):
            for current, previous in zip(per_core, self._previous_per_core, strict=True):
                value = current.utilisation_since(previous)
                if value is not None:
                    per_core_pct.append(value)

        self._previous_aggregate = aggregate
        self._previous_per_core = per_core

        if overall is None:
            overall = self._last_cpu_util_pct
        else:
            self._last_cpu_util_pct = overall
        if not per_core_pct:
            per_core_pct = list(self._last_per_cpu_util_pct)
        else:
            self._last_per_cpu_util_pct = list(per_core_pct)
        return overall, per_core_pct
