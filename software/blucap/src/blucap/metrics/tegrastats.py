"""``tegrastats`` line parsing and supervision of the ``tegrastats`` process.

Why this module exists
----------------------
On a Jetson the only supported way to read GPU, memory-controller and
per-rail power activity from userspace is NVIDIA's ``tegrastats`` binary.
There is no stable sysfs interface for those counters, so blucap shells out
to it -- but a data-collection engine must never depend on a helper process
staying alive. Everything here is therefore built so that *any* failure of
``tegrastats`` (missing binary, refused start, silent death, format change)
downgrades the metrics stream instead of touching the recording.

Why :class:`SystemSnapshot` is defined here
-------------------------------------------
``tegrastats`` observes the richest field set of any provider on this
platform, so its output defines the shape of a system sample. The sysfs and
simulated providers fill a documented subset of the same structure and set
``degraded=True``; keeping the definition next to the parser that populates
every field keeps the "which fields can actually be measured, and by whom"
question answerable in one place.

Platform reality on this rig (JetPack 7.2 / L4T R39.2.0), measured
-------------------------------------------------------------------
A verbatim line captured while the hardware H.265 encoder was encoding
1920x1536@30 UYVY::

    07-31-2026 09:41:37 RAM 12160/62817MB (lfb 45x4MB) CPU [38%@2201,...]
    GR3D_FREQ 47% cpu@51.593C/51.593C ... VDD_GPU_SOC 6767mW/6968mW/7168mW ...

Three facts follow, and they are load bearing:

* There is **no** ``NVENC`` field and **no** ``EMC_FREQ`` field on this
  release, not even under sustained encode. Therefore
  :attr:`SystemSnapshot.encoder_util_pct` and
  :attr:`SystemSnapshot.emc_util_pct` are ``None`` here. They are never
  synthesised from load, bitrate or anything else: an absent measurement is
  reported as absent.
* ``GR3D_FREQ`` is a bare percentage (``42%``) with no ``@freq`` suffix, so
  :attr:`SystemSnapshot.gpu_freq_mhz` is ``None`` here.
* Temperatures are ``name@CUR C/MAX C``. The *current* value is taken; the
  running maximum is a different quantity and is not recorded as if it were
  the reading.

Thermal zone naming
-------------------
``tegrastats`` labels the zones with short names (``cpu``, ``tj``, ``soc0``)
while the kernel calls the very same sensors ``cpu-thermal``, ``tj-thermal``
and ``soc0-thermal`` in ``/sys/class/thermal/thermal_zone*/type``. Measured
side by side on this rig the two agree to the millidegree, so they are the same
reading under two labels.

The kernel ``type`` string is the vocabulary the rest of blucap uses: it is
what ``thermal.zones`` in ``config.yaml`` is documented and shipped to contain,
and it is what :mod:`blucap.metrics.sysfs` reports. This module therefore
canonicalises the short ``tegrastats`` labels onto it through the explicit
table :data:`_TEGRASTATS_ZONE_ALIASES`.

Two consequences make this mandatory rather than cosmetic:

* ``ThermalConfig.zones`` is an allow-list matched by name. Left uncanonicalised
  it can never match under the default ``tegrastats`` provider, and the thermal
  watchdog then reports ``ok`` forever -- silently disabling the critical
  auto-stop on a vehicle.
* A mid-session fallback from ``tegrastats`` to sysfs would otherwise rename
  every key in ``metrics.jsonl`` half way through a recording.

Only renaming happens: a label not in the table is passed through verbatim
rather than being given an invented ``-thermal`` suffix, because inventing a
kernel zone name that does not exist on that platform would be a fabrication.

The parser still understands the older JetPack 4.x/5.x fields
(``EMC_FREQ 0%@2133``, ``NVENC 716``, ``GR3D_FREQ 42%@624``, unitless power
rails) because a fleet is not upgraded atomically and a rig that is one
JetPack behind must still report usable metrics.
"""

from __future__ import annotations

import logging
import re
import shutil
import subprocess
import threading
from dataclasses import dataclass, field
from typing import Any, Final, Protocol, runtime_checkable

from blucap.clocks import mono_ns, real_ns

__all__ = [
    "SystemSnapshot",
    "MetricsProvider",
    "TegrastatsProvider",
    "parse_tegrastats_line",
    "has_timestamp_prefix",
    "TEGRASTATS_BINARY",
    "PROVIDER_TEGRASTATS",
    "PROVIDER_SYSFS",
    "PROVIDER_FAKE",
    "PROVIDER_NONE",
]

_LOG: Final[logging.Logger] = logging.getLogger("blucap.metrics.tegrastats")

#: Default binary name. Resolved through ``PATH`` with :func:`shutil.which` at
#: start time, so a rig that installs it elsewhere only has to fix ``PATH``.
TEGRASTATS_BINARY: Final[str] = "tegrastats"

#: Provider identifiers written into every sample. They are part of the
#: ``metrics.jsonl`` contract: a consumer must be able to tell which code path
#: produced a number, months later, without guessing.
PROVIDER_TEGRASTATS: Final[str] = "tegrastats"
PROVIDER_SYSFS: Final[str] = "sysfs"
PROVIDER_FAKE: Final[str] = "fake"
PROVIDER_NONE: Final[str] = "none"

#: Thermal zone names reported by ``tegrastats`` that are not measurements.
#: ``PMIC`` is a fixed placeholder that always reads 100 C on the Tegra
#: releases that emit it; forwarding it would hand the engine watchdog a
#: permanent bogus over-temperature. Dropping it is the honest option -- the
#: alternative is publishing a constant as if it were a sensor.
_PLACEHOLDER_THERMAL_ZONES: Final[frozenset[str]] = frozenset({"PMIC"})

#: Short ``tegrastats`` zone label -> kernel ``/sys/class/thermal`` ``type``
#: name for the *same* physical sensor on the Orin thermal map. Verified on the
#: target rig by sampling both interfaces in the same instant: the pairs agree
#: to the millidegree.
#:
#: This is a rename, never a new measurement. Case-sensitive on purpose: the
#: Xavier/TX2-era ``tegrastats`` prints upper-case labels (``CPU``, ``GPU``,
#: ``AO``) whose kernel zones are named differently again (``CPU-therm``), so
#: those must not be folded into the Orin names. They fall through untouched.
_TEGRASTATS_ZONE_ALIASES: Final[dict[str, str]] = {
    "cpu": "cpu-thermal",
    "gpu": "gpu-thermal",
    "tj": "tj-thermal",
    "soc0": "soc0-thermal",
    "soc1": "soc1-thermal",
    "soc2": "soc2-thermal",
    "cv0": "cv0-thermal",
    "cv1": "cv1-thermal",
    "cv2": "cv2-thermal",
}

#: Temperatures outside this band are sentinels, not readings. Tegra drivers
#: emit values such as ``-274C`` (below absolute zero) for a disabled sensor.
_MIN_PLAUSIBLE_C: Final[float] = -100.0
_MAX_PLAUSIBLE_C: Final[float] = 250.0


# --------------------------------------------------------------------------
# Snapshot
# --------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class SystemSnapshot:
    """One immutable observation of system-wide load, thermals and power.

    Instances cross the reader-thread/asyncio boundary, so they are frozen and
    hold only plain data.

    Every optional field follows the same rule: ``None`` means *not measured on
    this platform by this provider*, never "zero". A consumer that sees
    ``encoder_util_pct is None`` knows the number was unavailable, and can say
    so, instead of charting a fabricated zero.

    Attributes:
        ts_mono_ns: CLOCK_MONOTONIC when the sample was taken. Authoritative
            for ordering and for ring-buffer ageing, because it never steps.
        ts_real_ns: CLOCK_REALTIME when the sample was taken, for joining
            against other data sources.
        cpu_util_pct: Mean utilisation across the cores that reported one.
            ``None`` when no core reported.
        per_cpu_util_pct: Per-core utilisation. Empty when unknown. Cores that
            the kernel reports as ``off`` are omitted -- an offline core has no
            utilisation, and inserting a zero would understate the mean.
        cpu_freqs_mhz: Per-core clock in MHz. Empty when unknown; offline cores
            contribute nothing.
        gpu_util_pct: GR3D (3D engine) utilisation percentage.
        gpu_freq_mhz: GR3D clock in MHz. ``None`` on L4T R39, whose
            ``GR3D_FREQ`` field carries no ``@freq`` suffix.
        encoder_util_pct: NVENC activity. ``None`` on L4T R39, which emits no
            ``NVENC`` field even while the hardware encoder is saturated. On
            JetPack 4.x/5.x the field exists; see :func:`parse_tegrastats_line`
            for exactly what its value means there.
        emc_util_pct: External memory controller utilisation percentage.
            ``None`` on L4T R39, which emits no ``EMC_FREQ`` field.
        ram_used_mb: Used system RAM in MB (MiB, as ``tegrastats`` reports it).
        ram_total_mb: Total system RAM in MB.
        thermal_c: Zone name to current temperature in degrees Celsius. Every
            provider uses one vocabulary -- the kernel
            ``/sys/class/thermal/thermal_zone*/type`` string (``cpu-thermal``,
            ``tj-thermal``) -- so the keys do not change when the collector
            falls back from ``tegrastats`` to sysfs mid-session, and so the
            ``thermal.zones`` allow-list in ``config.yaml`` matches whichever
            provider is active. See :data:`_TEGRASTATS_ZONE_ALIASES`.
        power_mw: Power rail name to instantaneous milliwatts.
        provider: Which code path produced this sample; one of
            :data:`PROVIDER_TEGRASTATS`, :data:`PROVIDER_SYSFS`,
            :data:`PROVIDER_FAKE`.
        degraded: True when the sample comes from a fallback or simulated
            path and therefore cannot carry the full field set. Consumers must
            not present a degraded sample as complete telemetry.
    """

    ts_mono_ns: int
    ts_real_ns: int
    cpu_util_pct: float | None = None
    per_cpu_util_pct: list[float] = field(default_factory=list)
    cpu_freqs_mhz: list[int] = field(default_factory=list)
    gpu_util_pct: float | None = None
    gpu_freq_mhz: int | None = None
    encoder_util_pct: float | None = None
    emc_util_pct: float | None = None
    ram_used_mb: float | None = None
    ram_total_mb: float | None = None
    thermal_c: dict[str, float] = field(default_factory=dict)
    power_mw: dict[str, float] = field(default_factory=dict)
    provider: str = PROVIDER_NONE
    degraded: bool = True

    def to_dict(self) -> dict[str, Any]:
        """Return the complete JSON-safe form of the snapshot.

        Used by the control API and the GUI, which want every field including
        the per-core detail that ``metrics.jsonl`` does not carry.
        """
        return {
            "ts_mono_ns": self.ts_mono_ns,
            "ts_real_ns": self.ts_real_ns,
            "cpu_util_pct": self.cpu_util_pct,
            "per_cpu_util_pct": list(self.per_cpu_util_pct),
            "cpu_freqs_mhz": list(self.cpu_freqs_mhz),
            "gpu_util_pct": self.gpu_util_pct,
            "gpu_freq_mhz": self.gpu_freq_mhz,
            "encoder_util_pct": self.encoder_util_pct,
            "emc_util_pct": self.emc_util_pct,
            "ram_used_mb": self.ram_used_mb,
            "ram_total_mb": self.ram_total_mb,
            "thermal_c": dict(self.thermal_c),
            "power_mw": dict(self.power_mw),
            "provider": self.provider,
            "degraded": self.degraded,
        }

    def system_fields(self) -> dict[str, Any]:
        """Return the system half of a ``metrics.jsonl`` line.

        The engine composes each metrics line from a per-camera half and a
        system half. This method owns the system half so that the field names
        are declared exactly once, here, next to the code that measures them --
        a rename can then never desynchronise the engine from the collector.

        Returns:
            A mapping with the ``metrics.jsonl`` system keys. ``thermal`` is a
            copy, so the caller may fold camera-specific entries into it
            without mutating the snapshot.
        """
        return {
            "cpu_util_pct": self.cpu_util_pct,
            "gpu_util_pct": self.gpu_util_pct,
            "encoder_util_pct": self.encoder_util_pct,
            "emc_util_pct": self.emc_util_pct,
            "ram_used_mb": self.ram_used_mb,
            "ram_total_mb": self.ram_total_mb,
            "thermal": dict(self.thermal_c),
            "power_mw": dict(self.power_mw),
            "metrics_provider": self.provider,
            "metrics_degraded": self.degraded,
        }


@runtime_checkable
class MetricsProvider(Protocol):
    """Contract every metrics source implements.

    Deliberately tiny. A provider is a passive sampler: it is started once,
    polled from the collector's asyncio task, and stopped once. It must never
    block the caller and must never raise -- an unavailable measurement is
    reported as ``None``, and an unusable provider reports itself unusable so
    the collector can fall back.
    """

    @property
    def name(self) -> str:
        """Stable provider identifier written into every sample."""

    @property
    def degraded(self) -> bool:
        """Whether this provider's samples are incomplete or simulated."""

    def start(self) -> None:
        """Begin sampling. Must not raise, and must not block."""

    def stop(self) -> None:
        """Release every resource the provider owns. Idempotent."""

    def latest(self) -> SystemSnapshot | None:
        """Return the most recent sample, or ``None`` if none is available."""


# --------------------------------------------------------------------------
# Parsing
# --------------------------------------------------------------------------

#: ``MM-DD-YYYY HH:MM:SS`` prefix. Recognised so it cannot be mistaken for a
#: data field, but deliberately *not* used as the sample timestamp: it has one
#: second resolution and carries no UTC offset, whereas every other timestamp
#: in blucap comes from :mod:`blucap.clocks`.
_TIMESTAMP_RE: Final[re.Pattern[str]] = re.compile(r"^\s*\d{2}-\d{2}-\d{4}\s+\d{2}:\d{2}:\d{2}\b")

_RAM_RE: Final[re.Pattern[str]] = re.compile(r"\bRAM\s+(\d+)/(\d+)\s*MB\b")
_CPU_BLOCK_RE: Final[re.Pattern[str]] = re.compile(r"\bCPU\s*\[([^\]]*)\]")
_CPU_CORE_RE: Final[re.Pattern[str]] = re.compile(r"^(\d+)%(?:@(\d+))?$")
_GR3D_RE: Final[re.Pattern[str]] = re.compile(r"\bGR3D_FREQ\s+(\d+)%(?:@\[?(\d+))?")
_EMC_RE: Final[re.Pattern[str]] = re.compile(r"\bEMC_FREQ\s+(\d+)%(?:@\[?(\d+))?")
_NVENC_RE: Final[re.Pattern[str]] = re.compile(r"\bNVENC\s+(\d+)(%)?")
_TEMP_RE: Final[re.Pattern[str]] = re.compile(
    r"\b([A-Za-z][A-Za-z0-9_]*)@(-?\d+(?:\.\d+)?)C(?:/(-?\d+(?:\.\d+)?)C)?"
)
#: Modern rails carry an explicit ``mW`` unit on every value. Requiring the
#: unit is what stops ``RAM 12006/62817MB`` from being mistaken for a rail.
_POWER_RE: Final[re.Pattern[str]] = re.compile(
    r"\b([A-Z][A-Z0-9_]*[A-Z0-9])\s+(\d+)mW(?:/(\d+)mW)?(?:/(\d+)mW)?"
)
#: JetPack 4.x printed rails unitless (``VDD_IN 4160/4160``). Anchored to the
#: known rail-name prefixes so it cannot swallow an unrelated ``NAME a/b`` pair.
_LEGACY_POWER_RE: Final[re.Pattern[str]] = re.compile(
    r"\b((?:VDD|VIN|POM)[A-Z0-9_]*)\s+(\d+)/(\d+)(?![\dmMkK])"
)


def parse_tegrastats_line(line: str) -> SystemSnapshot | None:
    """Parse one ``tegrastats`` output line into a :class:`SystemSnapshot`.

    Pure and total: it reads no clock-dependent state other than sampling the
    current time for the snapshot stamps, and it never raises. Anything it
    cannot make sense of yields ``None`` so the caller can count the failure
    and degrade, rather than dying on an unexpected firmware format.

    Field handling, and the reasoning behind each choice:

    * ``RAM used/totalMB`` -- taken as reported; the ``(lfb NxSIZE)`` largest
      free block is not part of the snapshot contract and is ignored.
    * ``CPU [pct@freq,...]`` -- a core may read ``off``; it is omitted from
      both lists rather than counted as 0 %, which would drag the mean down
      and misrepresent the load on the cores that are actually running.
    * ``GR3D_FREQ 42%`` and ``GR3D_FREQ 42%@624`` are both accepted. On L4T
      R39 only the first form occurs, so ``gpu_freq_mhz`` is ``None`` there.
    * ``EMC_FREQ 0%@2133`` -- percentage into ``emc_util_pct``. Absent on L4T
      R39, which therefore reports ``None``.
    * ``NVENC`` -- absent on L4T R39, which therefore reports ``None``. When
      present it is recorded in ``encoder_util_pct``. Note for consumers: on
      JetPack 4.x/5.x the bare form (``NVENC 716``) is the encoder *clock in
      MHz*, and only the ``NVENC 12%`` form is a percentage. Both are surfaced
      through the single encoder field the schema defines; a value above 100
      is a clock, not a percentage. Nothing is scaled or invented either way.
    * ``name@CUR C/MAX C`` -- the current reading is used, keyed by the kernel
      thermal-zone name rather than the short ``tegrastats`` label, so every
      provider speaks one vocabulary (see :data:`_TEGRASTATS_ZONE_ALIASES`).
      Placeholder zones (see :data:`_PLACEHOLDER_THERMAL_ZONES`) and out-of-band
      sentinel values are dropped rather than published as measurements.
    * ``RAIL cur/avg/maxmW`` -- the instantaneous value is used; the rolling
      average and maximum describe a different window and are not recorded as
      if they were the reading.

    Args:
        line: One line of ``tegrastats`` output, with or without its timestamp
            prefix and with or without a trailing newline.

    Returns:
        The parsed snapshot, or ``None`` if the line carries no recognisable
        ``tegrastats`` field.
    """
    try:
        return _parse_line(line)
    except Exception:  # noqa: BLE001 -- a metrics parser may never raise
        _LOG.debug("tegrastats line rejected by parser", exc_info=True)
        return None


def _parse_line(line: str) -> SystemSnapshot | None:
    """Do the parsing for :func:`parse_tegrastats_line`.

    Split out so the public entry point can wrap every conceivable failure --
    including a regex engine surprise on a corrupt line -- in one place.
    """
    if not isinstance(line, str):
        return None
    text = line.strip()
    if not text:
        return None

    ram_match = _RAM_RE.search(text)
    cpu_match = _CPU_BLOCK_RE.search(text)
    gpu_match = _GR3D_RE.search(text)
    if ram_match is None and cpu_match is None and gpu_match is None:
        # Not a tegrastats sample: an error message, a banner, or noise.
        return None

    ram_used: float | None = None
    ram_total: float | None = None
    if ram_match is not None:
        ram_used = float(ram_match.group(1))
        ram_total = float(ram_match.group(2))

    per_cpu: list[float] = []
    cpu_freqs: list[int] = []
    if cpu_match is not None:
        per_cpu, cpu_freqs = _parse_cpu_block(cpu_match.group(1))

    gpu_util: float | None = None
    gpu_freq: int | None = None
    if gpu_match is not None:
        gpu_util = float(gpu_match.group(1))
        gpu_freq = int(gpu_match.group(2)) if gpu_match.group(2) is not None else None

    emc_util: float | None = None
    if (emc_match := _EMC_RE.search(text)) is not None:
        emc_util = float(emc_match.group(1))

    encoder_util: float | None = None
    if (nvenc_match := _NVENC_RE.search(text)) is not None:
        encoder_util = float(nvenc_match.group(1))

    return SystemSnapshot(
        ts_mono_ns=mono_ns(),
        ts_real_ns=real_ns(),
        cpu_util_pct=_mean(per_cpu),
        per_cpu_util_pct=per_cpu,
        cpu_freqs_mhz=cpu_freqs,
        gpu_util_pct=gpu_util,
        gpu_freq_mhz=gpu_freq,
        encoder_util_pct=encoder_util,
        emc_util_pct=emc_util,
        ram_used_mb=ram_used,
        ram_total_mb=ram_total,
        thermal_c=_parse_temperatures(text),
        power_mw=_parse_power(text),
        provider=PROVIDER_TEGRASTATS,
        degraded=False,
    )


def _parse_cpu_block(block: str) -> tuple[list[float], list[int]]:
    """Parse the ``[33%@729,...,off]`` core list.

    Args:
        block: The text between the brackets.

    Returns:
        ``(per_core_utilisation, per_core_frequency_mhz)``. Offline cores and
        unrecognised entries appear in neither list, because neither a
        utilisation nor a clock was reported for them.
    """
    utilisations: list[float] = []
    frequencies: list[int] = []
    for raw_entry in block.split(","):
        entry = raw_entry.strip()
        if not entry or entry.lower() == "off":
            continue
        match = _CPU_CORE_RE.match(entry)
        if match is None:
            continue
        utilisations.append(float(match.group(1)))
        if match.group(2) is not None:
            frequencies.append(int(match.group(2)))
    return utilisations, frequencies


def _canonical_zone_name(name: str) -> str:
    """Map a ``tegrastats`` zone label onto the kernel ``type`` vocabulary.

    Args:
        name: The label exactly as ``tegrastats`` printed it.

    Returns:
        The ``/sys/class/thermal/thermal_zone*/type`` name of the same sensor
        when one is known, otherwise ``name`` unchanged. An unknown label is
        never given a synthesised ``-thermal`` suffix: that would assert the
        existence of a kernel zone nobody has verified.
    """
    return _TEGRASTATS_ZONE_ALIASES.get(name, name)


def _parse_temperatures(text: str) -> dict[str, float]:
    """Extract ``zone -> current temperature`` in degrees Celsius.

    Args:
        text: The whole tegrastats line.

    Returns:
        Every plausible zone reading, keyed by the kernel thermal-zone name
        (see :func:`_canonical_zone_name`).
    """
    zones: dict[str, float] = {}
    for match in _TEMP_RE.finditer(text):
        name = match.group(1)
        if name in _PLACEHOLDER_THERMAL_ZONES:
            continue
        try:
            current = float(match.group(2))
        except ValueError:
            continue
        if not _MIN_PLAUSIBLE_C < current < _MAX_PLAUSIBLE_C:
            continue
        zones[_canonical_zone_name(name)] = current
    return zones


def _parse_power(text: str) -> dict[str, float]:
    """Extract ``rail -> instantaneous milliwatts``.

    The modern ``mW``-suffixed form wins over the legacy unitless form for the
    same rail name, since a release emitting both would be emitting the newer
    one authoritatively.

    Args:
        text: The whole tegrastats line.

    Returns:
        Instantaneous power per rail in milliwatts.
    """
    rails: dict[str, float] = {}
    for match in _POWER_RE.finditer(text):
        try:
            rails[match.group(1)] = float(match.group(2))
        except ValueError:
            continue
    for match in _LEGACY_POWER_RE.finditer(text):
        name = match.group(1)
        if name in rails:
            continue
        try:
            rails[name] = float(match.group(2))
        except ValueError:
            continue
    return rails


def _mean(values: list[float]) -> float | None:
    """Arithmetic mean, or ``None`` for an empty sequence.

    Returning ``None`` rather than 0.0 keeps "no core reported" distinct from
    "every core was idle".
    """
    if not values:
        return None
    return sum(values) / len(values)


def has_timestamp_prefix(line: str) -> bool:
    """Whether a line begins with the ``MM-DD-YYYY HH:MM:SS`` prefix.

    Exposed for diagnostics (``blucap doctor``) that want to distinguish
    "tegrastats printed something that is not a sample" from "tegrastats
    printed a sample we failed to understand".

    Like :func:`parse_tegrastats_line` it is total: anything that is not a
    string is simply "no prefix", because a diagnostic helper on the
    observability path may not raise into its caller.

    Args:
        line: Candidate output line.

    Returns:
        True when the timestamp prefix is present.
    """
    if not isinstance(line, str):
        return False
    return _TIMESTAMP_RE.match(line) is not None


# --------------------------------------------------------------------------
# Supervised tegrastats process
# --------------------------------------------------------------------------


class TegrastatsProvider:
    """Supervises a ``tegrastats`` subprocess and publishes its latest sample.

    The process is read by one daemon thread, which is the only thread that
    touches the pipe. Callers only ever see :meth:`latest`, which returns the
    most recent successfully parsed snapshot without blocking.

    The class is built around one rule: **metrics must never be able to stop a
    recording**. Every failure mode is therefore terminal-but-quiet -- the
    provider marks itself failed, records a human-readable reason, tears the
    process down, and lets :class:`~blucap.metrics.collector.MetricsCollector`
    fall back to sysfs. The failure modes handled are:

    * the binary is not on ``PATH`` (not a Jetson, or a stripped image),
    * the process refuses to start or dies (another instance already holds the
      device, OOM kill, permissions),
    * output stops arriving while the process is still alive (a wedged driver);
      detected as a stall rather than waited on forever,
    * output arrives but stops being parseable after a firmware upgrade;
      detected after ``max_consecutive_parse_failures`` lines so that a single
      interleaved warning line does not trip the fallback.
    """

    def __init__(
        self,
        *,
        interval_ms: int = 1000,
        binary: str | None = None,
        max_consecutive_parse_failures: int = 20,
        stall_timeout_s: float | None = None,
        terminate_timeout_s: float = 3.0,
    ) -> None:
        """Create a provider. No process is started until :meth:`start`.

        Args:
            interval_ms: Value passed to ``tegrastats --interval``.
            binary: Binary to run. ``None`` resolves :data:`TEGRASTATS_BINARY`
                at start time, which keeps the lookup patchable in tests and
                lets an operator override the path without editing code.
            max_consecutive_parse_failures: Unparseable lines in a row that
                mark the provider failed.
            stall_timeout_s: Seconds without any output that mark the provider
                failed. ``None`` derives a value from ``interval_ms``, which is
                the only sensible scale for "late".
            terminate_timeout_s: Grace period between ``SIGTERM`` and
                ``SIGKILL`` on shutdown.
        """
        self._interval_ms = int(interval_ms)
        self._binary = binary
        self._max_parse_failures = max(1, int(max_consecutive_parse_failures))
        self._stall_timeout_ns = int(
            (stall_timeout_s if stall_timeout_s is not None else max(10.0, 10.0 * self._interval_ms / 1000.0))
            * 1e9
        )
        self._terminate_timeout_s = float(terminate_timeout_s)

        self._lock = threading.Lock()
        self._stop_lock = threading.Lock()
        self._stopping = threading.Event()

        self._proc: subprocess.Popen[str] | None = None
        self._thread: threading.Thread | None = None
        self._resolved_binary: str | None = None

        self._latest: SystemSnapshot | None = None
        self._failed = False
        self._failure_reason: str | None = None
        self._consecutive_parse_failures = 0
        self._last_unparsed_line: str | None = None
        self._lines_seen = 0
        self._lines_parsed = 0
        self._started_mono_ns: int | None = None
        self._last_line_mono_ns: int | None = None

    # ------------------------------------------------------------- identity

    @property
    def name(self) -> str:
        """Provider identifier written into every sample."""
        return PROVIDER_TEGRASTATS

    @property
    def degraded(self) -> bool:
        """Whether this provider is currently unable to deliver full samples."""
        return self.failed

    @property
    def failed(self) -> bool:
        """Whether the provider has given up and the collector must fall back.

        Evaluated rather than merely stored, so that a process which exited or
        went silent after the last read is noticed on the next poll instead of
        the collector serving an ever-staler snapshot.
        """
        with self._lock:
            if self._failed:
                return True
            if self._stopping.is_set():
                return False
            proc = self._proc
            if proc is not None and proc.poll() is not None:
                self._fail_locked(f"tegrastats exited with code {proc.returncode}")
                return True
            if self._is_stalled_locked():
                self._fail_locked(
                    f"tegrastats produced no output for {self._stall_timeout_ns / 1e9:.0f}s"
                )
                return True
            return False

    @property
    def failure_reason(self) -> str | None:
        """Human-readable reason recorded when the provider failed."""
        with self._lock:
            return self._failure_reason

    @property
    def stats(self) -> dict[str, Any]:
        """Counters for ``blucap doctor`` and for the degradation event body."""
        with self._lock:
            return {
                "binary": self._resolved_binary,
                "interval_ms": self._interval_ms,
                "lines_seen": self._lines_seen,
                "lines_parsed": self._lines_parsed,
                "consecutive_parse_failures": self._consecutive_parse_failures,
                "last_unparsed_line": self._last_unparsed_line,
                "failed": self._failed,
                "failure_reason": self._failure_reason,
            }

    # -------------------------------------------------------------- control

    def start(self) -> None:
        """Resolve the binary and spawn the reader thread. Never raises.

        A failure here is recorded on the instance and reported through
        :attr:`failed`; it is not raised, because the caller's only sensible
        response is to fall back, and that decision belongs to the collector.

        A provider is single-use. Calling :meth:`start` after :meth:`stop`
        records an explicit failure instead of quietly doing nothing: a silent
        no-op would leave the instance reporting ``failed=False`` and
        ``degraded=False`` while serving the snapshot it happened to hold at
        shutdown, which is exactly the "stale snapshot presented as live
        telemetry" this class exists to prevent. Callers that need a new run
        construct a new provider, which is what
        :class:`~blucap.metrics.collector.MetricsCollector` does.
        """
        with self._stop_lock:
            if self._proc is not None:
                return
            if self._stopping.is_set():
                self._fail("tegrastats provider was stopped and cannot be restarted")
                return
            binary = self._binary if self._binary is not None else TEGRASTATS_BINARY
            resolved = shutil.which(binary)
            if resolved is None:
                self._fail(f"tegrastats binary not found on PATH: {binary!r}")
                return
            self._resolved_binary = resolved
            try:
                proc = subprocess.Popen(  # noqa: S603 -- fixed argv, no shell
                    [resolved, "--interval", str(self._interval_ms)],
                    stdout=subprocess.PIPE,
                    # Fold stderr into stdout: tegrastats reports refusal to
                    # start ("tegrastats is already running") on stderr, and
                    # capturing it as an unparseable line keeps the reason
                    # visible in the degradation event instead of vanishing.
                    stderr=subprocess.STDOUT,
                    stdin=subprocess.DEVNULL,
                    text=True,
                    bufsize=1,
                    encoding="utf-8",
                    errors="replace",
                )
            except (OSError, ValueError) as exc:
                self._fail(f"cannot start {resolved}: {exc}")
                return

            self._proc = proc
            with self._lock:
                self._started_mono_ns = mono_ns()
                self._last_line_mono_ns = self._started_mono_ns
            thread = threading.Thread(
                target=self._read_loop,
                args=(proc,),
                name="blucap-tegrastats",
                daemon=True,
            )
            self._thread = thread
            thread.start()

    def stop(self) -> None:
        """Terminate the process and join the reader thread. Idempotent.

        SIGTERM first, SIGKILL after ``terminate_timeout_s``. The pipe is
        closed only after the reader thread has been joined, so the thread
        always sees a clean EOF rather than a closed-file error.
        """
        self._stopping.set()
        self._terminate_process()

        thread = self._thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=self._terminate_timeout_s)
            if thread.is_alive():
                # The thread is blocked on a pipe that is already closed by the
                # kernel; it is a daemon, so it cannot keep the process alive.
                _LOG.warning("tegrastats reader thread did not exit within the join timeout")
        self._thread = None

        with self._stop_lock:
            proc = self._proc
            self._proc = None
        if proc is not None and proc.stdout is not None:
            try:
                proc.stdout.close()
            except OSError:
                pass

    def latest(self) -> SystemSnapshot | None:
        """Return the most recent parsed snapshot, or ``None`` if there is none."""
        with self._lock:
            return self._latest

    # ------------------------------------------------------------- internals

    def _read_loop(self, proc: subprocess.Popen[str]) -> None:
        """Consume ``tegrastats`` output until EOF, failure or shutdown.

        Runs on the daemon reader thread. Every exception is swallowed and
        turned into a recorded failure: an exception escaping here would kill
        the thread silently and leave the collector serving a stale snapshot
        forever, which is strictly worse than an explicit degradation.
        """
        try:
            stream = proc.stdout
            if stream is None:
                self._fail("tegrastats stdout pipe was not created")
                return
            for raw_line in stream:
                if self._stopping.is_set():
                    return
                if not self._consume_line(raw_line):
                    return
        except (OSError, ValueError) as exc:
            if not self._stopping.is_set():
                self._fail(f"tegrastats stdout read failed: {exc}")
        except Exception as exc:  # noqa: BLE001 -- reader thread must not die loudly
            if not self._stopping.is_set():
                self._fail(f"unexpected tegrastats reader error: {exc!r}")
        finally:
            if not self._stopping.is_set():
                # Reaching here without a stop request means the pipe closed:
                # the process exited on its own, or we broke out after failing.
                self._note_process_exit(proc)
                self._terminate_process()

    def _consume_line(self, raw_line: str) -> bool:
        """Parse one output line and update state.

        Args:
            raw_line: One raw line from the pipe, newline included.

        Returns:
            True to keep reading, False when the provider has failed and the
            reader thread should stop.
        """
        line = raw_line.strip()
        if not line:
            return True
        snapshot = parse_tegrastats_line(line)
        with self._lock:
            self._lines_seen += 1
            self._last_line_mono_ns = mono_ns()
            if snapshot is not None:
                self._lines_parsed += 1
                self._consecutive_parse_failures = 0
                self._latest = snapshot
                return True
            self._consecutive_parse_failures += 1
            self._last_unparsed_line = line[:400]
            if self._consecutive_parse_failures >= self._max_parse_failures:
                self._fail_locked(
                    f"{self._consecutive_parse_failures} consecutive unparseable "
                    f"tegrastats lines; last was {self._last_unparsed_line!r}"
                )
                return False
        return True

    def _note_process_exit(self, proc: subprocess.Popen[str]) -> None:
        """Record an unexpected process exit if nothing else failed first."""
        code = proc.poll()
        with self._lock:
            if self._failed:
                return
            if code is None:
                self._fail_locked("tegrastats output ended while the process was still running")
            else:
                self._fail_locked(f"tegrastats exited with code {code}")

    def _terminate_process(self) -> None:
        """SIGTERM then SIGKILL the child, and reap it. Safe to call repeatedly.

        Never called while holding a lock that the reader thread needs, so a
        concurrent :meth:`stop` and reader-thread teardown cannot deadlock.
        """
        with self._stop_lock:
            proc = self._proc
            if proc is None:
                return
            if proc.poll() is not None:
                self._reap(proc)
                return
            try:
                proc.terminate()
            except OSError as exc:
                _LOG.debug("tegrastats terminate failed: %s", exc)
            try:
                proc.wait(timeout=self._terminate_timeout_s)
                return
            except subprocess.TimeoutExpired:
                _LOG.warning("tegrastats ignored SIGTERM; sending SIGKILL")
            except OSError as exc:
                _LOG.debug("tegrastats wait failed: %s", exc)
            try:
                proc.kill()
            except OSError as exc:
                _LOG.debug("tegrastats kill failed: %s", exc)
            self._reap(proc)

    @staticmethod
    def _reap(proc: subprocess.Popen[str]) -> None:
        """Wait for an already-signalled child so it cannot become a zombie."""
        try:
            proc.wait(timeout=5.0)
        except subprocess.TimeoutExpired:
            _LOG.error("tegrastats survived SIGKILL; leaving it to init")
        except OSError as exc:
            _LOG.debug("tegrastats reap failed: %s", exc)

    def _is_stalled_locked(self) -> bool:
        """Whether output has stopped arriving. Caller must hold ``_lock``."""
        if self._proc is None or self._last_line_mono_ns is None:
            return False
        return (mono_ns() - self._last_line_mono_ns) > self._stall_timeout_ns

    def _fail(self, reason: str) -> None:
        """Mark the provider failed, taking the lock."""
        with self._lock:
            self._fail_locked(reason)

    def _fail_locked(self, reason: str) -> None:
        """Mark the provider failed. Caller must hold ``_lock``.

        Only the first reason is kept: it is the one that explains the
        degradation, and later reasons are consequences of it.
        """
        if self._failed:
            return
        self._failed = True
        self._failure_reason = reason
        _LOG.warning("tegrastats provider failed: %s", reason)
