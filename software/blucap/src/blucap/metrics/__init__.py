"""System metrics subsystem: sampling, degradation and ``metrics.jsonl``.

This package is the engine's only source of system-wide load, thermal and
power numbers. It is deliberately a *measurement* layer with no policy: it
reports what the hardware says, marks anything it could not measure as
``None``, states which code path produced each sample, and leaves every
threshold judgement to the engine watchdog.

Layout::

    tegrastats.py  SystemSnapshot, the MetricsProvider protocol, the
                   tegrastats line parser and the supervised subprocess.
    sysfs.py       SysfsProvider -- the subprocess-free fallback that reads
                   /sys and /proc directly.
    collector.py   FakeProvider (--simulate) and MetricsCollector, which picks
                   a provider, degrades once if the preferred one fails, keeps
                   the GUI ring buffer and writes metrics.jsonl.

Everything other modules need is re-exported here, so consumers import from
``blucap.metrics`` and never from a submodule -- which keeps the internal
layout free to change.

Platform note, verified on the target rig (JetPack 7.2 / L4T R39.2.0): this
release of ``tegrastats`` emits neither an ``NVENC`` field nor an ``EMC_FREQ``
field, not even while the hardware H.265 encoder is saturated. Encoder and
memory-controller utilisation are therefore ``None`` on this platform and are
never synthesised. The parser still understands both fields so that a rig on an
older JetPack reports them.
"""

from __future__ import annotations

from blucap.metrics.collector import FakeProvider, MetricsCollector
from blucap.metrics.sysfs import (
    CpuTimes,
    SysfsProvider,
    read_cpu_frequencies_mhz,
    read_cpu_times,
    read_meminfo_mb,
    read_thermal_zones,
)
from blucap.metrics.tegrastats import (
    PROVIDER_FAKE,
    PROVIDER_NONE,
    PROVIDER_SYSFS,
    PROVIDER_TEGRASTATS,
    TEGRASTATS_BINARY,
    MetricsProvider,
    SystemSnapshot,
    TegrastatsProvider,
    has_timestamp_prefix,
    parse_tegrastats_line,
)

__all__ = [
    "SystemSnapshot",
    "MetricsProvider",
    "MetricsCollector",
    "TegrastatsProvider",
    "SysfsProvider",
    "FakeProvider",
    "CpuTimes",
    "parse_tegrastats_line",
    "has_timestamp_prefix",
    "read_thermal_zones",
    "read_meminfo_mb",
    "read_cpu_frequencies_mhz",
    "read_cpu_times",
    "TEGRASTATS_BINARY",
    "PROVIDER_TEGRASTATS",
    "PROVIDER_SYSFS",
    "PROVIDER_FAKE",
    "PROVIDER_NONE",
]
