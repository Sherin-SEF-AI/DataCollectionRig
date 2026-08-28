"""Tests for the metrics providers and the collector.

Two things matter more than anything else here and are tested directly:

1. **Graceful degradation.** If ``tegrastats`` is missing, dies or stops being
   parseable, the collector must fall back to sysfs, keep sampling, and say so
   exactly once. A rig that loses GPU telemetry must not lose its recording,
   and must not fill ``events.ndjson`` with one warning per sample.
2. **No fabricated measurements.** The sysfs path reports ``None`` for GPU,
   encoder and memory-controller utilisation because it genuinely cannot read
   them, and the simulated path labels every sample as fake.

The sysfs provider is additionally exercised against the *real* ``/sys`` of the
machine running the suite, because the failure this is guarding against -- the
``cv0/cv1/cv2-thermal`` zones on L4T R39 whose ``temp`` file reads back an
empty string -- only exists on real hardware.
"""

from __future__ import annotations

import asyncio
import io
import json
import os
import shutil
import stat
import sys
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest

from blucap.config import MetricsConfig, ThermalConfig
from blucap.engine.watchdog import ThermalWatchdog
from blucap.events import Category, Event, EventLog, Severity
from blucap.metrics import (
    PROVIDER_FAKE,
    PROVIDER_SYSFS,
    PROVIDER_TEGRASTATS,
    FakeProvider,
    MetricsCollector,
    SysfsProvider,
    SystemSnapshot,
    TegrastatsProvider,
    parse_tegrastats_line,
    read_cpu_frequencies_mhz,
    read_cpu_times,
    read_meminfo_mb,
    read_thermal_zones,
)

R39_LINE = (
    "07-31-2026 09:39:46 RAM 12006/62817MB (lfb 45x4MB) "
    "CPU [33%@729,14%@729,8%@729,19%@729,23%@1113,35%@1113,24%@1113,38%@1113,"
    "6%@806,8%@806,13%@806,20%@806] GR3D_FREQ 42% "
    "cpu@49.75C/49.75C soc2@47.093C/47.093C soc0@47.562C/47.562C gpu@45.5C/45.5C "
    "tj@50C/50C soc1@46.125C/46.125C "
    "VDD_GPU_SOC 5976mW/5976mW/5976mW VDD_CPU_CV 1195mW/1195mW/1195mW "
    "VIN_SYS_5V0 5535mW/5535mW/5535mW"
)

MISSING_BINARY = "/nonexistent/blucap-definitely-not-tegrastats"


# --------------------------------------------------------------------------
# Fixtures and helpers
# --------------------------------------------------------------------------


class _EventRecorder:
    """Captures every event an :class:`EventLog` emits, for assertions."""

    def __init__(self) -> None:
        self.events: list[Event] = []

    def __call__(self, event: Event) -> None:
        self.events.append(event)

    def of(self, category: Category) -> list[Event]:
        """Return the captured events of one category."""
        return [event for event in self.events if event.category is category]


@pytest.fixture()
def event_log() -> Iterator[EventLog]:
    """An event log with no file sinks and no journald mirror."""
    log = EventLog(engine_log_path=None, journald_mirror=False, stderr_stream=io.StringIO())
    try:
        yield log
    finally:
        log.close()


@pytest.fixture()
def recorder(event_log: EventLog) -> _EventRecorder:
    """Attach an event recorder to the log fixture."""
    sink = _EventRecorder()
    event_log.add_listener(sink)
    return sink


def _fast_config(**overrides: Any) -> MetricsConfig:
    """A metrics config tuned for a fast test run."""
    values: dict[str, Any] = {
        "interval_seconds": 0.2,
        "ring_minutes": 1,
        "tegrastats_interval_ms": 100,
        "tegrastats_enabled": True,
    }
    values.update(overrides)
    return MetricsConfig(**values)


def _write_script(directory: Path, name: str, body: str) -> str:
    """Write an executable Python stand-in for ``tegrastats``.

    Args:
        directory: Where to put the script.
        name: Filename.
        body: Python source, run by the interpreter running the tests.

    Returns:
        The absolute path of the executable script.
    """
    path = directory / name
    path.write_text(f"#!{sys.executable}\n{body}", encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return str(path)


def _good_tegrastats(directory: Path) -> str:
    """A stand-in that emits the verbatim R39 line forever."""
    return _write_script(
        directory,
        "tegrastats_good",
        "import sys, time\n"
        f"LINE = {R39_LINE!r}\n"
        "while True:\n"
        "    sys.stdout.write(LINE + '\\n')\n"
        "    sys.stdout.flush()\n"
        "    time.sleep(0.05)\n",
    )


def _garbage_tegrastats(directory: Path) -> str:
    """A stand-in that stays alive but emits output no parser can read."""
    return _write_script(
        directory,
        "tegrastats_garbage",
        "import sys, time\n"
        "while True:\n"
        "    sys.stdout.write('tegrastats is already running\\n')\n"
        "    sys.stdout.flush()\n"
        "    time.sleep(0.002)\n",
    )


def _dying_tegrastats(directory: Path) -> str:
    """A stand-in that exits immediately, like a refused start."""
    return _write_script(directory, "tegrastats_dying", "import sys\nsys.exit(3)\n")


async def _wait_for(predicate: Callable[[], bool], timeout: float = 5.0) -> bool:
    """Poll ``predicate`` until it is true or ``timeout`` elapses."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        await asyncio.sleep(0.02)
    return bool(predicate())


# --------------------------------------------------------------------------
# Graceful degradation
# --------------------------------------------------------------------------


async def test_missing_tegrastats_degrades_once_and_keeps_sampling(
    event_log: EventLog, recorder: _EventRecorder
) -> None:
    collector = MetricsCollector(
        config=_fast_config(),
        event_log=event_log,
        tegrastats_binary=MISSING_BINARY,
    )
    await collector.start()
    try:
        assert collector.provider_name == PROVIDER_SYSFS
        assert collector.degraded is True

        degraded = recorder.of(Category.METRICS_DEGRADED)
        assert len(degraded) == 1
        assert degraded[0].severity is Severity.WARN
        assert degraded[0].details["provider"] == PROVIDER_SYSFS
        assert "not found" in degraded[0].details["reason"]
        assert degraded[0].details["previous_provider"] == PROVIDER_TEGRASTATS

        # Sampling must continue on the fallback path.
        assert await _wait_for(lambda: collector.latest() is not None)
        snapshot = collector.latest()
        assert snapshot is not None
        assert snapshot.provider == PROVIDER_SYSFS
        assert snapshot.degraded is True
        # Never invented on the sysfs path.
        assert snapshot.gpu_util_pct is None
        assert snapshot.encoder_util_pct is None
        assert snapshot.emc_util_pct is None
        assert snapshot.ram_total_mb is not None and snapshot.ram_total_mb > 0
    finally:
        await collector.stop()


async def test_degraded_event_is_emitted_at_most_once_per_lifetime(
    event_log: EventLog, recorder: _EventRecorder
) -> None:
    collector = MetricsCollector(
        config=_fast_config(),
        event_log=event_log,
        tegrastats_binary=MISSING_BINARY,
    )
    await collector.start()
    try:
        assert len(recorder.of(Category.METRICS_DEGRADED)) == 1

        # Let the sampling loop run for several intervals: a per-sample warning
        # would bury real incidents in the event log.
        await asyncio.sleep(0.7)
        assert len(recorder.of(Category.METRICS_DEGRADED)) == 1

        # Force a second, independent degradation of a non-sysfs provider.
        replacement = TegrastatsProvider(interval_ms=100, binary=MISSING_BINARY)
        replacement.start()
        collector._provider = replacement  # noqa: SLF001 -- exercising the guard directly
        assert replacement.failed is True
        collector._sample_once()  # noqa: SLF001

        assert collector.provider_name == PROVIDER_SYSFS
        assert len(recorder.of(Category.METRICS_DEGRADED)) == 1
    finally:
        await collector.stop()


async def test_unparseable_tegrastats_output_degrades(
    tmp_path: Path, event_log: EventLog, recorder: _EventRecorder
) -> None:
    collector = MetricsCollector(
        config=_fast_config(),
        event_log=event_log,
        tegrastats_binary=_garbage_tegrastats(tmp_path),
    )
    await collector.start()
    try:
        assert collector.provider_name == PROVIDER_SYSFS
        degraded = recorder.of(Category.METRICS_DEGRADED)
        assert len(degraded) == 1
        assert "unparseable" in degraded[0].details["reason"]
        assert await _wait_for(lambda: collector.latest() is not None)
    finally:
        await collector.stop()


async def test_dead_tegrastats_process_degrades(
    tmp_path: Path, event_log: EventLog, recorder: _EventRecorder
) -> None:
    collector = MetricsCollector(
        config=_fast_config(),
        event_log=event_log,
        tegrastats_binary=_dying_tegrastats(tmp_path),
    )
    await collector.start()
    try:
        assert collector.provider_name == PROVIDER_SYSFS
        degraded = recorder.of(Category.METRICS_DEGRADED)
        assert len(degraded) == 1
        assert "exited with code" in degraded[0].details["reason"]
    finally:
        await collector.stop()


async def test_tegrastats_disabled_in_config_does_not_warn(
    event_log: EventLog, recorder: _EventRecorder
) -> None:
    """A configured sysfs path is a choice, not a fault; warning would be noise."""
    collector = MetricsCollector(
        config=_fast_config(tegrastats_enabled=False),
        event_log=event_log,
    )
    await collector.start()
    try:
        assert collector.provider_name == PROVIDER_SYSFS
        assert recorder.of(Category.METRICS_DEGRADED) == []
    finally:
        await collector.stop()


# --------------------------------------------------------------------------
# Happy path with a working tegrastats stand-in
# --------------------------------------------------------------------------


async def test_working_tegrastats_is_used_and_not_degraded(
    tmp_path: Path, event_log: EventLog, recorder: _EventRecorder
) -> None:
    collector = MetricsCollector(
        config=_fast_config(),
        event_log=event_log,
        tegrastats_binary=_good_tegrastats(tmp_path),
    )
    await collector.start()
    try:
        assert collector.provider_name == PROVIDER_TEGRASTATS
        assert collector.degraded is False
        assert recorder.of(Category.METRICS_DEGRADED) == []

        snapshot = collector.latest()
        assert snapshot is not None
        assert snapshot.provider == PROVIDER_TEGRASTATS
        assert snapshot.ram_used_mb == 12006.0
        assert snapshot.gpu_util_pct == 42.0
        assert snapshot.encoder_util_pct is None
        assert snapshot.thermal_c["tj-thermal"] == 50.0
    finally:
        await collector.stop()


async def test_stop_terminates_the_tegrastats_process(
    tmp_path: Path, event_log: EventLog
) -> None:
    """The subprocess must never be leaked; systemd would otherwise inherit it."""
    collector = MetricsCollector(
        config=_fast_config(),
        event_log=event_log,
        tegrastats_binary=_good_tegrastats(tmp_path),
    )
    await collector.start()
    provider = collector._provider  # noqa: SLF001 -- inspecting the child process
    assert isinstance(provider, TegrastatsProvider)
    proc = provider._proc  # noqa: SLF001
    reader = provider._thread  # noqa: SLF001
    assert proc is not None
    assert reader is not None
    assert proc.poll() is None

    await collector.stop()
    assert proc.poll() is not None
    assert not reader.is_alive()


async def test_stop_is_idempotent_and_safe_without_start(event_log: EventLog) -> None:
    collector = MetricsCollector(config=_fast_config(), event_log=event_log)
    await collector.stop()
    await collector.stop()
    assert collector.latest() is None


def test_tegrastats_provider_reports_missing_binary_without_raising() -> None:
    provider = TegrastatsProvider(interval_ms=100, binary=MISSING_BINARY)
    provider.start()
    assert provider.failed is True
    assert provider.failure_reason is not None
    assert "not found" in provider.failure_reason
    assert provider.latest() is None
    assert provider.degraded is True
    provider.stop()
    provider.stop()


@pytest.mark.skipif(shutil.which("tegrastats") is None, reason="tegrastats is not installed")
def test_real_tegrastats_output_parses() -> None:
    """Run the real binary on a real Jetson and require its output to parse.

    Skipped when another instance already owns the device (tegrastats refuses
    to run twice), because that is an environment condition, not a defect.
    """
    provider = TegrastatsProvider(interval_ms=200)
    provider.start()
    try:
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and provider.latest() is None and not provider.failed:
            time.sleep(0.05)
        if provider.failed:
            pytest.skip(f"tegrastats unusable here: {provider.failure_reason}")
        snapshot = provider.latest()
        assert snapshot is not None
        assert snapshot.provider == PROVIDER_TEGRASTATS
        assert snapshot.ram_total_mb is not None and snapshot.ram_total_mb > 0
        assert snapshot.cpu_util_pct is not None
        assert snapshot.thermal_c
        # Decisive for this platform: no NVENC and no EMC_FREQ field exists.
        assert snapshot.encoder_util_pct is None
        assert snapshot.emc_util_pct is None
    finally:
        provider.stop()


# --------------------------------------------------------------------------
# SysfsProvider against the real /sys on this machine
# --------------------------------------------------------------------------


@pytest.mark.skipif(not Path("/sys/class/thermal").is_dir(), reason="no sysfs thermal class")
def test_sysfs_provider_against_real_sys_does_not_raise() -> None:
    provider = SysfsProvider()
    provider.start()
    try:
        time.sleep(0.15)
        snapshot = provider.latest()
        assert isinstance(snapshot, SystemSnapshot)
        assert snapshot.provider == PROVIDER_SYSFS
        assert snapshot.degraded is True

        assert snapshot.gpu_util_pct is None
        assert snapshot.gpu_freq_mhz is None
        assert snapshot.encoder_util_pct is None
        assert snapshot.emc_util_pct is None
        assert snapshot.power_mw == {}

        assert snapshot.ram_total_mb is not None and snapshot.ram_total_mb > 0
        assert snapshot.ram_used_mb is not None and 0 <= snapshot.ram_used_mb <= snapshot.ram_total_mb
        assert snapshot.cpu_util_pct is not None
        assert 0.0 <= snapshot.cpu_util_pct <= 100.0
        assert snapshot.thermal_c
    finally:
        provider.stop()


@pytest.mark.skipif(not Path("/sys/class/thermal").is_dir(), reason="no sysfs thermal class")
def test_real_thermal_zones_with_empty_temp_are_skipped() -> None:
    """The cv0/cv1/cv2-thermal zones on this rig read back an empty string.

    A naive reader raises ValueError on them; this asserts every such zone is
    omitted rather than crashing the sampler or reporting a fabricated 0 C.
    """
    zones = read_thermal_zones()
    empty_zone_types: list[str] = []
    for zone_dir in sorted(Path("/sys/class/thermal").glob("thermal_zone*")):
        try:
            raw = (zone_dir / "temp").read_text(encoding="utf-8", errors="replace")
        except OSError:
            raw = ""
        if raw.strip() == "":
            try:
                empty_zone_types.append((zone_dir / "type").read_text(encoding="utf-8").strip())
            except OSError:
                empty_zone_types.append(zone_dir.name)

    for zone_type in empty_zone_types:
        assert zone_type not in zones, f"{zone_type} reads empty but was reported"

    # Anything that did answer must be a plausible temperature.
    assert zones
    for name, celsius in zones.items():
        assert -100.0 < celsius < 250.0, f"{name} reported {celsius}C"


def test_thermal_zone_reader_tolerates_every_broken_zone(tmp_path: Path) -> None:
    """Synthetic mirror of the rig's behaviour, so it is checked everywhere."""
    root = tmp_path / "thermal"
    root.mkdir()

    good = root / "thermal_zone0"
    good.mkdir()
    (good / "type").write_text("cpu-thermal\n", encoding="utf-8")
    (good / "temp").write_text("49625\n", encoding="utf-8")

    empty = root / "thermal_zone1"  # exactly the cv*-thermal behaviour
    empty.mkdir()
    (empty / "type").write_text("cv0-thermal\n", encoding="utf-8")
    (empty / "temp").write_text("", encoding="utf-8")

    missing = root / "thermal_zone2"
    missing.mkdir()
    (missing / "type").write_text("cv1-thermal\n", encoding="utf-8")

    garbage = root / "thermal_zone3"
    garbage.mkdir()
    (garbage / "type").write_text("cv2-thermal\n", encoding="utf-8")
    (garbage / "temp").write_text("not-a-number\n", encoding="utf-8")

    sentinel = root / "thermal_zone4"
    sentinel.mkdir()
    (sentinel / "type").write_text("dead-thermal\n", encoding="utf-8")
    (sentinel / "temp").write_text("-274000\n", encoding="utf-8")

    untyped = root / "thermal_zone5"
    untyped.mkdir()
    (untyped / "temp").write_text("41000\n", encoding="utf-8")

    zones = read_thermal_zones(root)
    assert zones == {"cpu-thermal": 49.625, "thermal_zone5": 41.0}


def test_thermal_zone_reader_tolerates_a_missing_root(tmp_path: Path) -> None:
    assert read_thermal_zones(tmp_path / "does-not-exist") == {}


def test_meminfo_reader_handles_a_truncated_file(tmp_path: Path) -> None:
    path = tmp_path / "meminfo"
    path.write_text("MemTotal:       64324768 kB\n", encoding="utf-8")
    used, total = read_meminfo_mb(path)
    assert total == pytest.approx(64324768 / 1024.0)
    assert used is None

    missing = tmp_path / "absent"
    assert read_meminfo_mb(missing) == (None, None)


def test_cpu_frequency_reader_orders_cores_numerically(tmp_path: Path) -> None:
    for index, khz in ((0, 729600), (2, 1113600), (10, 806400)):
        directory = tmp_path / f"cpu{index}" / "cpufreq"
        directory.mkdir(parents=True)
        (directory / "scaling_cur_freq").write_text(f"{khz}\n", encoding="utf-8")
    (tmp_path / "cpuidle").mkdir()  # must be ignored, it is not a core

    assert read_cpu_frequencies_mhz(tmp_path) == [730, 1114, 806]


def test_cpu_frequency_reader_returns_empty_when_cpufreq_is_absent(tmp_path: Path) -> None:
    (tmp_path / "cpu0").mkdir()
    assert read_cpu_frequencies_mhz(tmp_path) == []


def test_sysfs_provider_survives_a_completely_missing_procfs(tmp_path: Path) -> None:
    provider = SysfsProvider(
        thermal_root=tmp_path / "no-thermal",
        proc_stat=tmp_path / "no-stat",
        proc_meminfo=tmp_path / "no-meminfo",
        cpu_root=tmp_path / "no-cpu",
    )
    provider.start()
    snapshot = provider.latest()
    assert snapshot is not None
    assert snapshot.provider == PROVIDER_SYSFS
    assert snapshot.cpu_util_pct is None
    assert snapshot.ram_used_mb is None
    assert snapshot.thermal_c == {}
    assert provider.failed is False
    provider.stop()


def test_sysfs_provider_computes_a_delta_not_an_instantaneous_value() -> None:
    """Two reads of /proc/stat must produce load since the previous read."""
    provider = SysfsProvider()
    provider.start()
    try:
        provider.latest()
        deadline = time.monotonic() + 0.3
        while time.monotonic() < deadline:  # burn measurable CPU time
            sum(range(2000))
        snapshot = provider.latest()
        assert snapshot is not None
        assert snapshot.cpu_util_pct is not None
        assert 0.0 <= snapshot.cpu_util_pct <= 100.0
        assert snapshot.per_cpu_util_pct
        assert all(0.0 <= value <= 100.0 for value in snapshot.per_cpu_util_pct)
    finally:
        provider.stop()


# --------------------------------------------------------------------------
# FakeProvider
# --------------------------------------------------------------------------


def test_fake_provider_is_deterministic_for_a_given_seed() -> None:
    first = FakeProvider(seed=1234)
    second = FakeProvider(seed=1234)
    first.start()
    second.start()

    for _ in range(8):
        left = first.latest()
        right = second.latest()
        assert left is not None and right is not None
        left_fields = left.to_dict()
        right_fields = right.to_dict()
        # Timestamps come from the real clock and are expected to differ.
        for payload in (left_fields, right_fields):
            payload.pop("ts_mono_ns")
            payload.pop("ts_real_ns")
        assert left_fields == right_fields

    first.stop()
    second.stop()


def test_fake_provider_drifts_rather_than_repeating() -> None:
    provider = FakeProvider()
    provider.start()
    values = []
    for _ in range(30):
        snapshot = provider.latest()
        assert snapshot is not None
        values.append(snapshot.cpu_util_pct)
    provider.stop()
    assert len(set(values)) > 1


def test_fake_provider_labels_every_sample_as_fake() -> None:
    provider = FakeProvider()
    provider.start()
    try:
        for _ in range(5):
            snapshot = provider.latest()
            assert snapshot is not None
            assert snapshot.provider == PROVIDER_FAKE
            assert snapshot.degraded is True
            assert snapshot.to_dict()["provider"] == PROVIDER_FAKE
            assert snapshot.system_fields()["metrics_provider"] == PROVIDER_FAKE
            # Faithful to the real target: these are unmeasurable on L4T R39.
            assert snapshot.encoder_util_pct is None
            assert snapshot.emc_util_pct is None
            assert snapshot.gpu_freq_mhz is None
            assert snapshot.cpu_util_pct is not None
            assert 0.0 <= snapshot.cpu_util_pct <= 100.0
    finally:
        provider.stop()


async def test_simulate_mode_uses_the_fake_provider(
    event_log: EventLog, recorder: _EventRecorder
) -> None:
    collector = MetricsCollector(config=_fast_config(), event_log=event_log, simulate=True)
    await collector.start()
    try:
        assert collector.provider_name == PROVIDER_FAKE
        assert recorder.of(Category.METRICS_DEGRADED) == []
        snapshot = collector.latest()
        assert snapshot is not None
        assert snapshot.provider == PROVIDER_FAKE
        assert collector.system_fields()["metrics_provider"] == PROVIDER_FAKE
        assert collector.system_fields()["metrics_degraded"] is True
    finally:
        await collector.stop()


# --------------------------------------------------------------------------
# metrics.jsonl and the ring buffer
# --------------------------------------------------------------------------


async def test_write_sample_appends_json_lines_and_fills_the_ring(
    tmp_path: Path, event_log: EventLog
) -> None:
    collector = MetricsCollector(config=_fast_config(), event_log=event_log, simulate=True)
    await collector.start()
    metrics_path = tmp_path / "session" / "metrics.jsonl"
    collector.attach_session(metrics_path)
    try:
        for index in range(3):
            collector.write_sample({"schema_version": 1, "ts_real_ns": index, "cpu_util_pct": 1.5})

        assert collector.samples_written == 3
        assert collector.write_errors == 0

        lines = metrics_path.read_text(encoding="utf-8").splitlines()
        assert len(lines) == 3
        assert [json.loads(line)["ts_real_ns"] for line in lines] == [0, 1, 2]

        ring = collector.ring()
        assert [entry["ts_real_ns"] for entry in ring] == [0, 1, 2]
        assert collector.ring(seconds=3600) == ring
        assert collector.ring(seconds=0) == []
    finally:
        collector.detach_session()
        await collector.stop()


async def test_ring_entries_are_copies(tmp_path: Path, event_log: EventLog) -> None:
    collector = MetricsCollector(config=_fast_config(), event_log=event_log, simulate=True)
    await collector.start()
    try:
        collector.write_sample({"ts_real_ns": 1, "thermal": {"cpu": 40.0}})
        first = collector.ring()[0]
        first["ts_real_ns"] = 999
        assert collector.ring()[0]["ts_real_ns"] == 1
    finally:
        await collector.stop()


async def test_ring_is_bounded(tmp_path: Path, event_log: EventLog) -> None:
    config = _fast_config(interval_seconds=1.0, ring_minutes=1)
    collector = MetricsCollector(config=config, event_log=event_log, simulate=True)
    await collector.start()
    try:
        for index in range(500):
            collector.write_sample({"ts_real_ns": index})
        ring = collector.ring()
        assert len(ring) <= 500
        assert len(ring) <= collector._ring_capacity  # noqa: SLF001 -- bound under test
        assert ring[-1]["ts_real_ns"] == 499
    finally:
        await collector.stop()


async def test_write_sample_never_raises_on_an_awkward_payload(
    tmp_path: Path, event_log: EventLog
) -> None:
    class _Opaque:
        def __repr__(self) -> str:
            return "<opaque>"

    collector = MetricsCollector(config=_fast_config(), event_log=event_log, simulate=True)
    await collector.start()
    metrics_path = tmp_path / "metrics.jsonl"
    collector.attach_session(metrics_path)
    try:
        collector.write_sample(
            {
                "ts_real_ns": 1,
                "path": tmp_path,
                "cameras": {"front_wide"},
                "nan": float("nan"),
                "inf": float("inf"),
                "opaque": _Opaque(),
                "nested": {"deep": [float("nan"), 1.0]},
            }
        )
        assert collector.write_errors == 0
        payload = json.loads(metrics_path.read_text(encoding="utf-8").strip())
        assert payload["ts_real_ns"] == 1
        assert payload["nan"] is None
        assert payload["inf"] is None
        assert payload["nested"]["deep"] == [None, 1.0]
        assert payload["path"] == str(tmp_path)
        assert payload["cameras"] == ["front_wide"]
    finally:
        collector.detach_session()
        await collector.stop()


async def test_write_sample_without_a_session_only_feeds_the_ring(
    event_log: EventLog,
) -> None:
    collector = MetricsCollector(config=_fast_config(), event_log=event_log, simulate=True)
    await collector.start()
    try:
        collector.write_sample({"ts_real_ns": 7})
        assert collector.samples_written == 0
        assert [entry["ts_real_ns"] for entry in collector.ring()] == [7]
    finally:
        await collector.stop()


async def test_attach_session_failure_is_survivable(tmp_path: Path, event_log: EventLog) -> None:
    """A metrics file that cannot be opened must not abort a session."""
    blocker = tmp_path / "blocked"
    blocker.write_text("not a directory", encoding="utf-8")

    collector = MetricsCollector(config=_fast_config(), event_log=event_log, simulate=True)
    await collector.start()
    try:
        collector.attach_session(blocker / "metrics.jsonl")
        collector.write_sample({"ts_real_ns": 1})
        assert collector.samples_written == 0
        assert collector.ring()
    finally:
        collector.detach_session()
        await collector.stop()


async def test_detach_then_reattach_starts_a_new_file(
    tmp_path: Path, event_log: EventLog
) -> None:
    collector = MetricsCollector(config=_fast_config(), event_log=event_log, simulate=True)
    await collector.start()
    try:
        first = tmp_path / "a" / "metrics.jsonl"
        collector.attach_session(first)
        collector.write_sample({"ts_real_ns": 1})
        collector.detach_session()

        second = tmp_path / "b" / "metrics.jsonl"
        collector.attach_session(second)
        collector.write_sample({"ts_real_ns": 2})
        collector.detach_session()

        assert len(first.read_text(encoding="utf-8").splitlines()) == 1
        assert len(second.read_text(encoding="utf-8").splitlines()) == 1
        assert os.path.getsize(second) > 0
    finally:
        await collector.stop()


# --------------------------------------------------------------------------
# The system half of a metrics line
# --------------------------------------------------------------------------


async def test_system_fields_before_any_sample_are_honest(event_log: EventLog) -> None:
    collector = MetricsCollector(config=_fast_config(), event_log=event_log, simulate=True)
    fields = collector.system_fields()
    assert fields["cpu_util_pct"] is None
    assert fields["thermal"] == {}
    assert fields["metrics_provider"] == "none"
    assert fields["metrics_degraded"] is True


async def test_system_fields_compose_a_metrics_line(
    tmp_path: Path, event_log: EventLog
) -> None:
    """The engine adds its half and writes; no field name is duplicated."""
    collector = MetricsCollector(
        config=_fast_config(),
        event_log=event_log,
        tegrastats_binary=_good_tegrastats(tmp_path),
    )
    await collector.start()
    metrics_path = tmp_path / "metrics.jsonl"
    collector.attach_session(metrics_path)
    try:
        sample: dict[str, Any] = {
            "schema_version": 1,
            "ts_real_ns": 1234,
            "per_camera": {"front_wide": {"fps": 30.0, "drops": 0}},
            "disk": {"free_gb": 678.0},
            "clock_synced": True,
        }
        sample.update(collector.system_fields())
        collector.write_sample(sample)

        payload = json.loads(metrics_path.read_text(encoding="utf-8").strip())
        assert payload["schema_version"] == 1
        assert payload["per_camera"]["front_wide"]["fps"] == 30.0
        assert payload["cpu_util_pct"] == pytest.approx(241.0 / 12.0)
        assert payload["gpu_util_pct"] == 42.0
        assert payload["encoder_util_pct"] is None
        assert payload["emc_util_pct"] is None
        assert payload["ram_used_mb"] == 12006.0
        assert payload["thermal"]["tj-thermal"] == 50.0
        assert payload["metrics_provider"] == PROVIDER_TEGRASTATS
        assert payload["metrics_degraded"] is False
        assert payload["clock_synced"] is True
    finally:
        collector.detach_session()
        await collector.stop()


# --------------------------------------------------------------------------
# One thermal-zone vocabulary across every provider
# --------------------------------------------------------------------------


@pytest.mark.skipif(not Path("/sys/class/thermal").is_dir(), reason="no sysfs thermal class")
def test_tegrastats_and_sysfs_agree_on_zone_names() -> None:
    """Both providers must key thermal readings the same way.

    They observe the same sensors, so a fallback from tegrastats to sysfs must
    not rename every key in ``metrics.jsonl`` half way through a recording.
    """
    parsed = parse_tegrastats_line(R39_LINE)
    assert parsed is not None
    sysfs_zones = read_thermal_zones()
    assert sysfs_zones, "expected at least one readable zone on this host"

    # Every zone tegrastats reported also exists in the kernel's own naming.
    assert set(parsed.thermal_c) <= set(sysfs_zones)


def test_configured_zone_allow_list_matches_the_tegrastats_provider() -> None:
    """The exact failure this guards: a configured allow-list that never fires.

    ``ThermalWatchdog`` filters by zone name. With uncanonicalised tegrastats
    labels the filtered set is empty, the watchdog reports ``ok`` regardless of
    temperature, and the thermal critical auto-stop never fires on a vehicle.
    """
    parsed = parse_tegrastats_line(R39_LINE.replace("tj@50C/50C", "tj@99C/99C"))
    assert parsed is not None

    watchdog = ThermalWatchdog(ThermalConfig(warn_c=85.0, critical_c=95.0, zones=["tj-thermal"]))
    status = watchdog.poll(parsed.thermal_c)

    assert status.zone == "tj-thermal"
    assert status.temp_c == 99.0
    assert status.level == "critical"
    assert status.should_stop is True


def test_fake_provider_uses_the_same_zone_vocabulary() -> None:
    """A simulated session must exercise the real watchdog path, not a stub one."""
    provider = FakeProvider()
    provider.start()
    try:
        snapshot = provider.latest()
        assert snapshot is not None
        assert set(snapshot.thermal_c) == {
            "cpu-thermal",
            "gpu-thermal",
            "tj-thermal",
            "soc0-thermal",
            "soc1-thermal",
            "soc2-thermal",
        }
    finally:
        provider.stop()


# --------------------------------------------------------------------------
# Provider lifecycle
# --------------------------------------------------------------------------


def test_stopped_tegrastats_provider_reports_itself_unusable_on_restart(
    tmp_path: Path,
) -> None:
    """A stopped provider must never claim to be healthy.

    Restarting one used to be a silent no-op: no process, ``failed`` False,
    ``degraded`` False, and ``latest()`` still serving the snapshot held at
    shutdown -- a stale reading presented as live telemetry, which is precisely
    what this class exists to prevent.
    """
    provider = TegrastatsProvider(interval_ms=100, binary=_good_tegrastats(tmp_path))
    provider.start()
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline and provider.latest() is None:
        time.sleep(0.02)
    assert provider.latest() is not None
    provider.stop()

    provider.start()  # single-use: must not silently pretend to be running
    assert provider._proc is None  # noqa: SLF001 -- no process was spawned
    assert provider.failed is True
    assert provider.degraded is True
    assert provider.failure_reason is not None
    assert "cannot be restarted" in provider.failure_reason
    provider.stop()


# --------------------------------------------------------------------------
# write_sample must survive a pathological payload
# --------------------------------------------------------------------------


async def test_write_sample_survives_a_self_referential_sample(
    tmp_path: Path, event_log: EventLog
) -> None:
    """A cycle used to escape as RecursionError -- neither TypeError nor ValueError.

    ``json`` rejects the cycle with a ValueError, and the bounded sanitiser then
    unrolls it to a fixed depth and terminates it with a marker, so the sample's
    real fields still reach the file and the next sample is unaffected.
    """
    collector = MetricsCollector(config=_fast_config(), event_log=event_log, simulate=True)
    await collector.start()
    metrics_path = tmp_path / "metrics.jsonl"
    collector.attach_session(metrics_path)
    try:
        sample: dict[str, Any] = {"ts_real_ns": 1}
        sample["loop"] = sample
        collector.write_sample(sample)  # must not raise

        collector.write_sample({"ts_real_ns": 2, "ok": True})
        lines = metrics_path.read_text(encoding="utf-8").splitlines()
        assert len(lines) == 2

        first = json.loads(lines[0])  # valid JSON, not a truncated line
        assert first["ts_real_ns"] == 1
        depth = 0
        node: Any = first
        while isinstance(node, dict) and "loop" in node:
            node = node["loop"]
            depth += 1
        assert depth < 64, "the cycle must terminate, not unroll without bound"
        assert node == "<nesting too deep>"

        assert json.loads(lines[1])["ts_real_ns"] == 2
        assert collector.write_errors == 0
    finally:
        collector.detach_session()
        await collector.stop()


async def test_write_sample_survives_a_value_whose_str_raises(
    tmp_path: Path, event_log: EventLog
) -> None:
    class _Hostile:
        def __str__(self) -> str:
            raise RuntimeError("boom")

        def __repr__(self) -> str:
            raise RuntimeError("boom")

    collector = MetricsCollector(config=_fast_config(), event_log=event_log, simulate=True)
    await collector.start()
    metrics_path = tmp_path / "metrics.jsonl"
    collector.attach_session(metrics_path)
    try:
        collector.write_sample({"ts_real_ns": 3, "bad": _Hostile()})  # must not raise
        payload = json.loads(metrics_path.read_text(encoding="utf-8").strip())
        assert payload["ts_real_ns"] == 3
        assert "unrenderable" in payload["bad"]
        assert [entry["ts_real_ns"] for entry in collector.ring()] == [3]
    finally:
        collector.detach_session()
        await collector.stop()


async def test_ring_history_is_isolated_from_nested_mutation(event_log: EventLog) -> None:
    """The engine reuses the dicts it hands over; history must not follow them."""
    collector = MetricsCollector(config=_fast_config(), event_log=event_log, simulate=True)
    await collector.start()
    try:
        nested = {"front_wide": {"drops_total": 0}}
        collector.write_sample({"ts_real_ns": 1, "per_camera": nested})

        # The caller keeps mutating its own structure after handing it over.
        nested["front_wide"]["drops_total"] = 99
        assert collector.ring()[0]["per_camera"]["front_wide"]["drops_total"] == 0

        # And a consumer rewriting what it read must not corrupt the ring.
        borrowed = collector.ring()[0]
        borrowed["per_camera"]["front_wide"]["drops_total"] = 1234
        assert collector.ring()[0]["per_camera"]["front_wide"]["drops_total"] == 0
    finally:
        await collector.stop()


# --------------------------------------------------------------------------
# /proc/stat accounting
# --------------------------------------------------------------------------


def test_cpu_times_excludes_guest_from_the_total(tmp_path: Path) -> None:
    """``user``/``nice`` already contain guest time; adding it again inflates it.

    Field order: user nice system idle iowait irq softirq steal guest guest_nice
    """
    path = tmp_path / "stat"
    path.write_text(
        "cpu  100 0 0 100 0 0 0 0 400 0\n"
        "cpu0 100 0 0 100 0 0 0 0 400 0\n"
        "intr 1 2 3\n",
        encoding="utf-8",
    )
    aggregate, per_core = read_cpu_times(path)
    assert aggregate is not None
    assert aggregate.total == 200  # not 600
    assert aggregate.idle == 100
    assert len(per_core) == 1

    later = tmp_path / "stat2"
    later.write_text("cpu  200 0 0 100 0 0 0 0 800 0\n", encoding="utf-8")
    newer, _ = read_cpu_times(later)
    assert newer is not None
    # 100 busy jiffies out of 100 elapsed: fully busy, not 100/500 = 20 %.
    assert newer.utilisation_since(aggregate) == 100.0
