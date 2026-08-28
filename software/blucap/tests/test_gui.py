"""Tests for the operator dashboard.

Run headless::

    QT_QPA_PLATFORM=offscreen pytest tests/test_gui.py -q

The status documents below are **not invented**. They are trimmed copies of
frames captured from a running ``blucap-engine --simulate`` on the target rig,
so the key names, types and ``None``s are the ones the GUI actually receives --
including the two that matter most: an idle engine reports ``"cameras": {}``
with a ``sync`` block that has no spread keys at all, and ``encoder_util_pct``
is ``None`` even while hardware encoding is running.

Two of these tests assert architectural invariants rather than behaviour (no
engine import from the GUI, no Qt import from the engine). They are cheap, and
both invariants are easy to break with a convenient-looking import and
expensive to discover afterwards.
"""

from __future__ import annotations

import ast
import os
from pathlib import Path
from typing import Any

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtWidgets import QApplication  # noqa: E402 -- must follow the platform default

from blucap.events import Severity  # noqa: E402
from blucap.gui import model  # noqa: E402
from blucap.gui import widgets  # noqa: E402
from blucap.gui.model import (  # noqa: E402
    DASH,
    EVENT_FEED_CAP,
    CameraTileState,
    ClockState,
    DiskState,
    EngineState,
    EventRow,
    ReconnectBackoff,
    SessionState,
    SparklineSeries,
    SystemState,
    ThermalState,
    camera_ids_from_status,
    camera_tile_state,
    cpu_from_ring,
    spread_from_ring,
)

_SRC = Path(__file__).resolve().parent.parent / "src"


# --------------------------------------------------------------- fixtures


@pytest.fixture(scope="session")
def qt_app() -> QApplication:
    """One QApplication for the whole session.

    Qt permits exactly one per process and does not support tearing it down and
    recreating it, so this is session scoped rather than per test.
    """
    application = QApplication.instance() or QApplication([])
    assert isinstance(application, QApplication)
    return application


@pytest.fixture
def recording_status() -> dict[str, Any]:
    """A status frame captured while the engine was recording two cameras."""
    return {
        "engine": {
            "state": "recording",
            "version": "1.0.0",
            "mode": "simulate",
            "uptime_s": 98.4,
            "pid": 948106,
            "health": "OK",
        },
        "health": {"state": "OK", "cameras": {"front_wide": {"state": "OK"}}, "system": {}},
        "session": {
            "session_id": "20260731T054508Z-9339ad6c",
            "recording": True,
            "started_real_ns": 1785475784825191334,
            "started_iso": "2026-07-31T05:29:44.825191Z",
            "note": "route 7 morning",
            "segments": 4,
            "path": "/data/blucap/20260731T054508Z-9339ad6c",
        },
        "cameras": {
            "front_wide": {
                "camera_id": "front_wide",
                "state": "running",
                "device": "/dev/cam_front_wide",
                "role": "wide",
                "position": "front",
                "fps_1s": 30.0,
                "fps_60s": 30.021,
                "frames_recorded": 767,
                "drops_total": 3,
                "drops_seq_gap": 3,
                "drops_count_shortfall": 0,
                "drops_encoder_backlog": 0,
                "frames_encoded": 750,
                "startup_drops": 0,
                "restarts": 0,
                "last_frame_age_ms": 16.233833,
                "segment": 4,
                "negotiated_caps": "video/x-raw, format=(string)UYVY, width=(int)1920",
                "disabled_reason": None,
                "health": "OK",
                "drops_60s": 1,
            },
            "left": {
                "camera_id": "left",
                "state": "running",
                "device": "/dev/cam_left",
                "role": "wide",
                "position": "left",
                "fps_1s": 29.0,
                "fps_60s": 30.026,
                "frames_recorded": 767,
                "drops_total": 0,
                "last_frame_age_ms": 640.0,
                "segment": 4,
                "disabled_reason": None,
                "health": "DEGRADED",
                "drops_60s": 0,
            },
        },
        "sync": {
            "state": "warn",
            "active_cameras": ["front_wide", "left"],
            "max_spread_us": 6718.612,
            "mean_spread_us": 5143.6479,
            "per_camera_median_offset_us": {"front_wide": -2452.878, "left": 2452.879},
        },
        "disk": {
            "free_gb": 676.43,
            "min_free_gb": 1.0,
            "warn_free_gb": 2.0,
            "autostop_free_gb": 0.5,
            "est_minutes_left": 12038.5,
            "level": "ok",
        },
        "thermal": {
            "zones": {"cpu-thermal": 48.406, "gpu-thermal": 44.528, "tj-thermal": 49.175},
            "warn_c": 85.0,
            "critical_c": 95.0,
            "level": "ok",
        },
        "system": {
            "cpu_util_pct": 21.867171788001126,
            "gpu_util_pct": 18.180156342518384,
            "encoder_util_pct": None,
            "emc_util_pct": None,
            "ram_used_mb": 12038.5,
            "ram_total_mb": 62817.0,
            "metrics_provider": "tegrastats",
            "metrics_degraded": False,
        },
        "clock": {
            "synchronized": True,
            "trust": "synchronized",
            "offset_s": None,
            "offset_available": False,
            "source": "systemd-timesyncd:1.pool.ntp.org",
            "provider": "timedatectl",
            "detail": {"ntp_enabled": True},
            "sampled_real_ns": 1785475751941097658,
            "sampled_mono_ns": 78270260358304,
        },
        "ts_real_ns": 1785475766701858131,
        "ts_mono_ns": 78285020892342,
    }


@pytest.fixture
def idle_status() -> dict[str, Any]:
    """A status frame captured from an idle engine.

    Note ``cameras`` is empty and ``sync`` carries only ``state``: the spread
    keys are absent, not null. Every consumer must use ``.get()``.
    """
    return {
        "engine": {
            "state": "idle",
            "version": "1.0.0",
            "mode": "simulate",
            "uptime_s": 14.95,
            "pid": 935208,
            "health": "OK",
        },
        "health": {"state": "OK", "cameras": {}, "system": {}},
        "session": {
            "session_id": None,
            "recording": False,
            "started_real_ns": None,
            "started_iso": None,
            "note": None,
            "segments": 0,
            "path": None,
        },
        "cameras": {},
        "sync": {"state": "unknown"},
        "disk": {
            "free_gb": 676.43,
            "min_free_gb": 1.0,
            "warn_free_gb": 2.0,
            "autostop_free_gb": 0.5,
            "est_minutes_left": None,
            "level": "ok",
        },
        "thermal": {"zones": {}, "warn_c": 85.0, "critical_c": 95.0, "level": "ok"},
        "system": {
            "cpu_util_pct": None,
            "gpu_util_pct": None,
            "encoder_util_pct": None,
            "emc_util_pct": None,
            "ram_used_mb": None,
            "ram_total_mb": None,
            "metrics_provider": "none",
            "metrics_degraded": True,
        },
        "clock": {
            "synchronized": False,
            "trust": "unsynchronized",
            "offset_s": None,
            "offset_available": False,
            "source": "none",
            "provider": "timedatectl",
            "detail": {},
        },
        "ts_real_ns": 1785475766701858131,
        "ts_mono_ns": 78285020892342,
    }


# ------------------------------------------------ status -> tile mapping


def test_tile_state_maps_a_recording_camera(recording_status: dict[str, Any]) -> None:
    """Every tile field binds to the engine's real key names."""
    tile = camera_tile_state(recording_status, "front_wide")

    assert tile.present is True
    assert tile.camera_id == "front_wide"
    assert tile.state == "running"
    assert tile.health == "OK"
    assert tile.fps_1s == pytest.approx(30.0)
    assert tile.fps_60s == pytest.approx(30.021)
    assert tile.drops_total == 3
    assert tile.drops_60s == 1
    assert tile.last_frame_age_ms == pytest.approx(16.233833)
    assert tile.segment == 4
    assert tile.role == "wide"
    assert tile.position == "front"
    assert tile.disabled_reason is None
    # Pulled from the sync block, not the camera block.
    assert tile.offset_us == pytest.approx(-2452.878)
    assert tile.health_colour == model.HEALTH_COLOURS["OK"]


def test_tile_state_renders_a_camera_missing_from_the_status_dict(
    recording_status: dict[str, Any],
) -> None:
    """A camera absent from ``cameras`` reads as absent, never as zero."""
    tile = camera_tile_state(recording_status, "rear_narrow")

    assert tile.present is False
    assert tile.health_text == "ABSENT"
    assert tile.fps_1s is None
    assert tile.drops_total is None
    assert tile.offset_us is None
    assert tile.last_frame_age_ms is None
    # The rendered strings must be dashes, not "0.0" or "None".
    assert tile.fps_text() == DASH
    assert tile.drops_text() == DASH
    assert tile.offset_text() == DASH
    assert tile.age_text() == DASH
    assert tile.detail_text() == "not reported by engine"
    assert tile.health_colour == model.PALETTE["muted"]


def test_tile_state_on_an_idle_engine(idle_status: dict[str, Any]) -> None:
    """An idle engine sends ``cameras: {}``; every tile must survive that."""
    assert camera_ids_from_status(idle_status) == []
    for camera_id in ("front_wide", "left", "rear_narrow"):
        tile = camera_tile_state(idle_status, camera_id)
        assert tile.present is False
        assert tile.fps_text() == DASH


def test_tile_state_tolerates_truncated_frames() -> None:
    """A frame with no ``cameras`` or no ``sync`` key must not raise."""
    for status in ({}, {"cameras": None}, {"cameras": {"a": None}}, {"cameras": {}, "sync": None}):
        tile = camera_tile_state(status, "a")
        assert tile.present is False
        assert tile.offset_text() == DASH


def test_tile_state_reports_a_disabled_camera(recording_status: dict[str, Any]) -> None:
    """A disabled camera explains itself rather than showing stale numbers."""
    recording_status["cameras"]["front_wide"].update(
        {"state": "disabled", "health": "FAILED", "disabled_reason": "restart limit exceeded"}
    )
    tile = camera_tile_state(recording_status, "front_wide")

    assert tile.health_colour == model.HEALTH_COLOURS["FAILED"]
    assert tile.detail_text() == "disabled: restart limit exceeded"


def test_tile_offset_is_signed(recording_status: dict[str, Any]) -> None:
    """Which side of the trigger slot a camera sits on is the useful part."""
    assert camera_tile_state(recording_status, "front_wide").offset_text() == "-2453 µs"
    assert camera_tile_state(recording_status, "left").offset_text() == "+2453 µs"


def test_tile_age_colour_tracks_the_watchdog_threshold(recording_status: dict[str, Any]) -> None:
    """Frame age goes amber before the engine restarts the camera, red at it."""
    healthy = camera_tile_state(recording_status, "front_wide")
    stale = camera_tile_state(recording_status, "left")

    assert healthy.age_colour(stall_ms=500.0) == model.PALETTE["text"]
    assert stale.age_colour(stall_ms=500.0) == model.PALETTE["failed"]
    assert CameraTileState("x", present=True, last_frame_age_ms=300.0).age_colour(500.0) == (
        model.PALETTE["warn"]
    )
    assert CameraTileState("x", present=False).age_colour(500.0) == model.PALETTE["muted"]


# ------------------------------------------- unavailable metrics as dashes


def test_encoder_and_emc_utilisation_render_as_a_dash(recording_status: dict[str, Any]) -> None:
    """The metric this platform does not report must never render as zero.

    ``tegrastats`` on L4T R39.2.0 emits no NVENC or EMC field, verified under
    active hardware encode, so the engine reports ``None``. Rendering ``0 %``
    would tell an operator the encoders were idle while they were saturated.
    """
    system = SystemState.from_status(recording_status)

    assert system.encoder_util_pct is None
    assert system.emc_util_pct is None
    assert system.encoder_text() == DASH
    assert system.emc_text() == DASH
    # The metrics that *are* reported must still render as numbers.
    assert system.cpu_text() == "22%"
    assert system.gpu_text() == "18%"
    assert system.ram_text() == "11.8/61.3 GB"


def test_unmeasured_system_metrics_all_render_as_dashes(idle_status: dict[str, Any]) -> None:
    """Before the metrics provider has a sample, everything is a dash."""
    system = SystemState.from_status(idle_status)

    assert system.cpu_text() == DASH
    assert system.gpu_text() == DASH
    assert system.encoder_text() == DASH
    assert system.emc_text() == DASH
    assert system.ram_text() == DASH
    assert system.provider_text() == "via none (degraded)"


def test_fmt_optional_never_invents_a_zero() -> None:
    """The shared formatter is the single place ``None`` becomes a dash."""
    assert model.fmt_optional(None) == DASH
    assert model.fmt_optional(None, ".1f") == DASH
    assert model.fmt_optional(0.0, ".1f") == "0.0"
    assert model.fmt_optional(0) == "0"


def test_system_strip_widget_shows_dashes_and_says_why(
    qt_app: QApplication, recording_status: dict[str, Any]
) -> None:
    """The widget renders the dash and states the platform limitation."""
    strip = widgets.SystemStrip()
    strip.set_state(SystemState.from_status(recording_status))

    assert strip._values["encoder"].text() == DASH
    assert strip._values["emc"].text() == DASH
    assert strip._values["cpu"].text() == "22%"
    assert "not reported by tegrastats on L4T R39" in strip._unavailable.text()


# -------------------------------------------------- other status blocks


def test_disk_state_maps_and_colours(recording_status: dict[str, Any]) -> None:
    """The disk gauge uses the engine's own level and estimate."""
    disk = DiskState.from_status(recording_status)

    assert disk.free_gb == pytest.approx(676.43)
    assert disk.est_minutes_left == pytest.approx(12038.5)
    assert disk.colour == model.PALETTE["ok"]
    assert disk.free_text() == "676.4 GB free"
    assert "8.4 d remaining" == disk.remaining_text()
    assert 0.0 <= disk.fill_fraction() <= 1.0


def test_disk_state_without_an_estimate_says_so(idle_status: dict[str, Any]) -> None:
    """No write-rate estimate is a dash and an explanation, not a zero."""
    disk = DiskState.from_status(idle_status)

    assert disk.est_minutes_left is None
    assert disk.remaining_text().startswith(DASH)


@pytest.mark.parametrize(
    ("level", "expected"),
    [("ok", "ok"), ("warn", "warn"), ("critical", "failed"), ("nonsense", "muted")],
)
def test_disk_colour_follows_the_engine_level(level: str, expected: str) -> None:
    """Colour comes from the engine's watchdog, never a threshold guess here."""
    disk = DiskState.from_status({"disk": {"free_gb": 5.0, "level": level}})
    assert disk.colour == model.PALETTE[expected]


def test_thermal_state_finds_the_hottest_zone(recording_status: dict[str, Any]) -> None:
    """The hottest zone is highlighted because it is the one that will trip."""
    thermal = ThermalState.from_status(recording_status)

    assert len(thermal.zones) == 3
    assert thermal.hottest is not None
    assert thermal.hottest.name == "tj-thermal"
    assert thermal.hottest.colour == model.PALETTE["ok"]
    assert thermal.threshold_text() == "warn 85 °C · critical 95 °C"


def test_thermal_zone_colours_against_thresholds() -> None:
    """Each zone is judged individually against warn/critical."""
    status = {
        "thermal": {
            "zones": {"cool": 40.0, "warm": 86.0, "hot": 96.0},
            "warn_c": 85.0,
            "critical_c": 95.0,
            "level": "critical",
        }
    }
    zones = {zone.name: zone.colour for zone in ThermalState.from_status(status).zones}

    assert zones["cool"] == model.PALETTE["ok"]
    assert zones["warm"] == model.PALETTE["warn"]
    assert zones["hot"] == model.PALETTE["failed"]


def test_thermal_state_with_no_zones(idle_status: dict[str, Any]) -> None:
    """A rig reporting no zones must not break the strip."""
    thermal = ThermalState.from_status(idle_status)
    assert thermal.zones == ()
    assert thermal.hottest is None


def test_clock_badge_states(recording_status: dict[str, Any], idle_status: dict[str, Any]) -> None:
    """The badge reports both synchronisation and trust."""
    synced = ClockState.from_status(recording_status)
    assert synced.synchronized is True
    assert synced.headline() == "CLOCK SYNCED · trust: synchronized"
    # Synchronised but with no measurable offset is amber, not green: the
    # operator can trust ordering but not a millisecond alignment.
    assert synced.colour == model.PALETTE["warn"]
    assert synced.detail().startswith(f"offset {DASH} (not reported)")

    unsynced = ClockState.from_status(idle_status)
    assert unsynced.headline() == "CLOCK UNSYNCED · trust: unsynchronized"
    assert unsynced.colour == model.PALETTE["failed"]


def test_clock_badge_with_a_measured_offset() -> None:
    """A measured offset is shown in milliseconds and turns the badge green."""
    clock = ClockState.from_status(
        {
            "clock": {
                "synchronized": True,
                "trust": "synchronized",
                "offset_s": -0.00123,
                "offset_available": True,
                "source": "chrony",
                "provider": "chronyc",
            }
        }
    )
    assert clock.colour == model.PALETTE["ok"]
    assert "offset -1.23 ms" in clock.detail()


def test_session_and_engine_blocks(recording_status: dict[str, Any]) -> None:
    """Button state and the header come straight from the engine."""
    session = SessionState.from_status(recording_status)
    assert session.recording is True
    assert session.note == "route 7 morning"
    assert "RECORDING 20260731T054508Z-9339ad6c" in session.summary()

    engine = EngineState.from_status(recording_status)
    assert engine.health_colour == model.HEALTH_COLOURS["OK"]
    assert engine.summary() == "engine recording · simulate · v1.0.0 · up 1m38s"


def test_blocks_survive_a_completely_empty_status() -> None:
    """Every header block tolerates a frame with nothing in it."""
    empty: dict[str, Any] = {}
    assert SessionState.from_status(empty).recording is False
    assert EngineState.from_status(empty).state == "unknown"
    assert DiskState.from_status(empty).free_gb is None
    assert ThermalState.from_status(empty).zones == ()
    assert ClockState.from_status(empty).synchronized is False
    assert SystemState.from_status(empty).encoder_text() == DASH


# ------------------------------------------------------ bounded event feed


def _event(seq: int, severity: str = "WARN", category: str = "camera.frame_drop") -> dict[str, Any]:
    """Build one event frame payload."""
    return {
        "schema_version": 1,
        "ts_real_ns": 1785475766701858131 + seq,
        "ts_mono_ns": 78285020892342 + seq,
        "severity": severity,
        "category": category,
        "camera_id": "front_wide",
        "session_id": "20260731T054508Z-9339ad6c",
        "seq": seq,
        "details": {"gap_size": 2, "frame_idx": seq, "source": "seq_gap"},
    }


def test_event_row_parses_a_real_frame() -> None:
    """Rows bind to the engine's event schema."""
    row = EventRow.from_frame(_event(412, severity="ERROR"))

    assert row.seq == 412
    assert row.severity is Severity.ERROR
    assert row.category == "camera.frame_drop"
    assert row.camera_id == "front_wide"
    assert row.colour == model.SEVERITY_COLOURS["ERROR"]
    assert "gap_size=2" in row.details


def test_event_row_keeps_an_unknown_severity() -> None:
    """A severity from a newer engine is shown, not dropped.

    It also ranks high enough to pass the WARN filter: an unrecognised fault
    must still reach the operator.
    """
    row = EventRow.from_frame(_event(1, severity="EMERGENCY"))

    assert row.severity is None
    assert row.severity_text == "EMERGENCY"
    assert row.colour == model.PALETTE["muted"]
    assert row.rank >= Severity.WARN.rank


def test_event_details_are_bounded() -> None:
    """A GStreamer debug dump must not stretch a row across the screen."""
    rendered = model.compact_details({"debug": "x" * 5000})
    assert len(rendered) <= 160
    assert rendered.endswith("…")


def test_event_feed_stops_growing_at_its_cap(qt_app: QApplication) -> None:
    """The feed is bounded so a twelve-hour shift cannot exhaust memory."""
    feed = widgets.EventFeed()
    assert feed.cap == EVENT_FEED_CAP

    for seq in range(EVENT_FEED_CAP * 3):
        feed.add_row(EventRow.from_frame(_event(seq)))
        assert feed.rowCount() <= EVENT_FEED_CAP

    assert feed.rowCount() == EVENT_FEED_CAP
    # Newest first, and the oldest rows are the ones dropped.
    assert feed.item(0, 2).text() == "camera.frame_drop"
    newest_detail = feed.item(0, 4).text()
    assert f"frame_idx={EVENT_FEED_CAP * 3 - 1}" in newest_detail
    oldest_detail = feed.item(feed.rowCount() - 1, 4).text()
    assert f"frame_idx={EVENT_FEED_CAP * 2}" in oldest_detail


def test_event_feed_cap_is_configurable_and_enforced(qt_app: QApplication) -> None:
    """The bound is enforced by the widget, not by the caller remembering."""
    feed = widgets.EventFeed(cap=10)
    for seq in range(200):
        feed.add_row(EventRow.from_frame(_event(seq)))
    assert feed.rowCount() == 10


def test_event_feed_colours_rows_by_severity(qt_app: QApplication) -> None:
    """Severity is visible without reading the text."""
    feed = widgets.EventFeed()
    for severity in ("WARN", "ERROR", "CRITICAL"):
        feed.add_row(EventRow.from_frame(_event(1, severity=severity)))

    assert feed.item(0, 1).foreground().color().name() == model.SEVERITY_COLOURS["CRITICAL"]
    assert feed.item(1, 1).foreground().color().name() == model.SEVERITY_COLOURS["ERROR"]
    assert feed.item(2, 1).foreground().color().name() == model.SEVERITY_COLOURS["WARN"]


# ------------------------------------------------------- sparkline buffers


def _ns(seconds: float) -> int:
    """Seconds to nanoseconds."""
    return int(seconds * 1e9)


def test_sparkline_keeps_only_its_window() -> None:
    """Points older than the window are dropped as newer ones arrive."""
    series = SparklineSeries(window_s=600.0)
    # Twenty minutes of 2 s samples: twice the window.
    for index in range(600):
        series.append(_ns(index * 2), float(index))

    assert series.span_s() <= 600.0
    assert len(series) == 301
    assert series.points[0].value == pytest.approx(299.0)
    assert series.points[-1].value == pytest.approx(599.0)


def test_sparkline_hard_caps_point_count() -> None:
    """A faster-than-expected engine still cannot grow the buffer without end."""
    series = SparklineSeries(window_s=1e9, max_points=50)
    for index in range(5000):
        series.append(_ns(index * 0.001), float(index))

    assert len(series) == 50
    assert series.points[-1].value == pytest.approx(4999.0)


def test_sparkline_ignores_unmeasured_values() -> None:
    """``None`` is not charted as zero; the sample is simply absent."""
    series = SparklineSeries()
    series.append(_ns(0), 10.0)
    series.append(_ns(2), None)
    series.append(_ns(4), 12.0)

    assert [point.value for point in series.points] == [10.0, 12.0]


def test_sparkline_seed_prepends_history_without_disturbing_live_points() -> None:
    """Seeding fills history behind live data and cannot reorder or duplicate it."""
    series = SparklineSeries(window_s=600.0)
    series.append(_ns(100), 5.0)
    series.append(_ns(102), 6.0)

    # Includes points that overlap the live data; those must be discarded.
    series.seed([(_ns(96), 1.0), (_ns(94), 2.0), (_ns(100), 999.0), (_ns(104), 999.0)])

    assert [point.value for point in series.points] == [2.0, 1.0, 5.0, 6.0]
    assert [point.estimated for point in series.points] == [True, True, False, False]
    timestamps = [point.ts_mono_ns for point in series.points]
    assert timestamps == sorted(timestamps)


def test_sparkline_seed_respects_the_window() -> None:
    """Ancient ring samples do not widen the buffer past its window."""
    series = SparklineSeries(window_s=600.0)
    series.append(_ns(1000), 1.0)
    series.seed([(_ns(10), 9.0), (_ns(900), 8.0)])

    assert [point.value for point in series.points] == [8.0, 1.0]
    assert series.span_s() <= 600.0


def test_sparkline_range_and_latest() -> None:
    """Helpers the chart paints from."""
    series = SparklineSeries()
    assert series.value_range() == (0.0, 0.0)
    assert series.latest() is None

    for index, value in enumerate((3.0, 9.0, 1.0)):
        series.append(_ns(index * 2), value)

    assert series.value_range() == (1.0, 9.0)
    latest = series.latest()
    assert latest is not None and latest.value == pytest.approx(1.0)


def test_spread_series_reconstructed_from_the_metrics_ring() -> None:
    """Ring seeding uses per-camera median offsets, the only spread it stores."""
    samples = [
        {
            "ts_mono_ns": 78328333353877,
            "per_camera": {
                "front_wide": {"spread_us_last": -2456.478},
                "left": {"spread_us_last": 2456.479},
            },
            "cpu_util_pct": 26.366,
        },
        # One camera reporting: spread is undefined, so no point is produced.
        {
            "ts_mono_ns": 78330333353877,
            "per_camera": {"front_wide": {"spread_us_last": -10.0}},
            "cpu_util_pct": 27.0,
        },
        # Metrics provider had no sample yet: no CPU point either.
        {"ts_mono_ns": 78332333353877, "per_camera": {}, "cpu_util_pct": None},
    ]

    spread = spread_from_ring(samples)
    assert len(spread) == 1
    assert spread[0][0] == 78328333353877
    assert spread[0][1] == pytest.approx(4912.957)

    cpu = cpu_from_ring(samples)
    assert [value for _ts, value in cpu] == pytest.approx([26.366, 27.0])


def test_ring_helpers_tolerate_junk() -> None:
    """A malformed ring entry is skipped, never raised on."""
    assert spread_from_ring([{}, {"per_camera": None}, {"ts_mono_ns": None}]) == []
    assert cpu_from_ring([{}, {"cpu_util_pct": "n/a"}]) == []


def test_sparkline_widget_paints_every_state(qt_app: QApplication) -> None:
    """The chart renders empty, with data, and with an off-scale threshold."""
    from PyQt6.QtGui import QPixmap

    chart = widgets.Sparkline(
        "max inter-camera spread",
        unit="µs",
        references=(
            widgets.ReferenceLine("warn 2000 µs", 2000.0, model.PALETTE["warn"]),
            widgets.ReferenceLine("fail 10000 µs", 10000.0, model.PALETTE["failed"]),
        ),
    )
    chart.resize(400, 160)
    series = SparklineSeries(window_s=600.0)
    chart.set_series(series)

    def paint() -> bool:
        pixmap = QPixmap(chart.size())
        chart.render(pixmap)
        return not pixmap.isNull()

    assert paint()  # empty: draws "no samples yet"

    series.seed([(_ns(index * 2), 900.0) for index in range(30)])
    assert paint()  # dashed reconstruction only

    for index in range(30, 60):
        series.append(_ns(index * 2), 500.0 + index * 300.0)
    assert paint()  # solid live data crossing both thresholds

    # A gap wider than the engine's status period must not raise while painting.
    series.append(_ns(600), 1200.0)
    assert paint()


def test_sparkline_y_axis_admits_thresholds_progressively(qt_app: QApplication) -> None:
    """Warn is always on scale; fail joins it once the data reaches warn."""
    chart = widgets.Sparkline(
        "spread",
        references=(
            widgets.ReferenceLine("warn", 2000.0, model.PALETTE["warn"]),
            widgets.ReferenceLine("fail", 10000.0, model.PALETTE["failed"]),
        ),
    )

    # Quiet rig: the warn line stays visible so headroom is legible...
    assert chart._y_maximum(100.0) == pytest.approx(2000.0 * 1.15)
    # ...and the fail line only enters once warn has been reached, so a 10 ms
    # threshold does not flatten a chart that lives at 6 ms.
    assert chart._y_maximum(6000.0) == pytest.approx(10000.0 * 1.15)
    assert chart._y_maximum(20000.0) == pytest.approx(20000.0 * 1.15)


def test_percentage_chart_axis_is_pinned(qt_app: QApplication) -> None:
    """A CPU chart does not rescale to a 3% range and exaggerate noise."""
    chart = widgets.Sparkline("CPU utilisation", unit="%", y_max_fixed=100.0)
    assert chart._y_maximum(3.0) == pytest.approx(100.0)
    assert chart._y_maximum(90.0) == pytest.approx(100.0)


def test_cpu_chart_states_the_encoder_metric_is_unavailable() -> None:
    """Being honest about the missing metric is a requirement, not a nicety."""
    assert "encoder utilisation not reported by tegrastats on L4T R39" in (
        model.ENCODER_UNAVAILABLE_NOTE
    )
    assert "CPU" in model.ENCODER_UNAVAILABLE_NOTE


# ---------------------------------------------------------- reconnect logic


def test_reconnect_backoff_grows_and_caps() -> None:
    """Delays grow exponentially to a ceiling so a stopped engine idles."""
    backoff = ReconnectBackoff(initial=0.5, factor=2.0, maximum=10.0, jitter=0.0)

    delays = [backoff.next_delay() for _ in range(8)]

    assert delays == pytest.approx([0.5, 1.0, 2.0, 4.0, 8.0, 10.0, 10.0, 10.0])
    assert backoff.attempts == 8


def test_reconnect_backoff_resets_after_a_successful_connection() -> None:
    """A reconnect must not inherit the previous outage's delay."""
    backoff = ReconnectBackoff(initial=0.5, factor=2.0, maximum=10.0, jitter=0.0)
    for _ in range(5):
        backoff.next_delay()

    backoff.reset()

    assert backoff.attempts == 0
    assert backoff.next_delay() == pytest.approx(0.5)


def test_reconnect_backoff_first_delay_is_never_zero() -> None:
    """A zero first delay would make a down engine a busy loop."""
    backoff = ReconnectBackoff(jitter=0.0)
    assert backoff.next_delay() > 0.0


def test_reconnect_backoff_applies_bounded_jitter() -> None:
    """Jitter stays within its stated fraction so the ceiling still holds."""
    lowest = ReconnectBackoff(initial=1.0, factor=1.0, maximum=1.0, jitter=0.5, rng=lambda: 0.0)
    highest = ReconnectBackoff(initial=1.0, factor=1.0, maximum=1.0, jitter=0.5, rng=lambda: 1.0)

    assert lowest.next_delay() == pytest.approx(1.0)
    assert highest.next_delay() == pytest.approx(1.5)


def test_reconnect_backoff_default_rng_stays_in_range() -> None:
    """With the real RNG the delay still respects its bounds."""
    backoff = ReconnectBackoff(initial=0.5, factor=2.0, maximum=10.0, jitter=0.1)
    for _ in range(50):
        delay = backoff.next_delay()
        assert 0.5 <= delay <= 10.0 * 1.1


# ------------------------------------------------------------ widget wiring


def test_camera_tile_renders_absent_then_present(
    qt_app: QApplication, recording_status: dict[str, Any]
) -> None:
    """A tile survives the absent case and updates cleanly when data arrives."""
    tile = widgets.CameraTile("front_wide")

    tile.set_state(camera_tile_state({}, "front_wide"), stall_ms=500.0)
    assert tile._health.text() == "ABSENT"
    assert tile._values["fps"].text() == DASH

    tile.set_state(camera_tile_state(recording_status, "front_wide"), stall_ms=500.0)
    assert tile._health.text() == "OK"
    assert tile._values["fps"].text() == "30.0 (30.0)"
    assert tile._values["offset"].text() == "-2453 µs"


def test_camera_tile_switches_preview_off_when_the_camera_goes_away(
    qt_app: QApplication, recording_status: dict[str, Any]
) -> None:
    """A stale preview beside a live dashboard would be actively misleading.

    The engine clears its thumbnail set when a session stops, so no further
    frames are coming and the switch must follow.
    """
    tile = widgets.CameraTile("front_wide")
    tile.set_state(camera_tile_state(recording_status, "front_wide"), stall_ms=500.0)
    tile.set_thumbnails_enabled(True)
    assert tile.thumbnails_enabled is True

    tile.set_state(camera_tile_state({}, "front_wide"), stall_ms=500.0)

    assert tile.thumbnails_enabled is False


def test_camera_tile_toggle_emits_for_the_right_camera(qt_app: QApplication) -> None:
    """The tile asks the window to make the RPC; it never calls the engine."""
    tile = widgets.CameraTile("left")
    seen: list[tuple[str, bool]] = []
    tile.thumbnail_toggled.connect(lambda camera, enabled: seen.append((camera, enabled)))

    tile._toggle.setChecked(True)
    tile._on_toggled(True)
    tile._toggle.setChecked(False)
    tile._on_toggled(False)

    assert seen == [("left", True), ("left", False)]


def test_placeholder_tile_offers_no_preview(qt_app: QApplication) -> None:
    """Padding slots in the six-tile grid have nothing to preview."""
    tile = widgets.CameraTile("__slot4__", placeholder=True)
    assert tile._toggle.isEnabled() is False


def test_session_controls_follow_the_engine(qt_app: QApplication, recording_status: dict[str, Any]) -> None:
    """Buttons reflect ``session.recording``, including a session another client started."""
    controls = widgets.SessionControls()
    controls.set_connected(True)

    controls.set_session(SessionState.from_status({"session": {"recording": False}}))
    assert controls._start.isEnabled() is True
    assert controls._stop.isEnabled() is False

    controls.set_session(SessionState.from_status(recording_status))
    assert controls._start.isEnabled() is False
    assert controls._stop.isEnabled() is True
    # The note from the engine is adopted, so the operator sees what was recorded.
    assert controls.note() == "route 7 morning"


def test_session_controls_disable_while_busy_and_while_disconnected(qt_app: QApplication) -> None:
    """A 30-60 s start must not be startable twice, and neither works offline."""
    controls = widgets.SessionControls()
    controls.set_connected(True)
    controls.set_session(SessionState.from_status({"session": {"recording": False}}))

    controls.set_busy(True, "starting…")
    assert controls._start.isEnabled() is False
    assert controls._stop.isEnabled() is False

    controls.set_busy(False)
    assert controls._start.isEnabled() is True

    controls.set_connected(False)
    assert controls._start.isEnabled() is False


def test_session_controls_emit_the_note(qt_app: QApplication) -> None:
    """The note reaches ``start(note=...)`` and so the manifest."""
    controls = widgets.SessionControls()
    controls.set_connected(True)
    controls.set_session(SessionState.from_status({"session": {"recording": False}}))
    notes: list[str] = []
    controls.start_requested.connect(notes.append)

    controls._note.setText("  route 7 morning  ")
    controls._start.click()

    assert notes == ["route 7 morning"]


def test_banner_shows_and_hides(qt_app: QApplication) -> None:
    """The disconnected banner states the reason and the retry delay."""
    banner = widgets.Banner()
    assert banner.isHidden() is True

    banner.show_disconnected("engine is not running", 4.0)
    assert banner.isHidden() is False
    assert "engine is not running" in banner.text()
    assert "4.0 s" in banner.text()
    # It must also say the recording is unaffected, because that is the first
    # thing an operator seeing a red banner mid-shift will fear.
    assert "recording" in banner.text().lower()

    banner.show_connected()
    assert banner.isHidden() is True


def test_disk_gauge_and_thermal_strip_render(
    qt_app: QApplication, recording_status: dict[str, Any], idle_status: dict[str, Any]
) -> None:
    """Both panels render populated and empty states without raising."""
    from PyQt6.QtGui import QPixmap

    gauge = widgets.DiskGauge()
    strip = widgets.TempStrip()
    for status in (recording_status, idle_status):
        gauge.set_state(DiskState.from_status(status))
        strip.set_state(ThermalState.from_status(status))
        for widget in (gauge, strip):
            widget.resize(360, 130)
            pixmap = QPixmap(widget.size())
            widget.render(pixmap)
            assert not pixmap.isNull()

    assert strip._chips == {}  # rebuilt away when the idle frame reports none


# ------------------------------------------------------ window integration


def test_window_ingests_real_frames_without_an_engine(
    qt_app: QApplication, recording_status: dict[str, Any], idle_status: dict[str, Any], tmp_path: Path
) -> None:
    """The window handles frames, and opens fine against a dead socket.

    Points the window at a socket that does not exist: it must construct, show
    the disconnected banner and keep working, because refusing to open when the
    engine is down is exactly when an operator needs to watch it come back.
    """
    from blucap.gui.main import MainWindow

    window = MainWindow(tmp_path / "control.sock", tmp_path / "events.sock")
    try:
        window._on_disconnected("engine is not running", 2.0)
        assert window.banner.isHidden() is False
        assert "engine is not running" in window.banner.text()

        # Six slots always, even with no config and no engine.
        assert window._camera_grid.count() == 6

        window._on_status(recording_status)
        assert set(window._tiles) == {"front_wide", "left"}
        assert window._camera_grid.count() == 6
        assert window._tiles["front_wide"]._values["fps"].text() == "30.0 (30.0)"
        assert window.system_strip._values["encoder"].text() == DASH
        assert len(window._spread_series) == 1
        assert window._spread_series.points[0].value == pytest.approx(6718.612)
        assert len(window._cpu_series) == 1

        # An idle frame afterwards must blank the tiles, not keep stale values.
        window._on_status(idle_status)
        assert window._tiles["front_wide"]._values["fps"].text() == DASH
        # No spread and no CPU reading in the idle frame: nothing is charted.
        assert len(window._spread_series) == 1
        assert len(window._cpu_series) == 1

        # WARN and above reaches the feed; INFO and DEBUG do not.
        window._on_event(_event(1, severity="INFO", category="session.segment"))
        window._on_event(_event(2, severity="DEBUG"))
        assert window.event_feed.rowCount() == 0
        window._on_event(_event(3, severity="WARN"))
        window._on_event(_event(4, severity="CRITICAL"))
        assert window.event_feed.rowCount() == 2

        # A malformed thumbnail frame must not raise into the event loop.
        window._on_thumbnail({"camera_id": "front_wide", "jpeg_b64": "not base64!!"})
        window._on_thumbnail({"camera_id": "nonexistent", "jpeg_b64": "AAAA"})
        window._on_thumbnail({"camera_id": "front_wide"})
    finally:
        window.close()


def test_window_seeds_charts_from_the_metrics_window_reply(qt_app: QApplication, tmp_path: Path) -> None:
    """The ``metrics_window`` reply fills the charts with pre-connection history."""
    from blucap.gui.main import MainWindow

    window = MainWindow(tmp_path / "control.sock", tmp_path / "events.sock")
    try:
        samples = [
            {
                "ts_mono_ns": _ns(index * 2),
                "per_camera": {
                    "a": {"spread_us_last": -1000.0},
                    "b": {"spread_us_last": 1000.0},
                },
                "cpu_util_pct": 20.0 + index,
            }
            for index in range(20)
        ]
        window._on_rpc_succeeded("metrics_window", samples, None)

        assert len(window._spread_series) == 20
        assert all(point.estimated for point in window._spread_series.points)
        assert window._spread_series.points[0].value == pytest.approx(2000.0)
        assert len(window._cpu_series) == 20

        # A failed seed is not fatal; the charts just start from live data.
        window._on_rpc_failed("metrics_window", "engine closed the connection", None)
        assert "live only" in window.spread_chart._note
    finally:
        window.close()


def test_window_reverts_a_preview_toggle_the_engine_refuses(
    qt_app: QApplication, recording_status: dict[str, Any], tmp_path: Path
) -> None:
    """The engine refuses thumbnails for an inactive camera; the switch follows.

    Verified against the real engine: toggling a preview while idle returns
    ``unknown or inactive camera 'front_wide'``.
    """
    from blucap.gui.main import MainWindow

    window = MainWindow(tmp_path / "control.sock", tmp_path / "events.sock")
    try:
        window._on_status(recording_status)
        tile = window._tiles["front_wide"]
        tile.set_thumbnails_enabled(True)

        window._on_rpc_failed("thumbnails", "unknown or inactive camera 'front_wide'", "front_wide")

        assert tile.thumbnails_enabled is False
        assert "front_wide" in window.session_controls._status.text()
    finally:
        window.close()


def test_window_reports_a_failed_start(qt_app: QApplication, tmp_path: Path) -> None:
    """A failed start clears the busy state instead of leaving it stuck."""
    from blucap.gui.main import MainWindow

    window = MainWindow(tmp_path / "control.sock", tmp_path / "events.sock")
    try:
        window.session_controls.set_connected(True)
        window._on_start_requested("route 7")
        assert window.session_controls._start.isEnabled() is False

        window._on_rpc_failed("start", "a session is already running", "start")

        assert "start failed" in window.session_controls._status.text()
        assert window.session_controls._start.isEnabled() is True
    finally:
        window.close()


def test_window_grows_the_grid_for_an_unconfigured_camera(qt_app: QApplication, tmp_path: Path) -> None:
    """Running without a config file, the camera list comes from the engine."""
    from blucap.gui.main import MainWindow

    window = MainWindow(tmp_path / "control.sock", tmp_path / "events.sock")
    try:
        assert window._tiles == {}
        window._on_status({"cameras": {"rear_narrow": {"state": "running", "health": "OK"}}})
        assert set(window._tiles) == {"rear_narrow"}
        assert window._camera_grid.count() == 6
    finally:
        window.close()


def test_resolve_sockets_prefers_the_explicit_override(tmp_path: Path) -> None:
    """``--socket`` wins, and the event socket comes from the same directory."""
    from blucap.gui.main import resolve_sockets

    control, events, _config = resolve_sockets(None, tmp_path / "run" / "control.sock")

    assert control == tmp_path / "run" / "control.sock"
    assert events == tmp_path / "run" / "events.sock"


def test_resolve_sockets_falls_back_without_a_config(monkeypatch: pytest.MonkeyPatch) -> None:
    """No config file is normal on an operator laptop and must not be fatal."""
    from blucap.gui.main import resolve_sockets

    monkeypatch.setenv("BLUCAP_CONFIG", "/nonexistent/blucap/config.yaml")
    control, events, config = resolve_sockets(None, None)

    assert config is None
    assert control == Path("/run/blucap/control.sock")
    assert events == Path("/run/blucap/events.sock")


def test_resolve_sockets_reports_an_explicitly_named_broken_config(tmp_path: Path) -> None:
    """An explicit ``--config`` that is unusable is a usage error, not a default."""
    from blucap.config import ConfigError
    from blucap.gui.main import resolve_sockets

    broken = tmp_path / "config.yaml"
    broken.write_text("cameras: []\n", encoding="utf-8")

    with pytest.raises(ConfigError):
        resolve_sockets(broken, None)


def test_cli_parser_accepts_the_documented_arguments() -> None:
    """``--config``, ``--socket`` and ``--version``."""
    from blucap.gui.main import build_parser

    parser = build_parser()
    args = parser.parse_args(["--config", "/etc/blucap/config.yaml", "--socket", "/run/x.sock"])

    assert args.config == Path("/etc/blucap/config.yaml")
    assert args.socket == Path("/run/x.sock")
    assert parser.parse_args([]).config is None

    with pytest.raises(SystemExit) as exit_info:
        parser.parse_args(["--version"])
    assert exit_info.value.code == 0


# ------------------------------------------------------------- invariants


def _imported_modules(path: Path) -> set[str]:
    """Every module name imported by a source file, without importing it."""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
            names.add(node.module)
    return names


def test_the_gui_cannot_reach_engine_internals() -> None:
    """No GUI module may import :mod:`blucap.engine`.

    The GUI is a pure client: it talks to the engine over a socket and has no
    business holding a reference to a pipeline, a session or a health tracker.
    An in-process import would make it possible for a GUI bug to reach a
    recording, and is the kind of shortcut that looks harmless in review.
    """
    gui_modules = sorted((_SRC / "blucap" / "gui").glob("*.py"))
    assert gui_modules, "no GUI modules found"

    for module_path in gui_modules:
        imported = _imported_modules(module_path)
        offenders = {name for name in imported if name.startswith("blucap.engine")}
        assert not offenders, f"{module_path.name} imports engine internals: {sorted(offenders)}"

        # Only these blucap modules are legitimate: the wire client and pure
        # data/config modules. Anything else deserves a deliberate decision.
        allowed = {
            "blucap.cli.client",
            "blucap.config",
            "blucap.events",
            "blucap.version",
            "blucap.gui",
            "blucap.gui.model",
            "blucap.gui.bridge",
            "blucap.gui.widgets",
            "blucap.gui.main",
        }
        blucap_imports = {name for name in imported if name.startswith("blucap")}
        assert blucap_imports <= allowed, (
            f"{module_path.name} imports unexpected blucap modules: "
            f"{sorted(blucap_imports - allowed)}"
        )


#: Modules that are allowed to import Qt, because presenting a UI is their job.
#:
#: Two applications live in this tree. ``blucap.gui`` is the live capture
#: dashboard; ``blucap.studio`` is the offline inspection tool. Everything else
#: -- the engine, and Studio's own data, perception and mining layers -- must
#: stay importable with no display stack present.
_QT_PERMITTED: frozenset[str] = frozenset(
    {
        "blucap/gui",
        "blucap/studio/app.py",
        "blucap/studio/icons.py",
        "blucap/studio/work.py",
        "blucap/studio/widgets",
    }
)


def _may_import_qt(path: Path) -> bool:
    """Whether a module is one of the two UI layers."""
    relative = path.relative_to(_SRC).as_posix()
    return any(
        relative == allowed or relative.startswith(f"{allowed}/")
        for allowed in _QT_PERMITTED
    )


def test_the_engine_never_imports_qt() -> None:
    """No engine module may import Qt.

    The engine has to be importable on a rig with no display stack at all, and
    a recording must never depend on a GUI toolkit being installed.
    """
    modules = [
        path for path in sorted((_SRC / "blucap").rglob("*.py")) if not _may_import_qt(path)
    ]
    assert modules, "no engine modules found"

    for module_path in modules:
        imported = _imported_modules(module_path)
        offenders = {
            name
            for name in imported
            if name.split(".")[0] in {"PySide6", "PyQt5", "PyQt6", "shiboken6"}
        }
        assert not offenders, f"{module_path.name} imports Qt: {sorted(offenders)}"


def test_studio_data_and_analysis_layers_stay_headless() -> None:
    """Extraction, perception and mining must run with no display.

    They are used over SSH and from the CLI, where importing Qt would fail
    outright. This is the same invariant as the engine's, asserted separately so
    that widening the Qt allowance above can never silently cover them.
    """
    headless = sorted(
        path
        for area in ("data", "perception")
        for path in (_SRC / "blucap" / "studio" / area).rglob("*.py")
    )
    headless += [
        _SRC / "blucap" / "studio" / "miner.py",
        _SRC / "blucap" / "studio" / "cli.py",
        _SRC / "blucap" / "studio" / "theme.py",
    ]
    assert headless, "no studio analysis modules found"

    for module_path in headless:
        imported = _imported_modules(module_path)
        offenders = {
            name
            for name in imported
            if name.split(".")[0] in {"PySide6", "PyQt5", "PyQt6", "shiboken6"}
        }
        assert not offenders, f"{module_path.name} imports Qt: {sorted(offenders)}"


def test_closing_the_gui_cannot_stop_a_recording() -> None:
    """``closeEvent`` must not issue any control call.

    The guarantee an operator relies on is that closing the window is a pure
    client action. This checks it structurally rather than trusting a comment:
    the shutdown path may only stop this process's own threads.
    """
    main_path = _SRC / "blucap" / "gui" / "main.py"
    tree = ast.parse(main_path.read_text(encoding="utf-8"), filename=str(main_path))

    close_events = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and node.name == "closeEvent"
    ]
    assert len(close_events) == 1

    called_methods = {
        node.func.attr
        for node in ast.walk(close_events[0])
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
    }
    assert "call" not in called_methods, "closeEvent must not make an RPC call"
    assert called_methods <= {"stop", "shutdown", "closeEvent"}

    # And no string in the shutdown path names a session-mutating method.
    literals = {
        node.value
        for node in ast.walk(close_events[0])
        if isinstance(node, ast.Constant) and isinstance(node.value, str)
    }
    assert not ({"stop", "start", "shutdown", "rm"} & literals)
