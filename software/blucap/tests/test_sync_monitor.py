"""Tests for :mod:`blucap.engine.sync_monitor`.

The spread mathematics *is* the product: an annotation team decides whether a
six-camera clip is usable based on what this module reports, so every claim it
makes is pinned here with exact numbers rather than tolerances wherever the
arithmetic is exact.

The rig is simulated by :class:`_Rig`, which emits one hardware trigger at a
time -- six frames, one per camera, at a configurable per-camera offset -- and
advances a synthetic monotonic clock. Nothing in the monitor reads a real clock,
so these tests are exact and reproducible rather than timing-dependent.
"""

from __future__ import annotations

from typing import Any

import pytest

from blucap.config import SyncConfig
from blucap.engine.sync_monitor import (
    SlotResult,
    SyncMonitor,
    SyncState,
    SyncTick,
    TriggerAnomaly,
)
from blucap.version import SYNC_HEALTH_SCHEMA_VERSION

#: The rig: six hardware-triggered GMSL2 ISX031 cameras.
CAMERAS: tuple[str, ...] = (
    "front_wide",
    "front_narrow",
    "left",
    "right",
    "rear_wide",
    "rear_narrow",
)

#: Default slot width, in nanoseconds (33333 us at 30 fps).
SLOT_NS: int = 33_333_000

#: Realistic CLOCK_MONOTONIC starting point: ~3333 s of uptime, 5 ms into a slot
#: so that the trigger sits comfortably inside one bucket unless a test moves it.
T0: int = 100_000 * SLOT_NS + 5_000_000

#: Triggers per simulated second at 30 fps.
TRIGGERS_PER_SECOND: int = 30


class _Rig:
    """Deterministic six-camera hardware-trigger simulator.

    Attributes:
        t: Monotonic timestamp of the *next* trigger. Also used as the
            ``now_mono_ns`` handed to :meth:`SyncMonitor.evaluate`, which mirrors
            the engine calling evaluate right after the last frame it saw.
        offsets_ns: Per-camera arrival offset from the trigger instant. Absent
            cameras are perfectly on time.
        period_ns: Inter-trigger period. Defaults to exactly one slot width so
            the trigger phase is stationary unless a test wants drift.
    """

    def __init__(
        self,
        monitor: SyncMonitor,
        cameras: tuple[str, ...] = CAMERAS,
        *,
        t0: int = T0,
        period_ns: int = SLOT_NS,
        offsets_ns: dict[str, int] | None = None,
    ) -> None:
        self._monitor = monitor
        self._cameras = list(cameras)
        self.t = t0
        self.period_ns = period_ns
        self.offsets_ns: dict[str, int] = dict(offsets_ns or {})
        self._frame_idx: dict[str, int] = {camera_id: 0 for camera_id in self._cameras}

    def trigger(self, count: int = 1) -> None:
        """Fire ``count`` hardware triggers, feeding every camera's frame."""
        for _ in range(count):
            for camera_id in self._cameras:
                stamp = self.t + self.offsets_ns.get(camera_id, 0)
                self._monitor.add_frame(camera_id, stamp, self._frame_idx[camera_id])
                self._frame_idx[camera_id] += 1
            self.t += self.period_ns

    def settle(self, slots: int = 3) -> int:
        """A ``now`` far enough past the last trigger that every slot finalises."""
        return self.t + slots * SLOT_NS


def _staircase(step_ns: int = 10_000, cameras: tuple[str, ...] = CAMERAS) -> dict[str, int]:
    """Realistic small per-camera skew: 0, 10, 20 ... microseconds."""
    return {camera_id: index * step_ns for index, camera_id in enumerate(cameras)}


def _run_seconds(
    monitor: SyncMonitor,
    rig: _Rig,
    seconds: int,
    *,
    triggers_per_second: int = TRIGGERS_PER_SECOND,
) -> list[SyncTick]:
    """Drive one trigger-second per :meth:`SyncMonitor.evaluate`, as the engine does."""
    ticks: list[SyncTick] = []
    for _ in range(seconds):
        rig.trigger(triggers_per_second)
        ticks.append(monitor.evaluate(rig.t))
    return ticks


# --------------------------------------------------------------------- basics


def test_perfectly_synchronised_rig_is_ok_with_zero_spread() -> None:
    """Six cameras exposing on the same instant must read as exactly zero spread."""
    monitor = SyncMonitor(config=SyncConfig(), camera_ids=CAMERAS)
    rig = _Rig(monitor)
    rig.trigger(60)

    tick = monitor.evaluate(rig.settle())

    assert tick.state is SyncState.OK
    assert tick.state_changed is False
    assert tick.slots_evaluated == 60
    assert tick.slots_unmeasurable == 0
    assert tick.max_spread_us == 0.0
    assert tick.mean_spread_us == 0.0
    assert tick.p99_spread_us == 0.0
    assert tick.trigger_anomaly is None
    assert tick.recovered_after_s is None
    assert tick.cameras_reporting == sorted(CAMERAS)
    assert set(tick.per_camera_median_offset_us) == set(CAMERAS)
    assert all(value == 0.0 for value in tick.per_camera_median_offset_us.values())

    assert tick.worst_slot is not None
    assert tick.worst_slot.camera_count == 6
    assert tick.worst_slot.slot_mono_ns == tick.worst_slot.slot_index * SLOT_NS
    assert set(tick.worst_slot.per_camera_ts) == set(CAMERAS)


def test_small_realistic_skew_stays_ok_and_is_reported_faithfully() -> None:
    """A 50 us staircase is normal hardware skew: OK, but reported, not rounded away."""
    monitor = SyncMonitor(config=SyncConfig(), camera_ids=CAMERAS)
    rig = _Rig(monitor, offsets_ns=_staircase())
    rig.trigger(60)

    tick = monitor.evaluate(rig.settle())

    assert tick.state is SyncState.OK
    assert tick.max_spread_us == pytest.approx(50.0)
    # Median of 0,10,20,30,40,50 us is 25 us, so offsets run -25 .. +25.
    assert tick.per_camera_median_offset_us["front_wide"] == pytest.approx(-25.0)
    assert tick.per_camera_median_offset_us["rear_narrow"] == pytest.approx(25.0)


def test_slot_result_carries_median_and_signed_offsets() -> None:
    """The slot median is the reference point every per-camera offset is signed against."""
    monitor = SyncMonitor(config=SyncConfig(), camera_ids=CAMERAS)
    rig = _Rig(monitor, offsets_ns=_staircase())
    rig.trigger(10)

    tick = monitor.evaluate(rig.settle())
    slot = tick.worst_slot
    assert slot is not None

    stamps = list(slot.per_camera_ts.values())
    assert slot.spread_us == pytest.approx((max(stamps) - min(stamps)) / 1000)
    for camera_id, stamp in slot.per_camera_ts.items():
        assert slot.per_camera_offset_us[camera_id] == pytest.approx(
            (stamp - slot.median_mono_ns) / 1000
        )


# ------------------------------------------------------------- warn threshold


def test_three_thousand_microsecond_offset_raises_warn_and_names_the_camera() -> None:
    """3000 us is above warn (2000) and below fail (10000); the offender is named."""
    monitor = SyncMonitor(config=SyncConfig(), camera_ids=CAMERAS)
    rig = _Rig(monitor, offsets_ns={"left": 3_000_000})
    rig.trigger(60)

    tick = monitor.evaluate(rig.settle())

    assert tick.state is SyncState.WARN
    assert tick.state_changed is True
    assert tick.max_spread_us == pytest.approx(3000.0)
    assert tick.worst_slot is not None
    assert tick.worst_slot.camera_count == 6

    # Five cameras sit on the median, "left" is 3000 us late.
    assert tick.per_camera_median_offset_us["left"] == pytest.approx(3000.0)
    for camera_id in CAMERAS:
        if camera_id != "left":
            assert tick.per_camera_median_offset_us[camera_id] == pytest.approx(0.0)
    assert tick.worst_slot.per_camera_offset_us["left"] == pytest.approx(3000.0)


def test_warn_to_ok_transition_reports_recovered_after_s() -> None:
    """Leaving any degraded state reports how long the degradation lasted."""
    monitor = SyncMonitor(config=SyncConfig(), camera_ids=CAMERAS)
    rig = _Rig(monitor, offsets_ns={"left": 3_000_000})
    rig.trigger(60)
    warn_now = rig.settle()
    assert monitor.evaluate(warn_now).state is SyncState.WARN

    rig.offsets_ns = {}
    rig.t = warn_now
    rig.trigger(60)
    tick = monitor.evaluate(rig.settle())

    assert tick.state is SyncState.OK
    assert tick.state_changed is True
    assert tick.recovered_after_s is not None
    assert tick.recovered_after_s == pytest.approx(2.1, abs=0.3)


# ------------------------------------------------------------- fail threshold


def test_fifteen_thousand_microseconds_fails_and_recovery_takes_exactly_recover_seconds() -> None:
    """FAIL is sticky: it must survive nine clean evaluations and clear on the tenth.

    This is the behaviour the manifest tainted range hangs off, so the count is
    asserted from both sides -- still FAIL one evaluation early, OK exactly on
    ``recover_seconds``.
    """
    config = SyncConfig()
    monitor = SyncMonitor(config=config, camera_ids=CAMERAS)
    rig = _Rig(monitor, offsets_ns={"left": 15_000_000})
    rig.trigger(60)

    fail_now = rig.settle()
    failing = monitor.evaluate(fail_now)
    assert failing.state is SyncState.FAIL
    assert failing.state_changed is True
    assert failing.max_spread_us == pytest.approx(15000.0)
    assert failing.slots_evaluated == 60
    assert failing.recovered_after_s is None

    # Sync is restored; resume the rig past the horizon the failing tick consumed.
    rig.offsets_ns = {}
    rig.t = fail_now

    ticks = _run_seconds(monitor, rig, config.recover_seconds)
    assert len(ticks) == config.recover_seconds

    for index, tick in enumerate(ticks[:-1], start=1):
        assert tick.max_spread_us == 0.0, f"evaluation {index} was not clean"
        assert tick.state is SyncState.FAIL, f"FAIL cleared early at evaluation {index}"
        assert tick.state_changed is False
        assert tick.recovered_after_s is None

    recovered = ticks[-1]
    assert recovered.state is SyncState.OK
    assert recovered.state_changed is True
    assert recovered.recovered_after_s is not None
    assert recovered.recovered_after_s == pytest.approx(10.0, abs=0.5)


def test_fail_restarts_the_recovery_count_on_a_warn_level_excursion() -> None:
    """Below fail but above warn is not "recovered": the streak restarts from zero."""
    config = SyncConfig(recover_seconds=3)
    monitor = SyncMonitor(config=config, camera_ids=CAMERAS)
    rig = _Rig(monitor, offsets_ns={"left": 15_000_000})
    rig.trigger(60)
    fail_now = rig.settle()
    assert monitor.evaluate(fail_now).state is SyncState.FAIL

    rig.t = fail_now
    rig.offsets_ns = {}
    rig.trigger(TRIGGERS_PER_SECOND)
    assert monitor.evaluate(rig.t).state is SyncState.FAIL  # streak 1

    # One warn-level second wipes the progress out.
    rig.offsets_ns = {"left": 3_000_000}
    rig.trigger(TRIGGERS_PER_SECOND)
    excursion_now = rig.settle()
    assert monitor.evaluate(excursion_now).state is SyncState.FAIL  # streak reset

    rig.t = excursion_now
    rig.offsets_ns = {}
    states = [tick.state for tick in _run_seconds(monitor, rig, config.recover_seconds)]
    assert states == [SyncState.FAIL] * (config.recover_seconds - 1) + [SyncState.OK]


def test_state_changed_is_true_exactly_once_per_transition() -> None:
    """The engine emits one event per ``state_changed``; a plateau must be silent."""
    monitor = SyncMonitor(config=SyncConfig(), camera_ids=CAMERAS)
    rig = _Rig(monitor, offsets_ns={"left": 15_000_000})

    changes = 0
    for _ in range(5):
        rig.trigger(TRIGGERS_PER_SECOND)
        tick = monitor.evaluate(rig.t)
        assert tick.state is SyncState.FAIL
        changes += int(tick.state_changed)
    assert changes == 1


# ---------------------------------------------------------- slot boundaries


def test_trigger_straddling_a_slot_boundary_does_not_fail() -> None:
    """A trigger split across a slot boundary is one slot, not two half-empty ones.

    Two cameras land in slot ``k`` and four in ``k+1``; without the merge step
    this reads as two under-populated slots, and the aliasing that follows would
    eventually manufacture a full-slot-wide spread on a perfect rig.
    """
    monitor = SyncMonitor(config=SyncConfig(), camera_ids=CAMERAS)
    boundary = 200_000 * SLOT_NS
    rig = _Rig(monitor, t0=boundary - 20_000, offsets_ns=_staircase())
    rig.trigger(60)

    tick = monitor.evaluate(rig.settle())

    assert tick.state is SyncState.OK
    assert tick.state_changed is False
    assert tick.max_spread_us == pytest.approx(50.0)
    assert tick.slots_evaluated == 60, "the straddle was not merged back into one slot"
    assert tick.slots_unmeasurable == 0
    assert tick.worst_slot is not None
    assert tick.worst_slot.camera_count == 6


def test_grid_aliasing_sweep_never_fabricates_a_spread_failure() -> None:
    """Sweep the trigger phase across a slot boundary; every trigger stays one slot.

    The real period (33333.333 us) is not a multiple of the slot width, so the
    phase creeps and a boundary crossing is inevitable. During the crossing a raw
    slot holds the tail of one trigger and the head of the next -- a full slot
    width apart. This asserts the monitor never reports that as a spread.
    """
    monitor = SyncMonitor(config=SyncConfig(), camera_ids=CAMERAS)
    boundary = 300_000 * SLOT_NS
    rig = _Rig(
        monitor,
        t0=boundary - 20_000,
        period_ns=33_333_333,
        offsets_ns=_staircase(),
    )

    ticks = _run_seconds(monitor, rig, 6)
    ticks.append(monitor.evaluate(rig.settle()))

    for index, tick in enumerate(ticks):
        assert tick.state is SyncState.OK, f"false desync reported at second {index}"
        assert tick.trigger_anomaly is None
        assert tick.slots_unmeasurable == 0
        if tick.max_spread_us is not None:
            assert tick.max_spread_us == pytest.approx(50.0)

    # Exactly one logical slot per trigger: no trigger was split, none were fused.
    assert sum(tick.slots_evaluated for tick in ticks) == 6 * TRIGGERS_PER_SECOND


def test_duplicate_frame_in_a_slot_uses_the_one_closest_to_the_median() -> None:
    """A repeated buffer must not inflate the spread of an otherwise perfect slot."""
    monitor = SyncMonitor(config=SyncConfig(), camera_ids=CAMERAS)
    rig = _Rig(monitor)
    rig.trigger(10)

    # "left" delivers a second buffer 200 us after the trigger it already served.
    duplicate_at = T0 + 5 * SLOT_NS + 200_000
    monitor.add_frame("left", duplicate_at, 10_000)

    tick = monitor.evaluate(rig.settle())

    assert tick.state is SyncState.OK
    assert tick.max_spread_us == 0.0
    assert tick.slots_evaluated == 10
    assert tick.worst_slot is not None
    assert tick.worst_slot.camera_count == 6


# ------------------------------------------------------- unmeasurable slots


def test_fewer_than_min_cameras_yields_none_not_zero() -> None:
    """"Could not measure" and "measured zero" must never look the same."""
    config = SyncConfig(min_cameras_for_spread=4)
    monitor = SyncMonitor(config=config, camera_ids=CAMERAS)
    rig = _Rig(monitor, cameras=CAMERAS[:3])
    rig.trigger(60)

    tick = monitor.evaluate(rig.settle())

    assert tick.max_spread_us is None
    assert tick.mean_spread_us is None
    assert tick.p99_spread_us is None
    assert tick.worst_slot is None
    assert tick.slots_evaluated == 60
    assert tick.slots_unmeasurable == 60
    assert tick.per_camera_median_offset_us == {}
    assert tick.cameras_reporting == sorted(CAMERAS[:3])
    # No measurement is no evidence, so the state must not move either way.
    assert tick.state is SyncState.OK
    assert tick.state_changed is False


def test_unmeasurable_slots_do_not_clear_a_sticky_fail() -> None:
    """A rig that goes silent must not be able to close its own tainted range."""
    config = SyncConfig(recover_seconds=2)
    monitor = SyncMonitor(config=config, camera_ids=CAMERAS)
    rig = _Rig(monitor, offsets_ns={"left": 15_000_000})
    rig.trigger(60)
    fail_now = rig.settle()
    assert monitor.evaluate(fail_now).state is SyncState.FAIL

    # Only one camera keeps reporting: spread is undefined, not zero.
    rig.t = fail_now
    rig.offsets_ns = {}
    quiet = _Rig(monitor, cameras=CAMERAS[:1], t0=fail_now)
    for _ in range(5):
        quiet.trigger(TRIGGERS_PER_SECOND)
        tick = monitor.evaluate(quiet.t)
        assert tick.max_spread_us is None
        assert tick.state is SyncState.FAIL
        assert tick.state_changed is False


def test_no_frames_at_all_holds_state_and_reports_nothing() -> None:
    """An idle monitor reports an empty tick rather than inventing a healthy one."""
    monitor = SyncMonitor(config=SyncConfig(), camera_ids=CAMERAS)

    tick = monitor.evaluate(T0)

    assert tick.slots_evaluated == 0
    assert tick.slots_unmeasurable == 0
    assert tick.max_spread_us is None
    assert tick.state is SyncState.OK
    assert tick.state_changed is False
    assert tick.cameras_reporting == []
    assert tick.per_camera_period_us == {}


# ------------------------------------------------------------ active cameras


def test_disabling_a_camera_stops_it_counting_against_spread_immediately() -> None:
    """A watchdog-disabled camera must not hold the whole session in FAIL."""
    monitor = SyncMonitor(config=SyncConfig(), camera_ids=CAMERAS)
    rig = _Rig(monitor, offsets_ns={"rear_narrow": 15_000_000})
    rig.trigger(60)
    fail_now = rig.settle()
    assert monitor.evaluate(fail_now).state is SyncState.FAIL

    monitor.set_active_cameras([c for c in CAMERAS if c != "rear_narrow"])
    assert monitor.active_cameras == sorted(c for c in CAMERAS if c != "rear_narrow")

    rig.t = fail_now
    rig.trigger(TRIGGERS_PER_SECOND)
    tick = monitor.evaluate(rig.t)

    assert tick.max_spread_us == 0.0
    assert "rear_narrow" not in tick.cameras_reporting
    assert "rear_narrow" not in tick.per_camera_median_offset_us
    # Still sticky-FAIL, but now recovering rather than permanently failed.
    assert tick.state is SyncState.FAIL


def test_re_enabling_a_camera_brings_it_back_into_the_measurement() -> None:
    """A camera restarted by the watchdog counts again from its next frame."""
    monitor = SyncMonitor(config=SyncConfig(), camera_ids=CAMERAS)
    monitor.set_active_cameras(CAMERAS[:5])
    rig = _Rig(monitor)
    rig.trigger(30)
    first = monitor.evaluate(rig.t)
    assert "rear_narrow" not in first.cameras_reporting

    monitor.set_active_cameras(CAMERAS)
    rig.trigger(30)
    second = monitor.evaluate(rig.t)
    assert "rear_narrow" in second.cameras_reporting
    assert second.worst_slot is not None
    assert second.worst_slot.camera_count == 6


# ---------------------------------------------------------- trigger anomaly


def test_two_hundred_ppm_drift_reports_exactly_one_anomaly() -> None:
    """Common-mode drift is the deserializer's, is reported once, and is not a spread fault."""
    config = SyncConfig()
    monitor = SyncMonitor(config=config, camera_ids=CAMERAS)
    # 33333 us * 1.0002 -> +200 ppm.
    rig = _Rig(monitor, period_ns=33_339_667, offsets_ns=_staircase())

    ticks = _run_seconds(monitor, rig, 15)

    anomalies = [(index, tick.trigger_anomaly) for index, tick in enumerate(ticks) if tick.trigger_anomaly]
    assert len(anomalies) == 1, "an episode must yield one event, not one per second"

    index, anomaly = anomalies[0]
    assert isinstance(anomaly, TriggerAnomaly)
    assert index == config.trigger_anomaly_seconds - 1, "fired at the wrong evaluation"
    assert anomaly.camera_id is None, "all six drifting together points at the trigger source"
    assert anomaly.expected_period_us == pytest.approx(33333.0)
    assert anomaly.observed_period_us == pytest.approx(33339.667)
    assert anomaly.deviation_ppm == pytest.approx(200.0, abs=1.0)
    assert anomaly.sustained_s == pytest.approx(9.0, abs=0.3)

    # Drift is not desynchronisation: the cameras are still aligned with each other.
    assert all(tick.state is SyncState.OK for tick in ticks)
    for tick in ticks:
        assert set(tick.per_camera_period_us) == set(CAMERAS)
        for value in tick.per_camera_period_ppm.values():
            assert value == pytest.approx(200.0, abs=1.0)


def test_negative_drift_is_reported_with_a_negative_deviation() -> None:
    """A trigger running fast must be as visible as one running slow."""
    monitor = SyncMonitor(config=SyncConfig(), camera_ids=CAMERAS)
    # 33333 us * 0.9998 -> -200 ppm.
    rig = _Rig(monitor, period_ns=33_326_333, offsets_ns=_staircase())

    ticks = _run_seconds(monitor, rig, 12)
    anomalies = [tick.trigger_anomaly for tick in ticks if tick.trigger_anomaly]

    assert len(anomalies) == 1
    assert anomalies[0] is not None
    assert anomalies[0].camera_id is None
    assert anomalies[0].deviation_ppm == pytest.approx(-200.0, abs=1.0)


def test_exact_trigger_period_never_reports_an_anomaly() -> None:
    """A rig running exactly on period must stay silent for the whole shift."""
    monitor = SyncMonitor(config=SyncConfig(), camera_ids=CAMERAS)
    rig = _Rig(monitor, period_ns=SLOT_NS, offsets_ns=_staircase())

    ticks = _run_seconds(monitor, rig, 20)

    assert all(tick.trigger_anomaly is None for tick in ticks)
    for tick in ticks:
        for value in tick.per_camera_period_ppm.values():
            assert value == pytest.approx(0.0, abs=1.0)


def test_a_single_free_running_camera_is_named() -> None:
    """One sensor gone free-running must be attributed to that sensor, not the rig."""
    config = SyncConfig(warn_spread_us=100_000, fail_spread_us=200_000)
    monitor = SyncMonitor(config=config, camera_ids=CAMERAS)
    rig = _Rig(monitor, cameras=tuple(c for c in CAMERAS if c != "left"))
    rogue = _Rig(monitor, cameras=("left",), period_ns=33_339_667)

    anomalies: list[TriggerAnomaly] = []
    for _ in range(14):
        rig.trigger(TRIGGERS_PER_SECOND)
        rogue.trigger(TRIGGERS_PER_SECOND)
        tick = monitor.evaluate(min(rig.t, rogue.t))
        if tick.trigger_anomaly is not None:
            anomalies.append(tick.trigger_anomaly)

    assert len(anomalies) == 1
    assert anomalies[0].camera_id == "left"
    assert anomalies[0].deviation_ppm == pytest.approx(200.0, abs=1.0)


def test_anomaly_re_arms_only_after_returning_inside_tolerance() -> None:
    """One episode is one event; a *new* episode after recovery is a new event."""
    config = SyncConfig(trigger_anomaly_seconds=3)
    monitor = SyncMonitor(config=config, camera_ids=CAMERAS)
    rig = _Rig(monitor, period_ns=33_339_667, offsets_ns=_staircase())

    first = _run_seconds(monitor, rig, 5)
    assert sum(tick.trigger_anomaly is not None for tick in first) == 1

    rig.period_ns = SLOT_NS
    clear = _run_seconds(monitor, rig, 3)
    assert all(tick.trigger_anomaly is None for tick in clear)

    rig.period_ns = 33_339_667
    second = _run_seconds(monitor, rig, 5)
    assert sum(tick.trigger_anomaly is not None for tick in second) == 1


def test_a_silent_camera_cannot_bank_a_streak_and_fabricate_sustained_s() -> None:
    """An unobserved second is not a sustained breach, and must not be sold as one.

    A camera that drifts for nine seconds, goes silent for an hour and then
    returns drifting for one second was observed breaching for ten seconds in
    total but never for ten *consecutive* ones. Firing there would both raise the
    anomaly early and report a ``sustained_s`` of an hour -- a duration nothing
    ever measured. The streak of a camera with no usable period this evaluation
    is therefore forgotten, not frozen.
    """
    config = SyncConfig()  # trigger_anomaly_seconds = 10
    monitor = SyncMonitor(config=config, camera_ids=CAMERAS)
    healthy = _Rig(monitor, cameras=tuple(c for c in CAMERAS if c != "left"))
    rogue = _Rig(monitor, cameras=("left",), period_ns=33_339_667)

    for _ in range(config.trigger_anomaly_seconds - 1):
        healthy.trigger(TRIGGERS_PER_SECOND)
        rogue.trigger(TRIGGERS_PER_SECOND)
        assert monitor.evaluate(min(healthy.t, rogue.t)).trigger_anomaly is None

    # "left" now stops delivering entirely for a long time.
    for _ in range(120):
        healthy.trigger(TRIGGERS_PER_SECOND)
        tick = monitor.evaluate(healthy.t)
        assert tick.trigger_anomaly is None
        assert "left" not in tick.per_camera_period_us

    # It comes back, still drifting, for a single second.
    rogue.t = healthy.t
    healthy.trigger(TRIGGERS_PER_SECOND)
    rogue.trigger(TRIGGERS_PER_SECOND)
    tick = monitor.evaluate(min(healthy.t, rogue.t))
    assert tick.per_camera_period_ppm["left"] == pytest.approx(200.0, abs=1.0)
    assert tick.trigger_anomaly is None, "one observed second is not a sustained breach"

    # And it must still be able to fire once the breach really has persisted.
    fired: list[TriggerAnomaly] = []
    for _ in range(config.trigger_anomaly_seconds):
        healthy.trigger(TRIGGERS_PER_SECOND)
        rogue.trigger(TRIGGERS_PER_SECOND)
        anomaly = monitor.evaluate(min(healthy.t, rogue.t)).trigger_anomaly
        if anomaly is not None:
            fired.append(anomaly)
    assert len(fired) == 1
    assert fired[0].camera_id == "left"
    assert fired[0].sustained_s == pytest.approx(config.trigger_anomaly_seconds - 1, abs=1.0)


def test_streak_state_does_not_accumulate_for_cameras_that_came_and_went() -> None:
    """Per-camera anomaly bookkeeping must track live cameras, not session history.

    The rig is driven off period so that every camera really does carry a streak,
    then four cameras are disabled. Their bookkeeping must go with them; a
    two-hour session that restarts cameras would otherwise grow state forever and
    keep stale evidence about sensors it is no longer watching.
    """
    monitor = SyncMonitor(config=SyncConfig(), camera_ids=CAMERAS)
    rig = _Rig(monitor, period_ns=33_339_667)  # +200 ppm: everyone breaches
    rig.trigger(TRIGGERS_PER_SECOND * 2)
    monitor.evaluate(rig.t)
    streaks = set(monitor._ppm_streak)  # noqa: SLF001
    assert streaks == {*CAMERAS, "*"}, "the fixture must actually build streaks"

    monitor.set_active_cameras(CAMERAS[:2])
    rig.t = rig.settle()
    rig.trigger(TRIGGERS_PER_SECOND * 2)
    monitor.evaluate(rig.t)

    tracked = {key for key in monitor._ppm_streak if key != "*"}  # noqa: SLF001
    assert tracked == set(CAMERAS[:2]), "cameras no longer measured must not keep streak state"


def test_period_is_absent_rather_than_guessed_when_samples_are_too_few() -> None:
    """Two frames are not a median; the field is omitted rather than fabricated."""
    monitor = SyncMonitor(config=SyncConfig(), camera_ids=CAMERAS)
    rig = _Rig(monitor)
    rig.trigger(2)

    tick = monitor.evaluate(rig.settle())

    assert tick.per_camera_period_us == {}
    assert tick.per_camera_period_ppm == {}
    assert tick.trigger_anomaly is None


def test_dropped_frames_do_not_read_as_a_period_anomaly() -> None:
    """A delta spanning a dropped frame is two periods long and must be discarded."""
    config = SyncConfig()
    monitor = SyncMonitor(config=config, camera_ids=CAMERAS)
    rig = _Rig(monitor)

    # Every camera loses every third frame: the surviving deltas are still one
    # period each, and the gapped ones are rejected by their frame index.
    frame_idx = 0
    stamp = T0
    for step in range(config.trigger_anomaly_seconds * TRIGGERS_PER_SECOND + 60):
        if step % 3 != 2:
            for camera_id in CAMERAS:
                monitor.add_frame(camera_id, stamp, frame_idx)
        frame_idx += 1
        stamp += SLOT_NS
        if step % TRIGGERS_PER_SECOND == TRIGGERS_PER_SECOND - 1:
            tick = monitor.evaluate(stamp)
            assert tick.trigger_anomaly is None
            for value in tick.per_camera_period_us.values():
                assert value == pytest.approx(33333.0)

    assert rig.t == T0  # the rig was intentionally not used to fire triggers


# ---------------------------------------------------------------- serialising


def test_sync_tick_to_dict_carries_the_schema_version_and_is_json_safe() -> None:
    """``sync_health.jsonl`` consumers key off ``schema_version``; it must always be there."""
    import json

    monitor = SyncMonitor(config=SyncConfig(), camera_ids=CAMERAS)
    rig = _Rig(monitor, offsets_ns={"left": 15_000_000})
    rig.trigger(60)
    payload: dict[str, Any] = monitor.evaluate(rig.settle()).to_dict()

    assert payload["schema_version"] == SYNC_HEALTH_SCHEMA_VERSION
    assert payload["state"] == "fail"
    assert payload["state_changed"] is True
    assert payload["max_spread_us"] == pytest.approx(15000.0)
    assert payload["worst_slot"]["camera_count"] == 6
    # Five cameras sit on the median, so the median is the on-time instant and
    # the whole 15000 us lands on the offender rather than being smeared around.
    assert payload["worst_slot"]["per_camera_offset_us"]["left"] == pytest.approx(15000.0)
    for camera_id in CAMERAS:
        if camera_id != "left":
            assert payload["worst_slot"]["per_camera_offset_us"][camera_id] == 0.0
    assert json.loads(json.dumps(payload)) == payload


def test_slot_result_to_dict_round_trips_through_json() -> None:
    """Slot detail rides inside ``sync.spread_fail`` events, so it must be JSON-safe."""
    import json

    monitor = SyncMonitor(config=SyncConfig(), camera_ids=CAMERAS)
    rig = _Rig(monitor, offsets_ns=_staircase())
    rig.trigger(10)
    tick = monitor.evaluate(rig.settle())
    assert tick.worst_slot is not None

    payload = tick.worst_slot.to_dict()
    assert isinstance(payload["per_camera_ts"], dict)
    assert json.loads(json.dumps(payload)) == payload
    assert set(payload) == {
        "slot_index",
        "slot_mono_ns",
        "per_camera_ts",
        "spread_us",
        "median_mono_ns",
        "per_camera_offset_us",
        "camera_count",
    }


def test_negative_zero_is_normalised_in_serialised_output() -> None:
    """Two identical runs must produce byte-identical JSON, so -0.0 is not allowed out."""
    import json

    monitor = SyncMonitor(config=SyncConfig(), camera_ids=CAMERAS)
    rig = _Rig(monitor, offsets_ns=_staircase())
    rig.trigger(30)
    text = json.dumps(monitor.evaluate(rig.settle()).to_dict())

    assert "-0.0" not in text


# ------------------------------------------------------------- determinism


def _script(monitor: SyncMonitor) -> list[dict[str, Any]]:
    """Drive a fixed, deliberately eventful sequence and return every serialised tick."""
    rig = _Rig(monitor, offsets_ns=_staircase())
    ticks: list[SyncTick] = []

    ticks.extend(_run_seconds(monitor, rig, 2))
    rig.offsets_ns = {**_staircase(), "left": 3_000_000}
    ticks.extend(_run_seconds(monitor, rig, 2))
    rig.offsets_ns = {**_staircase(), "left": 15_000_000}
    ticks.extend(_run_seconds(monitor, rig, 2))
    rig.offsets_ns = _staircase()
    rig.period_ns = 33_339_667
    ticks.extend(_run_seconds(monitor, rig, 14))
    return [tick.to_dict() for tick in ticks]


def test_identical_input_produces_identical_output() -> None:
    """Purity is the design contract: no clock reads, no I/O, no hidden state."""
    first = _script(SyncMonitor(config=SyncConfig(), camera_ids=CAMERAS))
    second = _script(SyncMonitor(config=SyncConfig(), camera_ids=CAMERAS))

    assert first == second
    # The script must actually exercise the interesting paths, or this proves nothing.
    states = {entry["state"] for entry in first}
    assert states == {"ok", "warn", "fail"}
    assert sum(entry["trigger_anomaly"] is not None for entry in first) == 1


def test_reset_returns_the_monitor_to_a_fresh_state() -> None:
    """A new session must not inherit the previous session's sticky FAIL."""
    monitor = SyncMonitor(config=SyncConfig(), camera_ids=CAMERAS)
    rig = _Rig(monitor, offsets_ns={"left": 15_000_000})
    rig.trigger(60)
    assert monitor.evaluate(rig.settle()).state is SyncState.FAIL

    monitor.reset()
    assert monitor.state is SyncState.OK
    assert monitor.active_cameras == sorted(CAMERAS)

    fresh = _Rig(monitor, t0=T0 + 1_000 * SLOT_NS)
    fresh.trigger(60)
    tick = monitor.evaluate(fresh.settle())
    assert tick.state is SyncState.OK
    assert tick.state_changed is False
    assert tick.max_spread_us == 0.0


def test_re_evaluating_the_same_instant_finalises_nothing_twice() -> None:
    """Slots are consumed exactly once, so an extra evaluate cannot double-count."""
    monitor = SyncMonitor(config=SyncConfig(), camera_ids=CAMERAS)
    rig = _Rig(monitor)
    rig.trigger(60)
    now = rig.settle()

    assert monitor.evaluate(now).slots_evaluated == 60
    assert monitor.evaluate(now).slots_evaluated == 0


# ------------------------------------------------------------------ hardening


def test_history_is_bounded_regardless_of_session_length() -> None:
    """Eight hours of recording must cost the same memory as eight seconds."""
    monitor = SyncMonitor(config=SyncConfig(), camera_ids=CAMERAS)
    rig = _Rig(monitor)
    rig.trigger(5_000)

    for camera_id in CAMERAS:
        buffer = monitor._frames[camera_id]  # noqa: SLF001 -- asserting the memory bound
        assert buffer.maxlen is not None
        assert len(buffer) == buffer.maxlen
        assert buffer.maxlen < 400


def test_unusable_frames_are_counted_and_never_raise() -> None:
    """Nothing in the observability path may take down a recording."""
    monitor = SyncMonitor(config=SyncConfig(), camera_ids=CAMERAS)

    monitor.add_frame("left", None, 0)  # type: ignore[arg-type]
    monitor.add_frame("left", "not-a-timestamp", 1)  # type: ignore[arg-type]
    monitor.add_frame("left", T0, None)  # type: ignore[arg-type]
    for index in range(_max_tracked_overflow()):
        monitor.add_frame(f"ghost{index}", T0 + index, index)

    assert monitor.dropped_frames > 0
    tick = monitor.evaluate(T0 + 10 * SLOT_NS)
    assert isinstance(tick, SyncTick)
    assert tick.state is SyncState.OK


def _max_tracked_overflow() -> int:
    """Enough synthetic cameras to exceed the tracking cap."""
    from blucap.engine.sync_monitor import _MAX_TRACKED_CAMERAS

    return _MAX_TRACKED_CAMERAS + 8


def test_an_internal_error_holds_state_instead_of_crashing_the_engine() -> None:
    """An unexpected fault must degrade to "no information", never to an exception."""
    monitor = SyncMonitor(config=SyncConfig(), camera_ids=CAMERAS)
    rig = _Rig(monitor, offsets_ns={"left": 15_000_000})
    rig.trigger(60)
    assert monitor.evaluate(rig.settle()).state is SyncState.FAIL

    def _explode(*args: object, **kwargs: object) -> list[Any]:
        """Stand in for a grouping bug that no test anticipated."""
        raise RuntimeError("simulated fault inside the grouping algorithm")

    monitor._build_fragments = _explode  # type: ignore[method-assign]  # noqa: SLF001

    rig.trigger(TRIGGERS_PER_SECOND)
    tick = monitor.evaluate(rig.t)

    assert isinstance(tick, SyncTick)
    assert tick.state is SyncState.FAIL, "the previous verdict must be held, not reset"
    assert tick.state_changed is False
    assert tick.slots_evaluated == 0
    assert tick.max_spread_us is None
    assert monitor.internal_errors == 1


def test_a_blocked_engine_reports_the_timeline_it_could_not_evaluate() -> None:
    """Slots lost to a blocked event loop are reported as lost, never as absent.

    The per-camera history is bounded, so an asyncio loop that stalls for longer
    than the buffer holds loses trigger slots outright. A tick that quietly
    reported the survivors would be indistinguishable from a healthy second, and
    a session with a ten-second hole in its sync record would verify clean.
    """
    monitor = SyncMonitor(config=SyncConfig(), camera_ids=CAMERAS)
    rig = _Rig(monitor)

    # A normal second: everything is measurable, so no gap is claimed.
    rig.trigger(TRIGGERS_PER_SECOND)
    first = monitor.evaluate(rig.t)
    assert first.history_gap_ns == 0
    assert first.slots_evaluated > 0

    # Now the loop stalls: 30 s of triggers arrive before the next evaluate, far
    # more than the bounded buffers can hold.
    rig.trigger(30 * TRIGGERS_PER_SECOND)
    stalled = monitor.evaluate(rig.settle())

    assert stalled.history_gap_ns > 0, "silently dropping unevaluable slots is not acceptable"
    assert stalled.slots_evaluated > 0, "the frames that did survive must still be measured"
    assert stalled.history_gap_ns > 20 * 1_000_000_000
    assert stalled.to_dict()["history_gap_ns"] == stalled.history_gap_ns

    # Once the engine is keeping up again the gap goes back to zero.
    rig.t = rig.settle()
    rig.trigger(TRIGGERS_PER_SECOND)
    assert monitor.evaluate(rig.t).history_gap_ns == 0


def test_bounded_history_is_not_assumed_to_cover_a_fixed_number_of_seconds() -> None:
    """The retained window is measured from the frames held, not from a constant.

    Buffers are bounded by frame count, so a burst above the nominal rate -- the
    GMSL2 link-lock catch-up this rig produces at every stream start -- shortens
    the window in seconds. Assuming a fixed duration would discard slots that are
    still present and perfectly measurable.
    """
    monitor = SyncMonitor(config=SyncConfig(), camera_ids=CAMERAS)
    stamp = T0
    frame_idx = 0
    # 240 triggers at 4x the nominal rate: ~2 s of wall time, but more frames
    # than a nominal 8 s window would contain.
    for _ in range(240):
        for camera_id in CAMERAS:
            monitor.add_frame(camera_id, stamp, frame_idx)
        frame_idx += 1
        stamp += SLOT_NS // 4

    tick = monitor.evaluate(stamp + 3 * SLOT_NS)
    assert tick.history_gap_ns == 0
    assert tick.slots_evaluated > 0
    assert tick.max_spread_us == 0.0


def test_a_persistently_faulting_monitor_is_visible_in_sync_health() -> None:
    """A monitor failing every second must not read as an idle, healthy rig.

    ``state: ok`` with ``slots_evaluated: 0`` is exactly what an idle engine
    writes, so the fault counters have to travel on the tick itself -- the
    monitor object is not something any consumer reads.
    """
    monitor = SyncMonitor(config=SyncConfig(), camera_ids=CAMERAS)
    rig = _Rig(monitor)

    def _explode(*args: object, **kwargs: object) -> list[Any]:
        raise RuntimeError("simulated fault inside the grouping algorithm")

    monitor._build_fragments = _explode  # type: ignore[method-assign]  # noqa: SLF001

    payloads: list[dict[str, Any]] = []
    for _ in range(3):
        rig.trigger(TRIGGERS_PER_SECOND)
        payloads.append(monitor.evaluate(rig.t).to_dict())

    assert [entry["internal_errors"] for entry in payloads] == [1, 2, 3]
    assert all(entry["slots_evaluated"] == 0 for entry in payloads)

    monitor.add_frame("left", None, 0)  # type: ignore[arg-type]
    rig.trigger(TRIGGERS_PER_SECOND)
    assert monitor.evaluate(rig.t).to_dict()["frames_rejected"] == 1


def test_slot_and_tick_types_are_immutable() -> None:
    """Measurements cross into events and manifests; nothing may edit them after the fact."""
    monitor = SyncMonitor(config=SyncConfig(), camera_ids=CAMERAS)
    rig = _Rig(monitor)
    rig.trigger(10)
    tick = monitor.evaluate(rig.settle())
    assert tick.worst_slot is not None

    with pytest.raises((AttributeError, TypeError)):
        tick.state = SyncState.FAIL  # type: ignore[misc]
    with pytest.raises((AttributeError, TypeError)):
        tick.worst_slot.spread_us = 1.0  # type: ignore[misc]
    assert isinstance(tick.worst_slot, SlotResult)
