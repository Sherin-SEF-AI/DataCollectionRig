"""Tests for :mod:`blucap.engine.health`.

The health state machine decides what an operator is told and what the manifest
records, so every transition in its documented table is exercised here, at the
boundary rather than approximately. Because the machine is pure -- it takes the
timestamp as an argument and reads no clock -- ten simulated minutes run in
milliseconds and timing assertions are exact to the nanosecond.
"""

from __future__ import annotations

from typing import Any

import pytest

from blucap.config import WatchdogConfig
from blucap.engine.health import (
    DROP_WINDOW_S,
    HISTORY_LIMIT,
    MIN_RATE_SAMPLE_FRAMES,
    RESTART_OUTCOMES_RECOVERED,
    CameraHealth,
    EngineHealth,
    HealthState,
    HealthTransition,
)
from blucap.engine.watchdog import StallWatchdog
from blucap.events import CATEGORY_REQUIRED_DETAILS, Category, validate_event_details

SECOND_NS: int = 1_000_000_000
MS_NS: int = 1_000_000
FRAME_NS: int = SECOND_NS // 30
T0: int = 10 * SECOND_NS


def make_camera(camera_id: str = "front_wide", **kwargs: Any) -> CameraHealth:
    """Build a camera state machine with the production watchdog defaults."""
    watchdog = kwargs.pop("watchdog", WatchdogConfig())
    return CameraHealth(camera_id, watchdog=watchdog, **kwargs)


def feed_frames(camera: CameraHealth, count: int, start_ns: int) -> int:
    """Feed ``count`` frames at 30 fps and return the timestamp of the last one."""
    now = start_ns
    for _ in range(count):
        camera.on_frame(now)
        now += FRAME_NS
    return now - FRAME_NS


# --------------------------------------------------------------- HealthState


def test_rank_is_ordered_ok_to_failed() -> None:
    assert HealthState.OK.rank == 0
    assert HealthState.WARN.rank == 1
    assert HealthState.DEGRADED.rank == 2
    assert HealthState.FAILED.rank == 3


def test_state_values_match_manifest_final_health_vocabulary() -> None:
    # CameraTotals.final_health defaults to "OK" and is written from this enum.
    assert str(HealthState.OK) == "OK"
    assert [str(s) for s in HealthState] == ["OK", "WARN", "DEGRADED", "FAILED"]


def test_worst_of_empty_is_ok() -> None:
    assert HealthState.worst([]) is HealthState.OK


def test_worst_picks_the_most_severe() -> None:
    assert HealthState.worst([HealthState.OK, HealthState.WARN]) is HealthState.WARN
    assert (
        HealthState.worst([HealthState.DEGRADED, HealthState.OK, HealthState.WARN])
        is HealthState.DEGRADED
    )
    assert (
        HealthState.worst([HealthState.WARN, HealthState.FAILED, HealthState.DEGRADED])
        is HealthState.FAILED
    )


# ------------------------------------------------------------- construction


def test_camera_starts_ok_with_no_measurements() -> None:
    camera = make_camera()
    assert camera.state is HealthState.OK
    assert camera.camera_id == "front_wide"
    assert camera.frames_60s == 0
    assert camera.drops_60s == 0
    assert camera.drop_rate_60s is None  # never fabricate a rate with no data
    assert camera.last_frame_mono_ns is None
    assert camera.last_fault_mono_ns is None
    assert camera.restarts_in_window == 0
    assert camera.is_disabled is False
    assert camera.history == ()


@pytest.mark.parametrize(
    ("warn", "degraded"),
    [(0.01, 0.001), (0.0, 0.01), (0.001, 1.5), (0.5, 0.5)],
)
def test_misordered_drop_thresholds_are_rejected(warn: float, degraded: float) -> None:
    with pytest.raises(ValueError, match="drop thresholds"):
        make_camera(drop_warn_rate=warn, drop_degraded_rate=degraded)


@pytest.mark.parametrize(("ok_s", "degraded_s"), [(0.0, 120.0), (60.0, -1.0)])
def test_non_positive_recovery_intervals_are_rejected(ok_s: float, degraded_s: float) -> None:
    with pytest.raises(ValueError, match="recovery intervals"):
        make_camera(recover_ok_s=ok_s, recover_degraded_s=degraded_s)


def test_on_frame_records_but_never_transitions() -> None:
    camera = make_camera()
    last = feed_frames(camera, 100, T0)
    assert camera.state is HealthState.OK
    assert camera.frames_60s == 100
    assert camera.frames_total == 100
    assert camera.last_frame_mono_ns == last


# -------------------------------------------------------- OK -> WARN (drops)


def test_drop_rate_below_warn_threshold_does_not_move_state() -> None:
    camera = make_camera()
    last = feed_frames(camera, 1200, T0)
    # 1 / 1201 == 0.083 %, below the 0.1 % warn threshold.
    assert camera.on_drops(1, last) is None
    assert camera.state is HealthState.OK
    assert camera.drop_rate_60s is not None
    assert camera.drop_rate_60s < 0.001


def test_drop_rate_is_not_evaluated_below_the_minimum_sample() -> None:
    camera = make_camera()
    last = feed_frames(camera, 5, T0)
    # 1 of 6 expected frames is 16 %, but six frames is not evidence of a rate.
    assert camera.on_drops(1, last) is None
    assert camera.state is HealthState.OK
    assert camera.drops_60s == 1  # the drop is retained, not discarded


def test_minimum_sample_only_delays_the_verdict() -> None:
    camera = make_camera()
    now = feed_frames(camera, 5, T0)
    camera.on_drops(1, now)
    assert camera.state is HealthState.OK
    now = feed_frames(camera, MIN_RATE_SAMPLE_FRAMES, now + FRAME_NS)
    # As soon as the window is populated the retained drop is re-evaluated.
    transition = camera.on_drops(1, now)
    assert transition is not None
    assert transition.new is HealthState.WARN


def test_tick_judges_a_retained_drop_when_no_further_loss_arrives() -> None:
    """The minimum-sample guard must delay a verdict, never cancel it.

    A loss reported while the window is too sparse to judge is retained. If the
    rate were only re-tested when the *next* loss arrived, a burst at stream
    start followed by no further loss would leave the camera reading OK for the
    whole session at a rate above the warn threshold.
    """
    camera = make_camera()
    now = feed_frames(camera, 5, T0)
    camera.on_drops(1, now)  # 1 of 6 expected: real, but not yet judgeable
    assert camera.state is HealthState.OK

    transition: HealthTransition | None = None
    now += FRAME_NS
    for _ in range(900):  # 30 s of clean capture, not one further drop
        camera.on_frame(now)
        transition = camera.tick(now) or transition
        now += FRAME_NS

    rate = camera.drop_rate_60s
    assert rate is not None and rate > 0.001
    assert transition is not None
    assert transition.new is HealthState.WARN
    assert transition.cause == "drop_rate_exceeded"
    assert transition.detail["evaluated_on"] == "tick"
    assert transition.detail["drops"] is None  # no loss was reported at this instant
    assert camera.state is HealthState.WARN


def test_tick_evaluation_does_not_delay_recovery() -> None:
    """Judging the rate on tick must not push the recovery deadline out.

    The drops in the window were already marked as faults when they were
    reported; re-testing them is not a new fault, so a camera that goes 60 s
    without a loss still returns to OK exactly on schedule.
    """
    camera = make_camera()
    now = feed_frames(camera, 600, T0)
    assert camera.on_drops(1, now) is not None
    assert camera.state is HealthState.WARN
    for step in range(1, 60):
        assert camera.tick(now + step * SECOND_NS) is None
    transition = camera.tick(now + 60 * SECOND_NS)
    assert transition is not None
    assert transition.new is HealthState.OK
    assert transition.cause == "recovered_to_ok"


def test_tick_does_not_flap_the_state_back_after_recovery() -> None:
    camera = make_camera()
    now = feed_frames(camera, 600, T0)
    camera.on_drops(30, now)  # 5 %: straight to DEGRADED
    assert camera.state is HealthState.DEGRADED
    for step in range(1, 400):
        camera.tick(now + step * SECOND_NS)
    assert camera.state is HealthState.OK
    assert camera.drops_60s == 0
    assert camera.drop_rate_60s is None


def test_ok_to_warn_when_drop_rate_exceeds_warn_rate() -> None:
    camera = make_camera()
    last = feed_frames(camera, 600, T0)
    transition = camera.on_drops(1, last)
    assert transition is not None
    assert transition.camera_id == "front_wide"
    assert transition.old is HealthState.OK
    assert transition.new is HealthState.WARN
    assert transition.cause == "drop_rate_exceeded"
    assert transition.ts_mono_ns == last
    assert transition.is_escalation is True
    assert transition.detail["drops_60s"] == 1
    assert transition.detail["frames_60s"] == 600
    assert transition.detail["drop_warn_rate"] == 0.001
    assert transition.detail["window_s"] == DROP_WINDOW_S
    assert camera.state is HealthState.WARN


def test_repeat_drops_at_warn_level_do_not_re_emit_transitions() -> None:
    camera = make_camera()
    last = feed_frames(camera, 600, T0)
    assert camera.on_drops(1, last) is not None
    assert camera.on_drops(1, last + FRAME_NS) is None
    assert camera.state is HealthState.WARN


def test_zero_and_negative_drop_counts_are_ignored() -> None:
    camera = make_camera()
    last = feed_frames(camera, 600, T0)
    assert camera.on_drops(0, last) is None
    assert camera.on_drops(-5, last) is None
    assert camera.drops_60s == 0
    assert camera.drops_total == 0
    assert camera.state is HealthState.OK


@pytest.mark.parametrize("bad", [None, "", "seven", object(), True, float("nan")])
def test_malformed_drop_counts_never_raise(bad: Any) -> None:
    """A bad count from the capture path must not take down a recording.

    ``on_drops`` sits on the observability path: it is called from the frame
    accounting that runs for every buffer on six cameras. A ``None`` gap size
    from a partially-parsed message has to degrade to "nothing recorded", never
    to a traceback that kills the session.
    """
    camera = make_camera()
    last = feed_frames(camera, 600, T0)
    assert camera.on_drops(bad, last) is None  # type: ignore[arg-type]
    assert camera.drops_60s == 0
    assert camera.drops_total == 0  # a drop is never invented from a bad value
    assert camera.state is HealthState.OK


def test_a_real_drop_count_is_still_counted_exactly() -> None:
    camera = make_camera()
    last = feed_frames(camera, 600, T0)
    camera.on_drops(3, last)
    assert camera.drops_60s == 3
    assert camera.drops_total == 3


def test_a_numeric_string_count_is_honoured_not_discarded() -> None:
    """Losing a real drop is the dangerous direction, so a "3" is read as 3.

    Under-reporting loss is what makes a corpus untrustworthy; refusing a count
    that arrived through a JSON hop would do exactly that.
    """
    camera = make_camera()
    last = feed_frames(camera, 600, T0)
    camera.on_drops("3", last)  # type: ignore[arg-type]
    assert camera.drops_60s == 3
    assert camera.drops_total == 3


# --------------------------------------------------- WARN/OK -> DEGRADED


def test_warn_to_degraded_when_drop_rate_exceeds_degraded_rate() -> None:
    camera = make_camera()
    now = feed_frames(camera, 600, T0)
    first = camera.on_drops(1, now)
    assert first is not None and first.new is HealthState.WARN

    transition = None
    for _ in range(10):
        now += FRAME_NS
        camera.on_frame(now)
        transition = camera.on_drops(1, now) or transition
    assert transition is not None
    assert transition.old is HealthState.WARN
    assert transition.new is HealthState.DEGRADED
    assert transition.cause == "drop_rate_critical"
    assert transition.detail["drop_rate_60s"] > 0.01
    assert camera.state is HealthState.DEGRADED


def test_drop_rate_crossing_both_thresholds_at_once_goes_straight_to_degraded() -> None:
    camera = make_camera()
    last = feed_frames(camera, 600, T0)
    transition = camera.on_drops(20, last)
    assert transition is not None
    assert transition.old is HealthState.OK
    assert transition.new is HealthState.DEGRADED
    assert transition.cause == "drop_rate_critical"


# ------------------------------------------------- sliding window behaviour


def test_steady_half_percent_drip_reaches_warn_and_stays_there() -> None:
    """A 0.5 % drip must park the camera at WARN for as long as it continues.

    This is the test a reset counter fails: zeroing the count each minute would
    let the camera fall back to OK between windows and hide a fault that ruins
    a day of collection.
    """
    camera = make_camera()
    now = T0
    states_after_first_minute: set[HealthState] = set()
    reached_warn_at: int | None = None

    for index in range(1, 18_001):  # 600 s at 30 fps
        camera.on_frame(now)
        if index % 200 == 0:  # one drop per 200 frames == 0.5 %
            camera.on_drops(1, now)
        camera.tick(now)
        if reached_warn_at is None and camera.state is HealthState.WARN:
            reached_warn_at = now
        if now - T0 >= 60 * SECOND_NS:
            states_after_first_minute.add(camera.state)
        now += FRAME_NS

    assert reached_warn_at is not None
    assert reached_warn_at - T0 < 30 * SECOND_NS
    assert states_after_first_minute == {HealthState.WARN}
    assert camera.drops_total == 90
    # The window slides: it holds one minute of drips, not ten minutes of them.
    assert 8 <= camera.drops_60s <= 10
    assert 1780 <= camera.frames_60s <= 1810
    rate = camera.drop_rate_60s
    assert rate is not None
    assert 0.004 < rate < 0.006


def test_window_prunes_old_drops() -> None:
    camera = make_camera()
    now = feed_frames(camera, 600, T0)
    camera.on_drops(3, now)
    assert camera.drops_60s == 3
    camera.tick(now + 61 * SECOND_NS)
    assert camera.drops_60s == 0
    assert camera.frames_60s == 0
    assert camera.drops_total == 3  # lifetime accounting is untouched


def test_stale_timestamp_cannot_rewind_the_window() -> None:
    camera = make_camera()
    now = feed_frames(camera, 600, T0)
    camera.on_drops(2, now)
    # A late-arriving probe timestamp must not evict live window entries.
    camera.on_frame(now - 5 * SECOND_NS)
    assert camera.drops_60s == 2
    assert camera.frames_60s == 601


def test_last_frame_timestamp_is_the_camera_s_own_and_is_never_clamped() -> None:
    """``last_frame_mono_ns`` is a measurement, so it keeps the caller's value.

    Ticks run on the asyncio loop and frames arrive from the streaming thread,
    so a frame routinely reaches this machine stamped a few milliseconds before
    the tick that preceded it. Clamping the window forward is deliberate;
    clamping the *reported* arrival time would invent a moment at which no frame
    arrived and would contradict the ``ms_since_last_frame`` recorded on a
    stall.
    """
    camera = make_camera()
    camera.on_frame(T0)
    camera.tick(T0 + 2 * SECOND_NS)
    captured = T0 + 2 * SECOND_NS - 5 * MS_NS
    camera.on_frame(captured)
    assert camera.last_frame_mono_ns == captured

    # A genuinely stale duplicate must not move it backwards either.
    camera.on_frame(captured - SECOND_NS)
    assert camera.last_frame_mono_ns == captured

    stall = camera.on_stall(750.0, captured + 750 * MS_NS)
    assert stall is not None
    silence_ms = (stall.ts_mono_ns - stall.detail["last_frame_mono_ns"]) / 1e6
    assert silence_ms == pytest.approx(stall.detail["ms_since_last_frame"])


def test_clearing_sync_does_not_stamp_a_phantom_fault() -> None:
    """A condition ending is not a fault, even though it restarts the clock."""
    camera = make_camera()
    camera.on_sync_state(True, T0)
    assert camera.last_fault_mono_ns == T0
    cleared = T0 + 30 * SECOND_NS
    camera.on_sync_state(False, cleared)
    assert camera.last_fault_mono_ns == T0  # the fault was at T0, not at 'cleared'
    # The recovery clock still restarts from the moment the condition cleared.
    assert camera.tick(cleared + 60 * SECOND_NS - MS_NS) is None
    assert camera.tick(cleared + 60 * SECOND_NS) is not None


# ------------------------------------------------------- stalls and restarts


def test_stall_alone_escalates_ok_to_warn() -> None:
    camera = make_camera()
    feed_frames(camera, 60, T0)
    transition = camera.on_stall(750.0, T0 + 10 * SECOND_NS)
    assert transition is not None
    assert transition.old is HealthState.OK
    assert transition.new is HealthState.WARN
    assert transition.cause == "stall"
    assert transition.detail["ms_since_last_frame"] == 750.0
    assert transition.detail["stall_ms_threshold"] == WatchdogConfig().stall_ms
    assert camera.stalls_60s == 1


def test_stall_plus_restart_reaches_degraded_from_ok() -> None:
    camera = make_camera()
    feed_frames(camera, 60, T0)
    stall = camera.on_stall(600.0, T0 + 10 * SECOND_NS)
    restart = camera.on_restart("ok", T0 + 11 * SECOND_NS)
    assert stall is not None and stall.old is HealthState.OK
    assert restart is not None
    assert restart.new is HealthState.DEGRADED
    assert restart.cause == "stall_restart"
    assert restart.detail["stall_triggered"] is True
    assert camera.state is HealthState.DEGRADED


def test_restart_reported_without_a_stall_goes_straight_from_ok_to_degraded() -> None:
    camera = make_camera()
    feed_frames(camera, 60, T0)
    transition = camera.on_restart("ok", T0 + 10 * SECOND_NS)
    assert transition is not None
    assert transition.old is HealthState.OK
    assert transition.new is HealthState.DEGRADED
    assert transition.cause == "restart_recovered"


def test_stall_while_degraded_does_not_de_escalate() -> None:
    camera = make_camera()
    camera.on_restart("ok", T0)
    assert camera.state is HealthState.DEGRADED
    assert camera.on_stall(900.0, T0 + SECOND_NS) is None
    assert camera.state is HealthState.DEGRADED


def test_failed_restart_is_terminal_failed() -> None:
    camera = make_camera()
    camera.on_stall(600.0, T0)
    transition = camera.on_restart("failed", T0 + SECOND_NS)
    assert transition is not None
    assert transition.new is HealthState.FAILED
    assert transition.cause == "restart_failed"
    assert transition.detail["recovered"] is False
    assert transition.detail["outcome_recognised"] is True


def test_failed_restart_after_a_pipeline_error_names_the_error() -> None:
    camera = make_camera()
    camera.on_pipeline_error(T0)
    transition = camera.on_restart("timeout", T0 + SECOND_NS)
    assert transition is not None
    assert transition.new is HealthState.FAILED
    assert transition.cause == "pipeline_error_unrecovered"


def test_unrecognised_restart_outcome_fails_safe_under_its_own_cause() -> None:
    """Fail safe, but never let a caller's typo look like a dead camera.

    An unknown token counts as "not recovered", which is the only safe reading.
    It must not be logged as ``restart_failed`` though: that is the slug for a
    camera that genuinely would not come back, and conflating the two hides an
    integration bug behind a hardware fault for a whole session.
    """
    camera = make_camera()
    transition = camera.on_restart("probably-fine?", T0)
    assert transition is not None
    assert transition.new is HealthState.FAILED
    assert transition.cause == "restart_outcome_unknown"
    assert transition.detail["outcome_recognised"] is False
    assert transition.detail["recovered"] is False
    assert transition.detail["outcome"] == "probably-fine?"


def test_every_recovered_outcome_token_is_treated_as_a_recovery() -> None:
    for token in RESTART_OUTCOMES_RECOVERED:
        camera = make_camera()
        transition = camera.on_restart(token.upper(), T0)  # case-insensitive
        assert transition is not None, token
        assert transition.new is HealthState.DEGRADED, token
        assert transition.detail["recovered"] is True, token


def test_a_non_string_restart_outcome_does_not_raise() -> None:
    camera = make_camera()
    transition = camera.on_restart(None, T0)  # type: ignore[arg-type]
    assert transition is not None
    assert transition.new is HealthState.FAILED
    assert transition.cause == "restart_outcome_unknown"
    assert transition.detail["outcome"] == "None"


def test_restarts_in_window_slides_and_reports_budget() -> None:
    camera = make_camera(watchdog=WatchdogConfig(restart_window_s=60, max_restarts_in_window=1))
    assert camera.restart_budget_exhausted is False
    camera.on_restart("ok", T0)
    assert camera.restarts_in_window == 1
    # One restart is all the default policy tolerates: the next stall disables.
    assert camera.restart_budget_exhausted is True
    camera.on_restart("ok", T0 + 30 * SECOND_NS)
    assert camera.restarts_in_window == 2
    assert camera.restart_budget_exhausted is True
    camera.tick(T0 + 91 * SECOND_NS)
    assert camera.restarts_in_window == 0
    assert camera.restart_budget_exhausted is False
    assert camera.restarts_total == 2


def test_restart_budget_agrees_with_the_stall_watchdog() -> None:
    """The health verdict and the component that acts on it must not disagree.

    ``StallWatchdog`` disables once ``restart_count >= max_restarts``. If
    ``restart_budget_exhausted`` required the count to *exceed* the maximum it
    would stay False at the exact moment the watchdog gives up -- and with the
    shipped default of one restart it could never become True at all, because a
    second restart is never performed.
    """
    for max_restarts in (0, 1, 2):
        watchdog = WatchdogConfig(restart_window_s=60, max_restarts_in_window=max_restarts)
        camera = make_camera(watchdog=watchdog)
        policy = StallWatchdog(
            "front_wide",
            stall_ms=watchdog.stall_ms,
            restart_window_s=watchdog.restart_window_s,
            max_restarts=watchdog.max_restarts_in_window,
        )
        now = T0
        last_frame = T0
        for _ in range(max_restarts + 1):
            now += SECOND_NS
            decision = policy.poll(now_mono_ns=now, last_frame_mono_ns=last_frame)
            assert decision is not None
            # Health must call the budget exhausted exactly when the watchdog
            # stops restarting and disables instead.
            assert camera.restart_budget_exhausted is (decision.action == "disable")
            if decision.action == "restart":
                camera.on_stall(1000.0, now)
                camera.on_restart("ok", now)
            last_frame = now
            policy.note_frame()


def test_zero_restart_budget_is_exhausted_before_any_restart() -> None:
    camera = make_camera(watchdog=WatchdogConfig(max_restarts_in_window=0))
    assert camera.restarts_in_window == 0
    assert camera.restart_budget_exhausted is True


# ------------------------------------------------------------ pipeline error


def test_pipeline_error_escalates_to_degraded() -> None:
    camera = make_camera()
    transition = camera.on_pipeline_error(T0)
    assert transition is not None
    assert transition.old is HealthState.OK
    assert transition.new is HealthState.DEGRADED
    assert transition.cause == "pipeline_error"
    assert camera.error_unrecovered is True


def test_unrecovered_pipeline_error_becomes_failed_after_the_restart_timeout() -> None:
    watchdog = WatchdogConfig(restart_timeout_ms=10_000)
    camera = make_camera(watchdog=watchdog)
    camera.on_pipeline_error(T0)
    assert camera.tick(T0 + 10 * SECOND_NS - MS_NS) is None
    assert camera.state is HealthState.DEGRADED
    transition = camera.tick(T0 + 10 * SECOND_NS)
    assert transition is not None
    assert transition.new is HealthState.FAILED
    assert transition.cause == "pipeline_error_unrecovered"


def test_pipeline_error_recovered_by_restart_then_recovers_on_schedule() -> None:
    camera = make_camera()
    camera.on_pipeline_error(T0)
    assert camera.on_restart("ok", T0 + 2 * SECOND_NS) is None  # already DEGRADED
    assert camera.error_unrecovered is False
    recovered = camera.tick(T0 + 2 * SECOND_NS + 120 * SECOND_NS)
    assert recovered is not None
    assert recovered.new is HealthState.WARN


def test_unrecovered_error_blocks_recovery() -> None:
    # An outstanding error must never be recovered by the passage of time alone
    # when the restart timeout is long enough to allow a slow recovery attempt.
    camera = make_camera(watchdog=WatchdogConfig(restart_timeout_ms=60_000))
    camera.on_pipeline_error(T0)
    assert camera.tick(T0 + 50 * SECOND_NS) is None
    assert camera.state is HealthState.DEGRADED


# -------------------------------------------------------------- sync state


def test_sync_fail_escalates_ok_to_warn() -> None:
    camera = make_camera()
    transition = camera.on_sync_state(True, T0)
    assert transition is not None
    assert transition.old is HealthState.OK
    assert transition.new is HealthState.WARN
    assert transition.cause == "sync_fail"
    assert camera.sync_fail is True


def test_sync_fail_is_level_triggered() -> None:
    camera = make_camera()
    assert camera.on_sync_state(True, T0) is not None
    assert camera.on_sync_state(True, T0 + SECOND_NS) is None
    assert camera.on_sync_state(True, T0 + 2 * SECOND_NS) is None


def test_ongoing_sync_fail_blocks_recovery() -> None:
    camera = make_camera()
    camera.on_sync_state(True, T0)
    now = T0
    for _ in range(600):
        now += SECOND_NS
        camera.on_sync_state(True, now)
        assert camera.tick(now) is None
    assert camera.state is HealthState.WARN


def test_recovery_clock_starts_when_sync_returns() -> None:
    camera = make_camera()
    camera.on_sync_state(True, T0)
    cleared = T0 + 30 * SECOND_NS
    assert camera.on_sync_state(False, cleared) is None
    assert camera.tick(cleared + 60 * SECOND_NS - MS_NS) is None
    assert camera.state is HealthState.WARN
    transition = camera.tick(cleared + 60 * SECOND_NS)
    assert transition is not None
    assert transition.new is HealthState.OK


# ------------------------------------------------------------ recovery timing


def test_warn_to_ok_boundary_is_exact() -> None:
    camera = make_camera()
    now = feed_frames(camera, 600, T0)
    assert camera.on_drops(1, now) is not None
    assert camera.state is HealthState.WARN

    assert camera.tick(now + 60 * SECOND_NS - MS_NS) is None
    assert camera.state is HealthState.WARN

    transition = camera.tick(now + 60 * SECOND_NS)
    assert transition is not None
    assert transition.old is HealthState.WARN
    assert transition.new is HealthState.OK
    assert transition.cause == "recovered_to_ok"
    assert transition.is_escalation is False
    assert transition.detail["clean_for_s"] == pytest.approx(60.0)


def test_degraded_recovery_is_staged_and_exact() -> None:
    camera = make_camera()
    camera.on_stall(600.0, T0)
    camera.on_restart("ok", T0)
    assert camera.state is HealthState.DEGRADED

    assert camera.tick(T0 + 120 * SECOND_NS - MS_NS) is None
    assert camera.state is HealthState.DEGRADED

    to_warn = camera.tick(T0 + 120 * SECOND_NS)
    assert to_warn is not None
    assert to_warn.old is HealthState.DEGRADED
    assert to_warn.new is HealthState.WARN
    assert to_warn.cause == "recovered_to_warn"

    # The clock restarts at each stage: WARN must prove itself for another 60 s.
    assert camera.tick(T0 + 180 * SECOND_NS - MS_NS) is None
    assert camera.state is HealthState.WARN

    to_ok = camera.tick(T0 + 180 * SECOND_NS)
    assert to_ok is not None
    assert to_ok.new is HealthState.OK
    assert camera.state is HealthState.OK


def test_a_new_fault_restarts_the_recovery_clock() -> None:
    camera = make_camera()
    now = feed_frames(camera, 600, T0)
    camera.on_drops(1, now)
    camera.on_drops(1, now + 59 * SECOND_NS)  # fresh fault just before recovery
    assert camera.tick(now + 60 * SECOND_NS) is None
    assert camera.state is HealthState.WARN
    transition = camera.tick(now + 119 * SECOND_NS)
    assert transition is not None
    assert transition.new is HealthState.OK


def test_tick_on_a_healthy_camera_is_a_no_op() -> None:
    camera = make_camera()
    feed_frames(camera, 30, T0)
    assert camera.tick(T0 + 3600 * SECOND_NS) is None
    assert camera.state is HealthState.OK


def test_tick_returns_at_most_one_transition() -> None:
    camera = make_camera()
    camera.on_restart("ok", T0)
    # Ten minutes in one jump must still only step DEGRADED -> WARN.
    transition = camera.tick(T0 + 600 * SECOND_NS)
    assert transition is not None
    assert transition.new is HealthState.WARN


# ------------------------------------------------------------ FAILED is final


def test_disabled_camera_is_failed() -> None:
    camera = make_camera()
    feed_frames(camera, 600, T0)
    transition = camera.on_disabled("restart_budget_exhausted", T0 + 20 * SECOND_NS)
    assert transition is not None
    assert transition.new is HealthState.FAILED
    assert transition.cause == "camera_disabled"
    assert transition.detail["reason"] == "restart_budget_exhausted"
    assert transition.detail["terminal"] is True
    assert camera.is_disabled is True
    assert camera.disabled_reason == "restart_budget_exhausted"


def test_failed_is_terminal_for_ten_clean_minutes() -> None:
    camera = make_camera()
    camera.on_disabled("operator_disable", T0)
    now = T0
    for index in range(1, 18_001):  # 600 s of a perfectly behaved camera
        now += FRAME_NS
        camera.on_frame(now)
        assert camera.tick(now) is None
        if index % 900 == 0:
            assert camera.on_sync_state(False, now) is None
            assert camera.on_drops(0, now) is None
        assert camera.state is HealthState.FAILED
    assert camera.state is HealthState.FAILED
    assert camera.frames_60s > 0  # accounting keeps running while FAILED


def test_no_input_can_leave_failed() -> None:
    camera = make_camera()
    camera.on_disabled("operator_disable", T0)
    now = T0 + SECOND_NS
    assert camera.on_drops(5, now) is None
    assert camera.on_stall(900.0, now) is None
    assert camera.on_restart("ok", now) is None
    assert camera.on_pipeline_error(now) is None
    assert camera.on_sync_state(True, now) is None
    assert camera.on_sync_state(False, now) is None
    assert camera.on_disabled("again", now) is None
    assert camera.tick(now + 3600 * SECOND_NS) is None
    assert camera.state is HealthState.FAILED
    assert camera.disabled_reason == "operator_disable"  # the first reason wins


# ------------------------------------------------------- history and snapshot


def test_history_records_transitions_in_order() -> None:
    camera = make_camera()
    camera.on_sync_state(True, T0)
    camera.on_sync_state(False, T0 + SECOND_NS)
    camera.on_restart("ok", T0 + 2 * SECOND_NS)
    camera.on_disabled("operator_disable", T0 + 3 * SECOND_NS)
    causes = [transition.cause for transition in camera.history]
    assert causes == ["sync_fail", "restart_recovered", "camera_disabled"]
    assert isinstance(camera.history, tuple)


def test_history_is_bounded() -> None:
    camera = make_camera(recover_ok_s=1.0, recover_degraded_s=1.0)
    now = T0
    for _ in range(HISTORY_LIMIT * 2):
        camera.on_sync_state(True, now)
        now += SECOND_NS
        camera.on_sync_state(False, now)
        now += 2 * SECOND_NS
        camera.tick(now)
    assert len(camera.history) == HISTORY_LIMIT


def test_snapshot_reports_measurements_and_nulls() -> None:
    camera = make_camera()
    snapshot = camera.snapshot()
    assert snapshot["state"] == "OK"
    assert snapshot["drop_rate_60s"] is None
    assert snapshot["last_frame_mono_ns"] is None
    assert snapshot["last_cause"] is None

    now = feed_frames(camera, 600, T0)
    camera.on_drops(1, now)
    snapshot = camera.snapshot()
    assert snapshot["state"] == "WARN"
    assert snapshot["drops_60s"] == 1
    assert snapshot["frames_60s"] == 600
    assert snapshot["drop_rate_60s"] == pytest.approx(1 / 601)
    assert snapshot["last_cause"] == "drop_rate_exceeded"
    assert snapshot["window_s"] == DROP_WINDOW_S


def test_transition_serialisation_satisfies_the_engine_state_event_contract() -> None:
    camera = make_camera()
    transition = camera.on_sync_state(True, T0)
    assert transition is not None
    details = transition.event_details()
    assert validate_event_details(Category.ENGINE_STATE, details) == ()
    for key in CATEGORY_REQUIRED_DETAILS[Category.ENGINE_STATE]:
        assert key in details
    assert transition.to_dict()["new"] == "WARN"


def test_transition_is_immutable() -> None:
    transition = HealthTransition(
        camera_id="front_wide",
        old=HealthState.OK,
        new=HealthState.WARN,
        cause="stall",
        detail={},
        ts_mono_ns=T0,
    )
    with pytest.raises(AttributeError):
        transition.new = HealthState.FAILED  # type: ignore[misc]


# -------------------------------------------------------------- EngineHealth


def test_engine_starts_ok_and_reports_nothing() -> None:
    engine = EngineHealth()
    assert engine.state is HealthState.OK
    assert engine.poll(T0) is None
    assert engine.tree() == {"state": "OK", "cameras": {}, "system": {}}


def test_engine_folds_the_worst_camera() -> None:
    engine = EngineHealth()
    engine.set_camera("front_wide", HealthState.OK)
    engine.set_camera("rear", HealthState.WARN)
    assert engine.state is HealthState.WARN
    transition = engine.poll(T0)
    assert transition is not None
    assert transition.camera_id is None  # engine level
    assert transition.old is HealthState.OK
    assert transition.new is HealthState.WARN
    assert transition.cause == "worst_camera"
    assert transition.detail["worst_source"] == "rear"
    assert transition.detail["cameras"] == {"front_wide": "OK", "rear": "WARN"}


def test_one_failed_camera_makes_the_engine_failed() -> None:
    engine = EngineHealth()
    for camera_id in ("front_wide", "front_left", "front_right", "left", "right"):
        engine.set_camera(camera_id, HealthState.OK)
    engine.set_camera("rear", HealthState.FAILED)
    assert engine.state is HealthState.FAILED
    transition = engine.poll(T0)
    assert transition is not None
    assert transition.new is HealthState.FAILED
    assert transition.detail["worst_source"] == "rear"


def test_poll_reports_each_change_exactly_once() -> None:
    engine = EngineHealth()
    engine.set_camera("front_wide", HealthState.WARN)
    assert engine.poll(T0) is not None
    assert engine.poll(T0 + SECOND_NS) is None
    engine.set_camera("front_wide", HealthState.DEGRADED)
    second = engine.poll(T0 + 2 * SECOND_NS)
    assert second is not None
    assert second.old is HealthState.WARN
    assert second.new is HealthState.DEGRADED
    assert engine.poll(T0 + 3 * SECOND_NS) is None
    assert [t.new for t in engine.history] == [HealthState.WARN, HealthState.DEGRADED]


def test_system_condition_folds_and_clearing_it_restores_the_fold() -> None:
    engine = EngineHealth()
    engine.set_camera("front_wide", HealthState.WARN)
    engine.poll(T0)
    engine.set_system("disk", HealthState.DEGRADED, {"free_gb": 18.4, "est_minutes_left": 6})
    assert engine.state is HealthState.DEGRADED
    escalation = engine.poll(T0 + SECOND_NS)
    assert escalation is not None
    assert escalation.cause == "worst_system"
    assert escalation.detail["worst_source"] == "disk"

    engine.clear_system("disk")
    assert engine.state is HealthState.WARN  # back to the camera fold
    recovery = engine.poll(T0 + 2 * SECOND_NS)
    assert recovery is not None
    assert recovery.old is HealthState.DEGRADED
    assert recovery.new is HealthState.WARN
    assert "disk" not in engine.tree()["system"]


def test_clearing_every_condition_reports_all_clear() -> None:
    engine = EngineHealth()
    engine.set_system("thermal", HealthState.WARN, {"zone": "tj-thermal", "temp_c": 86.5})
    engine.poll(T0)
    engine.clear_system("thermal")
    transition = engine.poll(T0 + SECOND_NS)
    assert transition is not None
    assert transition.new is HealthState.OK
    assert transition.cause == "all_clear"
    assert transition.detail["worst_source"] is None


def test_clearing_an_unknown_condition_is_a_no_op() -> None:
    engine = EngineHealth()
    engine.clear_system("throttle")
    assert engine.state is HealthState.OK


def test_all_four_system_conditions_participate() -> None:
    engine = EngineHealth()
    engine.set_system("disk", HealthState.OK, {"free_gb": 678.0})
    engine.set_system("thermal", HealthState.OK, {"zone": "tj-thermal", "temp_c": 61.0})
    engine.set_system("clock", HealthState.WARN, {"trust": "unsynchronized"})
    engine.set_system("throttle", HealthState.OK, {"clocks": "nominal"})
    assert engine.state is HealthState.WARN
    assert set(engine.system) == {"disk", "thermal", "clock", "throttle"}
    assert engine.tree()["system"]["clock"]["detail"] == {"trust": "unsynchronized"}


def test_camera_beats_a_system_condition_of_equal_severity_as_the_named_source() -> None:
    engine = EngineHealth()
    engine.set_camera("front_wide", HealthState.WARN)
    engine.set_system("clock", HealthState.WARN, {"trust": "unknown"})
    transition = engine.poll(T0)
    assert transition is not None
    assert transition.detail["worst_kind"] == "camera"
    assert transition.detail["worst_source"] == "front_wide"


def test_tree_carries_real_camera_measurements() -> None:
    camera = make_camera()
    now = feed_frames(camera, 600, T0)
    camera.on_drops(2, now)

    engine = EngineHealth()
    engine.update_camera(camera)
    engine.set_system("disk", HealthState.WARN, {"free_gb": 92.0, "write_MBps": 18.75})

    tree = engine.tree()
    assert tree["state"] == "WARN"
    assert tree["cameras"]["front_wide"]["state"] == "WARN"
    assert tree["cameras"]["front_wide"]["drops_60s"] == 2
    assert tree["cameras"]["front_wide"]["frames_60s"] == 600
    assert tree["cameras"]["front_wide"]["drop_rate_60s"] == pytest.approx(2 / 602)
    assert tree["system"]["disk"] == {
        "state": "WARN",
        "detail": {"free_gb": 92.0, "write_MBps": 18.75},
    }


def test_set_camera_without_detail_keeps_the_previous_snapshot() -> None:
    camera = make_camera()
    now = feed_frames(camera, 600, T0)
    camera.on_drops(1, now)
    engine = EngineHealth()
    engine.update_camera(camera)
    engine.set_camera("front_wide", HealthState.DEGRADED)
    entry = engine.tree()["cameras"]["front_wide"]
    assert entry["state"] == "DEGRADED"
    assert entry["drops_60s"] == 1


def test_state_strings_are_accepted_in_the_fold() -> None:
    """``CameraTotals.final_health`` round-trips through JSON as a plain string."""
    engine = EngineHealth()
    engine.set_camera("front_wide", "DEGRADED")  # type: ignore[arg-type]
    engine.set_system("disk", "WARN", {"free_gb": 41.0})  # type: ignore[arg-type]
    assert engine.state is HealthState.DEGRADED
    assert engine.tree()["cameras"]["front_wide"]["state"] == "DEGRADED"


def test_an_unusable_state_folds_safe_and_is_recorded_not_dropped() -> None:
    """The status path must not raise, and must not claim health it cannot see.

    ``state``, ``tree`` and ``poll`` are read by the control API and by the
    engine's periodic loop. A value that is not a health state used to raise
    ``KeyError`` out of all three. It now folds as FAILED -- a component that
    cannot say a camera is healthy has not said that it is -- and the offending
    value is kept verbatim so the fault is visible rather than invented.
    """
    engine = EngineHealth()
    engine.set_camera("front_wide", HealthState.OK)
    engine.set_camera("rear", "BROKEN")  # type: ignore[arg-type]
    engine.set_system("disk", None, {"free_gb": 41.0})  # type: ignore[arg-type]

    assert engine.state is HealthState.FAILED
    transition = engine.poll(T0)
    assert transition is not None
    assert transition.new is HealthState.FAILED
    tree = engine.tree()
    assert tree["cameras"]["rear"]["state"] == "FAILED"
    assert tree["cameras"]["rear"]["invalid_state_reported"] == "'BROKEN'"
    assert tree["system"]["disk"]["detail"]["invalid_state_reported"] == "None"
    assert tree["system"]["disk"]["detail"]["free_gb"] == 41.0

    # The marker describes the current reading, so a good update clears it.
    engine.set_camera("rear", HealthState.WARN)
    engine.set_system("disk", HealthState.OK, {"free_gb": 210.0})
    tree = engine.tree()
    assert "invalid_state_reported" not in tree["cameras"]["rear"]
    assert "invalid_state_reported" not in tree["system"]["disk"]["detail"]
    assert engine.state is HealthState.WARN


def test_removing_a_camera_drops_it_from_the_fold() -> None:
    engine = EngineHealth()
    engine.set_camera("front_wide", HealthState.FAILED)
    assert engine.state is HealthState.FAILED
    engine.remove_camera("front_wide")
    assert engine.state is HealthState.OK
    assert engine.tree()["cameras"] == {}


def test_six_camera_rig_folds_end_to_end() -> None:
    """The real rig: six ISX031 cameras, one of which dies mid-session."""
    watchdog = WatchdogConfig()
    cameras = {
        camera_id: CameraHealth(camera_id, watchdog=watchdog)
        for camera_id in (
            "front_wide",
            "front_left",
            "front_right",
            "left",
            "right",
            "rear",
        )
    }
    engine = EngineHealth()
    now = T0
    for _ in range(300):  # 10 s of clean capture on every camera
        for camera in cameras.values():
            camera.on_frame(now)
        now += FRAME_NS
    for camera in cameras.values():
        engine.update_camera(camera)
    assert engine.state is HealthState.OK
    assert engine.poll(now) is None

    cameras["rear"].on_pipeline_error(now)
    cameras["rear"].on_restart("failed", now + SECOND_NS)
    engine.update_camera(cameras["rear"])
    assert engine.state is HealthState.FAILED
    transition = engine.poll(now + SECOND_NS)
    assert transition is not None
    assert transition.new is HealthState.FAILED
    assert transition.detail["worst_source"] == "rear"

    # The other five recover fully; the engine stays FAILED because a disabled
    # camera never comes back within a session.
    for camera_id, camera in cameras.items():
        if camera_id != "rear":
            camera.tick(now + 600 * SECOND_NS)
            engine.update_camera(camera)
    assert engine.state is HealthState.FAILED
    assert engine.poll(now + 600 * SECOND_NS) is None
    assert engine.tree()["cameras"]["rear"]["state"] == "FAILED"
