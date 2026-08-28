"""Deterministic camera and engine health state machine.

An operator sitting in a vehicle needs one question answered continuously: *is
this rig still collecting usable data?* That question is answered here, and
nowhere else. Every other engine component reports **facts** -- a buffer
arrived, three sequence numbers were skipped, the pipeline was restarted, the
sync spread exceeded ``fail_spread_us`` -- and this module folds those facts
into a health state per camera and one state for the engine.

Why this module is pure
-----------------------
The state machine reads no clock, emits no event and touches no file. The
caller passes ``now_mono_ns`` into every entry point and receives a
:class:`HealthTransition` (or ``None``) back. That has three consequences that
matter for a fleet deployment:

* **Reproducible.** A bug report ("the camera went DEGRADED at 14:02") can be
  replayed exactly from ``events.ndjson`` in a unit test, because the machine's
  only inputs are the recorded facts and their timestamps.
* **Testable at speed.** Ten simulated minutes of a 0.5 %/min drop drip run in
  milliseconds, so recovery timing is verified at the boundary rather than
  approximately.
* **No feedback loop.** Emitting an event from inside a transition would let a
  logging failure change health, and a health change trigger more logging. The
  engine emits exactly the transitions it is handed, once.

Transition rules
----------------
The rules below are the contract. ``CameraHealth`` implements exactly these::

    OK       -> WARN      drop rate over the trailing 60 s exceeds
                          ``drop_warn_rate`` (0.1 %), or the camera is in a
                          sync FAIL condition, or a stall was reported.
    WARN     -> DEGRADED  drop rate over the trailing 60 s exceeds
                          ``drop_degraded_rate`` (1 %), or a stall occurred and
                          the pipeline was restarted.
    *        -> DEGRADED  any stall+restart escalates straight to DEGRADED from
                          OK or WARN; so does a drop rate that crosses both
                          thresholds between two evaluations, and so does a
                          pipeline error.
    *        -> FAILED    the camera was disabled, or a pipeline error was not
                          recovered (a restart that failed, or an error still
                          outstanding after ``watchdog.restart_timeout_ms``).
    DEGRADED -> WARN      ``recover_degraded_s`` (120 s) with no new drops,
                          stalls or errors.
    WARN     -> OK        ``recover_ok_s`` (60 s) with no new drops, stalls or
                          errors.
    FAILED                terminal for the session.

Why FAILED is terminal
----------------------
A disabled camera never comes back inside a session; the operator restarts the
session. Silently re-enabling a camera mid-session would splice a gap into the
middle of a recording that the annotation team cannot see in the data: the
video for that camera would simply skip forward, with matching timestamps on
both sides of the seam and nothing in the frames themselves marking it. Leaving
the camera FAILED keeps the fault visible in ``status()``, in the manifest
verdict and in ``per_camera_totals``, which is what makes the session
reviewable. The cost of a terminal state is one lost session; the cost of a
silent re-enable is a corpus nobody can trust.

Why the windows really slide
----------------------------
Drop, stall, error and restart accounting uses deques of ``(timestamp, count)``
pruned against the newest timestamp seen -- never a counter that is zeroed at a
window boundary. A reset counter hides exactly the failure mode this rig is
most likely to exhibit: a steady 0.5 %/min drip from a marginal GMSL2 link,
which never accumulates enough inside one reset interval to trip a threshold
but ruins a day of collection. With a true sliding window that drip parks the
camera at WARN and keeps it there.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from enum import StrEnum
from typing import Any, Final

from blucap.config import WatchdogConfig

__all__ = [
    "HealthState",
    "HealthTransition",
    "CameraHealth",
    "EngineHealth",
    "DROP_WINDOW_S",
    "DROP_WINDOW_NS",
    "MIN_RATE_SAMPLE_FRAMES",
    "HISTORY_LIMIT",
    "RESTART_OUTCOMES_RECOVERED",
]

#: Length of every trailing rate window, in seconds. Drop rate, stall count and
#: error count are all measured over this span. 60 s is long enough that a
#: single dropped frame at 30 fps is 0.055 % -- below ``drop_warn_rate`` -- so
#: an isolated glitch does not move the state, while a sustained fault does.
DROP_WINDOW_S: Final[float] = 60.0

DROP_WINDOW_NS: Final[int] = int(DROP_WINDOW_S * 1_000_000_000)

#: Minimum number of *expected* frames (received + dropped) that must be inside
#: the window before a drop **rate** may move the state. 300 frames is 10 s at
#: 30 fps. Below this a single dropped frame is a double-digit percentage --
#: 1 drop out of 5 frames is 20 % -- and every camera would flap to DEGRADED in
#: its first second of life. The drops are not discarded: they stay in the
#: sliding window, and :meth:`CameraHealth.tick` re-evaluates the rate on every
#: pass, so the guard delays a verdict by at most 10 s and never suppresses one.
#: Re-evaluating on ``tick`` and not only on the next loss is what makes that
#: last clause true: a burst of drops in the first seconds of a stream would
#: otherwise sit unjudged until the *next* drop happened to arrive, which for a
#: camera that then goes quiet is never.
MIN_RATE_SAMPLE_FRAMES: Final[int] = 300

#: Transitions retained per state machine for ``status()`` and post-mortems.
#: Bounded because the engine runs for days and a camera on a marginal link can
#: transition thousands of times; ``events.ndjson`` remains the complete record.
HISTORY_LIMIT: Final[int] = 64

#: Restart outcome tokens that assert the pipeline is running again. Anything
#: else -- including an unrecognised token -- is treated as *not recovered*.
#: Inferring success from a token this module does not know would let a dead
#: camera masquerade as healthy for the rest of a session; the opposite error
#: is a FAILED camera the operator sees immediately on the status line.
RESTART_OUTCOMES_RECOVERED: Final[frozenset[str]] = frozenset(
    {"ok", "success", "succeeded", "recovered", "restarted", "running"}
)


class HealthState(StrEnum):
    """Health of one camera, or of the engine as a whole.

    The values are upper case to match ``CameraTotals.final_health`` in
    :mod:`blucap.manifest`, which is written straight from :attr:`CameraHealth.state`.
    """

    #: Recording normally; nothing recorded against this camera.
    OK = "OK"
    #: Usable data with a recorded fault: a low drop rate, a stall, or sync FAIL.
    WARN = "WARN"
    #: Data has a gap or a high loss rate. The session continues, the manifest
    #: records the taint.
    DEGRADED = "DEGRADED"
    #: The camera is not producing usable data and will not within this
    #: session. Terminal -- see the module docstring.
    FAILED = "FAILED"

    @property
    def rank(self) -> int:
        """Severity ordinal from 0 (OK) to 3 (FAILED).

        Used to fold many states into one and to decide whether a proposed
        transition is an escalation. Kept as an explicit table rather than
        enum declaration order so that reordering the members cannot silently
        change fleet-wide alerting behaviour.
        """
        return _HEALTH_RANK[self]

    @classmethod
    def worst(cls, states: Iterable[HealthState]) -> HealthState:
        """Return the most severe state in ``states``.

        Args:
            states: Any iterable of states, possibly empty.

        Returns:
            The highest-ranked state, or :attr:`OK` when ``states`` is empty.
            "No cameras reporting" folds to OK deliberately: the engine's own
            preflight refuses to start a session with zero cameras, so an empty
            fold means "nothing to report", not "everything is broken".
        """
        worst_state = cls.OK
        for state in states:
            if _HEALTH_RANK[state] > _HEALTH_RANK[worst_state]:
                worst_state = state
        return worst_state


_HEALTH_RANK: Final[dict[HealthState, int]] = {
    HealthState.OK: 0,
    HealthState.WARN: 1,
    HealthState.DEGRADED: 2,
    HealthState.FAILED: 3,
}


@dataclass(frozen=True, slots=True)
class HealthTransition:
    """One state change, carrying the numbers that justified it.

    Frozen because the engine hands transitions to the event log, the manifest
    and every connected client; none of them may mutate the record of what
    happened. ``detail`` is the evidence -- the drop counts, the measured rate
    and the threshold it crossed -- so that an event in ``events.ndjson`` can
    be audited months later without re-deriving anything.

    Attributes:
        camera_id: Camera this transition belongs to, or None for an
            engine-level transition produced by :meth:`EngineHealth.poll`.
        old: State before the change.
        new: State after the change. Always different from ``old``.
        cause: Short machine-readable slug, e.g. ``drop_rate_exceeded``. Stable
            across releases so fleet dashboards can group on it.
        detail: JSON-safe numbers backing the decision, for the event payload.
        ts_mono_ns: CLOCK_MONOTONIC timestamp supplied by the caller. Monotonic
            rather than wall clock because an NTP step must not reorder the
            health history of a session.
    """

    camera_id: str | None
    old: HealthState
    new: HealthState
    cause: str
    detail: dict[str, Any]
    ts_mono_ns: int

    @property
    def is_escalation(self) -> bool:
        """Whether the camera got worse (as opposed to recovering)."""
        return self.new.rank > self.old.rank

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe form for the status API and post-mortem tooling."""
        return {
            "camera_id": self.camera_id,
            "old": str(self.old),
            "new": str(self.new),
            "cause": self.cause,
            "detail": dict(self.detail),
            "ts_mono_ns": self.ts_mono_ns,
            "escalation": self.is_escalation,
        }

    def event_details(self) -> dict[str, Any]:
        """Detail payload for a ``engine.state`` event.

        :data:`blucap.events.CATEGORY_REQUIRED_DETAILS` requires ``old``,
        ``new`` and ``cause`` for :attr:`~blucap.events.Category.ENGINE_STATE`;
        this returns exactly those plus the supporting numbers, so the engine
        can emit a transition without re-assembling the payload and without
        risking a ``_missing_detail_keys`` marker in the log.

        Returns:
            A mapping ready to pass to :meth:`blucap.events.EventLog.emit`.
        """
        return {
            "old": str(self.old),
            "new": str(self.new),
            "cause": self.cause,
            "camera_id": self.camera_id,
            "ts_mono_ns": self.ts_mono_ns,
            "detail": dict(self.detail),
        }


class CameraHealth:
    """Health state machine for exactly one camera.

    Owned by the asyncio loop and driven entirely by facts the engine reports.
    Not thread-safe by design: pad probes post their observations to the loop,
    which is the only thread that calls these methods, so a lock would buy
    nothing but jitter on the capture path.

    Every input method returns the transition it caused, or ``None`` when the
    state did not change. The engine emits an event for exactly the transitions
    it is handed, which is what keeps ``events.ndjson`` free of the "still
    WARN" spam that makes a log unreadable during a long collection run.

    See the module docstring for the full transition table and the reasoning
    behind the sliding windows and the terminal FAILED state.
    """

    __slots__ = (
        "_camera_id",
        "_watchdog",
        "_drop_warn_rate",
        "_drop_degraded_rate",
        "_recover_ok_ns",
        "_recover_degraded_ns",
        "_restart_window_ns",
        "_restart_timeout_ns",
        "_state",
        "_latest_mono_ns",
        "_frames",
        "_drops",
        "_stalls",
        "_errors",
        "_restarts",
        "_frames_total",
        "_drops_total",
        "_stalls_total",
        "_errors_total",
        "_restarts_total",
        "_last_frame_mono_ns",
        "_last_fault_mono_ns",
        "_recovery_anchor_ns",
        "_stall_pending",
        "_sync_fail",
        "_error_unrecovered",
        "_error_since_ns",
        "_disabled",
        "_disabled_reason",
        "_history",
    )

    def __init__(
        self,
        camera_id: str,
        *,
        watchdog: WatchdogConfig,
        drop_warn_rate: float = 0.001,
        drop_degraded_rate: float = 0.01,
        recover_ok_s: float = 60.0,
        recover_degraded_s: float = 120.0,
    ) -> None:
        """Create a state machine for one camera, starting in ``OK``.

        Args:
            camera_id: Logical camera identifier, stamped into every
                transition so the engine can attribute the event.
            watchdog: Validated watchdog policy from the config, which is read
                once at engine start and not reloaded mid-session. Supplies
                ``stall_ms`` (recorded as context on stall transitions),
                ``restart_window_s`` and ``max_restarts_in_window`` (which back
                :attr:`restarts_in_window` and :attr:`restart_budget_exhausted`,
                the values the engine consults before disabling a camera) and
                ``restart_timeout_ms`` (how long a pipeline error may stay
                outstanding before it counts as unrecovered).
            drop_warn_rate: Fraction of expected frames lost over the trailing
                60 s that moves OK to WARN. At 30 fps the window holds ~1800
                expected frames, so 0.1 % is crossed by the second lost frame in
                a minute -- one isolated glitch (0.055 %) stays below it.
            drop_degraded_rate: Fraction that escalates to DEGRADED. 1 % is
                18 frames a minute per camera; at that rate object tracks break
                and the annotation team must be told.
            recover_ok_s: Fault-free seconds required for WARN to return to OK.
            recover_degraded_s: Fault-free seconds required for DEGRADED to
                step down to WARN. Longer than ``recover_ok_s`` because
                recovery is staged: a camera that lost a second of video has to
                prove itself for twice as long as one that dropped a frame.

        Raises:
            ValueError: If the thresholds are not ordered
                (``0 < drop_warn_rate < drop_degraded_rate <= 1``) or a
                recovery interval is not positive. A misordered threshold would
                make WARN unreachable, which is worse than refusing to start.
        """
        if not 0.0 < drop_warn_rate < drop_degraded_rate <= 1.0:
            raise ValueError(
                "drop thresholds must satisfy 0 < drop_warn_rate < drop_degraded_rate <= 1, got "
                f"drop_warn_rate={drop_warn_rate}, drop_degraded_rate={drop_degraded_rate}"
            )
        if recover_ok_s <= 0.0 or recover_degraded_s <= 0.0:
            raise ValueError(
                "recovery intervals must be positive, got "
                f"recover_ok_s={recover_ok_s}, recover_degraded_s={recover_degraded_s}"
            )

        self._camera_id = camera_id
        self._watchdog = watchdog
        self._drop_warn_rate = float(drop_warn_rate)
        self._drop_degraded_rate = float(drop_degraded_rate)
        self._recover_ok_ns = int(recover_ok_s * 1_000_000_000)
        self._recover_degraded_ns = int(recover_degraded_s * 1_000_000_000)
        self._restart_window_ns = int(watchdog.restart_window_s) * 1_000_000_000
        self._restart_timeout_ns = int(watchdog.restart_timeout_ms) * 1_000_000

        self._state = HealthState.OK
        self._latest_mono_ns = 0

        # Sliding windows of (timestamp, count). Never reset, only pruned.
        self._frames: deque[tuple[int, int]] = deque()
        self._drops: deque[tuple[int, int]] = deque()
        self._stalls: deque[tuple[int, int]] = deque()
        self._errors: deque[tuple[int, int]] = deque()
        self._restarts: deque[tuple[int, int]] = deque()

        self._frames_total = 0
        self._drops_total = 0
        self._stalls_total = 0
        self._errors_total = 0
        self._restarts_total = 0

        self._last_frame_mono_ns: int | None = None
        self._last_fault_mono_ns: int | None = None
        self._recovery_anchor_ns = 0

        self._stall_pending = False
        self._sync_fail = False
        self._error_unrecovered = False
        self._error_since_ns: int | None = None
        self._disabled = False
        self._disabled_reason: str | None = None

        self._history: deque[HealthTransition] = deque(maxlen=HISTORY_LIMIT)

    # --------------------------------------------------------------- inputs

    def on_frame(self, now_mono_ns: int) -> None:
        """Record one captured frame.

        A frame is the denominator of the drop rate, so it must be counted even
        while the camera is FAILED: ``drops_60s`` and ``frames_60s`` are read by
        the status API and must stay truthful about what the hardware is doing,
        independently of the state machine's verdict.

        A frame never changes state and never resets a recovery clock. Recovery
        is driven by the *absence of faults* over time in :meth:`tick`, not by
        the arrival of frames, because a camera can deliver frames perfectly
        while its sync spread is failing.

        Args:
            now_mono_ns: CLOCK_MONOTONIC timestamp of the frame.
        """
        arrived = int(now_mono_ns)
        now = self._advance(arrived)
        _append(self._frames, now, 1)
        self._frames_total += 1
        # The *window* uses the clamped timestamp so it can never rewind, but
        # last_frame_mono_ns is a measurement of the hardware and keeps the
        # caller's own value: clamping it would silently report a frame as
        # having arrived at the time of the last tick, which is a number no
        # camera produced and which would contradict the ms_since_last_frame
        # recorded on a stall.
        if self._last_frame_mono_ns is None or arrived > self._last_frame_mono_ns:
            self._last_frame_mono_ns = arrived
        _prune(self._frames, now, DROP_WINDOW_NS)

    def on_drops(self, count: int, now_mono_ns: int) -> HealthTransition | None:
        """Record ``count`` frames lost at one point in time.

        The rate is ``drops / (frames + drops)`` over the trailing 60 s: the
        denominator is *expected* frames, so losing 9 of 1809 expected frames
        reads as 0.50 %, which is what an operator means by "half a percent".

        Drops that the engine has classified as startup settling
        (``detection.startup_settle_ms``) must **not** be reported here: the
        configuration defines them as excluded from health degradation, they are
        already recorded at INFO in ``events.ndjson``, and this module cannot
        tell them apart from a real loss.

        Args:
            count: Frames lost. Zero, negative and non-numeric values are
                ignored rather than raising -- a bad count from a caller must
                not take down a recording, and inventing a drop would corrupt
                the rate.
            now_mono_ns: CLOCK_MONOTONIC timestamp of the loss.

        Returns:
            The escalation this loss caused, or None. ``drop_rate_exceeded``
            crosses ``drop_warn_rate``; ``drop_rate_critical`` crosses
            ``drop_degraded_rate`` and may escalate straight from OK, because a
            camera losing 5 % of its frames must not sit at WARN merely because
            it was healthy a moment ago.
        """
        now = self._advance(now_mono_ns)
        lost = _as_count(count)
        if lost <= 0:
            return None

        _append(self._drops, now, lost)
        self._drops_total += lost
        _prune(self._drops, now, DROP_WINDOW_NS)
        _prune(self._frames, now, DROP_WINDOW_NS)
        self._mark_fault(now)
        return self._evaluate_drop_rate(now, drops_reported=lost, trigger="on_drops")

    def on_stall(self, ms_since_last_frame: float, now_mono_ns: int) -> HealthTransition | None:
        """Record a stall detected by the watchdog.

        A stall means the source pad produced nothing for longer than
        ``watchdog.stall_ms``; frames were certainly missed even if the driver
        never reported a sequence gap, so a stall on its own is at least WARN.

        The stall is also latched: the restart the watchdog performs next
        escalates to DEGRADED with cause ``stall_restart``. The two facts are
        reported separately because the engine learns them separately, and a
        restart reported *without* a preceding stall escalates to DEGRADED on
        its own (see :meth:`on_restart`) -- so a stall+restart pair always ends
        at DEGRADED regardless of which halves the engine reports.

        Args:
            ms_since_last_frame: Measured silence in milliseconds, recorded as
                evidence. Passed through unaltered; this module never derives
                it from a clock of its own.
            now_mono_ns: CLOCK_MONOTONIC timestamp of the detection.

        Returns:
            The transition to WARN when the camera was OK, else None.
        """
        now = self._advance(now_mono_ns)
        _append(self._stalls, now, 1)
        self._stalls_total += 1
        _prune(self._stalls, now, DROP_WINDOW_NS)
        self._stall_pending = True
        self._mark_fault(now)

        detail: dict[str, Any] = {
            "ms_since_last_frame": ms_since_last_frame,
            "stall_ms_threshold": self._watchdog.stall_ms,
            "stalls_60s": _window_total(self._stalls),
            "stalls_total": self._stalls_total,
            "restarts_in_window": self.restarts_in_window,
            "last_frame_mono_ns": self._last_frame_mono_ns,
        }
        return self._escalate(HealthState.WARN, "stall", detail, now)

    def on_restart(self, outcome: str, now_mono_ns: int) -> HealthTransition | None:
        """Record the result of a pipeline restart.

        A restart always tears the pipeline down, so it always leaves a gap in
        the recording: a *successful* restart is DEGRADED, never WARN. A restart
        that did not bring the pipeline back is the "pipeline error that was not
        recovered" case and is terminal.

        Args:
            outcome: Result token from the restart routine. Compared
                case-insensitively against :data:`RESTART_OUTCOMES_RECOVERED`;
                any other token, including an unrecognised one, counts as not
                recovered. See that constant for why the unknown case fails
                safe. An unrecognised token still fails the camera but carries
                the distinct cause ``restart_outcome_unknown``, so an
                integration mistake is visible as one instead of being logged
                as a hardware failure.
            now_mono_ns: CLOCK_MONOTONIC timestamp of the restart completing.

        Returns:
            The transition caused, or None when the state already covered it.
        """
        now = self._advance(now_mono_ns)
        _append(self._restarts, now, 1)
        self._restarts_total += 1
        _prune(self._restarts, now, self._restart_window_ns)

        token = outcome.strip().lower() if isinstance(outcome, str) else ""
        recovered = token in RESTART_OUTCOMES_RECOVERED
        recognised = recovered or token in _RESTART_OUTCOMES_FAILED
        stall_triggered = self._stall_pending
        error_pending = self._error_unrecovered
        self._stall_pending = False
        self._mark_fault(now)

        detail: dict[str, Any] = {
            "outcome": outcome if isinstance(outcome, str) else repr(outcome),
            "recovered": recovered,
            "outcome_recognised": recognised,
            "stall_triggered": stall_triggered,
            "pipeline_error_pending": error_pending,
            "restarts_in_window": self.restarts_in_window,
            "restart_window_s": self._watchdog.restart_window_s,
            "max_restarts_in_window": self._watchdog.max_restarts_in_window,
            "restarts_total": self._restarts_total,
        }

        if not recovered:
            # The pipeline is down and the recovery attempt did not bring it
            # back. Whether an error preceded it only changes the slug -- except
            # for a token this module does not know, which gets its own slug.
            # Failing safe on an unknown token is right, but reporting it as
            # "restart_failed" would make a caller-side vocabulary mistake
            # indistinguishable from a genuinely dead camera, in the log, in the
            # manifest incidents and on any fleet dashboard that groups by
            # cause. It has to be visible as what it is.
            if error_pending:
                cause = "pipeline_error_unrecovered"
            elif recognised:
                cause = "restart_failed"
            else:
                cause = "restart_outcome_unknown"
            self._error_unrecovered = True
            if self._error_since_ns is None:
                self._error_since_ns = now
            return self._apply(HealthState.FAILED, cause, detail, now)

        self._error_unrecovered = False
        self._error_since_ns = None
        cause = "stall_restart" if stall_triggered else "restart_recovered"
        return self._escalate(HealthState.DEGRADED, cause, detail, now)

    def on_pipeline_error(self, now_mono_ns: int) -> HealthTransition | None:
        """Record a GStreamer bus ERROR on this camera's pipeline.

        An error means the pipeline stopped delivering data. It escalates to
        DEGRADED immediately and marks the camera as carrying an unrecovered
        error, which blocks recovery in :meth:`tick` and becomes FAILED if it is
        still outstanding ``watchdog.restart_timeout_ms`` later. The engine
        clears it by reporting a successful :meth:`on_restart`.

        Args:
            now_mono_ns: CLOCK_MONOTONIC timestamp of the bus message.

        Returns:
            The transition to DEGRADED, or None if the camera was already
            DEGRADED or FAILED.
        """
        now = self._advance(now_mono_ns)
        _append(self._errors, now, 1)
        self._errors_total += 1
        _prune(self._errors, now, DROP_WINDOW_NS)
        if not self._error_unrecovered:
            self._error_since_ns = now
        self._error_unrecovered = True
        self._mark_fault(now)

        detail: dict[str, Any] = {
            "errors_60s": _window_total(self._errors),
            "errors_total": self._errors_total,
            "restart_timeout_ms": self._watchdog.restart_timeout_ms,
            "error_since_mono_ns": self._error_since_ns,
        }
        return self._escalate(HealthState.DEGRADED, "pipeline_error", detail, now)

    def on_disabled(self, reason: str, now_mono_ns: int) -> HealthTransition | None:
        """Record that the engine has taken this camera out of the session.

        Terminal: the camera stays FAILED until the operator starts a new
        session. See the module docstring for why re-enabling mid-session is
        not offered.

        Args:
            reason: Why the camera was disabled, e.g.
                ``restart_budget_exhausted``. Recorded verbatim in the
                transition detail and in ``CameraTotals.disabled_reason``.
            now_mono_ns: CLOCK_MONOTONIC timestamp of the decision.

        Returns:
            The transition to FAILED, or None if the camera was already FAILED
            (a second disable is recorded but is not a state change).
        """
        now = self._advance(now_mono_ns)
        self._disabled = True
        if self._disabled_reason is None:
            self._disabled_reason = reason
        self._mark_fault(now)

        detail: dict[str, Any] = {
            "reason": reason,
            "frames_60s": self.frames_60s,
            "drops_60s": self.drops_60s,
            "drops_total": self._drops_total,
            "frames_total": self._frames_total,
            "restarts_in_window": self.restarts_in_window,
            "restarts_total": self._restarts_total,
            "terminal": True,
        }
        return self._apply(HealthState.FAILED, "camera_disabled", detail, now)

    def on_sync_state(self, state_is_fail: bool, now_mono_ns: int) -> HealthTransition | None:
        """Record whether this camera is currently in a sync FAIL condition.

        Level-triggered, not edge-triggered: the sync tracker calls this every
        evaluation, and only the rising edge produces a transition. While the
        condition holds it keeps resetting the recovery clock, so a camera
        cannot walk back to OK during an ongoing sync failure. When the
        condition clears, the recovery clock starts from the moment it cleared.

        Sync failure is WARN rather than DEGRADED because the frames are intact
        and individually timestamped; it is the *cross-camera* alignment that is
        untrustworthy, which the manifest already records as a tainted range.

        Args:
            state_is_fail: True while the camera's spread exceeds
                ``sync.fail_spread_us``.
            now_mono_ns: CLOCK_MONOTONIC timestamp of the evaluation.

        Returns:
            The transition to WARN on the rising edge, else None.
        """
        now = self._advance(now_mono_ns)
        previous = self._sync_fail
        self._sync_fail = bool(state_is_fail)

        if self._sync_fail:
            self._mark_fault(now)
            if previous:
                return None
            detail: dict[str, Any] = {"sync_fail": True, "since_mono_ns": now}
            return self._escalate(HealthState.WARN, "sync_fail", detail, now)

        if previous:
            # Sync just came back. Recovery is timed from here, not from the
            # start of the failure, so a camera must be clean *after* the fault.
            # The clock restarts but no fault is recorded at this instant --
            # nothing broke when the spread came back inside tolerance.
            self._restart_recovery_clock(now)
        return None

    def tick(self, now_mono_ns: int) -> HealthTransition | None:
        """Advance time and apply recovery or the unrecovered-error timeout.

        Called by the engine's periodic loop. Returns at most one transition per
        call: recovery is staged, and each stage resets the clock, so a DEGRADED
        camera reaches WARN after ``recover_degraded_s`` and OK only after a
        further ``recover_ok_s``. Making a single tick jump two levels would let
        a two-minute outage be forgotten in one loop iteration.

        Args:
            now_mono_ns: CLOCK_MONOTONIC timestamp of this tick.

        Returns:
            The transition this tick produced, or None.
        """
        now = self._advance(now_mono_ns)
        _prune(self._frames, now, DROP_WINDOW_NS)
        _prune(self._drops, now, DROP_WINDOW_NS)
        _prune(self._stalls, now, DROP_WINDOW_NS)
        _prune(self._errors, now, DROP_WINDOW_NS)
        _prune(self._restarts, now, self._restart_window_ns)

        if self._state is HealthState.FAILED:
            return None

        if self._error_unrecovered and self._error_since_ns is not None:
            outstanding = now - self._error_since_ns
            if outstanding >= self._restart_timeout_ns:
                detail: dict[str, Any] = {
                    "outstanding_ms": outstanding / 1_000_000.0,
                    "restart_timeout_ms": self._watchdog.restart_timeout_ms,
                    "errors_total": self._errors_total,
                    "restarts_total": self._restarts_total,
                }
                return self._apply(HealthState.FAILED, "pipeline_error_unrecovered", detail, now)

        # Re-test the trailing drop rate. A loss reported while the window was
        # too sparse to judge (a burst in the first seconds of a stream) is
        # judged here as soon as the window fills, whether or not another loss
        # ever arrives to trigger the evaluation from on_drops().
        rate_transition = self._evaluate_drop_rate(now, drops_reported=None, trigger="tick")
        if rate_transition is not None:
            return rate_transition

        if self._state is HealthState.OK:
            return None
        if self._sync_fail or self._error_unrecovered:
            # A condition is still asserted; time alone does not clear it.
            return None

        elapsed = now - self._recovery_anchor_ns
        detail = {
            "clean_for_s": elapsed / 1e9,
            "recover_ok_s": self._recover_ok_ns / 1e9,
            "recover_degraded_s": self._recover_degraded_ns / 1e9,
            "drops_60s": _window_total(self._drops),
            "frames_60s": _window_total(self._frames),
            "stalls_60s": _window_total(self._stalls),
            "errors_60s": _window_total(self._errors),
        }
        if self._state is HealthState.DEGRADED and elapsed >= self._recover_degraded_ns:
            self._recovery_anchor_ns = now
            # The camera has been clean for two minutes; any stall the watchdog
            # never acted on is history and must not label a later restart as
            # "stall_restart".
            self._stall_pending = False
            return self._apply(HealthState.WARN, "recovered_to_warn", detail, now)
        if self._state is HealthState.WARN and elapsed >= self._recover_ok_ns:
            self._recovery_anchor_ns = now
            self._stall_pending = False
            return self._apply(HealthState.OK, "recovered_to_ok", detail, now)
        return None

    # ----------------------------------------------------------- properties

    @property
    def camera_id(self) -> str:
        """Logical camera this machine tracks."""
        return self._camera_id

    @property
    def state(self) -> HealthState:
        """Current health state."""
        return self._state

    @property
    def frames_60s(self) -> int:
        """Frames received in the trailing 60 s, pruned to the newest input."""
        _prune(self._frames, self._latest_mono_ns, DROP_WINDOW_NS)
        return _window_total(self._frames)

    @property
    def drops_60s(self) -> int:
        """Frames lost in the trailing 60 s, pruned to the newest input."""
        _prune(self._drops, self._latest_mono_ns, DROP_WINDOW_NS)
        return _window_total(self._drops)

    @property
    def stalls_60s(self) -> int:
        """Stalls detected in the trailing 60 s."""
        _prune(self._stalls, self._latest_mono_ns, DROP_WINDOW_NS)
        return _window_total(self._stalls)

    @property
    def errors_60s(self) -> int:
        """Pipeline errors in the trailing 60 s."""
        _prune(self._errors, self._latest_mono_ns, DROP_WINDOW_NS)
        return _window_total(self._errors)

    @property
    def drop_rate_60s(self) -> float | None:
        """Fraction of expected frames lost in the trailing 60 s.

        Returns:
            ``drops / (frames + drops)``, or None when the window holds no
            frames and no drops at all. None means "not measured yet" and is
            reported as such; a zero would claim a perfect camera before a
            single frame has arrived.
        """
        _prune(self._frames, self._latest_mono_ns, DROP_WINDOW_NS)
        _prune(self._drops, self._latest_mono_ns, DROP_WINDOW_NS)
        drops = _window_total(self._drops)
        expected = _window_total(self._frames) + drops
        if expected <= 0:
            return None
        return drops / expected

    @property
    def restarts_in_window(self) -> int:
        """Restarts inside ``watchdog.restart_window_s``.

        The engine compares this against ``watchdog.max_restarts_in_window`` to
        decide whether to disable the camera. That decision stays in the engine
        -- this module never disables a camera on its own, so that the disable
        and the health verdict cannot disagree.
        """
        _prune(self._restarts, self._latest_mono_ns, self._restart_window_ns)
        return _window_total(self._restarts)

    @property
    def restart_budget_exhausted(self) -> bool:
        """Whether the camera has used up its restart allowance in the window.

        True once ``restarts_in_window`` has *reached*
        ``watchdog.max_restarts_in_window``, which is the exact point at which
        :class:`blucap.engine.watchdog.StallWatchdog` stops restarting and
        disables the camera instead (it compares
        ``len(self._restarts) >= self._max_restarts``). Requiring the count to
        strictly exceed the maximum would make this property disagree with the
        component that acts on it: with the default ``max_restarts_in_window=1``
        the watchdog disables after one restart, so a second restart never
        happens and the property could never become True; with
        ``max_restarts_in_window=0`` -- a legal config meaning "never restart,
        disable on the first stall" -- it would report budget remaining when
        there is none.
        """
        return self.restarts_in_window >= self._watchdog.max_restarts_in_window

    @property
    def is_disabled(self) -> bool:
        """Whether the engine has disabled this camera."""
        return self._disabled

    @property
    def disabled_reason(self) -> str | None:
        """Why the camera was disabled, or None if it was not."""
        return self._disabled_reason

    @property
    def sync_fail(self) -> bool:
        """Whether a sync FAIL condition is currently asserted."""
        return self._sync_fail

    @property
    def error_unrecovered(self) -> bool:
        """Whether a pipeline error is still outstanding."""
        return self._error_unrecovered

    @property
    def last_frame_mono_ns(self) -> int | None:
        """CLOCK_MONOTONIC of the last frame, or None if none has arrived."""
        return self._last_frame_mono_ns

    @property
    def last_fault_mono_ns(self) -> int | None:
        """CLOCK_MONOTONIC of the last fault, or None if the camera is clean."""
        return self._last_fault_mono_ns

    @property
    def frames_total(self) -> int:
        """Frames received since construction, for ``CameraTotals``."""
        return self._frames_total

    @property
    def drops_total(self) -> int:
        """Frames lost since construction, for ``CameraTotals``."""
        return self._drops_total

    @property
    def stalls_total(self) -> int:
        """Stalls detected since construction."""
        return self._stalls_total

    @property
    def errors_total(self) -> int:
        """Pipeline errors since construction."""
        return self._errors_total

    @property
    def restarts_total(self) -> int:
        """Restarts performed since construction, for ``CameraTotals``."""
        return self._restarts_total

    @property
    def history(self) -> tuple[HealthTransition, ...]:
        """Recent transitions, oldest first, bounded by :data:`HISTORY_LIMIT`."""
        return tuple(self._history)

    def snapshot(self) -> dict[str, Any]:
        """JSON-safe view of this camera for the status API and the manifest.

        Returns:
            A mapping of the current state and every measurement backing it.
            Unavailable measurements are ``None``, never a placeholder zero.
        """
        last = self._history[-1] if self._history else None
        return {
            "state": str(self._state),
            "frames_60s": self.frames_60s,
            "drops_60s": self.drops_60s,
            "drop_rate_60s": self.drop_rate_60s,
            "stalls_60s": self.stalls_60s,
            "errors_60s": self.errors_60s,
            "restarts_in_window": self.restarts_in_window,
            "restart_budget_exhausted": self.restart_budget_exhausted,
            "frames_total": self._frames_total,
            "drops_total": self._drops_total,
            "stalls_total": self._stalls_total,
            "errors_total": self._errors_total,
            "restarts_total": self._restarts_total,
            "is_disabled": self._disabled,
            "disabled_reason": self._disabled_reason,
            "sync_fail": self._sync_fail,
            "error_unrecovered": self._error_unrecovered,
            "last_frame_mono_ns": self._last_frame_mono_ns,
            "last_fault_mono_ns": self._last_fault_mono_ns,
            "last_cause": last.cause if last is not None else None,
            "drop_warn_rate": self._drop_warn_rate,
            "drop_degraded_rate": self._drop_degraded_rate,
            "window_s": DROP_WINDOW_S,
        }

    # -------------------------------------------------------------- private

    def _advance(self, now_mono_ns: int) -> int:
        """Clamp and record the caller's timestamp, returning the effective now.

        CLOCK_MONOTONIC never goes backwards, but a timestamp captured on the
        GStreamer streaming thread can reach this state machine *after* a newer
        one taken on the asyncio loop. Rewinding the window on such a stale
        value would evict live entries and understate the drop rate, so time
        here only ever moves forward.

        Args:
            now_mono_ns: Caller-supplied monotonic timestamp.

        Returns:
            The effective timestamp: ``max(now_mono_ns, newest seen so far)``.
        """
        value = int(now_mono_ns)
        if value < self._latest_mono_ns:
            value = self._latest_mono_ns
        self._latest_mono_ns = value
        return value

    def _mark_fault(self, now: int) -> None:
        """Record a fault instant and restart the recovery clock."""
        self._last_fault_mono_ns = now
        self._restart_recovery_clock(now)

    def _restart_recovery_clock(self, now: int) -> None:
        """Require another full clean interval from ``now``, without a fault.

        Separate from :meth:`_mark_fault` because a *condition clearing* -- sync
        spread coming back inside tolerance -- has to restart the clock without
        claiming that a fault happened at that instant. ``last_fault_mono_ns``
        is reported to the operator and written into post-mortems; stamping it
        with the moment a fault *ended* would misdate the incident.
        """
        self._recovery_anchor_ns = now

    def _evaluate_drop_rate(
        self, now: int, *, drops_reported: int | None, trigger: str
    ) -> HealthTransition | None:
        """Escalate on the trailing drop rate when there is enough evidence.

        Called from :meth:`on_drops` (a loss was just reported) and from
        :meth:`tick` (time passed, the window may have become populated enough
        to judge drops that were previously below :data:`MIN_RATE_SAMPLE_FRAMES`).
        Both callers prune the windows first.

        No fault is marked here: the drops in the window were already marked
        when they were reported, so an escalation on the ``tick`` path must not
        push the recovery deadline further out.

        Args:
            now: Effective monotonic timestamp, already advanced.
            drops_reported: Frames lost in the report that triggered this
                evaluation, or None when time alone triggered it. Recorded
                verbatim so an event never implies a loss that did not occur.
            trigger: ``on_drops`` or ``tick``, recorded for post-mortems.

        Returns:
            The escalation, or None when the rate is below both thresholds or
            the window holds too little evidence to judge one.
        """
        drops = _window_total(self._drops)
        frames = _window_total(self._frames)
        expected = frames + drops
        if expected <= 0:
            return None
        rate = drops / expected
        detail: dict[str, Any] = {
            "drops": drops_reported,
            "drops_60s": drops,
            "frames_60s": frames,
            "expected_frames_60s": expected,
            "drop_rate_60s": rate,
            "drop_warn_rate": self._drop_warn_rate,
            "drop_degraded_rate": self._drop_degraded_rate,
            "window_s": DROP_WINDOW_S,
            "min_rate_sample_frames": MIN_RATE_SAMPLE_FRAMES,
            "drops_total": self._drops_total,
            "evaluated_on": trigger,
        }
        if expected < MIN_RATE_SAMPLE_FRAMES:
            # Too little evidence for a rate. The drops stay in the window and
            # every tick re-tests them, so the verdict is delayed, not lost.
            return None
        if rate > self._drop_degraded_rate:
            return self._escalate(HealthState.DEGRADED, "drop_rate_critical", detail, now)
        if rate > self._drop_warn_rate:
            return self._escalate(HealthState.WARN, "drop_rate_exceeded", detail, now)
        return None

    def _escalate(
        self, target: HealthState, cause: str, detail: Mapping[str, Any], now: int
    ) -> HealthTransition | None:
        """Move to ``target`` only if it is worse than the current state.

        Escalation-only so that a fault can never accidentally *improve* a
        camera: a stall reported while the camera is DEGRADED must not pull it
        back to WARN.
        """
        if target.rank <= self._state.rank:
            return None
        return self._apply(target, cause, detail, now)

    def _apply(
        self, new_state: HealthState, cause: str, detail: Mapping[str, Any], now: int
    ) -> HealthTransition | None:
        """Commit a state change and record it in the history.

        Returns:
            The transition, or None when the state does not actually change or
            the camera is already FAILED. The FAILED guard is what makes the
            terminal state terminal, and it lives in one place so no input path
            can bypass it.
        """
        if self._state is HealthState.FAILED:
            return None
        if new_state is self._state:
            return None
        transition = HealthTransition(
            camera_id=self._camera_id,
            old=self._state,
            new=new_state,
            cause=cause,
            detail=dict(detail),
            ts_mono_ns=now,
        )
        self._state = new_state
        self._history.append(transition)
        return transition


#: Restart outcome tokens known to mean "did not recover". An unknown token is
#: treated the same *safety-wise* -- the camera fails -- but is reported under
#: the ``restart_outcome_unknown`` cause so that a caller-side vocabulary
#: mistake cannot masquerade as a genuinely dead camera in the log.
_RESTART_OUTCOMES_FAILED: Final[frozenset[str]] = frozenset(
    {"failed", "failure", "timeout", "timed_out", "error", "gave_up", "abandoned", "disabled"}
)


def _as_count(value: object) -> int:
    """Coerce a caller-supplied event count to an integer.

    The engine derives drop counts from v4l2 sequence arithmetic on the capture
    path. A malformed one -- None because a field was missing, a string because
    it came back through a JSON hop -- is a bug worth fixing upstream, but it
    must never propagate an exception into a running recording. An
    uninterpretable count yields 0, which the caller treats as "nothing to
    record"; it is never guessed at, because inventing a drop would corrupt the
    rate that decides the session verdict.

    Args:
        value: The count as supplied by the caller.

    Returns:
        The integer count, or 0 when the value cannot be interpreted as one.
    """
    if isinstance(value, bool):
        return 0
    if isinstance(value, int):
        return value
    try:
        return int(value)  # type: ignore[call-overload]
    except (TypeError, ValueError):
        return 0


def _coerce_state(value: object) -> tuple[HealthState, str | None]:
    """Normalise a state reported into the engine fold.

    ``EngineHealth`` is read by the status API and by :meth:`EngineHealth.poll`
    in the engine's periodic loop. Neither may raise, so an unusable value is
    folded rather than propagated: it counts as :attr:`HealthState.FAILED`,
    because a component that cannot say whether a camera is healthy has not said
    that it is. The offending text is returned so the caller can record it
    verbatim instead of losing the fact.

    Args:
        value: A :class:`HealthState`, or a string carrying one of its values
            (``CameraTotals.final_health`` round-trips through JSON as a string).

    Returns:
        ``(state, invalid_text)`` where ``invalid_text`` is None for a value
        that was understood.
    """
    if isinstance(value, HealthState):
        return value, None
    try:
        return HealthState(value), None  # type: ignore[call-overload]
    except (ValueError, KeyError, TypeError):
        return HealthState.FAILED, repr(value)


def _append(window: deque[tuple[int, int]], now: int, count: int) -> None:
    """Append ``count`` events at ``now``, merging into an identical timestamp.

    Merging keeps the deque short when several facts share one timestamp (six
    cameras reporting from the same trigger slot) without changing any total.
    """
    if window and window[-1][0] == now:
        window[-1] = (now, window[-1][1] + count)
        return
    window.append((now, count))


def _prune(window: deque[tuple[int, int]], now: int, span_ns: int) -> None:
    """Drop entries older than ``span_ns`` before ``now``.

    An entry exactly ``span_ns`` old is dropped: the window is the half-open
    interval ``(now - span_ns, now]``, which makes "60 s of history" mean the
    same thing on every read and keeps the boundary tests exact.
    """
    cutoff = now - span_ns
    while window and window[0][0] <= cutoff:
        window.popleft()


def _window_total(window: deque[tuple[int, int]]) -> int:
    """Sum the counts currently inside a window."""
    return sum(count for _, count in window)


class EngineHealth:
    """Folds every camera state and system condition into one engine state.

    The operator's status line shows one word. That word is computed here as
    the worst of every camera and every non-camera condition, so a healthy
    engine cannot be reported while a camera is dead, and a disk about to fill
    cannot hide behind six healthy cameras.

    System conditions are keyed strings -- ``disk``, ``thermal``, ``clock``,
    ``throttle`` -- set by the components that measure them and cleared when
    they resolve. They are kept separate from cameras because they are not
    attributable to a camera and because they *can* be cleared: unlike a
    disabled camera, a disk that was freed really is healthy again, and no gap
    was written into any camera's video by the disk having been low.

    Like :class:`CameraHealth` this is pure: it reads no clock and emits no
    event. :meth:`poll` is the only method that reports a change, and it does so
    exactly once per change.
    """

    __slots__ = ("_cameras", "_camera_detail", "_system", "_system_detail", "_reported", "_history")

    def __init__(self) -> None:
        """Create an engine fold with no cameras and no system conditions.

        The initial reported state is OK, so the first :meth:`poll` after
        something goes wrong produces a transition out of OK rather than a
        spurious "OK -> OK".
        """
        self._cameras: dict[str, HealthState] = {}
        self._camera_detail: dict[str, dict[str, Any]] = {}
        self._system: dict[str, HealthState] = {}
        self._system_detail: dict[str, dict[str, Any]] = {}
        self._reported = HealthState.OK
        self._history: deque[HealthTransition] = deque(maxlen=HISTORY_LIMIT)

    # --------------------------------------------------------------- inputs

    def set_camera(
        self, camera_id: str, state: HealthState, detail: Mapping[str, Any] | None = None
    ) -> None:
        """Record a camera's current state in the fold.

        Args:
            camera_id: Logical camera identifier.
            state: That camera's state, from :attr:`CameraHealth.state`.
            detail: Optional measurements to surface in :meth:`tree`. Omitting
                it leaves any previously recorded detail in place, so the engine
                may push a cheap state-only update on every transition and a
                full snapshot on the slower status path.
        """
        resolved, invalid = _coerce_state(state)
        self._cameras[camera_id] = resolved
        if detail is not None:
            self._camera_detail[camera_id] = dict(detail)
        if invalid is not None:
            self._camera_detail.setdefault(camera_id, {})["invalid_state_reported"] = invalid
        else:
            # The marker describes the *current* reading, not the camera's
            # history: leaving it behind after a good update would keep
            # reporting a fault the caller has already stopped making.
            self._camera_detail.get(camera_id, {}).pop("invalid_state_reported", None)

    def update_camera(self, camera: CameraHealth) -> None:
        """Record a camera's state and its full snapshot in one call.

        This is the normal path: it keeps :meth:`tree` populated with the real
        drop counts instead of a bare state word, without the engine having to
        assemble the payload itself.

        Args:
            camera: The camera state machine to read.
        """
        self.set_camera(camera.camera_id, camera.state, camera.snapshot())

    def set_system(
        self, key: str, state: HealthState, detail: Mapping[str, Any] | None = None
    ) -> None:
        """Record a non-camera condition.

        Args:
            key: Condition name. The engine uses ``disk``, ``thermal``,
                ``clock`` and ``throttle``; the set is open so a future probe
                can register without changing this module.
            state: Severity of the condition.
            detail: Measurements backing it -- free gigabytes, zone temperature,
                clock trust -- surfaced verbatim under ``system[key]["detail"]``.
                Unlike :meth:`set_camera` this replaces the stored detail, so a
                condition never carries stale numbers from a previous reading.
        """
        resolved, invalid = _coerce_state(state)
        self._system[key] = resolved
        self._system_detail[key] = dict(detail) if detail is not None else {}
        if invalid is not None:
            self._system_detail[key]["invalid_state_reported"] = invalid

    def clear_system(self, key: str) -> None:
        """Remove a system condition that has resolved.

        Silently ignores an unknown key: a component that clears a condition it
        never set is harmless, and raising would put an exception in the
        engine's recovery path.

        Args:
            key: Condition name to clear.
        """
        self._system.pop(key, None)
        self._system_detail.pop(key, None)

    def remove_camera(self, camera_id: str) -> None:
        """Drop a camera from the fold entirely.

        Used when a session ends. A camera that merely failed is *not* removed
        -- its FAILED state must keep the engine FAILED for the rest of the
        session.

        Args:
            camera_id: Logical camera identifier.
        """
        self._cameras.pop(camera_id, None)
        self._camera_detail.pop(camera_id, None)

    # ---------------------------------------------------------------- state

    @property
    def state(self) -> HealthState:
        """Worst state across every camera and every system condition."""
        return HealthState.worst([*self._cameras.values(), *self._system.values()])

    @property
    def cameras(self) -> dict[str, HealthState]:
        """Copy of the per-camera states in the fold."""
        return dict(self._cameras)

    @property
    def system(self) -> dict[str, HealthState]:
        """Copy of the system condition states in the fold."""
        return dict(self._system)

    @property
    def history(self) -> tuple[HealthTransition, ...]:
        """Engine-level transitions, oldest first, bounded by :data:`HISTORY_LIMIT`."""
        return tuple(self._history)

    def poll(self, now_mono_ns: int) -> HealthTransition | None:
        """Report an engine-level transition when the fold has changed.

        Args:
            now_mono_ns: CLOCK_MONOTONIC timestamp to stamp on the transition.

        Returns:
            A transition with ``camera_id=None`` when the folded state differs
            from the last one reported, else None. The detail names the
            dominant source so an operator reading ``engine.state`` in the log
            learns *which* camera or condition drove the engine to DEGRADED
            without cross-referencing six other events.
        """
        now = int(now_mono_ns)
        current = self.state
        if current is self._reported:
            return None

        previous = self._reported
        self._reported = current
        kind, source = self._dominant(current)
        if current is HealthState.OK:
            cause = "all_clear"
        elif kind == "camera":
            cause = "worst_camera"
        elif kind == "system":
            cause = "worst_system"
        else:
            cause = "engine_state_changed"

        detail: dict[str, Any] = {
            "worst_kind": kind,
            "worst_source": source,
            "cameras": {cam: str(state) for cam, state in sorted(self._cameras.items())},
            "system": {key: str(state) for key, state in sorted(self._system.items())},
        }
        transition = HealthTransition(
            camera_id=None,
            old=previous,
            new=current,
            cause=cause,
            detail=detail,
            ts_mono_ns=now,
        )
        self._history.append(transition)
        return transition

    def tree(self) -> dict[str, Any]:
        """Health tree returned by the ``status()`` control API.

        Returns:
            ``{"state": ..., "cameras": {id: {"state": ..., "drops_60s": ...}},
            "system": {key: {"state": ..., "detail": {...}}}}``. Camera entries
            are flattened because a GUI renders one row per camera from them;
            system entries keep their measurements under ``detail`` because
            their shapes differ per condition and a client must not have to
            guess which top-level keys belong to which probe.
        """
        cameras: dict[str, Any] = {}
        for camera_id, state in sorted(self._cameras.items()):
            entry: dict[str, Any] = dict(self._camera_detail.get(camera_id, {}))
            entry["state"] = str(state)
            cameras[camera_id] = entry

        system: dict[str, Any] = {}
        for key, state in sorted(self._system.items()):
            system[key] = {"state": str(state), "detail": dict(self._system_detail.get(key, {}))}

        return {"state": str(self.state), "cameras": cameras, "system": system}

    def _dominant(self, current: HealthState) -> tuple[str | None, str | None]:
        """Identify the entry that drives the fold.

        Args:
            current: The folded state.

        Returns:
            ``(kind, source)`` where kind is ``"camera"`` or ``"system"``, or
            ``(None, None)`` when the engine is OK or nothing is registered.
            Cameras win ties and names are compared in sorted order, so the
            answer is deterministic for a given fold.
        """
        if current is HealthState.OK:
            return None, None
        for camera_id, state in sorted(self._cameras.items()):
            if state is current:
                return "camera", camera_id
        for key, state in sorted(self._system.items()):
            if state is current:
                return "system", key
        return None, None
