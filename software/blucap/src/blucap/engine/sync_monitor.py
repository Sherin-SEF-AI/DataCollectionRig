"""Trigger-slot grouping and inter-camera spread mathematics.

The six GMSL2 cameras on this rig are **hardware triggered together** by the
deserializer FPGA at 30 fps. Every sensor should therefore expose inside the
same trigger instant, and the only meaningful measure of "are the cameras in
sync" is the max-minus-min of the per-camera ``CLOCK_MONOTONIC`` arrival stamps
belonging to one trigger. That number is called the *spread*.

``CLOCK_MONOTONIC`` is authoritative here and ``CLOCK_REALTIME`` is never used:
an NTP step of a few milliseconds would otherwise manufacture a synchronisation
failure out of thin air. See :mod:`blucap.clocks`.

Purity
------
This module is deliberately **pure and fully deterministic**. It reads no clock,
emits no events, opens no files and starts no threads. The engine feeds it
timestamps via :meth:`SyncMonitor.add_frame`, calls :meth:`SyncMonitor.evaluate`
once per second with a monotonic timestamp it sampled itself, and is solely
responsible for turning the returned :class:`SyncTick` into events, into
``sync_health.jsonl`` lines and into manifest tainted ranges. That separation is
what makes the spread maths -- the actual product -- exhaustively testable, and
it is what the acceptance tests depend on.

Slot grouping
-------------
A frame observed at ``mono_ns`` nominally belongs to the raw slot
``mono_ns // slot_ns``. Raw bucketing alone is not sufficient, for two reasons
that both occur on a *perfectly* synchronised rig:

1. **Boundary straddle.** The trigger instant is not phase-locked to the slot
   grid, so sooner or later a trigger lands a few microseconds before a slot
   boundary and its six frames are split across two adjacent raw slots. Reported
   naively that is two under-populated slots instead of one healthy one.

2. **Grid aliasing.** The true trigger period (33333.33 us at 30 fps) is not an
   exact multiple of the slot width (33333 us), so the trigger phase creeps
   forward and periodically crosses a boundary. While it is crossing, one raw
   slot holds the *tail* of trigger N and the *head* of trigger N+1 -- six
   cameras, two different exposures, roughly one slot width apart. Reported
   naively that is a 33 ms spread on a rig that is in perfect sync: a false
   ``sync.spread_fail`` and a spurious tainted range, once per alignment cycle.

The grouping therefore runs three steps, in this order:

* **Bucket** every eligible frame by ``mono_ns // slot_ns``.
* **Split** each bucket wherever two consecutive timestamps are further apart
  than :attr:`SyncMonitor.split_gap_ns`. Such a gap cannot occur inside one
  trigger without the spread already being catastrophic, so it provably
  separates two exposures. This kills case 2.
* **Merge** two adjacent fragments back into one logical slot when they sit in
  consecutive raw slots, *each* holds a strict subset of the active cameras,
  merging actually adds cameras, the two are within one split gap of each other
  and their combined span is under one slot width. This kills case 1.

The split threshold is ``max(slot_ns // 2, slot_ns - fail_spread_ns)``: it is as
large as possible -- so that every spread the monitor is contractually required
to classify (anything up to ``fail_spread_us``, and a good margin beyond) is
measured faithfully rather than being explained away as "two triggers" -- while
still being comfortably below one slot width.

Measurable range, stated honestly
---------------------------------
Beyond that threshold the analysis aliases, and the limit is a property of
trigger-slot analysis rather than of this implementation: a camera whose frames
arrive ``d`` after the trigger is, from arrival timestamps alone, indistinguish-
able from a camera whose frames arrive ``period - d`` *before the next* trigger.
The monitor therefore reports the smaller, aliased offset. Measured against the
shipped defaults (33333 us slot, 33333.33 us period, 10000 us fail threshold):

* 0 .. ~23333 us of per-camera lag  -- reported at its true magnitude, FAIL above
  ``fail_spread_us`` as designed;
* ~23333 .. ~31333 us -- reported as the aliased complement
  ``period - lag``, which still lands above ``warn_spread_us``, so the fault is
  visible but its magnitude is understated;
* above ~31333 us (i.e. within ``warn_spread_us`` of a whole frame period) --
  aliases below the warn threshold and reads as OK. A camera lagging by a whole
  frame period is a *frame offset*, not a spread, and this module cannot see it.

That last band is a real blind spot and is documented rather than papered over.
It is not left uncovered end to end: a camera running a whole frame behind while
still receiving the shared trigger shows up as a frame-count and sequence
mismatch in :mod:`blucap.engine.camera`, and a camera that has genuinely stopped
following the trigger shows up in the period/ppm path below.

Within one logical slot a camera that contributed two or more frames keeps the
one closest to the slot median, so a duplicated buffer cannot inflate the
spread.

Slots holding fewer than ``min_cameras_for_spread`` cameras have an
**undefined** spread, not a zero one. They are counted in
:attr:`SyncTick.slots_evaluated` and again in
:attr:`SyncTick.slots_unmeasurable`, never silently dropped: "we could not
measure" and "we measured zero" must not look the same downstream.
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Final

from blucap.config import SyncConfig
from blucap.version import SYNC_HEALTH_SCHEMA_VERSION

__all__ = [
    "SyncState",
    "SlotResult",
    "TriggerAnomaly",
    "SyncTick",
    "SyncMonitor",
    "ALL_CAMERAS_KEY",
]

_NS_PER_US: Final[int] = 1_000
_NS_PER_S: Final[int] = 1_000_000_000

#: Frame history retained per camera, in seconds. Only ~1.1 s is needed for one
#: evaluation window, but a generous buffer means a late :meth:`SyncMonitor.evaluate`
#: (the asyncio loop was busy) loses no slots instead of silently skipping them.
_HISTORY_SECONDS: Final[float] = 8.0

#: Raw slots left un-finalised at the head of the timeline. A slot may only be
#: reported once its right-hand neighbour is also complete, because the merge
#: step is allowed to pull frames from that neighbour into it.
_SETTLE_SLOTS: Final[int] = 2

#: Cameras tracked at most. A malformed caller must not be able to grow the
#: monitor without bound; six is the rig, sixty-four is absurdly generous.
_MAX_TRACKED_CAMERAS: Final[int] = 64

#: Inter-frame deltas required before a median period is reported at all. Below
#: this the median is not a measurement, and no number is better than a wrong one.
_MIN_PERIOD_SAMPLES: Final[int] = 3

#: Key used internally for the "every camera is drifting together" streak. Camera
#: ids are constrained to ``[A-Za-z0-9_-]+`` by :class:`~blucap.config.CameraConfig`,
#: so this sentinel can never collide with a real one.
ALL_CAMERAS_KEY: Final[str] = "*"


class SyncState(StrEnum):
    """Synchronisation verdict for one evaluation tick.

    ``FAIL`` is sticky: it is held until the spread has stayed below
    ``warn_spread_us`` for ``recover_seconds`` consecutive evaluations, because
    the engine opens a manifest tainted range on the way in and closes it on the
    way out, and a range that flickered open and shut every second would be
    useless to the annotation team.
    """

    OK = "ok"
    WARN = "warn"
    FAIL = "fail"


def _median_int(values: Sequence[int]) -> int:
    """Integer median, computed without floating point.

    Args:
        values: A non-empty sequence of nanosecond timestamps.

    Returns:
        The middle value for an odd count, the floor of the mean of the two
        middle values for an even count. Integer arithmetic keeps the result
        exactly reproducible, which matters because the median is the reference
        point for every reported per-camera offset.

    Raises:
        ValueError: If ``values`` is empty.
    """
    if not values:
        raise ValueError("median of an empty sequence is undefined")
    ordered = sorted(values)
    middle = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[middle]
    return (ordered[middle - 1] + ordered[middle]) // 2


def _median_float(values: Sequence[float]) -> float:
    """Median of a non-empty sequence of floats.

    Args:
        values: A non-empty sequence.

    Returns:
        The middle value, or the mean of the two middle values.

    Raises:
        ValueError: If ``values`` is empty.
    """
    if not values:
        raise ValueError("median of an empty sequence is undefined")
    ordered = sorted(values)
    middle = len(ordered) // 2
    if len(ordered) % 2:
        return float(ordered[middle])
    return (ordered[middle - 1] + ordered[middle]) / 2.0


def _percentile_nearest_rank(values: Sequence[float], quantile: float) -> float:
    """Nearest-rank percentile of a non-empty sequence.

    Nearest-rank is used rather than an interpolating definition so that the
    reported p99 is always a spread that was actually observed. An interpolated
    value is a number no camera ever produced, and operators chase those.

    Args:
        values: A non-empty sequence of observations.
        quantile: Fraction in ``[0, 1]``.

    Returns:
        The observation at the nearest rank.

    Raises:
        ValueError: If ``values`` is empty.
    """
    if not values:
        raise ValueError("percentile of an empty sequence is undefined")
    ordered = sorted(values)
    rank = math.ceil(quantile * len(ordered))
    index = min(max(rank - 1, 0), len(ordered) - 1)
    return float(ordered[index])


def _round_us(value: float) -> float:
    """Round a microsecond value for serialisation.

    Sub-nanosecond precision in a microsecond figure is noise from binary
    floating point, and it makes ``sync_health.jsonl`` unreadable. Rounding is
    applied only on the way out; the in-memory values keep full precision. The
    ``+ 0.0`` normalises ``-0.0`` to ``0.0`` so two runs of identical input
    produce byte-identical JSON.
    """
    return round(value, 3) + 0.0


def _round_opt_us(value: float | None) -> float | None:
    """:func:`_round_us` that passes ``None`` -- an unavailable measurement -- through."""
    return None if value is None else _round_us(value)


@dataclass(frozen=True, slots=True)
class SlotResult:
    """One logical trigger slot after grouping, deduplication and measurement.

    Frozen because instances are handed to the engine, embedded in event details
    and written to ``sync_health.jsonl``; nothing downstream may mutate a
    measurement after the fact.

    Attributes:
        slot_index: Raw slot index (``mono_ns // slot_ns``) of the earliest
            frame in the slot. For a slot that was merged across a boundary this
            is the *earlier* of the two raw indices, so the identifier of a
            trigger never depends on where the grid happened to fall.
        slot_mono_ns: Canonical slot start on the monotonic timeline,
            ``slot_index * slot_ns``.
        per_camera_ts: Camera id to the CLOCK_MONOTONIC arrival stamp of the
            frame attributed to this trigger, in camera-id order.
        spread_us: ``(max - min) / 1000`` of :attr:`per_camera_ts`. This is the
            quantity compared against ``warn_spread_us`` and ``fail_spread_us``.
        median_mono_ns: Median arrival stamp, used as the slot reference point.
        per_camera_offset_us: Signed offset of each camera from
            :attr:`median_mono_ns`, positive meaning late. This is what names the
            offending camera when the spread goes bad.
        camera_count: Number of distinct cameras that contributed.
    """

    slot_index: int
    slot_mono_ns: int
    per_camera_ts: dict[str, int]
    spread_us: float
    median_mono_ns: int
    per_camera_offset_us: dict[str, float]
    camera_count: int

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe form embedded in events and in ``sync_health.jsonl``."""
        return {
            "slot_index": self.slot_index,
            "slot_mono_ns": self.slot_mono_ns,
            "per_camera_ts": dict(self.per_camera_ts),
            "spread_us": _round_us(self.spread_us),
            "median_mono_ns": self.median_mono_ns,
            "per_camera_offset_us": {
                camera_id: _round_us(offset) for camera_id, offset in self.per_camera_offset_us.items()
            },
            "camera_count": self.camera_count,
        }


@dataclass(frozen=True, slots=True)
class TriggerAnomaly:
    """A sustained deviation of the observed frame period from the trigger period.

    Spread answers "are the cameras aligned with each other". This answers "is
    the trigger itself still the trigger", which is a different and quieter
    failure: a deserializer whose PLL has drifted, or a camera that has silently
    fallen back to free-running, both keep producing perfectly aligned-looking
    frames while the effective frame rate is wrong.

    Attributes:
        camera_id: The drifting camera, or ``None`` when every reporting camera
            is drifting by the same amount -- which points at the shared trigger
            source (the deserializer FPGA), not at any one sensor.
        expected_period_us: ``SyncConfig.trigger_period_us``.
        observed_period_us: Median inter-frame period actually measured.
        deviation_ppm: ``(observed - expected) / expected * 1e6``. Signed:
            positive means slow (period too long).
        sustained_s: Monotonic seconds elapsed since the first evaluation that
            observed the breach. A lower bound on the true duration -- the drift
            began at some unobservable instant before that evaluation -- because
            a measured lower bound is honest and an extrapolation would not be.
    """

    camera_id: str | None
    expected_period_us: float
    observed_period_us: float
    deviation_ppm: float
    sustained_s: float

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe form; also supplies the ``sync.trigger_anomaly`` details."""
        return {
            "camera_id": self.camera_id,
            "expected_period_us": _round_us(self.expected_period_us),
            "observed_period_us": _round_us(self.observed_period_us),
            "deviation_ppm": round(self.deviation_ppm, 3) + 0.0,
            "sustained_s": round(self.sustained_s, 3) + 0.0,
        }


@dataclass(frozen=True, slots=True)
class SyncTick:
    """The complete synchronisation picture for one evaluation second.

    One of these is produced per :meth:`SyncMonitor.evaluate` call. The engine
    writes :meth:`to_dict` to ``sync_health.jsonl`` and derives its events from
    :attr:`state_changed` and :attr:`trigger_anomaly` -- both of which are edge
    triggered precisely so that exactly one event is emitted per real change.

    Attributes:
        ts_mono_ns: The ``now_mono_ns`` the engine passed to
            :meth:`SyncMonitor.evaluate`. Echoed, never sampled here.
        slots_evaluated: Logical trigger slots finalised in this tick, including
            those whose spread could not be measured.
        slots_unmeasurable: Of those, how many held fewer than
            ``min_cameras_for_spread`` cameras. ``slots_evaluated`` minus this is
            the number of slots that contributed to the spread statistics.
        max_spread_us: Worst spread of the tick, or ``None`` when nothing was
            measurable. ``None`` never means zero.
        mean_spread_us: Arithmetic mean over measurable slots, or ``None``.
        p99_spread_us: Nearest-rank 99th percentile over measurable slots, or
            ``None``.
        worst_slot: The slot behind :attr:`max_spread_us`, carrying the
            per-camera timestamps that name the offender. ``None`` when nothing
            was measurable.
        per_camera_median_offset_us: Per camera, the median of its signed
            per-slot offsets across this tick. A camera absent from the mapping
            contributed to no measurable slot.
        per_camera_period_us: Per camera, the median inter-frame period observed
            over the recent period window. A camera with too few clean
            consecutive frames is absent rather than guessed at.
        per_camera_period_ppm: The same, expressed as a signed deviation from
            ``trigger_period_us`` in parts per million.
        state: Verdict after applying the threshold state machine.
        state_changed: True exactly on a transition, so the engine emits exactly
            one ``sync.spread_*`` event per state change.
        recovered_after_s: Seconds spent degraded, set only on the transition
            back into :attr:`SyncState.OK`.
        trigger_anomaly: Set on the tick that first confirms a sustained period
            deviation, and only that tick, so one episode yields one event.
        cameras_reporting: Active cameras that delivered at least one frame in
            this evaluation window, in camera-id order.
        slots_unmeasurable: Of :attr:`slots_evaluated`, how many held fewer than
            ``min_cameras_for_spread`` cameras.
        history_gap_ns: Monotonic nanoseconds of timeline that could **not** be
            evaluated because those frames had already aged out of the bounded
            per-camera history before this evaluation ran. Non-zero means the
            engine's 1 Hz tick was blocked long enough to lose slots outright.
            Those slots are gone; recording how much was lost is the difference
            between a gap and a silently clean-looking session.
        internal_errors: Cumulative count of evaluations that hit an unexpected
            fault and returned a held-state tick. Carried on every tick so that
            a monitor which is failing every second is visible in
            ``sync_health.jsonl`` instead of being indistinguishable from an idle
            rig reporting zero slots.
        frames_rejected: Cumulative count of :meth:`SyncMonitor.add_frame` calls
            that could not be interpreted. Same reasoning: a silently ignored
            frame is a silently wrong spread, so the count travels with the data.
    """

    ts_mono_ns: int
    slots_evaluated: int
    max_spread_us: float | None
    mean_spread_us: float | None
    p99_spread_us: float | None
    worst_slot: SlotResult | None
    per_camera_median_offset_us: dict[str, float]
    per_camera_period_us: dict[str, float]
    per_camera_period_ppm: dict[str, float]
    state: SyncState
    state_changed: bool
    recovered_after_s: float | None
    trigger_anomaly: TriggerAnomaly | None
    cameras_reporting: list[str]
    #: Trailing fields with defaults so the documented constructor signature is
    #: unaffected. See the attribute docs above for why each must exist at all;
    #: every one of them exists to record a fact that would otherwise be lost.
    slots_unmeasurable: int = 0
    history_gap_ns: int = 0
    internal_errors: int = 0
    frames_rejected: int = 0

    def to_dict(self) -> dict[str, Any]:
        """Serialise to the ``sync_health.jsonl`` line shape.

        Carries :data:`~blucap.version.SYNC_HEALTH_SCHEMA_VERSION` so downstream
        tooling detects a format change instead of misreading a field.
        """
        return {
            "schema_version": SYNC_HEALTH_SCHEMA_VERSION,
            "ts_mono_ns": self.ts_mono_ns,
            "slots_evaluated": self.slots_evaluated,
            "slots_unmeasurable": self.slots_unmeasurable,
            "max_spread_us": _round_opt_us(self.max_spread_us),
            "mean_spread_us": _round_opt_us(self.mean_spread_us),
            "p99_spread_us": _round_opt_us(self.p99_spread_us),
            "worst_slot": None if self.worst_slot is None else self.worst_slot.to_dict(),
            "per_camera_median_offset_us": {
                camera_id: _round_us(value)
                for camera_id, value in self.per_camera_median_offset_us.items()
            },
            "per_camera_period_us": {
                camera_id: _round_us(value) for camera_id, value in self.per_camera_period_us.items()
            },
            "per_camera_period_ppm": {
                camera_id: round(value, 3) + 0.0 for camera_id, value in self.per_camera_period_ppm.items()
            },
            "state": str(self.state),
            "state_changed": self.state_changed,
            "recovered_after_s": None
            if self.recovered_after_s is None
            else round(self.recovered_after_s, 3) + 0.0,
            "trigger_anomaly": None if self.trigger_anomaly is None else self.trigger_anomaly.to_dict(),
            "cameras_reporting": list(self.cameras_reporting),
            "history_gap_ns": self.history_gap_ns,
            "internal_errors": self.internal_errors,
            "frames_rejected": self.frames_rejected,
        }


@dataclass(slots=True)
class _Fragment:
    """A run of frames believed to belong to one trigger instant.

    Internal to the grouping algorithm. Frames are appended in ascending
    timestamp order, so :attr:`first_ns` and :attr:`last_ns` are simply the ends
    of :attr:`frames`; they are kept explicitly because the merge predicate reads
    them repeatedly.

    Attributes:
        slot_index: Raw slot index this fragment started in.
        first_ns: Earliest arrival stamp in the fragment.
        last_ns: Latest arrival stamp in the fragment.
        frames: ``(mono_ns, camera_id)`` pairs in ascending order.
        cameras: Distinct camera ids present.
    """

    slot_index: int
    first_ns: int
    last_ns: int
    frames: list[tuple[int, str]] = field(default_factory=list)
    cameras: set[str] = field(default_factory=set)

    def add(self, mono_ns: int, camera_id: str) -> None:
        """Append one frame, which must not predate the current last frame."""
        self.frames.append((mono_ns, camera_id))
        self.cameras.add(camera_id)
        self.last_ns = mono_ns

    def merged_with(self, other: _Fragment) -> _Fragment:
        """Return the union of this fragment and a later one as a single slot."""
        combined = _Fragment(
            slot_index=min(self.slot_index, other.slot_index),
            first_ns=min(self.first_ns, other.first_ns),
            last_ns=max(self.last_ns, other.last_ns),
            frames=[*self.frames, *other.frames],
            cameras=self.cameras | other.cameras,
        )
        combined.frames.sort()
        return combined


class SyncMonitor:
    """Bounded, pure, deterministic inter-camera synchronisation monitor.

    Owned by the asyncio loop. :meth:`add_frame` is on the hot path -- six
    cameras at 30 fps is ~180 calls per second -- and is O(1) with no allocation
    beyond one tuple; per-camera history is a bounded ``deque`` so a session that
    runs for eight hours uses exactly as much memory as one that runs for eight
    seconds. :meth:`evaluate` is called once per second.

    Nothing here reads a clock, emits an event or performs I/O: every timestamp
    is supplied by the caller. Two monitors fed the same sequence therefore
    produce byte-identical :class:`SyncTick` output, which is what makes the
    spread mathematics testable at all.
    """

    def __init__(self, *, config: SyncConfig, camera_ids: Sequence[str]) -> None:
        """Create a monitor for one session.

        Args:
            config: Validated synchronisation thresholds. Read once; the monitor
                holds a reference but never mutates it.
            camera_ids: Cameras expected to participate. This is the initial
                active set; change it mid-session with
                :meth:`set_active_cameras`.
        """
        self._config = config

        self._slot_ns: int = int(config.slot_us) * _NS_PER_US
        self._warn_us: float = float(config.warn_spread_us)
        self._fail_us: float = float(config.fail_spread_us)
        self._expected_period_us: float = float(config.trigger_period_us)
        self._expected_period_ns: int = int(config.trigger_period_us) * _NS_PER_US

        # See the module docstring: as large as possible while staying safely
        # under one slot width, so every spread we must classify is measured and
        # only a provably-two-triggers gap is split.
        fail_ns = int(config.fail_spread_us) * _NS_PER_US
        self._split_gap_ns: int = max(self._slot_ns // 2, self._slot_ns - fail_ns)
        self._split_gap_ns = max(1, min(self._split_gap_ns, self._slot_ns - 1))

        # A median period needs several periods of context; one second is the
        # natural window because that is the evaluation cadence, but a slow rate
        # gets at least five periods so the median stays meaningful.
        self._period_window_ns: int = max(_NS_PER_S, 5 * self._expected_period_ns)

        # History is bounded by frame *count*, not by duration, so that memory is
        # fixed no matter how fast the rig actually runs. How many seconds that
        # buys is therefore not a constant, which is why the retained window is
        # measured from the frames themselves in :meth:`_resolve_cursor` rather
        # than assumed.
        frames_per_second = _NS_PER_S / max(1, self._expected_period_ns)
        self._history_len: int = int(_HISTORY_SECONDS * frames_per_second) + 16

        self._frames: dict[str, deque[tuple[int, int]]] = {}
        self._active: set[str] = set()
        self.set_active_cameras(camera_ids)

        self._cursor_mono_ns: int | None = None
        self._state: SyncState = SyncState.OK
        self._recover_streak: int = 0
        self._degraded_since_mono_ns: int | None = None

        self._ppm_streak: dict[str, int] = {}
        self._ppm_streak_start_ns: dict[str, int] = {}
        self._ppm_reported: set[str] = set()

        self._dropped_frames: int = 0
        self._internal_errors: int = 0

    # ------------------------------------------------------------- properties

    @property
    def config(self) -> SyncConfig:
        """The thresholds this monitor was built with."""
        return self._config

    @property
    def slot_ns(self) -> int:
        """Trigger slot width in nanoseconds."""
        return self._slot_ns

    @property
    def split_gap_ns(self) -> int:
        """Gap above which two consecutive frames are provably different triggers."""
        return self._split_gap_ns

    @property
    def state(self) -> SyncState:
        """Current synchronisation state, between evaluations."""
        return self._state

    @property
    def active_cameras(self) -> list[str]:
        """Cameras currently counting towards spread, in camera-id order."""
        return sorted(self._active)

    @property
    def dropped_frames(self) -> int:
        """Frames rejected by :meth:`add_frame` as unusable.

        Non-zero means a caller handed the monitor something that was not a
        usable ``(camera_id, mono_ns)`` pair, or that more than
        :data:`_MAX_TRACKED_CAMERAS` distinct cameras appeared. Surfaced rather
        than swallowed, because a silently ignored frame is a silently wrong
        spread.
        """
        return self._dropped_frames

    @property
    def internal_errors(self) -> int:
        """Evaluations that hit an unexpected error and returned a held-state tick."""
        return self._internal_errors

    # ------------------------------------------------------------- ingestion

    def add_frame(self, camera_id: str, mono_ns: int, frame_idx: int) -> None:
        """Record one frame arrival. O(1), never raises.

        Called from the asyncio loop for every buffer seen on every camera's
        ``v4l2src`` source pad -- roughly 180 times a second on this rig -- so it
        does nothing but append to a bounded deque. All grouping and statistics
        happen in :meth:`evaluate`.

        A frame for a camera outside the active set is still stored, so that a
        camera re-enabled mid-session immediately has history, but it does not
        count towards spread until :meth:`set_active_cameras` names it again.

        Args:
            camera_id: Logical camera identifier.
            mono_ns: ``CLOCK_MONOTONIC`` arrival stamp from the pad probe.
                Authoritative; ``CLOCK_REALTIME`` must never be passed here.
            frame_idx: Per-camera frame counter that **gaps when a frame is
                lost** -- on this rig, the v4l2 sequence taken from
                ``GstBuffer.offset``. It is used only to reject inter-frame
                deltas that span a dropped frame, which are two periods long and
                would otherwise read as the trigger having halved its rate.

                A caller that supplies a dense counter (one that increments per
                *delivered* frame and so never gaps) does not break anything, but
                it silently disables that filter: the median period is robust to
                a minority of doubled deltas, so the reported figure stays right
                until loss becomes the majority. A caller that supplies a
                constant disables the period measurement entirely, because no two
                consecutive indices ever differ by one.
        """
        try:
            stamp = int(mono_ns)
            index = int(frame_idx)
            buffer = self._frames.get(camera_id)
            if buffer is None:
                if not isinstance(camera_id, str) or len(self._frames) >= _MAX_TRACKED_CAMERAS:
                    self._dropped_frames += 1
                    return
                buffer = deque(maxlen=self._history_len)
                self._frames[camera_id] = buffer
            buffer.append((stamp, index))
        except (TypeError, ValueError, OverflowError):
            # The observability path must never take down a recording; a frame
            # we cannot interpret is counted and discarded.
            self._dropped_frames += 1

    def set_active_cameras(self, camera_ids: Sequence[str]) -> None:
        """Replace the set of cameras that count towards spread.

        A camera disabled by the watchdog mid-session must stop dragging the
        spread immediately -- it is no longer producing frames, and letting it
        keep a stale slot membership would turn one dead camera into a permanent
        session-wide sync failure. Conversely a re-enabled camera starts counting
        from its next frame.

        Args:
            camera_ids: The new active set. Unknown ids are accepted and get an
                empty history buffer, so the caller does not have to sequence
                this against pipeline start.
        """
        active: set[str] = set()
        for camera_id in camera_ids:
            if not isinstance(camera_id, str) or not camera_id:
                continue
            active.add(camera_id)
            if camera_id not in self._frames and len(self._frames) < _MAX_TRACKED_CAMERAS:
                self._frames[camera_id] = deque(maxlen=self._history_len)
        self._active = active

    def reset(self) -> None:
        """Discard all history and return to a freshly constructed state.

        Used between sessions. The active camera set is preserved, because it
        describes the rig rather than the recording.
        """
        for buffer in self._frames.values():
            buffer.clear()
        self._cursor_mono_ns = None
        self._state = SyncState.OK
        self._recover_streak = 0
        self._degraded_since_mono_ns = None
        self._ppm_streak.clear()
        self._ppm_streak_start_ns.clear()
        self._ppm_reported.clear()
        self._dropped_frames = 0
        self._internal_errors = 0

    # ------------------------------------------------------------ evaluation

    def evaluate(self, now_mono_ns: int) -> SyncTick:
        """Group, measure and classify everything that became final since the last call.

        Args:
            now_mono_ns: ``CLOCK_MONOTONIC`` sampled by the caller. The monitor
                never samples a clock itself, so this value alone determines
                which slots are considered complete.

        Returns:
            The :class:`SyncTick` for this second. Never raises: an unexpected
            internal error is counted in :attr:`internal_errors` and yields a
            tick that holds the previous state and reports zero slots, because a
            crash in the observability path must not stop a recording.
        """
        try:
            return self._evaluate(int(now_mono_ns))
        except Exception:  # noqa: BLE001 -- sync maths must never break the engine
            self._internal_errors += 1
            return self._held_state_tick(now_mono_ns)

    def _held_state_tick(self, now_mono_ns: Any) -> SyncTick:
        """Build an empty tick that changes nothing, for the error path.

        It still carries :attr:`SyncTick.internal_errors`, so a monitor that is
        faulting every second shows up in ``sync_health.jsonl`` rather than
        looking exactly like a rig that simply had nothing to report.
        """
        try:
            stamp = int(now_mono_ns)
        except (TypeError, ValueError, OverflowError):
            stamp = 0
        return SyncTick(
            ts_mono_ns=stamp,
            slots_evaluated=0,
            max_spread_us=None,
            mean_spread_us=None,
            p99_spread_us=None,
            worst_slot=None,
            per_camera_median_offset_us={},
            per_camera_period_us={},
            per_camera_period_ppm={},
            state=self._state,
            state_changed=False,
            recovered_after_s=None,
            trigger_anomaly=None,
            cameras_reporting=[],
            slots_unmeasurable=0,
            history_gap_ns=0,
            internal_errors=self._internal_errors,
            frames_rejected=self._dropped_frames,
        )

    def _evaluate(self, now_mono_ns: int) -> SyncTick:
        """Implementation of :meth:`evaluate`; see there for the contract.

        Ordering note: :meth:`_advance_state` is deliberately the **last**
        mutating step, with nothing but dataclass construction after it. If a
        later step were to raise, :meth:`evaluate` would return a held-state tick
        carrying ``state_changed=False`` while ``self._state`` had already moved,
        and the engine would miss the one edge it emits its ``sync.spread_*``
        event on. Keep it last.
        """
        horizon_ns = self._horizon(now_mono_ns)
        cursor_ns, history_gap_ns = self._resolve_cursor(horizon_ns)

        frames = self._eligible_frames(cursor_ns, horizon_ns)
        active_count = len(self._active)
        fragments = self._build_fragments(frames)
        fragments, next_cursor_ns = self._defer_unsettled(fragments, horizon_ns, active_count)
        fragments = self._merge_fragments(fragments, active_count)
        self._cursor_mono_ns = max(cursor_ns, next_cursor_ns)

        measured: list[SlotResult] = []
        unmeasurable = 0
        offsets_by_camera: dict[str, list[float]] = {}
        for fragment in fragments:
            result = self._measure(fragment)
            if result is None:
                unmeasurable += 1
                continue
            measured.append(result)
            for camera_id, offset in result.per_camera_offset_us.items():
                offsets_by_camera.setdefault(camera_id, []).append(offset)

        spreads = [result.spread_us for result in measured]
        max_spread_us = max(spreads) if spreads else None
        mean_spread_us = (sum(spreads) / len(spreads)) if spreads else None
        p99_spread_us = _percentile_nearest_rank(spreads, 0.99) if spreads else None
        worst_slot = self._worst(measured)

        periods_us = self._camera_periods(now_mono_ns)
        period_ppm = {
            camera_id: (value - self._expected_period_us) / self._expected_period_us * 1e6
            for camera_id, value in periods_us.items()
        }
        anomaly = self._advance_trigger_anomaly(now_mono_ns, periods_us, period_ppm)
        median_offsets = {
            camera_id: _median_float(values) for camera_id, values in sorted(offsets_by_camera.items())
        }

        # Last mutating step; see the method docstring.
        state, state_changed, recovered_after_s = self._advance_state(now_mono_ns, max_spread_us)

        return SyncTick(
            ts_mono_ns=now_mono_ns,
            slots_evaluated=len(fragments),
            max_spread_us=max_spread_us,
            mean_spread_us=mean_spread_us,
            p99_spread_us=p99_spread_us,
            worst_slot=worst_slot,
            per_camera_median_offset_us=median_offsets,
            per_camera_period_us=periods_us,
            per_camera_period_ppm=period_ppm,
            state=state,
            state_changed=state_changed,
            recovered_after_s=recovered_after_s,
            trigger_anomaly=anomaly,
            cameras_reporting=sorted({camera_id for _stamp, camera_id in frames}),
            slots_unmeasurable=unmeasurable,
            history_gap_ns=history_gap_ns,
            internal_errors=self._internal_errors,
            frames_rejected=self._dropped_frames,
        )

    # ------------------------------------------------------------- windowing

    def _horizon(self, now_mono_ns: int) -> int:
        """Exclusive upper bound of the finalisable window.

        Frames newer than this are left for a later evaluation: a slot may only
        be reported once its right-hand neighbour is complete too, because the
        boundary-straddle merge is allowed to pull frames out of that neighbour.
        """
        return max(0, now_mono_ns - _SETTLE_SLOTS * self._slot_ns)

    def _resolve_cursor(self, horizon_ns: int) -> tuple[int, int]:
        """Inclusive lower bound of the finalisable window, and what was lost.

        On the very first evaluation the cursor starts at the oldest frame held,
        so nothing recorded before the first tick is thrown away. Thereafter it
        is wherever the previous evaluation stopped, clamped forward to the
        oldest frame still retained: if the asyncio loop was blocked so long that
        frames aged out of the bounded buffers, the monitor cannot report slots
        it no longer has the data for.

        The clamp is measured against the frames actually still held rather than
        against a nominal history duration, because the per-camera buffers are
        bounded by *count*: a burst above the configured frame rate shortens the
        retained window, and assuming a fixed number of seconds would discard
        slots that are still perfectly measurable.

        Args:
            horizon_ns: Exclusive upper bound of the finalisable window, used as
                the starting cursor when no frame has ever been seen.

        Returns:
            The cursor, and the nanoseconds of timeline skipped because the
            frames covering it had already been evicted. The second value is
            reported on the tick rather than being swallowed: slots that were
            never evaluated must not be indistinguishable from slots that were
            evaluated and found healthy.
        """
        if self._cursor_mono_ns is None:
            starts = [buffer[0][0] for buffer in self._frames.values() if buffer]
            return (min(starts) if starts else horizon_ns), 0

        cursor = self._cursor_mono_ns
        retained = [
            self._frames[camera_id][0][0]
            for camera_id in self._active
            if self._frames.get(camera_id)
        ]
        if not retained:
            return cursor, 0
        oldest_retained = min(retained)
        if oldest_retained <= cursor:
            return cursor, 0
        return oldest_retained, oldest_retained - cursor

    def _eligible_frames(self, cursor_ns: int, horizon_ns: int) -> list[tuple[int, str]]:
        """Collect active-camera frames inside ``[cursor_ns, horizon_ns)``.

        Sorted by ``(mono_ns, camera_id)``: the camera id tie-break makes the
        ordering total, so two identical input sequences group identically even
        when two cameras report the very same nanosecond.
        """
        collected: list[tuple[int, str]] = []
        for camera_id in sorted(self._active):
            buffer = self._frames.get(camera_id)
            if not buffer:
                continue
            for stamp, _frame_idx in buffer:
                if cursor_ns <= stamp < horizon_ns:
                    collected.append((stamp, camera_id))
        collected.sort()
        return collected

    # -------------------------------------------------------------- grouping

    def _build_fragments(self, frames: Sequence[tuple[int, str]]) -> list[_Fragment]:
        """Bucket by raw slot, then split each bucket on an inter-trigger gap.

        A new fragment starts when the raw slot index changes -- the plain
        ``mono_ns // slot_ns`` bucketing the design calls for -- or when the gap
        from the previous frame exceeds :attr:`split_gap_ns`, which can only
        happen between two different trigger instants. The split is what stops
        the tail of trigger N and the head of trigger N+1 sharing a bucket during
        a grid alignment cycle and faking a one-slot-wide spread.
        """
        fragments: list[_Fragment] = []
        current: _Fragment | None = None
        for stamp, camera_id in frames:
            slot_index = stamp // self._slot_ns
            if (
                current is None
                or slot_index != current.slot_index
                or stamp - current.last_ns > self._split_gap_ns
            ):
                current = _Fragment(slot_index=slot_index, first_ns=stamp, last_ns=stamp)
                fragments.append(current)
            current.add(stamp, camera_id)
        return fragments

    def _defer_unsettled(
        self, fragments: list[_Fragment], horizon_ns: int, active_count: int
    ) -> tuple[list[_Fragment], int]:
        """Hold back trailing fragments that may still gain frames or a merge partner.

        Two, and only two, fragments can be unsettled:

        * the last one, if it ends within one split gap of the horizon -- a frame
          that has not been handed to :meth:`add_frame` yet could still belong to
          it, so reporting it now risks an under-populated slot;
        * the one before that, but *only* if it is still a plausible
          boundary-straddle partner for the deferred fragment. A fragment that
          already holds every active camera can never merge with anything, so it
          is final regardless of what happens to its right.

        The second clause matters: without it, a rig with a large but steady
        spread has every fragment within a split gap of the next, and a naive
        walk backwards would defer the entire window forever and report nothing
        at all.

        Args:
            fragments: Fragments in ascending time order; mutated in place.
            horizon_ns: The current finalisation horizon.
            active_count: Number of cameras currently counting towards spread.

        Returns:
            The fragments to report now, and the cursor for the next evaluation.
        """
        if not fragments:
            return fragments, horizon_ns
        tail = fragments[-1]
        if horizon_ns - tail.last_ns > self._split_gap_ns:
            return fragments, horizon_ns

        deferred_from = tail.first_ns
        fragments.pop()
        if fragments:
            previous = fragments[-1]
            if (
                active_count > 0
                and len(previous.cameras) < active_count
                and previous.slot_index + 1 == tail.slot_index
                and deferred_from - previous.last_ns <= self._split_gap_ns
                and tail.last_ns - previous.first_ns < self._slot_ns
            ):
                deferred_from = previous.first_ns
                fragments.pop()
        return fragments, deferred_from

    def _merge_fragments(self, fragments: list[_Fragment], active_count: int) -> list[_Fragment]:
        """Re-join fragments split by a slot boundary rather than by a new trigger.

        Greedy and left to right, so a fragment participates in at most one merge
        and the result is independent of evaluation timing.
        """
        merged: list[_Fragment] = []
        index = 0
        while index < len(fragments):
            fragment = fragments[index]
            if index + 1 < len(fragments) and self._should_merge(
                fragment, fragments[index + 1], active_count
            ):
                merged.append(fragment.merged_with(fragments[index + 1]))
                index += 2
                continue
            merged.append(fragment)
            index += 1
        return merged

    def _should_merge(self, left: _Fragment, right: _Fragment, active_count: int) -> bool:
        """Whether two consecutive fragments are one trigger split by a slot boundary.

        Every clause exists to stop a *different* false positive:

        * consecutive raw slots -- a straddle spans exactly one boundary;
        * neither side already holds every active camera -- a complete trigger
          needs no partner, and merging one would swallow the next trigger;
        * the union must be strictly larger than either side -- otherwise the two
          are the same cameras firing twice, i.e. two triggers;
        * the two must be within one split gap -- beyond that they are provably
          different exposures;
        * the combined span must stay under one slot width -- the design's
          explicit condition, and a backstop for all of the above.
        """
        if right.slot_index != left.slot_index + 1:
            return False
        if active_count <= 0:
            return False
        if len(left.cameras) >= active_count or len(right.cameras) >= active_count:
            return False
        if len(left.cameras | right.cameras) <= max(len(left.cameras), len(right.cameras)):
            return False
        if right.first_ns - left.last_ns > self._split_gap_ns:
            return False
        if right.last_ns - left.first_ns >= self._slot_ns:
            return False
        return True

    # ----------------------------------------------------------- measurement

    def _measure(self, fragment: _Fragment) -> SlotResult | None:
        """Reduce a fragment to one frame per camera and measure the spread.

        A camera that contributed more than one frame keeps the frame closest to
        a provisional median taken over every frame in the slot, so a duplicated
        or retimed buffer cannot inflate the reported spread. The final median is
        then recomputed over the surviving one-per-camera set.

        Args:
            fragment: One logical trigger slot.

        Returns:
            The measurement, or ``None`` when fewer than
            ``min_cameras_for_spread`` cameras contributed -- in which case the
            spread is undefined and the caller counts the slot as unmeasurable.
        """
        by_camera: dict[str, list[int]] = {}
        for stamp, camera_id in fragment.frames:
            by_camera.setdefault(camera_id, []).append(stamp)

        if len(by_camera) < self._config.min_cameras_for_spread:
            return None

        provisional = _median_int([stamp for stamp, _camera_id in fragment.frames])
        chosen: dict[str, int] = {
            camera_id: min(stamps, key=lambda stamp: (abs(stamp - provisional), stamp))
            for camera_id, stamps in sorted(by_camera.items())
        }
        stamps = list(chosen.values())
        median = _median_int(stamps)
        return SlotResult(
            slot_index=fragment.slot_index,
            slot_mono_ns=fragment.slot_index * self._slot_ns,
            per_camera_ts=chosen,
            spread_us=(max(stamps) - min(stamps)) / _NS_PER_US,
            median_mono_ns=median,
            per_camera_offset_us={
                camera_id: (stamp - median) / _NS_PER_US for camera_id, stamp in chosen.items()
            },
            camera_count=len(chosen),
        )

    @staticmethod
    def _worst(results: Iterable[SlotResult]) -> SlotResult | None:
        """The slot with the largest spread, earliest slot winning a tie."""
        worst: SlotResult | None = None
        for result in results:
            if worst is None or result.spread_us > worst.spread_us:
                worst = result
        return worst

    # ---------------------------------------------------------- state machine

    def _advance_state(
        self, now_mono_ns: int, max_spread_us: float | None
    ) -> tuple[SyncState, bool, float | None]:
        """Apply the sticky threshold state machine to this tick.

        A tick with nothing measurable holds the previous state and touches
        neither the recovery streak nor the degraded-episode start: absence of a
        measurement is not evidence of recovery, and counting it as one would let
        a rig whose cameras all went silent quietly close its own tainted range.

        Args:
            now_mono_ns: Caller-supplied monotonic timestamp.
            max_spread_us: Worst spread of the tick, or ``None``.

        Returns:
            The new state, whether this is a transition, and the degraded
            duration when the transition is back into :attr:`SyncState.OK`.
        """
        previous = self._state
        if max_spread_us is None:
            return previous, False, None

        if max_spread_us > self._fail_us:
            new_state = SyncState.FAIL
            self._recover_streak = 0
        elif max_spread_us > self._warn_us:
            # FAIL is sticky and "above warn" is not below warn, so the recovery
            # streak restarts rather than merely pausing.
            new_state = SyncState.FAIL if previous is SyncState.FAIL else SyncState.WARN
            self._recover_streak = 0
        elif previous is SyncState.FAIL:
            self._recover_streak += 1
            new_state = (
                SyncState.OK
                if self._recover_streak >= self._config.recover_seconds
                else SyncState.FAIL
            )
        else:
            new_state = SyncState.OK
            self._recover_streak = 0

        recovered_after_s: float | None = None
        if previous is SyncState.OK and new_state is not SyncState.OK:
            self._degraded_since_mono_ns = now_mono_ns
        elif new_state is SyncState.OK and previous is not SyncState.OK:
            self._recover_streak = 0
            if self._degraded_since_mono_ns is not None:
                recovered_after_s = (now_mono_ns - self._degraded_since_mono_ns) / _NS_PER_S
            self._degraded_since_mono_ns = None

        self._state = new_state
        return new_state, new_state is not previous, recovered_after_s

    # -------------------------------------------------------- trigger period

    def _camera_periods(self, now_mono_ns: int) -> dict[str, float]:
        """Median inter-frame period per active camera, in microseconds.

        Only deltas between frames whose engine-assigned indices are exactly
        consecutive are used: a delta that spans a dropped frame is two periods
        long and would be indistinguishable from the deserializer having halved
        its rate. A camera with fewer than :data:`_MIN_PERIOD_SAMPLES` usable
        deltas in the window is omitted entirely rather than reported with a
        guess.

        Args:
            now_mono_ns: Caller-supplied monotonic timestamp; the window is
                ``(now - period_window, now]``.

        Returns:
            Camera id to median period in microseconds, in camera-id order.
        """
        window_start = now_mono_ns - self._period_window_ns
        periods: dict[str, float] = {}
        for camera_id in sorted(self._active):
            buffer = self._frames.get(camera_id)
            if not buffer or len(buffer) < 2:
                continue
            ordered = sorted(buffer, key=lambda entry: (entry[1], entry[0]))
            deltas: list[float] = []
            for (stamp_a, index_a), (stamp_b, index_b) in zip(ordered, ordered[1:]):
                if index_b - index_a != 1:
                    continue
                if stamp_b <= stamp_a:
                    continue
                if not (window_start < stamp_b <= now_mono_ns):
                    continue
                deltas.append((stamp_b - stamp_a) / _NS_PER_US)
            if len(deltas) < _MIN_PERIOD_SAMPLES:
                continue
            periods[camera_id] = _median_float(deltas)
        return periods

    def _advance_trigger_anomaly(
        self,
        now_mono_ns: int,
        periods_us: dict[str, float],
        period_ppm: dict[str, float],
    ) -> TriggerAnomaly | None:
        """Track sustained period deviation and emit at most one anomaly per episode.

        A breach must persist for ``trigger_anomaly_seconds`` consecutive
        evaluations before it is believed, which filters the one-off jitter that
        a busy encoder produces. Once reported, the camera (or the whole rig) is
        disarmed until its deviation comes back inside tolerance, so a
        deserializer that stays 200 ppm out produces one event rather than one
        every second for the rest of the shift.

        When *every* reporting camera is breaching simultaneously the anomaly is
        attributed to no camera at all: the sensors share one trigger, so a
        common-mode deviation is the deserializer's, and naming an arbitrary
        camera would send a technician to the wrong box.

        Args:
            now_mono_ns: Caller-supplied monotonic timestamp.
            periods_us: Output of :meth:`_camera_periods`.
            period_ppm: Signed deviation of each of those from the expected period.

        Returns:
            The anomaly to attach to this tick, or ``None``.
        """
        tolerance = float(self._config.trigger_ppm_tolerance)
        breaching = {camera_id for camera_id, ppm in period_ppm.items() if abs(ppm) > tolerance}

        # A camera that produced no usable period this evaluation was not
        # observed, and an unobserved second is not a sustained breach. Its
        # streak is therefore forgotten rather than frozen: keeping it would let
        # a camera that breached for nine seconds, went silent for an hour and
        # came back breach for one more second fire an anomaly claiming it had
        # been sustained for an hour -- a duration nothing ever measured.
        for stale_key in [
            key
            for key in self._ppm_streak
            if key != ALL_CAMERAS_KEY and key not in period_ppm
        ]:
            self._forget_streak(stale_key)

        for camera_id, ppm in period_ppm.items():
            self._update_streak(camera_id, abs(ppm) > tolerance, now_mono_ns)
        common_mode = len(period_ppm) >= 2 and len(breaching) == len(period_ppm)
        self._update_streak(ALL_CAMERAS_KEY, common_mode, now_mono_ns)

        required = self._config.trigger_anomaly_seconds

        if (
            self._ppm_streak.get(ALL_CAMERAS_KEY, 0) >= required
            and ALL_CAMERAS_KEY not in self._ppm_reported
        ):
            self._ppm_reported.add(ALL_CAMERAS_KEY)
            # Suppress the per-camera duplicates for the same episode; each is
            # re-armed individually as soon as it returns inside tolerance.
            self._ppm_reported.update(period_ppm)
            observed = _median_float(list(periods_us.values()))
            return TriggerAnomaly(
                camera_id=None,
                expected_period_us=self._expected_period_us,
                observed_period_us=observed,
                deviation_ppm=(observed - self._expected_period_us) / self._expected_period_us * 1e6,
                sustained_s=self._sustained_s(ALL_CAMERAS_KEY, now_mono_ns),
            )

        candidates = [
            camera_id
            for camera_id in sorted(period_ppm)
            if self._ppm_streak.get(camera_id, 0) >= required and camera_id not in self._ppm_reported
        ]
        if not candidates:
            return None
        # Worst offender first; ``max`` keeps the first maximum of an already
        # sorted list, so ties resolve by camera id and stay deterministic.
        offender = max(candidates, key=lambda camera_id: abs(period_ppm[camera_id]))
        self._ppm_reported.add(offender)
        return TriggerAnomaly(
            camera_id=offender,
            expected_period_us=self._expected_period_us,
            observed_period_us=periods_us[offender],
            deviation_ppm=period_ppm[offender],
            sustained_s=self._sustained_s(offender, now_mono_ns),
        )

    def _update_streak(self, key: str, breaching: bool, now_mono_ns: int) -> None:
        """Advance or clear one consecutive-breach streak.

        Clearing also re-arms the key, which is the whole re-arming rule: an
        episode ends when, and only when, the deviation returns inside tolerance
        or stops being measurable at all.
        """
        if breaching:
            if self._ppm_streak.get(key, 0) == 0:
                self._ppm_streak_start_ns[key] = now_mono_ns
            self._ppm_streak[key] = self._ppm_streak.get(key, 0) + 1
            return
        self._forget_streak(key)

    def _forget_streak(self, key: str) -> None:
        """Drop every trace of one streak, re-arming the key for a fresh episode.

        Removing the entry outright rather than zeroing it keeps the three
        tracking structures the same size as the set of cameras currently being
        measured, so a long session cannot accumulate state for cameras that came
        and went.
        """
        self._ppm_streak.pop(key, None)
        self._ppm_streak_start_ns.pop(key, None)
        self._ppm_reported.discard(key)

    def _sustained_s(self, key: str, now_mono_ns: int) -> float:
        """Monotonic seconds since the first evaluation that saw this breach."""
        started = self._ppm_streak_start_ns.get(key)
        if started is None:
            return 0.0
        return max(0.0, (now_mono_ns - started) / _NS_PER_S)
