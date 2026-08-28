"""Edge-case mining: finding the instants in a drive worth looking at.

A 33-second window holds a thousand instants and almost all of them are
unremarkable. This ranks them, so the interesting ones can be jumped to rather
than scrubbed for.

The scoring uses signals this dataset genuinely carries, and each is scored
against the *dataset's own distribution* rather than an absolute threshold. A
hard brake on a congested city street and a hard brake on a highway have
different absolute decelerations; a robust z-score against the window's own
median and MAD flags both. Absolute thresholds would need retuning for every
session, and would quietly stop firing when they were wrong.

Signals fall into three groups:

* **Inertial** -- braking and acceleration from the accelerometer, swerve from
  the yaw rate, road shock from vertical variance. 100 Hz, so these are the
  sharpest signals available.
* **Positional** -- speed change, heading change, and degradation of the fix
  itself. 5 Hz.
* **Synchronisation** -- instants where the six-camera spread is in the tail of
  its own distribution. These are not events in the world; they are frames where
  the multi-camera geometry is least trustworthy, which is worth knowing before
  anyone annotates them.

Vision signals are added only when perception has been run, and are optional
throughout: mining must work on a machine where no model will load.
"""

from __future__ import annotations

import statistics
from dataclasses import dataclass, field
from typing import Final, Iterable, Sequence

from blucap.studio.data.dataset import Dataset, GnssRecord, ImuRecord

__all__ = [
    "Signal",
    "MinedEvent",
    "MinerConfig",
    "mine",
    "SIGNAL_COLOURS",
]

#: Colour per signal category, used on the timeline and in the outliner.
SIGNAL_COLOURS: Final[dict[str, str]] = {
    "brake": "#f4564a",
    "accelerate": "#e8913c",
    "swerve": "#e8c33c",
    "shock": "#a97bd0",
    "speed_drop": "#c4453c",
    "heading_change": "#4ec9c9",
    "fix_degraded": "#d9a23c",
    "sync_outlier": "#6f8ad1",
    "crowding": "#5cb85c",
    "vru_near": "#f4564a",
    "drivable_collapse": "#e0603a",
    "markings_lost": "#9d9d9d",
}


@dataclass(frozen=True, slots=True)
class Signal:
    """One scored observation at one instant.

    Attributes:
        name: Signal category, a key of :data:`SIGNAL_COLOURS`.
        score: Robust z-score. Higher is more unusual.
        value: The raw measurement, for display.
        unit: Unit of ``value``.
    """

    name: str
    score: float
    value: float
    unit: str

    def describe(self) -> str:
        """Human-readable summary."""
        return f"{self.name} {self.value:.2f} {self.unit} (z={self.score:.1f})"


@dataclass(frozen=True, slots=True)
class MinedEvent:
    """An instant worth looking at.

    Attributes:
        group_index: Index into the dataset's sync groups.
        session_t_s: Time from the window start.
        score: Strength of the strongest contributing signal.
        signals: Every signal that fired here, strongest first.
    """

    group_index: int
    session_t_s: float
    score: float
    signals: tuple[Signal, ...]

    @property
    def category(self) -> str:
        """The dominant signal's name."""
        return self.signals[0].name if self.signals else "unknown"

    @property
    def colour(self) -> str:
        """Timeline colour for the dominant signal."""
        return SIGNAL_COLOURS.get(self.category, "#e6e6e6")

    def summary(self) -> str:
        """One-line description for the outliner."""
        names = ", ".join(signal.name for signal in self.signals[:3])
        return f"{self.session_t_s:6.2f}s  {names}  (z={self.score:.1f})"


@dataclass(slots=True)
class MinerConfig:
    """Tuning for :func:`mine`.

    Attributes:
        z_threshold: Minimum robust z-score for a signal to fire. 3.5 is the
            conventional MAD-based outlier cutoff.
        min_separation_s: Events closer than this are merged, so one brake does
            not produce forty adjacent hits.
        max_events: Cap on returned events.
        use_vision: Include vision signals when perception results are supplied.
    """

    z_threshold: float = 3.5
    min_separation_s: float = 0.40
    max_events: int = 120
    use_vision: bool = True


#: Ceiling on a reported z-score.
#:
#: Robust z is unbounded, and on a very tightly clustered series the MAD is
#: nearly zero, so an ordinary value scores in the hundreds. Six-camera spread
#: does exactly this: almost every instant sits within a few hundred microseconds
#: of the median, so a single wider frame scored z=474 and buried every inertial
#: signal beneath it. Capping keeps cross-signal ranking meaningful; ordering
#: within a signal is preserved below the cap, which is where it matters.
_Z_CEILING: Final[float] = 25.0


def _robust_z(values: Sequence[float]) -> list[float]:
    """One-sided z-scores against the median and MAD.

    **One-sided on purpose.** Every signal here is "high is unusual": hard
    braking, a large yaw rate, a wide camera spread, a degraded fix. A two-sided
    score would flag the *tightest*-synchronised frames in the window as
    anomalies, which is precisely backwards.

    The median absolute deviation is used rather than the standard deviation
    because the outliers being searched for would inflate a standard deviation
    and hide themselves. The 1.4826 factor makes MAD a consistent estimator of
    sigma for normally distributed data.

    Args:
        values: The series to score.

    Returns:
        One score per value, zero for anything at or below the median, capped at
        :data:`_Z_CEILING`. All zeros when the series has no spread, which is the
        correct answer for a constant signal -- nothing in it is unusual.
    """
    if len(values) < 3:
        return [0.0] * len(values)
    median = statistics.median(values)
    deviations = [abs(value - median) for value in values]
    mad = statistics.median(deviations)
    if mad < 1e-12:
        # Degenerate: fall back to the mean absolute deviation, and give up if
        # that is flat too rather than dividing by zero.
        mad = statistics.fmean(deviations)
        if mad < 1e-12:
            return [0.0] * len(values)
    scale = 1.4826 * mad
    return [min(_Z_CEILING, max(0.0, value - median) / scale) for value in values]


def _resample_to_groups(
    dataset: Dataset,
    times: Sequence[float],
    values: Sequence[float],
) -> list[float]:
    """Map a sensor series onto the group timeline by nearest sample.

    Nearest-sample rather than interpolation: at 5 Hz a GNSS epoch can be 100 ms
    from a frame, and interpolating would invent a reading the receiver never
    produced.
    """
    import bisect

    if not times:
        return [0.0] * len(dataset.groups)
    result: list[float] = []
    for group in dataset.groups:
        t = group.session_t_s
        position = bisect.bisect_left(times, t)
        candidates = [i for i in (position - 1, position, position + 1) if 0 <= i < len(times)]
        best = min(candidates, key=lambda i: abs(times[i] - t))
        result.append(values[best])
    return result


def _imu_signals(dataset: Dataset) -> dict[str, tuple[list[float], str]]:
    """Derive inertial series on the group timeline."""
    samples: list[ImuRecord] = [r for r in dataset.imu if r.accel is not None]
    if len(samples) < 8:
        return {}

    times = [r.session_t_ns / 1e9 for r in samples]
    # Longitudinal acceleration: the accelerometer's x axis carries braking and
    # throttle. Sign is kept so braking and accelerating separate cleanly.
    longitudinal = [r.accel[0] for r in samples if r.accel is not None]
    vertical = [r.accel[2] for r in samples if r.accel is not None]
    yaw_rate = [
        abs(r.gyro[2]) if r.gyro is not None else 0.0
        for r in samples
    ]

    # Road shock: rolling deviation of vertical acceleration about gravity.
    window = 10
    shock: list[float] = []
    for index in range(len(vertical)):
        low = max(0, index - window // 2)
        high = min(len(vertical), index + window // 2 + 1)
        chunk = vertical[low:high]
        shock.append(statistics.pstdev(chunk) if len(chunk) > 1 else 0.0)

    return {
        "brake": (_resample_to_groups(dataset, times, [-v for v in longitudinal]), "m/s²"),
        "accelerate": (_resample_to_groups(dataset, times, longitudinal), "m/s²"),
        "swerve": (_resample_to_groups(dataset, times, yaw_rate), "rad/s"),
        "shock": (_resample_to_groups(dataset, times, shock), "m/s²"),
    }


def _gnss_signals(dataset: Dataset) -> dict[str, tuple[list[float], str]]:
    """Derive positional series on the group timeline."""
    records: list[GnssRecord] = list(dataset.gnss)
    if len(records) < 4:
        return {}

    times = [r.session_t_ns / 1e9 for r in records]
    speeds = [r.speed_kmh if r.speed_kmh is not None else 0.0 for r in records]

    speed_drop = [0.0]
    for previous, current, t0, t1 in zip(speeds, speeds[1:], times, times[1:]):
        dt = max(1e-3, t1 - t0)
        speed_drop.append(max(0.0, (previous - current) / dt))

    heading_change = [0.0]
    for previous, current, t0, t1 in zip(records, records[1:], times, times[1:]):
        if previous.heading_deg is None or current.heading_deg is None:
            heading_change.append(0.0)
            continue
        delta = abs(current.heading_deg - previous.heading_deg)
        # Heading wraps at 360; the short way round is the real turn.
        delta = min(delta, 360.0 - delta)
        heading_change.append(delta / max(1e-3, t1 - t0))

    # Fix degradation: PDOP rising or satellites dropping. Both are "the
    # geometry got worse", which is when position should be trusted least.
    degraded: list[float] = []
    for record in records:
        pdop = record.pdop if record.pdop is not None else 0.0
        satellites = record.num_sv if record.num_sv is not None else 0
        penalty = pdop + max(0.0, (12 - satellites) * 0.5)
        if not record.fix_ok:
            penalty += 10.0
        degraded.append(penalty)

    return {
        "speed_drop": (_resample_to_groups(dataset, times, speed_drop), "km/h/s"),
        "heading_change": (_resample_to_groups(dataset, times, heading_change), "°/s"),
        "fix_degraded": (_resample_to_groups(dataset, times, degraded), "penalty"),
    }


#: One frame period at 30 fps, in microseconds.
_FRAME_PERIOD_US: Final[float] = 33333.0


def _sync_signals(dataset: Dataset) -> dict[str, tuple[list[float], str]]:
    """Six-camera spread, which flags frames whose geometry is least reliable."""
    if not dataset.groups:
        return {}
    return {"sync_outlier": ([group.spread_us for group in dataset.groups], "µs")}


def _physical_sync_scores(values: Sequence[float], threshold: float) -> list[float]:
    """Score camera spread against a frame period, not against its own spread.

    Robust z is wrong for this series. Because the cameras free-run, almost every
    instant sits within a few hundred microseconds of the same ~22 ms spread, so
    the MAD is nearly zero and an utterly ordinary frame scores in the hundreds.
    Statistically correct; practically useless, and it drowned every inertial
    signal.

    What actually matters here is physical: one frame period. Below it, the
    nearest-neighbour match is the best available and the geometry is as good as
    this rig gets. Above it, at least one camera is closer to the *neighbouring*
    reference frame, and the six views are no longer one instant in any useful
    sense.

    Scaling so that exactly one frame period equals the firing threshold gives
    the signal a meaning that survives being read months later: it fired because
    the spread exceeded a frame, not because it was unusual for this window.

    Args:
        values: Spread per instant, in microseconds.
        threshold: The miner's firing threshold.

    Returns:
        One score per value.
    """
    return [value / _FRAME_PERIOD_US * threshold for value in values]


def _vision_signals(
    dataset: Dataset,
    vision: dict[int, dict[str, float]] | None,
) -> dict[str, tuple[list[float], str]]:
    """Series derived from perception output, when it has been run.

    Args:
        dataset: The dataset.
        vision: ``group_index -> {metric: value}``, as produced by a perception
            sweep. Groups without an entry contribute the series median, so a
            partial sweep does not manufacture outliers at the un-analysed
            frames.
    """
    if not vision:
        return {}

    series: dict[str, tuple[list[float], str]] = {}
    metrics = {
        "crowding": ("detections", "objects"),
        "vru_near": ("vru_area", "px²"),
        "drivable_collapse": ("drivable_deficit", "fraction"),
        "markings_lost": ("marking_deficit", "px"),
    }
    for name, (key, unit) in metrics.items():
        present = [values[key] for values in vision.values() if key in values]
        if len(present) < 4:
            continue
        fallback = statistics.median(present)
        column = [
            vision.get(index, {}).get(key, fallback) for index in range(len(dataset.groups))
        ]
        series[name] = (column, unit)
    return series


def mine(
    dataset: Dataset,
    *,
    config: MinerConfig | None = None,
    vision: dict[int, dict[str, float]] | None = None,
) -> list[MinedEvent]:
    """Rank the instants of a dataset by how unusual they are.

    Args:
        dataset: The loaded dataset.
        config: Tuning. Defaults to :class:`MinerConfig`.
        vision: Optional per-group perception metrics.

    Returns:
        Events sorted by score, strongest first, thinned so that no two are
        closer than ``config.min_separation_s``.
    """
    config = config or MinerConfig()
    if not dataset.groups:
        return []

    series: dict[str, tuple[list[float], str]] = {}
    series.update(_imu_signals(dataset))
    series.update(_gnss_signals(dataset))
    series.update(_sync_signals(dataset))
    if config.use_vision:
        series.update(_vision_signals(dataset, vision))

    # Score every series once, then collect what fired at each instant.
    per_group: dict[int, list[Signal]] = {}
    for name, (values, unit) in series.items():
        if len(values) != len(dataset.groups):
            continue
        scores = (
            _physical_sync_scores(values, config.z_threshold)
            if name == "sync_outlier"
            else _robust_z(values)
        )
        for index, score in enumerate(scores):
            if score < config.z_threshold:
                continue
            per_group.setdefault(index, []).append(
                Signal(name=name, score=score, value=values[index], unit=unit)
            )

    events: list[MinedEvent] = []
    for index, signals in per_group.items():
        signals.sort(key=lambda signal: signal.score, reverse=True)
        events.append(
            MinedEvent(
                group_index=index,
                session_t_s=dataset.groups[index].session_t_s,
                score=signals[0].score,
                signals=tuple(signals),
            )
        )

    # Thin per category, not globally. Thinning globally lets one prolific
    # signal crowd out every other: six-camera spread fires on far more instants
    # than hard braking does, so a global pass returned 36 sync outliers and
    # three speed drops, which is a worse answer than a balanced set even though
    # every entry in it was individually valid.
    events.sort(key=lambda event: event.score, reverse=True)
    per_category: dict[str, list[MinedEvent]] = {}
    for event in events:
        bucket = per_category.setdefault(event.category, [])
        if all(
            abs(event.session_t_s - other.session_t_s) >= config.min_separation_s
            for other in bucket
        ):
            bucket.append(event)

    # Round-robin across categories so the cap is shared rather than taken by
    # whichever signal happens to score highest.
    kept: list[MinedEvent] = []
    order = sorted(per_category, key=lambda name: -per_category[name][0].score)
    depth = 0
    while len(kept) < config.max_events:
        added = False
        for name in order:
            bucket = per_category[name]
            if depth < len(bucket):
                kept.append(bucket[depth])
                added = True
                if len(kept) >= config.max_events:
                    break
        if not added:
            break
        depth += 1

    kept.sort(key=lambda event: event.session_t_s)
    return kept
