"""Tests for the edge-case miner.

These lock in three scoring decisions that were each made after the first
implementation produced a visibly wrong ranking on the real dataset:

* scoring is **one-sided**, so the best-synchronised frames are not reported as
  anomalies,
* camera spread is scored against **one frame period**, not against its own
  distribution, because that distribution is so tight an ordinary frame scored
  z=474 and buried every other signal,
* thinning is **per category**, because a global pass let the most prolific
  signal crowd out the rest.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from blucap.studio.data.dataset import Dataset, DatasetGroup, GnssRecord, ImuRecord
from blucap.studio.miner import MinerConfig, _robust_z, mine

FRAME_PERIOD_US = 33333.0


def _group(index: int, spread_us: float = 20000.0) -> DatasetGroup:
    t_ns = int(index * (1e9 / 30))
    return DatasetGroup(
        index=index,
        reference_camera="front_wide",
        reference_frame_idx=index,
        mono_ns=t_ns,
        session_t_ns=t_ns,
        frames={},
        offsets_us={},
        spread_us=spread_us,
        usable=spread_us <= FRAME_PERIOD_US,
    )


def _dataset(
    groups: list[DatasetGroup],
    imu: list[ImuRecord] | None = None,
    gnss: list[GnssRecord] | None = None,
) -> Dataset:
    return Dataset(
        root=Path("/nonexistent"),
        provenance={"reference_camera": "front_wide"},
        cameras=["front_wide"],
        groups=groups,
        frames_by_camera={"front_wide": []},
        imu=imu or [],
        gnss=gnss or [],
    )


def _imu(count: int, spike_at: int | None = None) -> list[ImuRecord]:
    records = []
    for index in range(count):
        t_ns = int(index * 1e7)  # 100 Hz
        longitudinal = -6.0 if index == spike_at else 0.05
        records.append(
            ImuRecord(
                mono_ns=t_ns,
                session_t_ns=t_ns,
                accel=(longitudinal, 0.02, 9.81),
                gyro=(0.001, 0.001, 0.002),
                temp_c=None,
            )
        )
    return records


class TestRobustZ:
    def test_scoring_is_one_sided(self) -> None:
        """Only values above the median are unusual.

        A two-sided score would flag the tightest-synchronised frames in a
        window as anomalies, which is exactly backwards.
        """
        values = [10.0] * 40 + [1.0, 40.0]
        scores = _robust_z(values)

        assert scores[-2] == 0.0, "a low outlier must not score"
        assert scores[-1] > 3.5, "a high outlier must score"

    def test_constant_series_scores_zero(self) -> None:
        """Nothing in a flat signal is unusual, and nothing divides by zero."""
        assert _robust_z([5.0] * 20) == [0.0] * 20

    def test_scores_are_capped(self) -> None:
        """A near-zero MAD must not produce an unbounded score.

        Camera spread does this in practice: a tight cluster plus one wide frame
        gave z=474, which swamped every other signal in the ranking.
        """
        values = [10.0] * 200 + [10_000.0]
        assert max(_robust_z(values)) <= 25.0

    def test_short_series_is_not_scored(self) -> None:
        assert _robust_z([1.0, 9.0]) == [0.0, 0.0]


class TestSyncScoring:
    def test_spread_below_one_frame_period_does_not_fire(self) -> None:
        """Free-running cameras always show spread; only past a frame is it an event."""
        groups = [_group(i, spread_us=22_000.0) for i in range(60)]
        events = mine(_dataset(groups))

        assert not [e for e in events if e.category == "sync_outlier"]

    def test_spread_above_one_frame_period_fires(self) -> None:
        groups = [_group(i, spread_us=22_000.0) for i in range(60)]
        groups[30] = _group(30, spread_us=48_000.0)

        events = mine(_dataset(groups))
        hits = [e for e in events if e.category == "sync_outlier"]

        assert len(hits) == 1
        assert hits[0].group_index == 30

    def test_a_uniformly_tight_window_yields_no_sync_events(self) -> None:
        """The statistical alternative would flag something here; physical does not."""
        groups = [_group(i, spread_us=1000.0 + (i % 3)) for i in range(90)]
        events = mine(_dataset(groups))
        assert not [e for e in events if e.category == "sync_outlier"]


class TestMining:
    def test_hard_braking_is_found(self) -> None:
        groups = [_group(i) for i in range(60)]
        imu = _imu(200, spike_at=100)

        events = mine(_dataset(groups, imu=imu))

        assert events, "a 6 m/s^2 deceleration must be mined"
        assert any(
            signal.name == "brake" for event in events for signal in event.signals
        )

    def test_events_are_separated(self) -> None:
        """One brake must not produce a hit at every frame it spans."""
        groups = [_group(i) for i in range(120)]
        imu = _imu(400, spike_at=200)
        config = MinerConfig(min_separation_s=0.5)

        events = mine(_dataset(groups, imu=imu), config=config)
        times = sorted(event.session_t_s for event in events)

        for earlier, later in zip(times, times[1:]):
            assert later - earlier >= config.min_separation_s

    def test_no_groups_yields_no_events(self) -> None:
        assert mine(_dataset([])) == []

    def test_mining_works_without_any_sensors(self) -> None:
        """A camera-only session must still mine on sync alone, not crash."""
        groups = [_group(i, spread_us=20_000.0) for i in range(40)]
        groups[10] = _group(10, spread_us=50_000.0)

        events = mine(_dataset(groups))
        assert len(events) == 1

    def test_per_category_thinning_keeps_a_balanced_set(self) -> None:
        """A prolific signal must not consume the whole event budget."""
        groups = [_group(i, spread_us=20_000.0) for i in range(200)]
        # Many sync outliers, spread out so separation does not merge them.
        for index in range(0, 200, 6):
            groups[index] = _group(index, spread_us=60_000.0)
        imu = _imu(660, spike_at=330)

        events = mine(_dataset(groups, imu=imu), config=MinerConfig(max_events=12))
        categories = {event.category for event in events}

        assert len(events) <= 12
        assert len(categories) >= 2, f"only {categories} survived thinning"
