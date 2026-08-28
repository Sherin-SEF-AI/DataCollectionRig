"""Tests for whole-session playback: lazy indexing, frame sources, ruler ticks.

Each of these locks in a fix for something that actually went wrong while
building direct 44-minute playback, and that would have been invisible from the
outside until the application felt slow:

* frames and sync groups are materialised lazily -- building all 478,763 frame
  objects and 79,802 group objects up front cost 12 seconds and 300 MB before
  the first picture appeared,
* the timeline's tick-step search fell through to a one-second step on a
  44-minute view, drawing 2,670 labels per repaint and throttling playback to
  six frames a second,
* a frame source must return ``None`` for anything it cannot decode rather than
  raising, because a session with a missing or truncated segment is a normal
  input here.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from blucap.studio.data.dataset import FrameColumns, GroupIndex
from blucap.studio.data.source import FrameRequest, JpegFrameSource, VideoFrameSource
from blucap.studio.widgets.timeline import _format_time, _tick_step

FRAME_PERIOD_NS = 33_333_333


def _block(count: int, start_ns: int = 0, phase_ns: int = 0) -> np.ndarray:
    """A camera's column block: idx, mono, real, seq, pts, segment, in-segment."""
    block = np.empty((count, 7), dtype=np.int64)
    for row in range(count):
        mono = start_ns + phase_ns + row * FRAME_PERIOD_NS
        block[row] = (row, mono, mono + 1_000, row, row * FRAME_PERIOD_NS, row // 100, row % 100)
    return block


class TestFrameColumns:
    def test_behaves_like_a_sequence(self) -> None:
        columns = FrameColumns("front_wide", _block(500), 0)
        assert len(columns) == 500
        assert columns[0].frame_idx == 0
        assert columns[-1].frame_idx == 499
        assert sum(1 for _ in columns) == 500

    def test_segment_position_is_recovered(self) -> None:
        """The decoder needs the in-segment position, not the global index."""
        columns = FrameColumns("cam", _block(250), 0)
        assert columns[0].segment_index == 0
        assert columns[0].frame_in_segment == 0
        assert columns[150].segment_index == 1
        assert columns[150].frame_in_segment == 50

    def test_axis_is_available_without_materialising(self) -> None:
        """The whole point: a column costs one array, not 500 objects."""
        columns = FrameColumns("cam", _block(500), 0)
        axis = columns.mono_ns
        assert isinstance(axis, np.ndarray)
        assert axis.size == 500

    def test_indices_between_is_a_half_open_range(self) -> None:
        columns = FrameColumns("cam", _block(300), 0)
        first, last = columns.indices_between(0, 10 * FRAME_PERIOD_NS)
        assert first == 0
        assert last == 11
        assert columns[first].session_t_ns == 0

    def test_out_of_range_raises(self) -> None:
        columns = FrameColumns("cam", _block(10), 0)
        with pytest.raises(IndexError):
            columns[10]


class TestGroupIndex:
    def _index(self, phase_ns: int = 0) -> GroupIndex:
        frames = {
            "ref": FrameColumns("ref", _block(400), 0),
            "other": FrameColumns("other", _block(400, phase_ns=phase_ns), 0),
        }
        return GroupIndex(frames, "ref", 0)

    def test_length_matches_the_reference_camera(self) -> None:
        assert len(self._index()) == 400

    def test_aligned_cameras_match_index_for_index(self) -> None:
        index = self._index(phase_ns=0)
        group = index[100]
        assert group.frames["other"].frame_idx == 100
        assert group.offsets_us["other"] == pytest.approx(0.0)
        assert group.spread_us == pytest.approx(0.0)

    def test_a_phase_shifted_camera_matches_by_time_not_index(self) -> None:
        """The reason every join in Studio goes through mono_ns."""
        index = self._index(phase_ns=-FRAME_PERIOD_NS)
        group = index[100]
        assert group.frames["other"].frame_idx == 101
        assert abs(group.offsets_us["other"]) < 1.0

    def test_columns_are_arrays_not_object_walks(self) -> None:
        index = self._index(phase_ns=FRAME_PERIOD_NS // 4)
        assert index.spreads_us.size == 400
        assert index.session_t_ns.size == 400
        assert index.offsets_us("other").size == 400

    def test_spread_reflects_the_phase_offset(self) -> None:
        quarter = FRAME_PERIOD_NS // 4
        index = self._index(phase_ns=quarter)
        assert index.spreads_us[200] == pytest.approx(quarter / 1000.0, rel=0.02)

    def test_unknown_camera_offsets_are_zero_not_an_error(self) -> None:
        index = self._index()
        assert np.all(index.offsets_us("absent") == 0.0)


class TestTickStep:
    def test_never_falls_through_on_a_long_span(self) -> None:
        """The bug: a 44-minute view returned a one-second step.

        2,670 labels per repaint took 182 ms and capped playback at six frames
        per second.
        """
        step = _tick_step(2660.0 / (1200.0 / 90.0))
        assert step >= 180.0, f"step {step} would draw {2660 / step:.0f} labels"

    def test_is_monotonic_in_target(self) -> None:
        steps = [_tick_step(t) for t in (0.005, 0.05, 0.5, 5.0, 50.0, 500.0, 5000.0)]
        assert steps == sorted(steps)

    def test_always_at_least_the_target(self) -> None:
        for target in (0.001, 0.3, 7.0, 123.0, 4000.0, 100_000.0):
            assert _tick_step(target) >= target

    def test_labels_use_minutes_for_long_spans(self) -> None:
        assert _format_time(1500.0, 300.0) == "25:00"
        assert _format_time(90.0, 60.0) == "1:30"

    def test_labels_keep_precision_when_zoomed_in(self) -> None:
        assert "s" in _format_time(0.25, 0.1)


class TestFrameSources:
    def test_jpeg_source_returns_none_for_a_missing_file(self, tmp_path: Path) -> None:
        source = JpegFrameSource()
        assert source.fetch(FrameRequest("cam", 0, path=tmp_path / "absent.jpg")) is None

    def test_jpeg_source_needs_a_path(self) -> None:
        assert JpegFrameSource().fetch(FrameRequest("cam", 0)) is None

    def test_video_source_survives_a_missing_segment(self, tmp_path: Path) -> None:
        """A session with a lost segment must not take the application down."""
        source = VideoFrameSource(
            lambda camera_id, index: tmp_path / f"{camera_id}_{index:05d}.mp4",
            ["front_wide"],
        )
        try:
            assert source.fetch(FrameRequest("front_wide", 0, 0, 0)) is None
            assert source.fetch_many([FrameRequest("front_wide", 1, 0, 1)]) == {}
        finally:
            source.close()

    def test_video_source_ignores_an_unknown_camera(self, tmp_path: Path) -> None:
        source = VideoFrameSource(lambda c, i: tmp_path / "x.mp4", ["front_wide"])
        try:
            assert source.fetch(FrameRequest("rear_wide", 0, 0, 0)) is None
        finally:
            source.close()

    def test_close_is_idempotent(self, tmp_path: Path) -> None:
        source = VideoFrameSource(lambda c, i: tmp_path / "x.mp4", ["a"])
        source.close()
        source.close()
        assert source.fetch(FrameRequest("a", 0, 0, 0)) is None
