"""Tests for the Qt-free half of Studio: frame tables, sync joins, sensors.

These lock in the invariants that make an extracted dataset trustworthy. The
fixtures are synthetic, and deliberately model the awkward parts of the real
recordings rather than an idealised session: cameras whose phases drift apart,
sensor columns that are empty rather than zero, and the GNSS no-fix sentinel.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from blucap.session import SessionPaths
from blucap.studio.data.frames import CameraTable, FrameEntry, load_camera_table
from blucap.studio.data.mp4 import probe_mp4
from blucap.studio.data.sensors import (
    H_ACC_NO_FIX_SENTINEL_M,
    load_gnss_table,
    load_imu_table,
)
from blucap.studio.data.sync import (
    DEFAULT_USABLE_SPREAD_US,
    build_sync_groups,
    offset_series,
    spread_statistics,
)

FRAME_PERIOD_NS = 33_333_333


def _entry(index: int, mono_ns: int, segment: int = 0, in_segment: int | None = None) -> FrameEntry:
    return FrameEntry(
        frame_idx=index,
        mono_ns=mono_ns,
        real_ns=mono_ns + 1_700_000_000_000_000_000,
        v4l2_sequence=index,
        pts_ns=index * FRAME_PERIOD_NS,
        segment_index=segment,
        frame_in_segment=index if in_segment is None else in_segment,
    )


def _table(camera_id: str, count: int, *, phase_ns: int = 0, start_ns: int = 1_000_000_000) -> CameraTable:
    """A camera running at 30 fps, offset from the others by ``phase_ns``."""
    return CameraTable(
        camera_id=camera_id,
        entries=tuple(
            _entry(index, start_ns + phase_ns + index * FRAME_PERIOD_NS) for index in range(count)
        ),
    )


def _write_sidecar(directory: Path, camera_id: str, segment: int, rows: list[tuple[int, ...]]) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"frames_{camera_id}_{segment:05d}.csv"
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["frame_idx", "v4l2_sequence", "pts_ns", "mono_ns", "real_ns"])
        writer.writerows(rows)


class TestCameraTable:
    def test_frame_in_segment_is_position_within_its_own_sidecar(self, tmp_path: Path) -> None:
        """Global index and in-segment position must not be conflated.

        Segment 1 continues the global count at 3, but its first frame is still
        position 0 inside its own file -- which is the number the decoder needs.
        """
        camera = tmp_path / "front_wide"
        _write_sidecar(camera, "front_wide", 0, [(i, i, i, 1000 + i * 10, 5000 + i) for i in range(3)])
        _write_sidecar(camera, "front_wide", 1, [(i, i, i, 1000 + i * 10, 5000 + i) for i in range(3, 6)])

        table = load_camera_table(SessionPaths("s", tmp_path), "front_wide")

        assert [e.frame_idx for e in table] == [0, 1, 2, 3, 4, 5]
        assert [e.frame_in_segment for e in table] == [0, 1, 2, 0, 1, 2]
        assert [e.segment_index for e in table] == [0, 0, 0, 1, 1, 1]

    def test_non_monotonic_mono_ns_is_rejected(self, tmp_path: Path) -> None:
        """Every join binary-searches mono_ns, so it must be ordered."""
        camera = tmp_path / "cam"
        _write_sidecar(camera, "cam", 0, [(0, 0, 0, 5000, 1), (1, 1, 1, 4000, 2)])

        with pytest.raises(ValueError, match="mono_ns decreases"):
            load_camera_table(SessionPaths("s", tmp_path), "cam")

    def test_nearest_to_mono_picks_the_closest_frame_either_side(self) -> None:
        table = _table("cam", 10)
        target = table.entries[4].mono_ns

        assert table.nearest_to_mono(target).frame_idx == 4
        assert table.nearest_to_mono(target + 1_000_000).frame_idx == 4
        assert table.nearest_to_mono(target + FRAME_PERIOD_NS - 1_000_000).frame_idx == 5

    def test_segments_spanning_reports_only_the_files_needed(self) -> None:
        entries = (
            _entry(0, 100, segment=6),
            _entry(1, 200, segment=6),
            _entry(2, 300, segment=7),
        )
        table = CameraTable("cam", entries)
        assert table.segments_spanning(entries) == (6, 7)


class TestSync:
    def test_equal_frame_index_is_not_equal_time(self) -> None:
        """The core reason every join goes through mono_ns.

        Two cameras half a frame period apart in phase return different frames
        for the same instant, even though their indices line up.
        """
        reference = _table("front_wide", 20)
        lagging = _table("left", 20, phase_ns=FRAME_PERIOD_NS // 2 + 1_000_000)

        groups = build_sync_groups(
            {"front_wide": reference, "left": lagging},
            reference_camera="front_wide",
            reference_frames=reference.entries[5:6],
        )

        match = groups[0].matches["left"]
        assert match.entry.frame_idx != groups[0].reference_frame_idx
        assert abs(match.offset_us) <= FRAME_PERIOD_NS / 2000.0

    def test_offset_series_exposes_drift_rather_than_averaging_it_away(self) -> None:
        """A camera drifting relative to the reference must show as a trend."""
        reference = _table("ref", 60)
        drifting = CameraTable(
            camera_id="drift",
            entries=tuple(
                _entry(i, 1_000_000_000 + i * (FRAME_PERIOD_NS + 200_000)) for i in range(60)
            ),
        )

        groups = build_sync_groups(
            {"ref": reference, "drift": drifting}, reference_camera="ref"
        )
        series = offset_series(groups)["drift"]

        assert series[0] < series[-1]
        assert series[-1] - series[0] > 1000.0

    def test_spread_statistics_on_no_groups_is_none_not_zero(self) -> None:
        """An empty set has no median; 0.0 would read as perfect sync."""
        stats = spread_statistics([])
        assert stats["groups"] == 0
        for key in ("median_us", "p95_us", "p99_us", "max_us", "mean_us"):
            assert stats[key] is None

    def test_spread_counts_groups_wider_than_one_frame_period(self) -> None:
        reference = _table("a", 5)
        far = _table("b", 5, phase_ns=int(DEFAULT_USABLE_SPREAD_US * 1000) + 5_000_000)
        groups = build_sync_groups({"a": reference, "b": far}, reference_camera="a")

        stats = spread_statistics(groups)
        assert stats["groups"] == 5
        assert stats["max_us"] is not None


class TestSensors:
    def _write(self, path: Path, columns: list[str], rows: list[list[object]]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(columns)
            writer.writerows(rows)

    def test_gnss_no_fix_sentinel_becomes_none(self, tmp_path: Path) -> None:
        """4294967.295 m is 'no fix', not a four-million-metre accuracy."""
        columns = [
            "seq", "fit_epoch", "itow_ms", "itow_unwrapped_ms", "mono_ns", "real_ns",
            "fix_type", "fix_ok", "carrier_solution", "num_sv", "lat_deg", "lon_deg",
            "height_m", "hmsl_m", "h_acc_m", "v_acc_m", "vel_n_ms", "vel_e_ms", "vel_d_ms",
            "ground_speed_ms", "heading_deg", "pdop", "time_accuracy_ns", "utc_ns",
            "leap_seconds",
        ]
        rows = [
            [0, 0, 1, 1, 1000, 2000, 0, 0, 0, 0, "", "", "", "",
             H_ACC_NO_FIX_SENTINEL_M, 1.0, 0, 0, 0, 0, 0, 9.9, 1, "", ""],
            [1, 0, 2, 2, 2000, 3000, 3, 1, 0, 21, 12.98, 77.7, 800.0, 890.0,
             2.0, 3.0, 1, 2, 3, 4, 90, 1.2, 1, 12345, ""],
        ]
        self._write(tmp_path / "gnss0" / "gnss_gnss0_00000.csv", columns, rows)

        table = load_gnss_table(SessionPaths("s", tmp_path))

        assert table.samples[0].h_acc_m is None
        assert table.samples[0].has_position is False
        assert table.samples[1].h_acc_m == 2.0
        assert table.samples[1].has_position is True
        assert table.samples[1].ground_speed_kmh == pytest.approx(14.4)

    def test_imu_partial_vector_is_none_not_a_half_reading(self, tmp_path: Path) -> None:
        """Status-only packets carry no motion data; half a vector is not a vector."""
        columns = [
            "seq", "fit_epoch", "dev_ticks", "packet_counter", "mono_ns", "real_ns",
            "ax_ms2", "ay_ms2", "az_ms2", "gx_rads", "gy_rads", "gz_rads",
            "status_word", "temp_c", "mx_au", "my_au", "mz_au", "qw", "qx", "qy", "qz",
        ]
        rows = [
            [0, 0, 10, 0, 1000, 2000, "", "", "", "", "", "", 1, 26.2, "", "", "", "", "", "", ""],
            [1, 0, 20, 1, 2000, 3000, 0.1, 0.2, 9.8, 0.01, 0.02, 0.03, 129, "", "", "", "", "", "", "", ""],
        ]
        self._write(tmp_path / "imu0" / "imu_imu0_00000.csv", columns, rows)

        table = load_imu_table(SessionPaths("s", tmp_path))

        assert table.samples[0].accel_ms2 is None
        assert table.samples[0].gyro_rads is None
        assert table.samples[0].accel_magnitude is None
        assert table.samples[0].temp_c == 26.2
        assert table.samples[1].accel_ms2 == (0.1, 0.2, 9.8)
        assert table.samples[1].accel_magnitude == pytest.approx(96.09**0.5, abs=1e-9)

    def test_rate_is_none_when_unmeasurable(self, tmp_path: Path) -> None:
        table = load_imu_table(SessionPaths("s", tmp_path))
        assert len(table) == 0
        assert table.rate_hz is None
        assert table.span_s is None


class TestMp4Probe:
    def test_missing_file_reports_rather_than_raises(self, tmp_path: Path) -> None:
        probe = probe_mp4(tmp_path / "absent.mp4")
        assert probe.samples == 0
        assert probe.is_decodable is False

    def test_empty_file_is_flagged_empty(self, tmp_path: Path) -> None:
        path = tmp_path / "empty.mp4"
        path.write_bytes(b"")
        probe = probe_mp4(path)
        assert probe.is_empty is True
        assert probe.describe() == "empty (0 bytes)"

    def test_garbage_is_not_decodable(self, tmp_path: Path) -> None:
        path = tmp_path / "junk.mp4"
        path.write_bytes(b"\x00" * 512)
        probe = probe_mp4(path)
        assert probe.has_moov is False
        assert probe.is_decodable is False
