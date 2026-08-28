"""Per-frame timestamp sidecars.

Python never touches frame data. All frame accounting comes from a pad probe on
the **v4l2src source pad** -- the true capture point, upstream of any conversion
or encoding, so the timestamps describe when the sensor data actually arrived
rather than when the encoder got round to it.

Each buffer yields one immutable :class:`FrameRecord`, posted from the GStreamer
streaming thread to the asyncio loop, which owns all file I/O. Records land in
``frames_<cam>_<seg>.csv`` alongside the segment they belong to::

    frame_idx,v4l2_sequence,pts_ns,mono_ns,real_ns

``v4l2_sequence`` is the driver's own frame counter, carried in
``GstBuffer.offset`` by ``v4l2src``. It is the primary drop signal: a gap in the
sequence is a frame the driver knows it lost. ``mono_ns`` is authoritative for
inter-camera synchronisation; ``real_ns`` is for joining against other data
sources and is only as trustworthy as :mod:`blucap.clocks` reports.

Rows are buffered and flushed once per second: at 6 cameras x 30 fps a
per-row flush would mean 180 syscalls a second for no benefit, while a one
second buffer bounds the loss from an unclean shutdown to one second of
*metadata* -- the video itself is protected separately by fMP4 fragmentation.
"""

from __future__ import annotations

import csv
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Final, TextIO

__all__ = ["FrameRecord", "SidecarWriter", "SIDECAR_COLUMNS", "sidecar_filename", "read_sidecar"]

#: Column order of every sidecar CSV. Downstream tooling relies on this exact
#: header, so append new columns at the end only.
SIDECAR_COLUMNS: Final[tuple[str, ...]] = (
    "frame_idx",
    "v4l2_sequence",
    "pts_ns",
    "mono_ns",
    "real_ns",
)


@dataclass(frozen=True, slots=True)
class FrameRecord:
    """One captured frame, as observed at the v4l2src source pad.

    Frozen because instances cross the GStreamer/asyncio thread boundary.

    Attributes:
        camera_id: Logical camera this frame came from.
        frame_idx: Engine-assigned index, counting from 0 for the session. It
            increments per *received* buffer, so it does not skip over dropped
            frames -- compare it against ``v4l2_sequence`` to see losses.
        v4l2_sequence: Driver frame counter from ``GstBuffer.offset``. May be
            ``-1`` if the driver does not populate it.
        pts_ns: GStreamer presentation timestamp on the buffer, in nanoseconds.
        mono_ns: CLOCK_MONOTONIC at probe time. Authoritative for sync.
        real_ns: CLOCK_REALTIME at probe time.
        segment_index: splitmuxsink segment this frame belongs to.
    """

    camera_id: str
    frame_idx: int
    v4l2_sequence: int
    pts_ns: int
    mono_ns: int
    real_ns: int
    segment_index: int

    def as_row(self) -> tuple[int, int, int, int, int]:
        """Values in :data:`SIDECAR_COLUMNS` order."""
        return (self.frame_idx, self.v4l2_sequence, self.pts_ns, self.mono_ns, self.real_ns)


def sidecar_filename(camera_id: str, segment_index: int) -> str:
    """Return the sidecar filename for a camera/segment pair.

    Args:
        camera_id: Logical camera identifier.
        segment_index: Zero-based segment number.

    Returns:
        ``frames_<cam>_<seg>.csv`` with the segment zero-padded to five digits
        so that lexical order matches numeric order for the annotation team's
        globbing.
    """
    return f"frames_{camera_id}_{segment_index:05d}.csv"


class SidecarWriter:
    """Buffered CSV writer producing one sidecar per camera per segment.

    Owned by the asyncio loop; not thread-safe by design. Rolling to a new
    segment closes the previous file completely, so a session interrupted by
    power loss leaves every finished segment's sidecar intact and at most the
    active one truncated.
    """

    def __init__(self, camera_id: str, directory: Path, *, flush_interval_ns: int = 1_000_000_000) -> None:
        """Create a writer for one camera.

        Args:
            camera_id: Logical camera identifier, used in filenames.
            directory: The camera's directory inside the session.
            flush_interval_ns: Minimum nanoseconds between flushes to disk.
        """
        self._camera_id = camera_id
        self._directory = directory
        self._flush_interval_ns = flush_interval_ns

        self._handle: TextIO | None = None
        self._writer: "csv._writer | None" = None  # type: ignore[name-defined]
        self._segment_index: int | None = None
        self._last_flush_mono_ns = 0
        self._pending = 0
        self._rows_written = 0
        self._closed = False
        self._paths: dict[int, Path] = {}

    @property
    def camera_id(self) -> str:
        """Logical camera this writer serves."""
        return self._camera_id

    @property
    def rows_written(self) -> int:
        """Total rows handed to the CSV writer since construction."""
        return self._rows_written

    @property
    def current_segment(self) -> int | None:
        """Segment index of the open sidecar, or None if none is open."""
        return self._segment_index

    def path_for(self, segment_index: int) -> Path:
        """Absolute path of the sidecar for a segment, whether open or closed."""
        return self._paths.get(segment_index, self._directory / sidecar_filename(self._camera_id, segment_index))

    def _open_segment(self, segment_index: int) -> None:
        """Close any open sidecar and start the one for ``segment_index``.

        Raises:
            OSError: If the sidecar cannot be created. The caller treats this
                as fatal for the camera, because frames without timestamps are
                not annotation-ready.
        """
        self._close_current()
        self._directory.mkdir(parents=True, exist_ok=True)
        path = self._directory / sidecar_filename(self._camera_id, segment_index)
        handle = path.open("w", encoding="utf-8", newline="")
        writer = csv.writer(handle)
        writer.writerow(SIDECAR_COLUMNS)
        handle.flush()
        self._handle = handle
        self._writer = writer
        self._segment_index = segment_index
        self._paths[segment_index] = path
        self._pending = 0

    def _close_current(self) -> None:
        """Flush, fsync and close the currently open sidecar, if any."""
        if self._handle is None:
            return
        try:
            self._handle.flush()
            os.fsync(self._handle.fileno())
        except OSError:
            pass
        try:
            self._handle.close()
        except OSError:
            pass
        self._handle = None
        self._writer = None
        self._segment_index = None
        self._pending = 0

    def write(self, record: FrameRecord) -> None:
        """Append one frame record, rolling the file if the segment changed.

        Args:
            record: The frame to record. Its ``segment_index`` selects the
                target file.

        Raises:
            RuntimeError: If the writer has already been closed.
            OSError: If a new sidecar file cannot be created.
        """
        if self._closed:
            raise RuntimeError(f"sidecar writer for {self._camera_id!r} is closed")
        if record.segment_index != self._segment_index:
            self._open_segment(record.segment_index)

        assert self._writer is not None
        self._writer.writerow(record.as_row())
        self._rows_written += 1
        self._pending += 1

        if record.mono_ns - self._last_flush_mono_ns >= self._flush_interval_ns:
            self.flush(now_mono_ns=record.mono_ns)

    def flush(self, *, now_mono_ns: int | None = None) -> None:
        """Flush buffered rows to the OS.

        Args:
            now_mono_ns: Monotonic timestamp to record as the flush time;
                sampled from the clock when omitted.
        """
        if self._handle is not None and self._pending:
            try:
                self._handle.flush()
            except OSError:
                pass
            self._pending = 0
        if now_mono_ns is None:
            import time

            now_mono_ns = time.clock_gettime_ns(time.CLOCK_MONOTONIC)
        self._last_flush_mono_ns = now_mono_ns

    def close(self) -> None:
        """Flush and close the writer. Idempotent."""
        if self._closed:
            return
        self._close_current()
        self._closed = True

    def __enter__(self) -> SidecarWriter:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()


def read_sidecar(path: Path) -> list[FrameRecord]:
    """Parse a sidecar CSV back into frame records.

    Used by ``blucap verify`` and the MCAP exporter. A trailing partial row --
    possible when the engine was killed mid-flush -- is skipped rather than
    raising, so a crashed session still verifies everything that was written.

    Args:
        path: Sidecar file to read.

    Returns:
        Records in file order.

    Raises:
        OSError: If the file cannot be read.
        ValueError: If the header does not match :data:`SIDECAR_COLUMNS`.
    """
    camera_id, segment_index = _parse_sidecar_name(path.name)
    records: list[FrameRecord] = []
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle)
        try:
            header = next(reader)
        except StopIteration:
            return records
        if tuple(header) != SIDECAR_COLUMNS:
            raise ValueError(
                f"{path}: unexpected sidecar header {header!r}, expected {list(SIDECAR_COLUMNS)!r}"
            )
        for row in reader:
            if len(row) != len(SIDECAR_COLUMNS):
                continue  # truncated final row from an unclean shutdown
            try:
                frame_idx, sequence, pts_ns, mono_ns, real_ns = (int(value) for value in row)
            except ValueError:
                continue
            records.append(
                FrameRecord(
                    camera_id=camera_id,
                    frame_idx=frame_idx,
                    v4l2_sequence=sequence,
                    pts_ns=pts_ns,
                    mono_ns=mono_ns,
                    real_ns=real_ns,
                    segment_index=segment_index,
                )
            )
    return records


def _parse_sidecar_name(name: str) -> tuple[str, int]:
    """Recover ``(camera_id, segment_index)`` from a sidecar filename.

    Args:
        name: Basename such as ``frames_front_wide_00003.csv``.

    Returns:
        The camera id and segment index.

    Raises:
        ValueError: If the name does not follow the sidecar convention.
    """
    if not name.startswith("frames_") or not name.endswith(".csv"):
        raise ValueError(f"not a sidecar filename: {name!r}")
    stem = name[len("frames_") : -len(".csv")]
    camera_id, _, segment = stem.rpartition("_")
    if not camera_id or not segment.isdigit():
        raise ValueError(f"not a sidecar filename: {name!r}")
    return camera_id, int(segment)
