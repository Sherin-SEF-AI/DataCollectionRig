"""Buffered writers for sensor sidecars and raw byte streams.

Owned by the asyncio loop, not thread-safe by design -- the same rule as
:class:`blucap.sidecar.SidecarWriter`, and for the same reason: the reader
thread hands over immutable objects and never touches a file.

Rotation is on **elapsed wall time**, not on camera segment boundaries. Camera
boundaries come from ``splitmuxsink`` and are keyframe-aligned, so the six
cameras roll at six slightly different instants (measured on this rig at 0.396,
1.430, 2.430 and 4.430 s against a 2 s target). Binding a sensor to one
camera's boundary would make the sensor's file layout depend on that camera's
GOP structure, and would reintroduce exactly the off-by-one attribution problem
that already exists between the camera sidecars and their MP4s. Independent
time-based rotation keeps the crash-safety property -- a finished segment is
complete on disk -- with no cross-stream coupling, and the manifest records
each file's true first and last timestamp so the correspondence with video is
*measured* rather than assumed.

Flushing follows the sidecar precedent: buffer, and flush once per second from
the engine's existing 1 s tick. A per-sample flush at 400 Hz would be 400
syscalls a second for no benefit, while a one-second buffer bounds the loss
from an unclean shutdown to one second of metadata.
"""

from __future__ import annotations

import csv
import os
from pathlib import Path
from typing import Any, BinaryIO, Final, Sequence, TextIO

__all__ = ["SensorCsvWriter", "RawStreamWriter"]

#: Bytes buffered before the raw stream is written through, independent of the
#: 1 s tick. Bounds memory if a device floods the port.
_RAW_BUFFER_LIMIT: Final[int] = 64 * 1024


class SensorCsvWriter:
    """Buffered CSV writer producing one sidecar per sensor per segment."""

    __slots__ = (
        "_sensor_id", "_directory", "_columns", "_namer", "_handle", "_writer",
        "_segment_index", "_rows_written", "_pending", "_closed", "_paths",
        "_first_mono", "_last_mono", "_segment_rows",
    )

    def __init__(
        self,
        sensor_id: str,
        directory: Path,
        *,
        columns: Sequence[str],
        namer: Any,
    ) -> None:
        """Create a writer for one sensor.

        Args:
            sensor_id: Logical sensor identifier, used in filenames.
            directory: The sensor's directory inside the session.
            columns: Header row, one of :data:`blucap.sensors.records.IMU_COLUMNS`
                or :data:`~blucap.sensors.records.GNSS_COLUMNS`.
            namer: ``(sensor_id, segment_index) -> filename``.
        """
        self._sensor_id = sensor_id
        self._directory = directory
        self._columns = tuple(columns)
        self._namer = namer
        self._handle: TextIO | None = None
        self._writer: Any = None
        self._segment_index: int | None = None
        self._rows_written = 0
        self._segment_rows = 0
        self._pending = 0
        self._closed = False
        self._paths: dict[int, Path] = {}
        self._first_mono: int | None = None
        self._last_mono: int | None = None

    @property
    def rows_written(self) -> int:
        """Total rows handed to the CSV writer since construction."""
        return self._rows_written

    @property
    def current_segment(self) -> int | None:
        """Segment index of the open sidecar, or ``None``."""
        return self._segment_index

    def path_for(self, segment_index: int) -> Path:
        """Absolute path of a segment's sidecar, open or closed."""
        return self._paths.get(
            segment_index, self._directory / self._namer(self._sensor_id, segment_index)
        )

    def segment_bounds(self) -> tuple[int | None, int | None, int]:
        """First and last ``mono_ns`` of the open segment, and its row count.

        Returned for the manifest so the correspondence between a sensor file
        and the video segments beside it is a recorded measurement rather than
        an assumption.
        """
        return self._first_mono, self._last_mono, self._segment_rows

    def write(self, segment_index: int, row: tuple[Any, ...], mono_ns: int) -> None:
        """Append one row, rolling to a new file when the segment changes.

        Args:
            segment_index: Segment this sample belongs to.
            row: Values in column order.
            mono_ns: Arrival stamp, recorded for the segment bounds.

        Raises:
            RuntimeError: If the writer is closed.
        """
        if self._closed:
            raise RuntimeError(f"sensor writer for {self._sensor_id!r} is closed")
        if segment_index != self._segment_index:
            self._open_segment(segment_index)

        assert self._writer is not None
        self._writer.writerow(row)
        self._rows_written += 1
        self._segment_rows += 1
        self._pending += 1
        if self._first_mono is None:
            self._first_mono = mono_ns
        self._last_mono = mono_ns

    def _open_segment(self, segment_index: int) -> None:
        """Close the current file completely and start the next."""
        self._close_current()
        self._directory.mkdir(parents=True, exist_ok=True)
        path = self._directory / self._namer(self._sensor_id, segment_index)
        handle = path.open("w", newline="", encoding="utf-8")
        writer = csv.writer(handle)
        writer.writerow(self._columns)
        handle.flush()
        self._handle = handle
        self._writer = writer
        self._segment_index = segment_index
        self._paths[segment_index] = path
        self._pending = 0
        self._segment_rows = 0
        self._first_mono = None
        self._last_mono = None

    def _close_current(self) -> None:
        if self._handle is None:
            return
        try:
            self._handle.flush()
            os.fsync(self._handle.fileno())
        except OSError:
            pass
        finally:
            self._handle.close()
            self._handle = None
            self._writer = None

    def flush(self) -> None:
        """Write buffered rows through to the OS. Never raises."""
        if self._handle is None or not self._pending:
            return
        try:
            self._handle.flush()
        except OSError:
            pass
        self._pending = 0

    def close(self) -> None:
        """Flush and close. Idempotent."""
        self._close_current()
        self._closed = True


class RawStreamWriter:
    """Append-only log of the verbatim inbound byte stream.

    Contains **only inbound bytes**, exactly as received, from the moment the
    port is opened -- including configuration acknowledgements and including
    bytes the framer rejected as corrupt. Outbound configuration is recorded
    separately in the open transcript, because mixing the two directions into
    one file would produce something that is neither a faithful capture of what
    the device said nor a usable record of what it was told.

    The point is recoverability: a parser bug found months later can be fixed
    and the data re-derived. That only holds for what the device was
    *configured to emit*, so the manifest records the accepted configuration
    alongside -- an absence in this file is then explained by the manifest
    rather than being a mystery.
    """

    __slots__ = ("_sensor_id", "_directory", "_suffix", "_handle", "_segment_index",
                 "_bytes_written", "_buffer", "_closed", "_paths")

    def __init__(self, sensor_id: str, directory: Path, *, suffix: str) -> None:
        """Create a raw writer.

        Args:
            sensor_id: Logical sensor identifier.
            directory: The sensor's directory inside the session.
            suffix: File extension -- ``xbus`` or ``ubx``.
        """
        self._sensor_id = sensor_id
        self._directory = directory
        self._suffix = suffix
        self._handle: BinaryIO | None = None
        self._segment_index: int | None = None
        self._bytes_written = 0
        self._buffer = bytearray()
        self._closed = False
        self._paths: dict[int, Path] = {}

    @property
    def bytes_written(self) -> int:
        """Total bytes accepted since construction."""
        return self._bytes_written

    def path_for(self, segment_index: int) -> Path:
        """Absolute path of a segment's raw log."""
        from blucap.sensors.records import raw_stream_filename

        return self._paths.get(
            segment_index,
            self._directory / raw_stream_filename(self._sensor_id, segment_index, self._suffix),
        )

    def write(self, segment_index: int, data: bytes) -> None:
        """Buffer bytes for the given segment.

        Args:
            segment_index: Segment these bytes belong to.
            data: Bytes exactly as read from the port.

        Raises:
            RuntimeError: If the writer is closed.
        """
        if self._closed:
            raise RuntimeError(f"raw writer for {self._sensor_id!r} is closed")
        if not data:
            return
        if segment_index != self._segment_index:
            self._open_segment(segment_index)
        self._buffer += data
        self._bytes_written += len(data)
        if len(self._buffer) >= _RAW_BUFFER_LIMIT:
            self.flush()

    def _open_segment(self, segment_index: int) -> None:
        self._close_current()
        from blucap.sensors.records import raw_stream_filename

        self._directory.mkdir(parents=True, exist_ok=True)
        path = self._directory / raw_stream_filename(self._sensor_id, segment_index, self._suffix)
        self._handle = path.open("wb")
        self._segment_index = segment_index
        self._paths[segment_index] = path

    def _close_current(self) -> None:
        if self._handle is None:
            return
        try:
            if self._buffer:
                self._handle.write(bytes(self._buffer))
                self._buffer.clear()
            self._handle.flush()
            os.fsync(self._handle.fileno())
        except OSError:
            pass
        finally:
            self._handle.close()
            self._handle = None

    def flush(self) -> None:
        """Write buffered bytes through. Never raises."""
        if self._handle is None or not self._buffer:
            return
        try:
            self._handle.write(bytes(self._buffer))
            self._handle.flush()
        except OSError:
            pass
        self._buffer.clear()

    def close(self) -> None:
        """Flush and close. Idempotent."""
        self._close_current()
        self._closed = True
