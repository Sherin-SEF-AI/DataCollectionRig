"""Session directory layout, discovery and lifecycle helpers.

A session is a directory under the storage root::

    /data/sessions/<session_id>/
      manifest.json
      events.ndjson
      metrics.jsonl
      sync_health.jsonl
      sync_report.json
      engine.log
      <cam_id>/
        <cam_id>_00000.mp4
        frames_<cam_id>_00000.csv

The identifier is a UTC timestamp plus a short uuid --
``20260731T094012Z-a1b2c3d4`` -- so that directory listings sort
chronologically while remaining unique across a fleet even if two units record
in the same second.

This module owns *paths and discovery only*. Recording lives in
:mod:`blucap.engine`; report generation lives in :mod:`blucap.reports`.
"""

from __future__ import annotations

import re
import shutil
import time
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final

from blucap.manifest import MANIFEST_FILENAME, Manifest

__all__ = [
    "SESSION_ID_RE",
    "EVENTS_FILENAME",
    "METRICS_FILENAME",
    "SYNC_HEALTH_FILENAME",
    "SYNC_REPORT_FILENAME",
    "ENGINE_LOG_FILENAME",
    "SENSOR_HEALTH_FILENAME",
    "SessionPaths",
    "SessionSummary",
    "new_session_id",
    "SessionStore",
]

EVENTS_FILENAME: Final[str] = "events.ndjson"
METRICS_FILENAME: Final[str] = "metrics.jsonl"
SYNC_HEALTH_FILENAME: Final[str] = "sync_health.jsonl"
SYNC_REPORT_FILENAME: Final[str] = "sync_report.json"
ENGINE_LOG_FILENAME: Final[str] = "engine.log"
SENSOR_HEALTH_FILENAME: Final[str] = "sensor_health.jsonl"

#: Session identifiers are validated against this before being used as a path
#: component, so a malicious or malformed id from the control API can never
#: escape the storage root.
SESSION_ID_RE: Final[re.Pattern[str]] = re.compile(r"^\d{8}T\d{6}Z-[0-9a-f]{8}$")


def new_session_id(now: datetime | None = None) -> str:
    """Generate a session identifier.

    Args:
        now: Timestamp to encode; the current UTC time when omitted.

    Returns:
        An identifier of the form ``20260731T094012Z-a1b2c3d4``.
    """
    moment = now.astimezone(UTC) if now is not None else datetime.now(UTC)
    return f"{moment.strftime('%Y%m%dT%H%M%SZ')}-{uuid.uuid4().hex[:8]}"


@dataclass(frozen=True, slots=True)
class SessionPaths:
    """Resolved paths inside one session directory."""

    session_id: str
    root: Path

    @property
    def manifest(self) -> Path:
        """``manifest.json``."""
        return self.root / MANIFEST_FILENAME

    @property
    def events(self) -> Path:
        """``events.ndjson``."""
        return self.root / EVENTS_FILENAME

    @property
    def metrics(self) -> Path:
        """``metrics.jsonl``."""
        return self.root / METRICS_FILENAME

    @property
    def sync_health(self) -> Path:
        """``sync_health.jsonl``."""
        return self.root / SYNC_HEALTH_FILENAME

    @property
    def sync_report(self) -> Path:
        """``sync_report.json``."""
        return self.root / SYNC_REPORT_FILENAME

    @property
    def engine_log(self) -> Path:
        """``engine.log``."""
        return self.root / ENGINE_LOG_FILENAME

    def camera_dir(self, camera_id: str) -> Path:
        """Directory holding one camera's segments and sidecars."""
        return self.root / camera_id

    def sensor_dir(self, sensor_id: str) -> Path:
        """Directory holding one serial sensor's sidecars and raw stream.

        Sensor and camera ids share this namespace, which is why
        :class:`blucap.config.BluCapConfig` rejects a sensor id that collides
        with a camera id.
        """
        return self.root / sensor_id

    @property
    def sensor_health(self) -> Path:
        """``sensor_health.jsonl`` -- the per-second clock-fit time series.

        Separate from ``sync_health.jsonl`` because the two answer different
        questions. Camera sync health is about spread *between* cameras inside
        one hardware trigger slot; sensor health is about how each device's own
        counter maps onto ``CLOCK_MONOTONIC``. Feeding a 100 Hz IMU into the
        camera slot maths would corrupt its unmeasurable-slot accounting and
        read as a permanent trigger anomaly.
        """
        return self.root / SENSOR_HEALTH_FILENAME

    def segment_pattern(self, camera_id: str) -> str:
        """``splitmuxsink`` ``location`` pattern for a camera.

        ``splitmuxsink`` substitutes ``%05d`` with the segment index, giving
        ``front_wide/front_wide_00000.mp4``. Zero padding keeps lexical and
        numeric ordering identical for downstream globbing.
        """
        return str(self.camera_dir(camera_id) / f"{camera_id}_%05d.mp4")

    def segment_path(self, camera_id: str, index: int) -> Path:
        """Concrete path of one segment file."""
        return self.camera_dir(camera_id) / f"{camera_id}_{index:05d}.mp4"

    def relative(self, path: Path) -> str:
        """Render ``path`` relative to the session root for the manifest."""
        try:
            return str(path.relative_to(self.root))
        except ValueError:
            return str(path)


@dataclass(frozen=True, slots=True)
class SessionSummary:
    """Lightweight view of a session on disk, for ``blucap sessions``."""

    session_id: str
    path: Path
    started_real_ns: int | None
    ended_real_ns: int | None
    complete: bool
    verdict: str
    mode: str
    note: str | None
    cameras: list[str]
    segments: int
    frames: int
    drops: int
    bytes_on_disk: int
    readable: bool
    error: str | None = None

    @property
    def duration_s(self) -> float | None:
        """Wall-clock duration in seconds, or None if still running."""
        if self.started_real_ns is None or self.ended_real_ns is None:
            return None
        return (self.ended_real_ns - self.started_real_ns) / 1e9

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe form returned by the control API."""
        return {
            "session_id": self.session_id,
            "path": str(self.path),
            "started_real_ns": self.started_real_ns,
            "ended_real_ns": self.ended_real_ns,
            "duration_s": self.duration_s,
            "complete": self.complete,
            "verdict": self.verdict,
            "mode": self.mode,
            "note": self.note,
            "cameras": self.cameras,
            "segments": self.segments,
            "frames": self.frames,
            "drops": self.drops,
            "bytes_on_disk": self.bytes_on_disk,
            "readable": self.readable,
            "error": self.error,
        }


class SessionStore:
    """Discovery and lifecycle operations over the session storage root."""

    def __init__(self, root: Path) -> None:
        """Create a store rooted at ``root``.

        Args:
            root: Storage root, typically ``/data/sessions``.
        """
        self._root = root

    @property
    def root(self) -> Path:
        """The storage root directory."""
        return self._root

    def ensure_root(self) -> None:
        """Create the storage root if it does not exist.

        Raises:
            OSError: If the directory cannot be created, which is fatal at
                engine start -- there is nowhere to record.
        """
        self._root.mkdir(parents=True, exist_ok=True)

    def paths(self, session_id: str) -> SessionPaths:
        """Resolve the paths of a session by id.

        Args:
            session_id: Session identifier.

        Returns:
            The resolved :class:`SessionPaths`.

        Raises:
            ValueError: If the identifier is malformed. Validating here stops a
                crafted id from the control API traversing outside the root.
        """
        if not SESSION_ID_RE.match(session_id):
            raise ValueError(
                f"invalid session id {session_id!r}; expected the form 20260731T094012Z-a1b2c3d4"
            )
        return SessionPaths(session_id=session_id, root=self._root / session_id)

    def create(
        self, session_id: str, camera_ids: list[str], sensor_ids: list[str] | None = None
    ) -> SessionPaths:
        """Create a session directory tree.

        Args:
            session_id: Identifier for the new session.
            camera_ids: Cameras to create subdirectories for.
            sensor_ids: Serial sensors to create subdirectories for. Defaults
                to none, so every existing caller is unaffected.

        Returns:
            The resolved paths of the new session.

        Raises:
            FileExistsError: If the directory already exists.
            OSError: If the tree cannot be created.
        """
        paths = self.paths(session_id)
        paths.root.mkdir(parents=True, exist_ok=False)
        for camera_id in camera_ids:
            paths.camera_dir(camera_id).mkdir(parents=True, exist_ok=True)
        for sensor_id in sensor_ids or ():
            paths.sensor_dir(sensor_id).mkdir(parents=True, exist_ok=True)
        return paths

    def exists(self, session_id: str) -> bool:
        """Whether a session directory exists."""
        try:
            return self.paths(session_id).root.is_dir()
        except ValueError:
            return False

    def list_ids(self) -> list[str]:
        """Return session ids present on disk, newest first."""
        if not self._root.is_dir():
            return []
        ids = [
            entry.name
            for entry in self._root.iterdir()
            if entry.is_dir() and SESSION_ID_RE.match(entry.name)
        ]
        return sorted(ids, reverse=True)

    def summarize(self, session_id: str) -> SessionSummary:
        """Build a :class:`SessionSummary` by reading a session's manifest.

        A session whose manifest is missing or corrupt still yields a summary,
        flagged ``readable=False`` with the reason. ``blucap sessions`` must be
        able to show a broken session rather than failing on it.

        Args:
            session_id: Session to summarise.

        Returns:
            The summary.

        Raises:
            ValueError: If the session id is malformed.
        """
        paths = self.paths(session_id)
        size = _directory_size(paths.root)
        try:
            document = Manifest.load(paths.root)
        except (FileNotFoundError, ValueError, OSError) as exc:
            return SessionSummary(
                session_id=session_id,
                path=paths.root,
                started_real_ns=None,
                ended_real_ns=None,
                complete=False,
                verdict="failed",
                mode="unknown",
                note=None,
                cameras=[],
                segments=0,
                frames=0,
                drops=0,
                bytes_on_disk=size,
                readable=False,
                error=str(exc),
            )

        totals = document.get("per_camera_totals") or {}
        return SessionSummary(
            session_id=session_id,
            path=paths.root,
            started_real_ns=document.get("started_real_ns"),
            ended_real_ns=document.get("ended_real_ns"),
            complete=bool(document.get("complete")),
            verdict=str(document.get("verdict", "failed")),
            mode=str(document.get("mode", "unknown")),
            note=document.get("note"),
            cameras=sorted(totals),
            segments=len(document.get("segments") or []),
            frames=sum(int(t.get("frames_recorded", 0)) for t in totals.values()),
            drops=sum(int(t.get("drops_total", 0)) for t in totals.values()),
            bytes_on_disk=size,
            readable=True,
        )

    def list_summaries(self, limit: int | None = None) -> list[SessionSummary]:
        """Summarise sessions on disk, newest first.

        Args:
            limit: Maximum number to return; all when None.
        """
        ids = self.list_ids()
        if limit is not None:
            ids = ids[:limit]
        return [self.summarize(session_id) for session_id in ids]

    def find_orphans(self, *, exclude: str | None = None) -> list[str]:
        """Return sessions that were never closed out.

        A session is orphaned when its manifest says ``complete: false``, which
        can only happen if the engine died without writing a stop record. The
        engine calls this at start and closes each one out.

        Args:
            exclude: Session id to skip, normally the one about to start.

        Returns:
            Orphaned session ids, oldest first so recovery happens in order.
        """
        orphans: list[str] = []
        for session_id in reversed(self.list_ids()):
            if session_id == exclude:
                continue
            try:
                document = Manifest.load(self.paths(session_id).root)
            except (FileNotFoundError, ValueError, OSError):
                continue
            if not document.get("complete"):
                orphans.append(session_id)
        return orphans

    def remove(self, session_id: str) -> int:
        """Delete a session directory and everything in it.

        The caller is responsible for refusing to remove the active session and
        for obtaining operator confirmation; this method only performs the
        deletion.

        Args:
            session_id: Session to delete.

        Returns:
            Bytes freed.

        Raises:
            ValueError: If the session id is malformed.
            FileNotFoundError: If the session does not exist.
            OSError: If deletion fails.
        """
        paths = self.paths(session_id)
        if not paths.root.is_dir():
            raise FileNotFoundError(f"no such session: {session_id}")
        freed = _directory_size(paths.root)
        shutil.rmtree(paths.root)
        return freed

    def disk_usage(self) -> tuple[float, float, float]:
        """Return ``(total_gb, used_gb, free_gb)`` for the storage filesystem.

        Falls back to the nearest existing parent when the root has not been
        created yet, so ``blucap doctor`` can report disk state before the first
        session.
        """
        probe = self._root
        while not probe.exists() and probe != probe.parent:
            probe = probe.parent
        usage = shutil.disk_usage(probe)
        gb = 1024.0**3
        return usage.total / gb, usage.used / gb, usage.free / gb


def _directory_size(path: Path) -> int:
    """Total size in bytes of every regular file under ``path``.

    Unreadable entries are skipped rather than raising, so a partially
    permission-denied tree still yields a usable number.
    """
    total = 0
    if not path.is_dir():
        return 0
    for entry in path.rglob("*"):
        try:
            if entry.is_file() and not entry.is_symlink():
                total += entry.stat().st_size
        except OSError:
            continue
    return total


def utc_iso(ns: int | None) -> str | None:
    """Render a CLOCK_REALTIME nanosecond timestamp as an ISO-8601 UTC string.

    Args:
        ns: Nanoseconds since the Unix epoch, or None.

    Returns:
        e.g. ``2026-07-31T09:40:12.345678Z``, or None when ``ns`` is None.
    """
    if ns is None:
        return None
    return datetime.fromtimestamp(ns / 1e9, tz=UTC).strftime("%Y-%m-%dT%H:%M:%S.%f") + "Z"


def parse_since(text: str) -> int:
    """Parse a ``--since`` argument into a CLOCK_REALTIME nanosecond bound.

    Accepts a relative duration (``10m``, ``2h``, ``90s``, ``1d``) or an
    absolute ISO-8601 timestamp. Naive timestamps are interpreted as UTC.

    Args:
        text: The user-supplied value.

    Returns:
        Nanoseconds since the Unix epoch.

    Raises:
        ValueError: If the value cannot be interpreted.
    """
    stripped = text.strip()
    match = re.fullmatch(r"(\d+(?:\.\d+)?)\s*([smhd])", stripped, re.IGNORECASE)
    if match is not None:
        scale = {"s": 1, "m": 60, "h": 3600, "d": 86400}[match.group(2).lower()]
        delta_ns = int(float(match.group(1)) * scale * 1e9)
        return time.clock_gettime_ns(time.CLOCK_REALTIME) - delta_ns
    try:
        moment = datetime.fromisoformat(stripped.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError(
            f"cannot parse time {text!r}; use a duration like 10m/2h/1d or an ISO-8601 timestamp"
        ) from exc
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=UTC)
    return int(moment.timestamp() * 1e9)
