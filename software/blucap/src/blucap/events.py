"""Structured operational event log.

Observability is a core feature of blucap, not a debugging afterthought: every
fault must be attributable to a camera, a timestamp and a cause. That contract
is implemented here.

Every operational fault and state change becomes one JSON object on one line of
``events.ndjson``::

    {"schema_version": 1, "ts_real_ns": ..., "ts_mono_ns": ..., "severity": "WARN",
     "category": "camera.frame_drop", "camera_id": "front_wide", "session_id": "...",
     "seq": 412, "details": {...}}

Three sinks receive every event:

* the append-only per-session ``events.ndjson``,
* a size-rotated engine-wide file that spans sessions and survives restarts,
* journald, at matching severity.

The journald mirror is deliberately dependency-free. Under systemd, a service's
stderr is captured by the journal, and with the default ``SyslogLevelPrefix=yes``
a leading ``<N>`` sets the priority of that line. Writing ``<4>`` therefore lands
the record in the journal as a warning without linking ``libsystemd`` or
installing ``python3-systemd``.

``seq`` is a monotonically increasing engine-lifetime counter. It is unique
across every event the engine emits, so a gap inside one session file simply
means an engine-level or other-session event was interleaved; it never means an
event was lost.
"""

from __future__ import annotations

import json
import os
import sys
import threading
import time
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any, Final, TextIO

from blucap.version import EVENT_SCHEMA_VERSION

__all__ = [
    "Severity",
    "Category",
    "Event",
    "EventLog",
    "CATEGORY_REQUIRED_DETAILS",
    "validate_event_details",
    "SYSLOG_PRIORITY",
]


class Severity(StrEnum):
    """Event severity, mirrored to journald at the matching syslog priority."""

    DEBUG = "DEBUG"
    INFO = "INFO"
    WARN = "WARN"
    ERROR = "ERROR"
    CRITICAL = "CRITICAL"

    @property
    def rank(self) -> int:
        """Ordinal used for threshold filtering (``--severity WARN``)."""
        return _SEVERITY_RANK[self]


_SEVERITY_RANK: Final[dict[Severity, int]] = {
    Severity.DEBUG: 0,
    Severity.INFO: 1,
    Severity.WARN: 2,
    Severity.ERROR: 3,
    Severity.CRITICAL: 4,
}

#: Syslog priorities used for the journald mirror prefix.
SYSLOG_PRIORITY: Final[dict[Severity, int]] = {
    Severity.DEBUG: 7,
    Severity.INFO: 6,
    Severity.WARN: 4,
    Severity.ERROR: 3,
    Severity.CRITICAL: 2,
}


class Category(StrEnum):
    """Event categories. Every operational fault has exactly one."""

    CAMERA_FRAME_DROP = "camera.frame_drop"
    CAMERA_STALL = "camera.stall"
    CAMERA_PIPELINE_ERROR = "camera.pipeline_error"
    CAMERA_PIPELINE_WARNING = "camera.pipeline_warning"
    CAMERA_RESTART = "camera.restart"
    CAMERA_DISABLED = "camera.disabled"
    CAMERA_STARTED = "camera.started"

    SYNC_SPREAD_WARN = "sync.spread_warn"
    SYNC_SPREAD_FAIL = "sync.spread_fail"
    SYNC_SPREAD_RECOVERED = "sync.spread_recovered"
    SYNC_TRIGGER_ANOMALY = "sync.trigger_anomaly"

    DISK_WARN = "disk.warn"
    DISK_CRITICAL = "disk.critical"

    THERMAL_WARN = "thermal.warn"
    THERMAL_CRITICAL = "thermal.critical"

    SYSTEM_THROTTLE = "system.throttle"

    CLOCK_SYNC_LOST = "clock.sync_lost"
    CLOCK_SYNC_REGAINED = "clock.sync_regained"

    ENGINE_STATE = "engine.state"
    ENGINE_ERROR = "engine.error"
    ENGINE_PREFLIGHT = "engine.preflight"

    SESSION_START = "session.start"
    SESSION_STOP = "session.stop"
    SESSION_TAINTED_RANGE = "session.tainted_range"
    SESSION_SEGMENT = "session.segment"

    METRICS_DEGRADED = "metrics.degraded"

    # Serial sensors (IMU, GNSS). The sensor id travels in ``details`` as
    # ``sensor_id`` rather than in a new top-level field: ``Event`` carries
    # ``camera_id`` only, and widening it would ripple into ``blucap logs
    # --camera``, the GUI event table and the MCAP exporter for no gain.
    SENSOR_STARTED = "sensor.started"
    SENSOR_ABSENT = "sensor.absent"
    SENSOR_LINK_LOST = "sensor.link_lost"
    SENSOR_LINK_RESTORED = "sensor.link_restored"
    SENSOR_STALL = "sensor.stall"
    SENSOR_PARSE_ERROR = "sensor.parse_error"
    SENSOR_CONFIG_MISMATCH = "sensor.config_mismatch"
    SENSOR_TIME_FIT = "sensor.time_fit"
    GNSS_FIX_ACQUIRED = "gnss.fix_acquired"
    GNSS_FIX_LOST = "gnss.fix_lost"


#: Detail keys every category must carry. Enforced by
#: :func:`validate_event_details`, which the test suite runs over every emit
#: site and which :meth:`EventLog.emit` applies defensively at runtime.
CATEGORY_REQUIRED_DETAILS: Final[dict[Category, tuple[str, ...]]] = {
    Category.CAMERA_FRAME_DROP: (
        "expected_seq",
        "got_seq",
        "gap_size",
        "frame_idx",
        "segment",
        "running_drop_total",
        "source",
    ),
    Category.CAMERA_STALL: ("ms_since_last_frame", "action", "restart_count"),
    Category.CAMERA_PIPELINE_ERROR: ("source", "code", "message", "debug"),
    Category.CAMERA_PIPELINE_WARNING: ("source", "message", "debug"),
    Category.CAMERA_RESTART: ("outcome", "downtime_ms"),
    Category.CAMERA_DISABLED: ("reason", "total_frames_recorded"),
    Category.CAMERA_STARTED: ("device", "negotiated_caps"),
    Category.SYNC_SPREAD_WARN: ("slot_mono_ns", "spread_us", "per_camera_ts"),
    Category.SYNC_SPREAD_FAIL: ("slot_mono_ns", "spread_us", "per_camera_ts"),
    Category.SYNC_SPREAD_RECOVERED: ("slot_mono_ns", "spread_us", "recovered_after_s"),
    Category.SYNC_TRIGGER_ANOMALY: ("expected_period_us", "observed_period_us", "deviation_ppm"),
    Category.DISK_WARN: ("free_gb", "write_MBps", "est_minutes_left"),
    Category.DISK_CRITICAL: ("free_gb", "write_MBps", "est_minutes_left"),
    Category.THERMAL_WARN: ("zone", "temp_c", "threshold"),
    Category.THERMAL_CRITICAL: ("zone", "temp_c", "threshold"),
    Category.SYSTEM_THROTTLE: ("clocks", "reduction"),
    Category.CLOCK_SYNC_LOST: ("offset", "source"),
    Category.CLOCK_SYNC_REGAINED: ("offset", "source"),
    Category.ENGINE_STATE: ("old", "new", "cause"),
    Category.ENGINE_ERROR: ("message",),
    Category.ENGINE_PREFLIGHT: ("check", "outcome"),
    Category.SESSION_START: ("start_ns", "cameras"),
    Category.SESSION_STOP: ("start_ns", "end_ns", "cameras", "reason"),
    Category.SESSION_TAINTED_RANGE: ("start_ns", "end_ns", "reason"),
    Category.SESSION_SEGMENT: ("camera_id", "segment", "path"),
    Category.METRICS_DEGRADED: ("provider", "reason"),
    Category.SENSOR_STARTED: ("sensor_id", "device", "identity", "latency_timer_ms"),
    Category.SENSOR_ABSENT: ("sensor_id", "device", "reason", "required"),
    Category.SENSOR_LINK_LOST: ("sensor_id", "reason", "samples_recorded"),
    Category.SENSOR_LINK_RESTORED: ("sensor_id", "downtime_ms", "fit_epoch"),
    Category.SENSOR_STALL: ("sensor_id", "ms_since_last_sample", "action", "restart_count"),
    Category.SENSOR_PARSE_ERROR: ("sensor_id", "checksum_errors", "resyncs", "bytes_discarded"),
    Category.SENSOR_CONFIG_MISMATCH: ("sensor_id", "requested", "accepted"),
    Category.SENSOR_TIME_FIT: ("sensor_id", "converged", "drift_ppm", "residual_p95_ns"),
    Category.GNSS_FIX_ACQUIRED: ("sensor_id", "fix_type", "num_sv", "pdop"),
    Category.GNSS_FIX_LOST: ("sensor_id", "fix_type", "num_sv", "samples_recorded"),
}


def validate_event_details(category: Category, details: Mapping[str, Any]) -> tuple[str, ...]:
    """Return the required detail keys missing from ``details``.

    Args:
        category: The event category being emitted.
        details: The detail mapping supplied by the caller.

    Returns:
        A tuple of missing key names, empty when the event is well formed.
    """
    required = CATEGORY_REQUIRED_DETAILS.get(category, ())
    return tuple(key for key in required if key not in details)


@dataclass(frozen=True, slots=True)
class Event:
    """One immutable operational event.

    Instances cross the GStreamer/asyncio thread boundary, so they are frozen
    and carry no references to live pipeline objects.
    """

    seq: int
    ts_real_ns: int
    ts_mono_ns: int
    severity: Severity
    category: Category
    session_id: str | None
    camera_id: str | None
    details: Mapping[str, Any] = field(default_factory=dict)
    schema_version: int = EVENT_SCHEMA_VERSION

    def to_dict(self) -> dict[str, Any]:
        """Serialise to the on-disk/on-wire JSON object shape."""
        return {
            "schema_version": self.schema_version,
            "ts_real_ns": self.ts_real_ns,
            "ts_mono_ns": self.ts_mono_ns,
            "severity": str(self.severity),
            "category": str(self.category),
            "camera_id": self.camera_id,
            "session_id": self.session_id,
            "seq": self.seq,
            "details": dict(self.details),
        }

    def to_json(self) -> str:
        """Serialise to a single JSON line (no trailing newline)."""
        return json.dumps(self.to_dict(), separators=(",", ":"), default=_json_fallback)

    @classmethod
    def from_dict(cls, obj: Mapping[str, Any]) -> Event:
        """Rebuild an event from its serialised form.

        Args:
            obj: A mapping produced by :meth:`to_dict` (or parsed from a log line).

        Returns:
            The reconstructed event.

        Raises:
            ValueError: If a required field is missing or has an unknown value.
        """
        try:
            return cls(
                seq=int(obj["seq"]),
                ts_real_ns=int(obj["ts_real_ns"]),
                ts_mono_ns=int(obj["ts_mono_ns"]),
                severity=Severity(obj["severity"]),
                category=Category(obj["category"]),
                session_id=obj.get("session_id"),
                camera_id=obj.get("camera_id"),
                details=dict(obj.get("details") or {}),
                schema_version=int(obj.get("schema_version", EVENT_SCHEMA_VERSION)),
            )
        except (KeyError, TypeError) as exc:
            raise ValueError(f"malformed event record: {exc}") from exc

    def human(self) -> str:
        """One-line human rendering used by ``blucap logs`` and the journal."""
        who = self.camera_id or "-"
        detail = " ".join(f"{k}={_compact(v)}" for k, v in self.details.items())
        return f"{self.severity:<8} {self.category:<24} {who:<14} {detail}"


def _compact(value: Any) -> str:
    """Render a detail value compactly for one-line human output."""
    if isinstance(value, float):
        return f"{value:.3f}".rstrip("0").rstrip(".")
    if isinstance(value, (dict, list, tuple)):
        return json.dumps(value, separators=(",", ":"), default=_json_fallback)
    return str(value)


def _json_fallback(value: Any) -> Any:
    """Serialise values json does not handle natively (Path, StrEnum, sets)."""
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, StrEnum):
        return str(value)
    if isinstance(value, (set, frozenset)):
        return sorted(value)
    return repr(value)


class EventLog:
    """Fan-out event sink owned by the engine for its whole lifetime.

    A single instance serves the engine. A session attaches its own
    ``events.ndjson`` for the duration of the recording via
    :meth:`attach_session`; the engine-wide rotated file and the journald mirror
    receive everything regardless.

    :meth:`emit` is thread-safe: the metrics reader thread and the asyncio loop
    both use it. It never raises on an I/O error -- losing the ability to write
    a log line must not take down a recording -- and instead degrades to the
    remaining sinks and reports the failure once.
    """

    def __init__(
        self,
        *,
        engine_log_path: Path | None = None,
        max_bytes: int = 64 * 1024 * 1024,
        backups: int = 5,
        journald_mirror: bool = True,
        stderr_stream: TextIO | None = None,
    ) -> None:
        """Create the engine event log.

        Args:
            engine_log_path: Size-rotated engine-wide event file. None disables
                that sink (used in tests).
            max_bytes: Rotate the engine file once it exceeds this size.
            backups: How many rotated engine files to keep.
            journald_mirror: Mirror events to stderr with syslog priority
                prefixes so journald records them at matching severity.
            stderr_stream: Override the mirror stream; defaults to ``sys.stderr``.
        """
        self._lock = threading.Lock()
        self._seq = 0
        self._engine_log_path = engine_log_path
        self._max_bytes = max_bytes
        self._backups = backups
        self._journald_mirror = journald_mirror
        self._stderr = stderr_stream if stderr_stream is not None else sys.stderr

        self._engine_fh: TextIO | None = None
        self._engine_size = 0
        self._session_fh: TextIO | None = None
        self._session_id: str | None = None
        self._session_path: Path | None = None
        self._listeners: list[Callable[[Event], None]] = []
        self._io_errors = 0
        self._closed = False

        if self._engine_log_path is not None:
            self._open_engine_log()

    # ---------------------------------------------------------------- sinks

    def _open_engine_log(self) -> None:
        """Open (creating parents) the engine-wide rotated event file."""
        assert self._engine_log_path is not None
        try:
            self._engine_log_path.parent.mkdir(parents=True, exist_ok=True)
            self._engine_fh = self._engine_log_path.open("a", encoding="utf-8")
            self._engine_size = self._engine_log_path.stat().st_size
        except OSError as exc:
            self._engine_fh = None
            self._warn_once(f"cannot open engine event log {self._engine_log_path}: {exc}")

    def _rotate_engine_log_locked(self) -> None:
        """Roll the engine event file over. Caller must hold ``self._lock``."""
        assert self._engine_log_path is not None
        if self._engine_fh is not None:
            try:
                self._engine_fh.close()
            except OSError:
                pass
            self._engine_fh = None
        try:
            for index in range(self._backups - 1, 0, -1):
                src = self._engine_log_path.with_suffix(self._engine_log_path.suffix + f".{index}")
                dst = self._engine_log_path.with_suffix(self._engine_log_path.suffix + f".{index + 1}")
                if src.exists():
                    os.replace(src, dst)
            if self._backups > 0:
                os.replace(
                    self._engine_log_path,
                    self._engine_log_path.with_suffix(self._engine_log_path.suffix + ".1"),
                )
            else:
                self._engine_log_path.unlink(missing_ok=True)
        except OSError as exc:
            self._warn_once(f"engine event log rotation failed: {exc}")
        self._open_engine_log()

    def attach_session(self, session_id: str, events_path: Path) -> None:
        """Route subsequent events to a session's append-only ``events.ndjson``.

        Args:
            session_id: Session identifier stamped into every event.
            events_path: Destination file; parents are created if needed.

        Raises:
            OSError: If the session event file cannot be created. Unlike the
                engine-wide sink this *is* fatal, because a session without an
                event log cannot be verified and must not be started.
        """
        with self._lock:
            self._close_session_locked()
            events_path.parent.mkdir(parents=True, exist_ok=True)
            self._session_fh = events_path.open("a", encoding="utf-8")
            self._session_id = session_id
            self._session_path = events_path

    def detach_session(self) -> None:
        """Stop routing events to the session file and flush it."""
        with self._lock:
            self._close_session_locked()

    def _close_session_locked(self) -> None:
        """Close the session sink. Caller must hold ``self._lock``."""
        if self._session_fh is not None:
            try:
                self._session_fh.flush()
                os.fsync(self._session_fh.fileno())
                self._session_fh.close()
            except OSError:
                pass
        self._session_fh = None
        self._session_id = None
        self._session_path = None

    @property
    def session_id(self) -> str | None:
        """Session currently attached, if any."""
        return self._session_id

    # ------------------------------------------------------------ listeners

    def add_listener(self, callback: Callable[[Event], None]) -> None:
        """Register a fan-out callback (used by the event socket server).

        The callback runs inline on the emitting thread and must not block. It
        is wrapped so that an exception in a listener can never disturb the
        emitting code path.
        """
        with self._lock:
            self._listeners.append(callback)

    def remove_listener(self, callback: Callable[[Event], None]) -> None:
        """Unregister a previously added fan-out callback."""
        with self._lock:
            try:
                self._listeners.remove(callback)
            except ValueError:
                pass

    # ----------------------------------------------------------------- emit

    def emit(
        self,
        category: Category,
        severity: Severity,
        details: Mapping[str, Any] | None = None,
        *,
        camera_id: str | None = None,
        session_id: str | None = None,
    ) -> Event:
        """Record one event to every sink and return it.

        Missing mandatory detail keys are filled with ``None`` and reported
        rather than raised: a malformed event is a bug worth surfacing, but not
        worth aborting a recording for. :func:`validate_event_details` gives the
        test suite the strict view.

        Args:
            category: Event category.
            severity: Event severity.
            details: Category-specific payload.
            camera_id: Camera the event is attributable to, if any.
            session_id: Override the attached session id (rarely needed).

        Returns:
            The emitted, immutable :class:`Event`.
        """
        payload: dict[str, Any] = dict(details or {})
        missing = validate_event_details(category, payload)
        if missing:
            for key in missing:
                payload[key] = None
            payload["_missing_detail_keys"] = list(missing)

        with self._lock:
            self._seq += 1
            event = Event(
                seq=self._seq,
                ts_real_ns=time.clock_gettime_ns(time.CLOCK_REALTIME),
                ts_mono_ns=time.clock_gettime_ns(time.CLOCK_MONOTONIC),
                severity=severity,
                category=category,
                session_id=session_id if session_id is not None else self._session_id,
                camera_id=camera_id,
                details=payload,
            )
            line = event.to_json()
            self._write_locked(line)
            listeners = list(self._listeners)

        if self._journald_mirror:
            self._mirror_to_journal(event)

        for callback in listeners:
            try:
                callback(event)
            except Exception:  # noqa: BLE001 -- a listener must never break emit
                self._warn_once("event listener raised; continuing")

        return event

    def _write_locked(self, line: str) -> None:
        """Append ``line`` to both file sinks. Caller must hold ``self._lock``."""
        record = line + "\n"
        if self._session_fh is not None:
            try:
                self._session_fh.write(record)
                self._session_fh.flush()
            except OSError as exc:
                self._warn_once(f"session event log write failed: {exc}")

        if self._engine_fh is not None:
            try:
                self._engine_fh.write(record)
                self._engine_fh.flush()
                self._engine_size += len(record)
                if self._engine_size >= self._max_bytes:
                    self._rotate_engine_log_locked()
            except OSError as exc:
                self._warn_once(f"engine event log write failed: {exc}")

    def _mirror_to_journal(self, event: Event) -> None:
        """Write the event to stderr with a syslog priority prefix.

        Under systemd this lands in the journal at matching severity without any
        libsystemd dependency.
        """
        priority = SYSLOG_PRIORITY[event.severity]
        try:
            self._stderr.write(f"<{priority}>blucap {event.human()}\n")
            self._stderr.flush()
        except (OSError, ValueError):
            # stderr can be closed during shutdown; never let that propagate.
            pass

    def _warn_once(self, message: str) -> None:
        """Report an internal logging failure without recursing into emit()."""
        self._io_errors += 1
        if self._io_errors <= 3:
            try:
                self._stderr.write(f"<3>blucap eventlog: {message}\n")
                self._stderr.flush()
            except (OSError, ValueError):
                pass

    # ---------------------------------------------------------------- close

    def close(self) -> None:
        """Flush and close every file sink. Idempotent."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._close_session_locked()
            if self._engine_fh is not None:
                try:
                    self._engine_fh.flush()
                    self._engine_fh.close()
                except OSError:
                    pass
                self._engine_fh = None

    def __enter__(self) -> EventLog:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()


def read_events(path: Path) -> Iterable[Event]:
    """Parse an ``events.ndjson`` file, skipping malformed or partial lines.

    A session killed by power loss can leave a truncated final line; that must
    not stop ``blucap verify`` or ``blucap logs`` from reading everything before
    it.

    Args:
        path: File to read.

    Yields:
        Each successfully parsed :class:`Event`, in file order.
    """
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                yield Event.from_dict(json.loads(line))
            except (ValueError, json.JSONDecodeError):
                continue
