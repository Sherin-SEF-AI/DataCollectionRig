"""Session manifest: the authoritative record of what was recorded and how.

``manifest.json`` is the one file an annotation team must read to understand a
session. It carries the config snapshot, the exact software versions, the camera
map, the clock trust level, every segment, per-camera frame and drop totals,
incidents, tainted ranges and an overall verdict.

Two properties matter operationally:

* **Atomic saves.** The manifest is rewritten via a temporary file plus
  ``os.replace``, with the directory fsynced. A power cut can therefore leave
  the previous complete manifest or the new complete manifest, never a
  half-written one.
* **Crash visibility.** The manifest is saved on every segment rollover, so a
  session lost to power failure still has a manifest describing everything up to
  the last rollover, and :meth:`Manifest.close_out_orphan` can complete it when
  the engine restarts.
"""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any, Final

from blucap.clocks import ClockSyncState
from blucap.events import Category, Event, Severity
from blucap.version import MANIFEST_SCHEMA_VERSION, __version__

__all__ = ["Verdict", "SegmentRecord", "TaintedRange", "CameraTotals", "Manifest", "MANIFEST_FILENAME"]

MANIFEST_FILENAME: Final[str] = "manifest.json"


class Verdict(StrEnum):
    """Quality verdict for a segment or for the whole session."""

    #: No faults recorded that affect usability.
    CLEAN = "clean"
    #: Usable, but overlapping a tainted range or carrying recorded drops.
    TAINTED = "tainted"
    #: A fail threshold was breached, or a camera died mid-session.
    FAILED = "failed"


#: Ordering used to fold per-segment verdicts into a session verdict.
_VERDICT_RANK: Final[dict[Verdict, int]] = {Verdict.CLEAN: 0, Verdict.TAINTED: 1, Verdict.FAILED: 2}


def worst_verdict(verdicts: list[Verdict]) -> Verdict:
    """Return the most severe verdict in a list, defaulting to ``CLEAN``."""
    if not verdicts:
        return Verdict.CLEAN
    return max(verdicts, key=lambda v: _VERDICT_RANK[v])


@dataclass(slots=True)
class SegmentRecord:
    """One ``splitmuxsink`` output file.

    Attributes:
        camera_id: Owning camera.
        index: Zero-based segment number.
        path: Path relative to the session directory.
        sidecar: Sidecar CSV path relative to the session directory.
        opened_real_ns: CLOCK_REALTIME when the segment was opened.
        opened_mono_ns: CLOCK_MONOTONIC when the segment was opened.
        closed_real_ns: CLOCK_REALTIME when it was finalised, None if the engine
            died before finalising it.
        first_frame_idx: Index of the first frame written to this segment.
        frames: Frames written to this segment.
        drops: Frame drops attributed to this segment.
        bytes: Final file size, filled in at finalisation.
        verdict: Per-segment verdict.
    """

    camera_id: str
    index: int
    path: str
    sidecar: str
    opened_real_ns: int
    opened_mono_ns: int
    closed_real_ns: int | None = None
    closed_mono_ns: int | None = None
    first_frame_idx: int | None = None
    frames: int = 0
    drops: int = 0
    bytes: int | None = None
    verdict: Verdict = Verdict.CLEAN

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe form."""
        return {
            "camera_id": self.camera_id,
            "index": self.index,
            "path": self.path,
            "sidecar": self.sidecar,
            "opened_real_ns": self.opened_real_ns,
            "opened_mono_ns": self.opened_mono_ns,
            "closed_real_ns": self.closed_real_ns,
            "closed_mono_ns": self.closed_mono_ns,
            "first_frame_idx": self.first_frame_idx,
            "frames": self.frames,
            "drops": self.drops,
            "bytes": self.bytes,
            "verdict": str(self.verdict),
            "finalized": self.closed_real_ns is not None,
        }


@dataclass(slots=True)
class TaintedRange:
    """A wall-clock window during which the data must not be trusted.

    Opened when synchronisation spread exceeds ``fail_spread_us``, and closed
    only after spread has stayed below ``warn_spread_us`` for
    ``recover_seconds`` consecutive seconds. An unclosed range at session end is
    closed at the session end timestamp.

    Attributes:
        start_real_ns: Wall-clock start.
        start_mono_ns: Monotonic start, authoritative for correlating with
            frame sidecars.
        end_real_ns: Wall-clock end, None while still open.
        end_mono_ns: Monotonic end, None while still open.
        reason: Why the range was opened, e.g. ``sync_spread_fail``.
        cameras: Cameras implicated, empty meaning all.
        peak_spread_us: Worst spread observed inside the range.
    """

    start_real_ns: int
    start_mono_ns: int
    reason: str
    end_real_ns: int | None = None
    end_mono_ns: int | None = None
    cameras: list[str] = field(default_factory=list)
    peak_spread_us: float | None = None

    @property
    def open(self) -> bool:
        """True while the range has not yet been closed."""
        return self.end_mono_ns is None

    def contains_mono(self, mono_ns: int) -> bool:
        """Whether a monotonic timestamp falls inside this range."""
        if mono_ns < self.start_mono_ns:
            return False
        return self.end_mono_ns is None or mono_ns <= self.end_mono_ns

    def overlaps_mono(self, start_mono_ns: int, end_mono_ns: int | None) -> bool:
        """Whether a monotonic interval intersects this range."""
        range_end = self.end_mono_ns if self.end_mono_ns is not None else float("inf")
        other_end = end_mono_ns if end_mono_ns is not None else float("inf")
        return start_mono_ns <= range_end and self.start_mono_ns <= other_end

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe form."""
        duration_ns = None
        if self.end_mono_ns is not None:
            duration_ns = self.end_mono_ns - self.start_mono_ns
        return {
            "start_real_ns": self.start_real_ns,
            "start_mono_ns": self.start_mono_ns,
            "end_real_ns": self.end_real_ns,
            "end_mono_ns": self.end_mono_ns,
            "duration_ns": duration_ns,
            "reason": self.reason,
            "cameras": list(self.cameras),
            "peak_spread_us": self.peak_spread_us,
            "open": self.open,
        }


@dataclass(slots=True)
class CameraTotals:
    """Per-camera accounting rolled up at session end.

    Attributes:
        camera_id: Logical camera.
        frames_recorded: Buffers observed at the v4l2src source pad.
        drops_seq_gap: Frames lost according to v4l2 sequence gaps.
        drops_count_shortfall: Frames missing per second without a sequence
            gap, indicating loss below the driver's own counter.
        restarts: Pipeline restarts performed by the stall watchdog.
        disabled: Whether the camera was disabled mid-session.
        disabled_reason: Why, if it was.
        segments: Number of segments written.
        first_frame_mono_ns: Monotonic timestamp of the first frame.
        last_frame_mono_ns: Monotonic timestamp of the last frame.
        final_health: Terminal health state.
    """

    camera_id: str
    frames_recorded: int = 0
    frames_encoded: int = 0
    drops_seq_gap: int = 0
    drops_count_shortfall: int = 0
    drops_encoder_backlog: int = 0
    restarts: int = 0
    disabled: bool = False
    disabled_reason: str | None = None
    segments: int = 0
    first_frame_mono_ns: int | None = None
    last_frame_mono_ns: int | None = None
    final_health: str = "OK"

    @property
    def drops_total(self) -> int:
        """All frames lost, by any detection path.

        ``drops_encoder_backlog`` counts frames the sensor delivered but the
        leaky record queue discarded before encoding. They are absent from the
        video exactly like a driver-level loss, so they belong in the total.
        """
        return self.drops_seq_gap + self.drops_count_shortfall + self.drops_encoder_backlog

    @property
    def expected_frames(self) -> int | None:
        """Frames the camera should have produced over its observed lifetime."""
        if self.first_frame_mono_ns is None or self.last_frame_mono_ns is None:
            return None
        return self.frames_recorded + self.drops_total

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe form."""
        duration_ns = None
        if self.first_frame_mono_ns is not None and self.last_frame_mono_ns is not None:
            duration_ns = self.last_frame_mono_ns - self.first_frame_mono_ns
        return {
            "camera_id": self.camera_id,
            "frames_recorded": self.frames_recorded,
            "frames_encoded": self.frames_encoded,
            "drops_seq_gap": self.drops_seq_gap,
            "drops_count_shortfall": self.drops_count_shortfall,
            "drops_encoder_backlog": self.drops_encoder_backlog,
            "drops_total": self.drops_total,
            "restarts": self.restarts,
            "disabled": self.disabled,
            "disabled_reason": self.disabled_reason,
            "segments": self.segments,
            "first_frame_mono_ns": self.first_frame_mono_ns,
            "last_frame_mono_ns": self.last_frame_mono_ns,
            "duration_ns": duration_ns,
            "final_health": self.final_health,
        }


class Manifest:
    """Mutable in-memory manifest, saved atomically to ``manifest.json``.

    Owned by the asyncio loop. All mutation happens there, so no locking is
    required; :meth:`save` is the only method that touches the filesystem.
    """

    def __init__(
        self,
        *,
        session_id: str,
        session_dir: Path,
        mode: str,
        note: str | None,
        config_snapshot: dict[str, Any],
        platform_snapshot: dict[str, Any],
        camera_map: dict[str, dict[str, Any]],
        started_real_ns: int,
        started_mono_ns: int,
        clock_at_start: ClockSyncState,
        encoder_snapshot: dict[str, Any],
    ) -> None:
        """Build a manifest for a session that is starting.

        Args:
            session_id: Session identifier, also the directory name.
            session_dir: Absolute session directory.
            mode: ``hardware`` or ``simulate``.
            note: Free-text operator note supplied to ``start``.
            config_snapshot: Full validated config, JSON-safe.
            platform_snapshot: Output of :func:`collect_platform_info`.
            camera_map: Per-camera descriptor, keyed by camera id.
            started_real_ns: CLOCK_REALTIME at session start.
            started_mono_ns: CLOCK_MONOTONIC at session start.
            clock_at_start: Clock trust assessment at session start.
            encoder_snapshot: Effective encoder settings, including any
                simulate-mode substitution.
        """
        self._path = session_dir / MANIFEST_FILENAME
        self.session_id = session_id
        self.session_dir = session_dir
        self.mode = mode
        self.note = note
        self.config_snapshot = config_snapshot
        self.platform_snapshot = platform_snapshot
        self.camera_map = camera_map
        #: Per-sensor descriptors, keyed by sensor id. Empty when no serial
        #: sensor is enabled, which keeps the manifest shape identical to v1
        #: for a camera-only rig.
        self.sensor_map: dict[str, dict[str, Any]] = {}
        #: Per-sensor recorded totals, filled in at session stop.
        self.sensor_totals: dict[str, dict[str, Any]] = {}
        self.encoder_snapshot = encoder_snapshot
        self.started_real_ns = started_real_ns
        self.started_mono_ns = started_mono_ns
        self.ended_real_ns: int | None = None
        self.ended_mono_ns: int | None = None
        self.stop_reason: str | None = None

        self.clock_at_start = clock_at_start
        self.clock_samples: list[dict[str, Any]] = [clock_at_start.to_dict()]
        self.clock_ever_unsynchronized = not clock_at_start.synchronized

        self.baseline: dict[str, Any] = {"enforced": False, "matched": True, "mismatches": [], "forced": False}
        self.segments: list[SegmentRecord] = []
        self.tainted_ranges: list[TaintedRange] = []
        self.incidents: list[dict[str, Any]] = []
        self.totals: dict[str, CameraTotals] = {cam_id: CameraTotals(cam_id) for cam_id in camera_map}
        self.preflight: dict[str, Any] = {}
        # Camera-clock provenance. capture_timestamps says which clock pts_ns is
        # on; the tsc_offset probes place the driver's own stamps relative to
        # CLOCK_MONOTONIC, measured at start and again at stop so drift is
        # visible rather than assumed away.
        self.capture_timestamps: str = "arrival"
        self.tsc_offset_at_start: dict[str, Any] | None = None
        self.tsc_offset_at_stop: dict[str, Any] | None = None
        self.orphan_recovery: dict[str, Any] | None = None

    # ------------------------------------------------------------- mutation

    def add_segment(self, segment: SegmentRecord) -> None:
        """Record a newly opened segment."""
        self.segments.append(segment)
        totals = self.totals.setdefault(segment.camera_id, CameraTotals(segment.camera_id))
        totals.segments += 1

    def find_segment(self, camera_id: str, index: int) -> SegmentRecord | None:
        """Look up a segment by camera and index."""
        for segment in self.segments:
            if segment.camera_id == camera_id and segment.index == index:
                return segment
        return None

    def open_tainted_range(
        self, *, real_ns: int, mono_ns: int, reason: str, cameras: list[str] | None = None
    ) -> TaintedRange:
        """Open a tainted range, or return the one already open for ``reason``.

        Re-opening is idempotent: a sustained sync failure produces one range,
        not one per second.
        """
        for existing in self.tainted_ranges:
            if existing.open and existing.reason == reason:
                return existing
        rng = TaintedRange(
            start_real_ns=real_ns, start_mono_ns=mono_ns, reason=reason, cameras=list(cameras or [])
        )
        self.tainted_ranges.append(rng)
        return rng

    def close_tainted_ranges(self, *, real_ns: int, mono_ns: int, reason: str | None = None) -> list[TaintedRange]:
        """Close open tainted ranges and return the ones that were closed.

        Args:
            real_ns: Wall-clock close time.
            mono_ns: Monotonic close time.
            reason: Close only ranges opened for this reason; None closes all.

        Returns:
            The ranges that this call closed.
        """
        closed: list[TaintedRange] = []
        for rng in self.tainted_ranges:
            if rng.open and (reason is None or rng.reason == reason):
                rng.end_real_ns = real_ns
                rng.end_mono_ns = mono_ns
                closed.append(rng)
        return closed

    def record_incident(self, event: Event) -> None:
        """Add a WARN-or-worse event to the manifest incident list.

        The manifest keeps a compact summary; ``events.ndjson`` remains the
        complete record, and the manifest points at it by ``seq``.
        """
        if event.severity.rank < Severity.WARN.rank:
            return
        self.incidents.append(
            {
                "seq": event.seq,
                "ts_real_ns": event.ts_real_ns,
                "ts_mono_ns": event.ts_mono_ns,
                "severity": str(event.severity),
                "category": str(event.category),
                "camera_id": event.camera_id,
                "details": dict(event.details),
            }
        )

    def record_clock_sample(self, state: ClockSyncState) -> None:
        """Append a periodic clock sync sample."""
        self.clock_samples.append(state.to_dict())
        if not state.synchronized:
            self.clock_ever_unsynchronized = True

    # -------------------------------------------------------------- verdict

    def compute_segment_verdicts(self) -> None:
        """Assign a verdict to every segment.

        A segment is ``failed`` if its camera was disabled while it was open or
        it was never finalised; ``tainted`` if it carries drops or overlaps a
        tainted range; otherwise ``clean``.
        """
        for segment in self.segments:
            totals = self.totals.get(segment.camera_id)
            overlaps = any(
                rng.overlaps_mono(segment.opened_mono_ns, segment.closed_mono_ns)
                for rng in self.tainted_ranges
            )
            if segment.closed_real_ns is None:
                segment.verdict = Verdict.FAILED
            elif totals is not None and totals.disabled and segment.index == totals.segments - 1:
                segment.verdict = Verdict.FAILED
            elif segment.drops > 0 or overlaps:
                segment.verdict = Verdict.TAINTED
            else:
                segment.verdict = Verdict.CLEAN

    def verdict(self) -> Verdict:
        """Fold segment verdicts and session-level faults into one verdict."""
        self.compute_segment_verdicts()
        verdicts = [segment.verdict for segment in self.segments]
        if any(totals.disabled for totals in self.totals.values()):
            verdicts.append(Verdict.FAILED)
        if any(totals.drops_total > 0 for totals in self.totals.values()):
            verdicts.append(Verdict.TAINTED)
        if self.tainted_ranges:
            verdicts.append(Verdict.TAINTED)
        if not self.segments:
            verdicts.append(Verdict.FAILED)
        return worst_verdict(verdicts)

    # ----------------------------------------------------------------- I/O

    def to_dict(self) -> dict[str, Any]:
        """Full JSON-safe manifest document."""
        verdict = self.verdict()
        duration_ns = None
        if self.ended_mono_ns is not None:
            duration_ns = self.ended_mono_ns - self.started_mono_ns
        return {
            "schema_version": MANIFEST_SCHEMA_VERSION,
            "blucap_version": __version__,
            "session_id": self.session_id,
            "mode": self.mode,
            "note": self.note,
            "started_real_ns": self.started_real_ns,
            "started_mono_ns": self.started_mono_ns,
            "ended_real_ns": self.ended_real_ns,
            "ended_mono_ns": self.ended_mono_ns,
            "duration_ns": duration_ns,
            "stop_reason": self.stop_reason,
            "complete": self.ended_real_ns is not None,
            "platform": self.platform_snapshot,
            "baseline": self.baseline,
            "preflight": self.preflight,
            "config": self.config_snapshot,
            "encoder": self.encoder_snapshot,
            "cameras": self.camera_map,
            "sensors": self.sensor_map,
            "clock": {
                # This string is embedded verbatim into every exported MCAP by
                # mcap_export._provenance_metadata, so it travels with the data
                # and must describe what THIS session actually had.
                "note": (
                    (
                        "A GNSS receiver is attached and its navigation epochs are recorded, "
                        "but NO PPS signal is wired and CLOCK_REALTIME was never disciplined "
                        "from it: GNSS time reaches this host only over USB, so the absolute "
                        "offset it implies carries an unmeasured, strictly positive transport "
                        "latency of order 10 ms. See sensors.<id>.time_fit for the measured "
                        "relationship between each sensor's own counter and CLOCK_MONOTONIC, "
                        "with its stated uncertainty. "
                        if self.sensor_map
                        else "This rig has no GNSS time source. "
                    )
                    + "CLOCK_MONOTONIC (mono_ns) is authoritative for inter-camera and "
                    "cross-sensor synchronisation. CLOCK_REALTIME (real_ns) is only as "
                    "trustworthy as 'trust_at_start' and the samples below indicate."
                ),
                "capture_timestamps": self.capture_timestamps,
                "capture_timestamps_note": (
                    "pts_ns is the driver's hardware capture stamp, rebased by "
                    "GStreamer to running time from stream start. mono_ns is "
                    "CLOCK_MONOTONIC read at the source pad on arrival."
                    if self.capture_timestamps == "hardware"
                    else "pts_ns and mono_ns are both arrival-time quantities; the "
                    "driver's hardware capture stamp was not retained."
                ),
                "tsc_offset_at_start": self.tsc_offset_at_start,
                "tsc_offset_at_stop": self.tsc_offset_at_stop,
                "trust_at_start": str(self.clock_at_start.trust),
                "synchronized_at_start": self.clock_at_start.synchronized,
                "ever_unsynchronized": self.clock_ever_unsynchronized,
                "at_start": self.clock_at_start.to_dict(),
                "samples": self.clock_samples,
            },
            "segments": [segment.to_dict() for segment in self.segments],
            "per_camera_totals": {cam: totals.to_dict() for cam, totals in self.totals.items()},
            "per_sensor_totals": self.sensor_totals,
            "tainted_ranges": [rng.to_dict() for rng in self.tainted_ranges],
            "incidents": self.incidents,
            "orphan_recovery": self.orphan_recovery,
            "verdict": str(verdict),
        }

    def save(self) -> None:
        """Write the manifest atomically.

        Writes to a temporary file in the same directory, fsyncs it, renames it
        over the target and fsyncs the directory. A crash therefore always
        leaves a complete manifest -- either the old one or the new one.

        Raises:
            OSError: If the manifest cannot be written.
        """
        self.session_dir.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(self.to_dict(), indent=2, sort_keys=False)
        fd, tmp_name = tempfile.mkstemp(dir=self.session_dir, prefix=".manifest-", suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(payload)
                handle.write("\n")
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp_name, self._path)
        except BaseException:
            Path(tmp_name).unlink(missing_ok=True)
            raise
        try:
            dir_fd = os.open(self.session_dir, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(dir_fd)
            finally:
                os.close(dir_fd)
        except OSError:
            # Directory fsync is a durability optimisation; its failure must not
            # invalidate a manifest that has already been renamed into place.
            pass

    @property
    def path(self) -> Path:
        """Absolute path of ``manifest.json``."""
        return self._path

    @staticmethod
    def load(session_dir: Path) -> dict[str, Any]:
        """Read a manifest document from disk.

        Args:
            session_dir: Session directory containing ``manifest.json``.

        Returns:
            The parsed document.

        Raises:
            FileNotFoundError: If there is no manifest.
            ValueError: If the manifest is not valid JSON.
        """
        path = session_dir / MANIFEST_FILENAME
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path} is not valid JSON: {exc}") from exc


def close_out_orphan(
    session_dir: Path, *, reason: str, now_real_ns: int, now_mono_ns: int
) -> dict[str, Any] | None:
    """Finalise a session directory left behind by an engine crash or restart.

    A manifest with ``complete: false`` means the engine died while recording.
    On the next start the engine closes that session out rather than leaving it
    ambiguous: the final segment of every camera is marked ``failed``, a tainted
    range covering it is opened and closed, and the session verdict becomes
    ``tainted`` at best.

    Args:
        session_dir: The orphaned session directory.
        reason: Stop reason to record, e.g. ``engine_restart``.
        now_real_ns: CLOCK_REALTIME at recovery.
        now_mono_ns: CLOCK_MONOTONIC at recovery. Note this belongs to the *new*
            boot's monotonic timeline, so it is recorded for provenance only and
            never used to bound the recovered session's monotonic ranges.

    Returns:
        The updated manifest document, or None if the directory holds no
        manifest or the session was already complete.

    Raises:
        OSError: If the manifest cannot be rewritten.
    """
    path = session_dir / MANIFEST_FILENAME
    if not path.exists():
        return None
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if document.get("complete"):
        return None

    segments = document.get("segments") or []
    # The last segment of each camera was open when the engine died.
    last_by_camera: dict[str, dict[str, Any]] = {}
    for segment in segments:
        camera = segment.get("camera_id")
        if camera is None:
            continue
        current = last_by_camera.get(camera)
        if current is None or segment.get("index", -1) > current.get("index", -1):
            last_by_camera[camera] = segment

    unfinalized: list[str] = []
    end_mono_candidates: list[int] = []
    for segment in segments:
        if segment.get("closed_real_ns") is None:
            segment["verdict"] = str(Verdict.FAILED)
            segment["finalized"] = False
            unfinalized.append(f"{segment.get('camera_id')}#{segment.get('index')}")
        opened = segment.get("opened_mono_ns")
        closed = segment.get("closed_mono_ns")
        if isinstance(closed, int):
            end_mono_candidates.append(closed)
        elif isinstance(opened, int):
            end_mono_candidates.append(opened)

    # Bound the recovered session on the old boot's monotonic timeline: using
    # the current CLOCK_MONOTONIC would be meaningless across a reboot.
    started_mono = document.get("started_mono_ns") or 0
    end_mono = max(end_mono_candidates) if end_mono_candidates else started_mono

    for segment in last_by_camera.values():
        if segment.get("verdict") == str(Verdict.CLEAN):
            segment["verdict"] = str(Verdict.TAINTED)

    tainted = document.setdefault("tainted_ranges", [])
    tainted.append(
        {
            "start_real_ns": document.get("started_real_ns"),
            "start_mono_ns": started_mono,
            "end_real_ns": now_real_ns,
            "end_mono_ns": end_mono,
            "duration_ns": None,
            "reason": f"unclean_shutdown:{reason}",
            "cameras": sorted(last_by_camera),
            "peak_spread_us": None,
            "open": False,
            "note": (
                "The engine did not finalise this session. Segments listed in "
                "orphan_recovery.unfinalized_segments were open at the time and are "
                "playable only up to their last complete fMP4 fragment."
            ),
        }
    )

    document["ended_real_ns"] = now_real_ns
    document["ended_mono_ns"] = end_mono
    document["stop_reason"] = reason
    document["complete"] = True
    document["verdict"] = str(Verdict.FAILED if unfinalized else Verdict.TAINTED)
    document["orphan_recovery"] = {
        "recovered": True,
        "reason": reason,
        "recovered_at_real_ns": now_real_ns,
        "recovered_at_mono_ns": now_mono_ns,
        "unfinalized_segments": unfinalized,
        "note": (
            "Session closed out by a later engine start; the recording process died "
            "without writing a stop record."
        ),
    }

    fd, tmp_name = tempfile.mkstemp(dir=session_dir, prefix=".manifest-", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(json.dumps(document, indent=2))
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, path)
    except BaseException:
        Path(tmp_name).unlink(missing_ok=True)
        raise
    return document
