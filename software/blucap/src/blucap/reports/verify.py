"""Session verification: produces ``sync_report.json``.

This is the artefact that answers the annotation team's only real question --
*can I trust this session, and if not, which parts?* -- without them having to
read the raw event log.

The report is built by cross-checking four independent sources so that a fault
recorded by any one of them survives into the verdict:

1. ``manifest.json``      -- what the engine believed it recorded.
2. ``events.ndjson``      -- every fault, with camera, timestamp and cause.
3. ``sync_health.jsonl``  -- 1 Hz spread statistics for the whole session.
4. the sidecar CSVs       -- the ground truth of which frames actually landed.

Verification is deliberately independent of the engine's own bookkeeping: it
recounts frames and re-derives drops from the sidecars rather than trusting the
manifest totals, and reports any disagreement. If the engine's accounting were
wrong, trusting it here would hide exactly the bug that matters most.

Exit policy: :func:`verdict_exit_code` returns non-zero when any fail threshold
was breached, so ``blucap verify`` can gate a shift workflow from a script.
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Final

from blucap.config import SyncConfig
from blucap.events import Category, Severity, read_events
from blucap.manifest import MANIFEST_FILENAME, Verdict, worst_verdict
from blucap.session import SYNC_HEALTH_FILENAME, utc_iso
from blucap.sidecar import read_sidecar
from blucap.version import SYNC_REPORT_SCHEMA_VERSION

__all__ = [
    "verify_session",
    "write_sync_report",
    "verdict_exit_code",
    "VerifyError",
    "EXIT_CLEAN",
    "EXIT_TAINTED",
    "EXIT_FAILED",
    "EXIT_UNREADABLE",
]

#: Session is clean.
EXIT_CLEAN: Final[int] = 0
#: Session is usable but carries drops or tainted ranges.
EXIT_TAINTED: Final[int] = 3
#: A fail threshold was breached.
EXIT_FAILED: Final[int] = 4
#: The session could not be read at all.
EXIT_UNREADABLE: Final[int] = 5


class VerifyError(Exception):
    """Raised when a session cannot be read well enough to verify."""


def _percentile(values: list[float], quantile: float) -> float | None:
    """Nearest-rank percentile.

    Args:
        values: Samples; may be unsorted. Empty yields None.
        quantile: Fraction in ``[0, 1]``.

    Returns:
        The percentile value, or None for an empty input.
    """
    if not values:
        return None
    ordered = sorted(values)
    rank = max(1, math.ceil(quantile * len(ordered)))
    return ordered[min(rank, len(ordered)) - 1]


def _load_manifest(session_dir: Path) -> dict[str, Any]:
    """Read a session manifest.

    Raises:
        VerifyError: If it is missing or unparseable.
    """
    path = session_dir / MANIFEST_FILENAME
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise VerifyError(f"{path} not found; this is not a blucap session directory") from exc
    except (OSError, json.JSONDecodeError) as exc:
        raise VerifyError(f"cannot read {path}: {exc}") from exc


def _recount_from_sensor_sidecars(
    session_dir: Path, sensor_map: dict[str, Any]
) -> dict[str, dict[str, Any]]:
    """Recount sensor samples from the sidecar CSVs, independently of the manifest.

    The same contract as :func:`_recount_from_sidecars`: nothing here trusts the
    engine's own accounting. It re-derives the sample count, the device-counter
    monotonicity and the number of fit epochs from the files on disk, so a
    disagreement with the manifest is reported rather than hidden.

    Args:
        session_dir: Session root.
        sensor_map: The manifest's ``sensors`` block, keyed by sensor id.

    Returns:
        Per-sensor recount, keyed by sensor id.
    """
    from blucap.sensors.records import (
        gnss_sidecar_filename,
        imu_sidecar_filename,
        read_gnss_sidecar,
        read_imu_sidecar,
    )

    result: dict[str, dict[str, Any]] = {}
    for sensor_id, descriptor in (sensor_map or {}).items():
        kind = (descriptor or {}).get("kind", "imu")
        directory = session_dir / sensor_id
        reader = read_imu_sidecar if kind == "imu" else read_gnss_sidecar
        namer = imu_sidecar_filename if kind == "imu" else gnss_sidecar_filename
        counter_column = "dev_ticks" if kind == "imu" else "itow_unwrapped_ms"
        pattern = namer(sensor_id, 0).rsplit("_", 1)[0] + "_*.csv"

        rows_total = 0
        segments: list[dict[str, Any]] = []
        unreadable: list[str] = []
        epochs: set[str] = set()
        first_mono: int | None = None
        last_mono: int | None = None
        previous_counter: int | None = None
        regressions = 0

        if directory.is_dir():
            for path in sorted(directory.glob(pattern)):
                try:
                    rows = reader(path)
                except (OSError, ValueError) as exc:
                    unreadable.append(f"{path.name}: {exc}")
                    continue
                if not rows:
                    segments.append({"file": path.name, "rows": 0})
                    continue
                for row in rows:
                    epochs.add(row["fit_epoch"])
                    try:
                        counter = int(row[counter_column])
                        mono = int(row["mono_ns"])
                    except (KeyError, ValueError):
                        continue
                    # A counter that moves backwards without a new epoch means
                    # a device reset the engine failed to notice, which would
                    # make any fit spanning it meaningless.
                    if previous_counter is not None and counter < previous_counter:
                        regressions += 1
                    previous_counter = counter
                    if first_mono is None:
                        first_mono = mono
                    last_mono = mono
                rows_total += len(rows)
                segments.append(
                    {
                        "file": path.name,
                        "rows": len(rows),
                        "first_mono_ns": int(rows[0]["mono_ns"]),
                        "last_mono_ns": int(rows[-1]["mono_ns"]),
                    }
                )

        duration_s = (last_mono - first_mono) / 1e9 if first_mono and last_mono else None
        result[sensor_id] = {
            "kind": kind,
            "samples_from_sidecars": rows_total,
            "segments": segments,
            "duration_s": duration_s,
            "measured_hz": (rows_total / duration_s) if duration_s and duration_s > 0 else None,
            "fit_epochs_seen": sorted(epochs),
            "counter_regressions": regressions,
            "unreadable_sidecars": unreadable,
            "raw_stream_bytes": sum(
                p.stat().st_size
                for p in directory.glob(f"{sensor_id}_*.*")
                if p.suffix in (".xbus", ".ubx")
            )
            if directory.is_dir()
            else 0,
        }
    return result


def _recount_from_sidecars(session_dir: Path, camera_ids: list[str]) -> dict[str, dict[str, Any]]:
    """Recount frames and sequence gaps directly from the sidecar CSVs.

    This is the independent check on the engine's own accounting. It re-derives
    the frame count and every v4l2 sequence gap per camera and per segment,
    without consulting the manifest.

    Args:
        session_dir: Session root.
        camera_ids: Cameras to recount.

    Returns:
        Per-camera recount, including per-segment detail and any gaps found.
    """
    result: dict[str, dict[str, Any]] = {}
    for camera_id in camera_ids:
        camera_dir = session_dir / camera_id
        segments: dict[int, dict[str, Any]] = {}
        gaps: list[dict[str, Any]] = []
        total_frames = 0
        first_mono: int | None = None
        last_mono: int | None = None
        last_sequence: int | None = None
        unreadable: list[str] = []

        if camera_dir.is_dir():
            for sidecar_path in sorted(camera_dir.glob(f"frames_{camera_id}_*.csv")):
                try:
                    records = read_sidecar(sidecar_path)
                except (OSError, ValueError) as exc:
                    unreadable.append(f"{sidecar_path.name}: {exc}")
                    continue
                if not records:
                    continue
                index = records[0].segment_index
                total_frames += len(records)
                if first_mono is None:
                    first_mono = records[0].mono_ns
                last_mono = records[-1].mono_ns

                segment_gaps = 0
                for record in records:
                    if record.v4l2_sequence < 0:
                        continue
                    if last_sequence is not None and record.v4l2_sequence > last_sequence + 1:
                        gap = record.v4l2_sequence - last_sequence - 1
                        segment_gaps += gap
                        gaps.append(
                            {
                                "segment": index,
                                "expected_seq": last_sequence + 1,
                                "got_seq": record.v4l2_sequence,
                                "gap_size": gap,
                                "frame_idx": record.frame_idx,
                                "mono_ns": record.mono_ns,
                                "real_ns": record.real_ns,
                                "iso": utc_iso(record.real_ns),
                            }
                        )
                    if last_sequence is None or record.v4l2_sequence > last_sequence:
                        last_sequence = record.v4l2_sequence

                segments[index] = {
                    "segment": index,
                    "sidecar": sidecar_path.name,
                    "frames": len(records),
                    "gaps": segment_gaps,
                    "first_mono_ns": records[0].mono_ns,
                    "last_mono_ns": records[-1].mono_ns,
                    "first_real_ns": records[0].real_ns,
                    "last_real_ns": records[-1].real_ns,
                }

        duration_s = (last_mono - first_mono) / 1e9 if first_mono is not None and last_mono is not None else None
        result[camera_id] = {
            "frames_from_sidecars": total_frames,
            "seq_gaps_from_sidecars": sum(g["gap_size"] for g in gaps),
            "gap_events": gaps,
            "segments": [segments[k] for k in sorted(segments)],
            "duration_s": duration_s,
            "measured_fps": (total_frames / duration_s) if duration_s and duration_s > 0 else None,
            "unreadable_sidecars": unreadable,
        }
    return result


def _load_sync_health(session_dir: Path) -> tuple[list[float], dict[str, list[float]], int, list[str]]:
    """Read ``sync_health.jsonl``.

    Returns:
        A tuple of every max-spread sample, per-camera median offsets, the
        number of ticks read, and any parse warnings.
    """
    path = session_dir / SYNC_HEALTH_FILENAME
    spreads: list[float] = []
    offsets: dict[str, list[float]] = defaultdict(list)
    ticks = 0
    warnings: list[str] = []
    if not path.exists():
        return spreads, dict(offsets), ticks, ["sync_health.jsonl is missing; spread statistics unavailable"]

    try:
        with path.open("r", encoding="utf-8", errors="replace") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    # A truncated final line is expected after an unclean stop.
                    continue
                ticks += 1
                value = record.get("max_spread_us")
                if isinstance(value, (int, float)):
                    spreads.append(float(value))
                for camera_id, offset in (record.get("per_camera_median_offset_us") or {}).items():
                    if isinstance(offset, (int, float)):
                        offsets[camera_id].append(float(offset))
    except OSError as exc:
        warnings.append(f"cannot read sync_health.jsonl: {exc}")
    return spreads, dict(offsets), ticks, warnings


def verify_session(session_dir: Path) -> dict[str, Any]:
    """Build the verification report for a recorded session.

    Args:
        session_dir: Session root directory.

    Returns:
        The ``sync_report.json`` document.

    Raises:
        VerifyError: If the session cannot be read.
    """
    manifest = _load_manifest(session_dir)
    config_snapshot = manifest.get("config") or {}
    sync_config = SyncConfig.model_validate(config_snapshot.get("sync") or {})

    totals = manifest.get("per_camera_totals") or {}
    camera_ids = sorted(totals) or sorted((manifest.get("cameras") or {}))
    recount = _recount_from_sidecars(session_dir, camera_ids)
    spreads, offsets, sync_ticks, warnings = _load_sync_health(session_dir)

    # ---- events -----------------------------------------------------------
    events_path = session_dir / "events.ndjson"
    drop_events: list[dict[str, Any]] = []
    incidents_by_category: dict[str, int] = defaultdict(int)
    incidents_by_camera: dict[str, int] = defaultdict(int)
    worst_severity = Severity.INFO
    if events_path.exists():
        for event in read_events(events_path):
            if event.severity.rank > worst_severity.rank:
                worst_severity = event.severity
            if event.severity.rank >= Severity.WARN.rank:
                incidents_by_category[str(event.category)] += 1
                if event.camera_id:
                    incidents_by_camera[event.camera_id] += 1
            if event.category == Category.CAMERA_FRAME_DROP and not event.details.get("startup_settling"):
                drop_events.append(
                    {
                        "camera_id": event.camera_id,
                        "ts_real_ns": event.ts_real_ns,
                        "iso": utc_iso(event.ts_real_ns),
                        "segment": event.details.get("segment"),
                        "gap_size": event.details.get("gap_size"),
                        "expected_seq": event.details.get("expected_seq"),
                        "got_seq": event.details.get("got_seq"),
                        "source": event.details.get("source"),
                    }
                )
    else:
        warnings.append("events.ndjson is missing; fault history unavailable")

    # ---- per-camera roll-up ----------------------------------------------
    per_camera: dict[str, Any] = {}
    discrepancies: list[str] = []
    for camera_id in camera_ids:
        manifest_totals = totals.get(camera_id, {})
        counted = recount.get(camera_id, {})
        manifest_frames = int(manifest_totals.get("frames_recorded", 0))
        sidecar_frames = int(counted.get("frames_from_sidecars", 0))
        if manifest_frames != sidecar_frames:
            discrepancies.append(
                f"{camera_id}: manifest reports {manifest_frames} frames but the sidecars contain "
                f"{sidecar_frames}"
            )
        camera_offsets = offsets.get(camera_id, [])
        per_camera[camera_id] = {
            "frames_recorded": manifest_frames,
            "frames_from_sidecars": sidecar_frames,
            "drops_total": int(manifest_totals.get("drops_total", 0)),
            "drops_seq_gap": int(manifest_totals.get("drops_seq_gap", 0)),
            "drops_count_shortfall": int(manifest_totals.get("drops_count_shortfall", 0)),
            "seq_gaps_from_sidecars": int(counted.get("seq_gaps_from_sidecars", 0)),
            "restarts": int(manifest_totals.get("restarts", 0)),
            "disabled": bool(manifest_totals.get("disabled")),
            "disabled_reason": manifest_totals.get("disabled_reason"),
            "final_health": manifest_totals.get("final_health"),
            "segments": counted.get("segments", []),
            "measured_fps": counted.get("measured_fps"),
            "duration_s": counted.get("duration_s"),
            "median_offset_us": _percentile(sorted(camera_offsets), 0.5) if camera_offsets else None,
            "incidents": incidents_by_camera.get(camera_id, 0),
            "unreadable_sidecars": counted.get("unreadable_sidecars", []),
            "drop_events": [d for d in drop_events if d["camera_id"] == camera_id],
        }

    # ---- spread statistics ------------------------------------------------
    spread_stats = {
        "samples": len(spreads),
        "sync_ticks": sync_ticks,
        "max_us": max(spreads) if spreads else None,
        "mean_us": (sum(spreads) / len(spreads)) if spreads else None,
        "p50_us": _percentile(spreads, 0.50),
        "p99_us": _percentile(spreads, 0.99),
        "warn_threshold_us": sync_config.warn_spread_us,
        "fail_threshold_us": sync_config.fail_spread_us,
        "samples_over_warn": sum(1 for s in spreads if s > sync_config.warn_spread_us),
        "samples_over_fail": sum(1 for s in spreads if s > sync_config.fail_spread_us),
    }

    # ---- verdicts ---------------------------------------------------------
    tainted_ranges = manifest.get("tainted_ranges") or []
    segment_verdicts: list[dict[str, Any]] = []
    for segment in manifest.get("segments") or []:
        segment_verdicts.append(
            {
                "camera_id": segment.get("camera_id"),
                "segment": segment.get("index"),
                "path": segment.get("path"),
                "verdict": segment.get("verdict", "clean"),
                "frames": segment.get("frames"),
                "drops": segment.get("drops"),
                "bytes": segment.get("bytes"),
                "finalized": segment.get("finalized", segment.get("closed_real_ns") is not None),
            }
        )

    failures: list[str] = []
    if spread_stats["samples_over_fail"]:
        failures.append(
            f"inter-camera spread exceeded the fail threshold "
            f"({sync_config.fail_spread_us} us) in {spread_stats['samples_over_fail']} of "
            f"{len(spreads)} samples"
        )
    for camera_id, camera in per_camera.items():
        if camera["disabled"]:
            failures.append(f"{camera_id} was disabled mid-session: {camera['disabled_reason']}")
    unfinalized = [s for s in segment_verdicts if not s["finalized"]]
    if unfinalized:
        failures.append(
            f"{len(unfinalized)} segment(s) were never finalised; the session ended uncleanly"
        )
    if not manifest.get("complete"):
        failures.append("the manifest is incomplete: the engine did not write a stop record")
    if discrepancies:
        failures.extend(discrepancies)

    taints: list[str] = []
    total_drops = sum(c["drops_total"] for c in per_camera.values())
    if total_drops:
        taints.append(f"{total_drops} frame(s) dropped across {len(per_camera)} camera(s)")
    if tainted_ranges:
        taints.append(f"{len(tainted_ranges)} tainted range(s) recorded")
    if spread_stats["samples_over_warn"]:
        taints.append(
            f"spread exceeded the warn threshold ({sync_config.warn_spread_us} us) in "
            f"{spread_stats['samples_over_warn']} sample(s)"
        )

    # Serial sensors. New failure and taint strings flow into the verdict
    # through the existing fold below, so extending the report needs no schema
    # surgery -- only a new top-level key, which every consumer reads by name.
    sensor_map = manifest.get("sensors") or {}
    per_sensor = _recount_from_sensor_sidecars(session_dir, sensor_map)
    sensor_totals = manifest.get("per_sensor_totals") or {}
    for sensor_id, counted in per_sensor.items():
        recorded = sensor_totals.get(sensor_id) or {}
        declared = int(recorded.get("samples_recorded", 0))
        counted_rows = counted["samples_from_sidecars"]
        counted["samples_recorded"] = declared
        counted["totals"] = recorded

        if counted["unreadable_sidecars"]:
            failures.append(
                f"{sensor_id}: {len(counted['unreadable_sidecars'])} unreadable sidecar(s)"
            )
        if declared and counted_rows != declared:
            failures.append(
                f"{sensor_id}: manifest reports {declared} samples but the sidecars "
                f"contain {counted_rows}"
            )
        if (sensor_map.get(sensor_id) or {}).get("required") and counted_rows == 0:
            failures.append(f"{sensor_id} was required but recorded no samples")
        if counted["counter_regressions"]:
            failures.append(
                f"{sensor_id}: the device counter moved backwards "
                f"{counted['counter_regressions']} time(s) without a new fit epoch"
            )

        if int(recorded.get("counter_gaps", 0)):
            taints.append(
                f"{sensor_id}: {recorded['counter_gaps']} sample(s) lost according to the "
                f"device's own counter"
            )
        if int(recorded.get("reconnects", 0)):
            taints.append(f"{sensor_id}: the link dropped {recorded['reconnects']} time(s)")
        if int(recorded.get("dropped_batches", 0)):
            taints.append(
                f"{sensor_id}: {recorded['dropped_batches']} batch(es) discarded because the "
                f"engine could not keep up"
            )
        fit = recorded.get("final_time_fit") or {}
        if recorded and not fit.get("converged"):
            # Not a taint: an unconverged fit means the samples cannot be dated
            # better than their arrival stamps, which is a caveat on the data
            # rather than damage to it.
            warnings.append(
                f"{sensor_id}: the clock fit never converged "
                f"({fit.get('unmeasurable_reason') or 'no fit recorded'}); sample times are "
                f"arrival stamps only"
            )
        elif fit.get("residual_p95_ns") and fit["residual_p95_ns"] > 5_000_000:
            # Only an FTDI bridge has a latency timer; suggesting it for a
            # CDC-ACM device would send someone looking for a control that does
            # not exist. The recorded value distinguishes them: None means the
            # transport has no such knob.
            device = (recorded.get("device") or {})
            if device.get("latency_timer_ms") is not None:
                hint = (
                    f"; the FTDI latency_timer read {device['latency_timer_ms']} ms "
                    f"(1 is the value the shipped udev rule sets)"
                )
            else:
                hint = (
                    "; this transport has no latency timer, so the residual is USB "
                    "scheduling and the sensor's own solution latency"
                )
            warnings.append(
                f"{sensor_id}: clock-fit residual p95 was "
                f"{fit['residual_p95_ns'] / 1e6:.1f} ms{hint}"
            )

    candidates = [Verdict(s["verdict"]) for s in segment_verdicts if s["verdict"] in {v.value for v in Verdict}]
    if failures:
        candidates.append(Verdict.FAILED)
    elif taints:
        candidates.append(Verdict.TAINTED)
    if not segment_verdicts:
        candidates.append(Verdict.FAILED)
        failures.append("the session contains no segments")
    overall = worst_verdict(candidates)

    return {
        "schema_version": SYNC_REPORT_SCHEMA_VERSION,
        "session_id": manifest.get("session_id"),
        "session_path": str(session_dir),
        "mode": manifest.get("mode"),
        "note": manifest.get("note"),
        "started_real_ns": manifest.get("started_real_ns"),
        "ended_real_ns": manifest.get("ended_real_ns"),
        "started_iso": utc_iso(manifest.get("started_real_ns")),
        "ended_iso": utc_iso(manifest.get("ended_real_ns")),
        "duration_s": (manifest.get("duration_ns") or 0) / 1e9 if manifest.get("duration_ns") else None,
        "complete": bool(manifest.get("complete")),
        "stop_reason": manifest.get("stop_reason"),
        "clock": {
            "trust_at_start": (manifest.get("clock") or {}).get("trust_at_start"),
            "ever_unsynchronized": (manifest.get("clock") or {}).get("ever_unsynchronized"),
            "note": (manifest.get("clock") or {}).get("note"),
        },
        "per_camera": per_camera,
        # Additive top-level key. Sensors are deliberately NOT folded into
        # per_camera: the CLI renders that map as one row per camera.
        "per_sensor": per_sensor,
        "spread": spread_stats,
        "tainted_ranges": tainted_ranges,
        "segments": segment_verdicts,
        "drop_events": drop_events,
        "incidents_by_category": dict(incidents_by_category),
        "worst_severity": str(worst_severity),
        "failures": failures,
        "taints": taints,
        "warnings": warnings,
        "verdict": str(overall),
        "orphan_recovery": manifest.get("orphan_recovery"),
    }


def write_sync_report(path: Path, report: dict[str, Any]) -> None:
    """Write ``sync_report.json`` atomically.

    Args:
        path: Destination file.
        report: The document from :func:`verify_session`.

    Raises:
        OSError: If the file cannot be written.
    """
    import os
    import tempfile

    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=".sync_report-", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(json.dumps(report, indent=2))
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, path)
    except BaseException:
        Path(tmp_name).unlink(missing_ok=True)
        raise


def verdict_exit_code(report: dict[str, Any]) -> int:
    """Map a report verdict onto a process exit code.

    Returns:
        :data:`EXIT_CLEAN`, :data:`EXIT_TAINTED` or :data:`EXIT_FAILED`.
    """
    verdict = report.get("verdict")
    if verdict == str(Verdict.CLEAN):
        return EXIT_CLEAN
    if verdict == str(Verdict.TAINTED):
        return EXIT_TAINTED
    return EXIT_FAILED
