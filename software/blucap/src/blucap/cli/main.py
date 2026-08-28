"""``blucap`` command-line client.

Human-readable tables by default, ``--json`` everywhere, and exit codes that
compose into a shift script::

    blucap doctor --full || exit 1        # refuse to start a shift on a bad rig
    blucap start --note "route 7 morning"
    ...
    blucap stop
    blucap verify $SESSION                # non-zero if the data is not usable

Exit codes:

==  ================================================
0   success / clean
1   general failure (including doctor FAIL)
2   usage or configuration error
3   verify: session is tainted
4   verify: session failed a threshold
5   verify: session unreadable
6   engine unavailable
==  ================================================
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Final, TextIO

from blucap.cli.client import EngineClient, EngineError, EngineUnavailable, stream_events
from blucap.config import ConfigError, load_config
from blucap.events import Category, Event, Severity
from blucap.reports.verify import EXIT_FAILED, EXIT_TAINTED, EXIT_UNREADABLE
from blucap.session import SessionStore, parse_since, utc_iso
from blucap.version import __version__

__all__ = ["main", "build_parser"]

EXIT_OK: Final[int] = 0
EXIT_FAILURE: Final[int] = 1
EXIT_USAGE: Final[int] = 2
EXIT_ENGINE_UNAVAILABLE: Final[int] = 6

_COLOR = {
    "OK": "\033[32m",
    "CLEAN": "\033[32m",
    "WARN": "\033[33m",
    "TAINTED": "\033[33m",
    "DEGRADED": "\033[35m",
    "FAILED": "\033[31m",
    "ERROR": "\033[31m",
    "CRITICAL": "\033[1;31m",
    "RESET": "\033[0m",
    "DIM": "\033[2m",
    "BOLD": "\033[1m",
}


def _use_color(stream: TextIO) -> bool:
    """Whether to emit ANSI colour on this stream."""
    if os.environ.get("NO_COLOR"):
        return False
    return hasattr(stream, "isatty") and stream.isatty()


def _paint(text: str, key: str, *, enabled: bool) -> str:
    """Colourise ``text`` with the palette entry ``key`` when enabled."""
    if not enabled:
        return text
    code = _COLOR.get(key.upper())
    return f"{code}{text}{_COLOR['RESET']}" if code else text


def _emit_json(payload: Any) -> None:
    """Print a JSON document to stdout."""
    json.dump(payload, sys.stdout, indent=2, default=str)
    sys.stdout.write("\n")


def _table(rows: list[list[str]], headers: list[str]) -> str:
    """Render a fixed-width table.

    Args:
        rows: Row cells, already stringified.
        headers: Column headers.

    Returns:
        The rendered table, without a trailing newline.
    """
    if not rows:
        return "  (none)"
    widths = [len(h) for h in headers]
    for row in rows:
        for index, cell in enumerate(row):
            if index < len(widths):
                widths[index] = max(widths[index], len(cell))
    lines = ["  " + "  ".join(h.ljust(widths[i]) for i, h in enumerate(headers))]
    lines.append("  " + "  ".join("-" * widths[i] for i in range(len(headers))))
    for row in rows:
        lines.append("  " + "  ".join(str(cell).ljust(widths[i]) for i, cell in enumerate(row)))
    return "\n".join(lines)


def _fmt(value: Any, spec: str = "", dash: str = "-") -> str:
    """Format a possibly-None value, rendering None as a dash."""
    if value is None:
        return dash
    if spec:
        try:
            return format(value, spec)
        except (TypeError, ValueError):
            return str(value)
    return str(value)


def _human_bytes(size: float | int | None) -> str:
    """Render a byte count in human units."""
    if size is None:
        return "-"
    value = float(size)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(value) < 1024.0 or unit == "TB":
            return f"{value:.1f}{unit}" if unit != "B" else f"{int(value)}B"
        value /= 1024.0
    return f"{value:.1f}TB"


def _human_duration(seconds: float | None) -> str:
    """Render a duration compactly (``1h02m``, ``3m07s``, ``12.4s``)."""
    if seconds is None:
        return "-"
    if seconds < 60:
        return f"{seconds:.1f}s"
    minutes, secs = divmod(int(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours}h{minutes:02d}m"
    return f"{minutes}m{secs:02d}s"


# ------------------------------------------------------------------ commands


def _resolve_sockets(args: argparse.Namespace) -> tuple[Path, Path]:
    """Determine the control and event socket paths.

    Explicit ``--socket`` wins, then the config file, then the built-in default.
    Falling back rather than failing means the CLI works on a machine that has
    no ``/etc/blucap/config.yaml`` at all, which is the normal case for an
    operator laptop talking to a locally running simulate engine.
    """
    if args.socket is not None:
        control = Path(args.socket)
        return control, control.parent / "events.sock"
    try:
        config = load_config(args.config)
        return config.runtime.control_socket, config.runtime.event_socket
    except ConfigError:
        return Path("/run/blucap/control.sock"), Path("/run/blucap/events.sock")


def cmd_start(args: argparse.Namespace) -> int:
    """``blucap start`` -- begin a recording session."""
    control, _events = _resolve_sockets(args)
    # Starting is the slowest control operation: six pipelines must be built and
    # reach PLAYING, and an encoder preroll at 1920x1536 is not instant. Measured
    # at ~35 s for two software-encoded cameras in simulate mode, so the default
    # 30 s timeout is too tight and would report a failure for a start that is
    # actually succeeding.
    with EngineClient(control, timeout=180.0) as client:
        result = client.call("start", note=args.note, cameras=args.cameras)
    if args.json:
        _emit_json(result)
    else:
        print(f"started session {result['session_id']}")
        print(f"  path: {result.get('path')}")
    return EXIT_OK


def cmd_stop(args: argparse.Namespace) -> int:
    """``blucap stop`` -- finalise the active session."""
    control, _events = _resolve_sockets(args)
    with EngineClient(control, timeout=60.0) as client:
        summary = client.call("stop")
    if args.json:
        _emit_json(summary)
        return EXIT_OK

    color = _use_color(sys.stdout)
    verdict = str(summary.get("verdict", "unknown")).upper()
    print(f"stopped session {summary.get('session_id')}")
    print(f"  duration : {_human_duration(summary.get('duration_s'))}")
    print(f"  reason   : {summary.get('stop_reason')}")
    print(f"  segments : {summary.get('segments')}")
    print(f"  verdict  : {_paint(verdict, verdict, enabled=color)}")
    totals = summary.get("per_camera_totals") or {}
    if totals:
        rows = [
            [
                cid,
                str(t.get("frames_recorded", 0)),
                str(t.get("drops_total", 0)),
                str(t.get("restarts", 0)),
                str(t.get("final_health", "-")),
            ]
            for cid, t in sorted(totals.items())
        ]
        print(_table(rows, ["camera", "frames", "drops", "restarts", "health"]))
    if summary.get("tainted_ranges"):
        print(f"  {_paint('tainted ranges: ' + str(len(summary['tainted_ranges'])), 'WARN', enabled=color)}")
    return EXIT_OK


def _render_status(status: dict[str, Any], *, color: bool) -> str:
    """Render a status document as a human dashboard."""
    engine = status.get("engine", {})
    session = status.get("session", {})
    disk = status.get("disk", {})
    clock = status.get("clock", {})
    system = status.get("system", {})
    sync = status.get("sync", {})

    health = str(engine.get("health", "?")).upper()
    lines = [
        f"{_paint('blucap', 'BOLD', enabled=color)} {engine.get('version')}  "
        f"[{engine.get('mode')}]  state={engine.get('state')}  "
        f"health={_paint(health, health, enabled=color)}  "
        f"up={_human_duration(engine.get('uptime_s'))}"
    ]

    if session.get("recording"):
        lines.append(
            f"recording {session.get('session_id')}  segments={session.get('segments')}  "
            f"note={session.get('note') or '-'}"
        )
    else:
        lines.append("idle (no session recording)")

    rows = []
    for camera_id, camera in sorted((status.get("cameras") or {}).items()):
        camera_health = str(camera.get("health", "-")).upper()
        rows.append(
            [
                camera_id,
                str(camera.get("state", "-")),
                _paint(camera_health, camera_health, enabled=color),
                _fmt(camera.get("fps_1s"), ".0f"),
                _fmt(camera.get("fps_60s"), ".1f"),
                str(camera.get("frames_recorded", 0)),
                str(camera.get("drops_total", 0)),
                _fmt(camera.get("last_frame_age_ms"), ".0f"),
                _fmt(camera.get("segment")),
            ]
        )
    lines.append(
        _table(rows, ["camera", "state", "health", "fps", "fps60", "frames", "drops", "age_ms", "seg"])
    )

    # Serial sensors get their own table rather than extra camera rows: the
    # columns that matter are different (clock drift and residual, not fps and
    # spread) and an IMU listed as a camera reads as a broken camera.
    sensors = status.get("sensors") or {}
    if sensors:
        sensor_rows = []
        for sensor_id, item in sorted(sensors.items()):
            fit = item.get("time_fit") or {}
            residual = fit.get("residual_p95_ns")
            extra = ""
            if item.get("fix_name") is not None:
                extra = f"{item['fix_name']}/{_fmt(item.get('num_sv'), 'd')}sv"
            sensor_rows.append(
                [
                    sensor_id,
                    _fmt(item.get("rate_hz"), ".2f"),
                    str(item.get("samples", 0)),
                    str(item.get("counter_gaps", 0)),
                    _fmt(item.get("last_sample_age_ms"), ".0f"),
                    _fmt(fit.get("drift_ppm"), "+.2f"),
                    _fmt(residual / 1e6 if residual is not None else None, ".2f"),
                    extra or "-",
                ]
            )
        lines.append("")
        lines.append(
            _table(
                sensor_rows,
                ["sensor", "rate_hz", "samples", "gaps", "age_ms", "drift_ppm", "resid_p95_ms", "fix"],
            )
        )

    spread = sync.get("max_spread_us")
    lines.append(
        f"sync    : state={sync.get('state', '?')}  max_spread="
        f"{_fmt(spread, '.0f')} us  mean={_fmt(sync.get('mean_spread_us'), '.0f')} us"
    )
    disk_level = str(disk.get("level", "ok")).upper()
    lines.append(
        f"disk    : {_fmt(disk.get('free_gb'), '.1f')} GB free "
        f"[{_paint(disk_level, 'OK' if disk_level == 'OK' else disk_level, enabled=color)}]  "
        f"~{_fmt(disk.get('est_minutes_left'), '.0f')} min left"
    )
    zones = status.get("thermal", {}).get("zones") or {}
    if zones:
        hottest = max(zones.items(), key=lambda kv: kv[1])
        temps = "  ".join(f"{k}={v:.1f}C" for k, v in sorted(zones.items()))
        lines.append(f"thermal : hottest {hottest[0]}={hottest[1]:.1f}C")
        lines.append(f"          {_paint(temps, 'DIM', enabled=color)}")
    lines.append(
        f"system  : cpu={_fmt(system.get('cpu_util_pct'), '.0f')}%  "
        f"gpu={_fmt(system.get('gpu_util_pct'), '.0f')}%  "
        f"enc={_fmt(system.get('encoder_util_pct'), '.0f')}%  "
        f"ram={_fmt(system.get('ram_used_mb'), '.0f')}MB  "
        f"[{system.get('metrics_provider')}"
        f"{' DEGRADED' if system.get('metrics_degraded') else ''}]"
    )
    synced = clock.get("synchronized")
    badge = "SYNCED" if synced else "UNSYNCED"
    lines.append(
        f"clock   : {_paint(badge, 'OK' if synced else 'WARN', enabled=color)}  "
        f"trust={clock.get('trust')}  source={clock.get('source')}"
    )
    return "\n".join(lines)


def cmd_status(args: argparse.Namespace) -> int:
    """``blucap status [--watch]`` -- live engine status."""
    control, events = _resolve_sockets(args)
    if not args.watch:
        with EngineClient(control) as client:
            status = client.call("status")
        if args.json:
            _emit_json(status)
        else:
            print(_render_status(status, color=_use_color(sys.stdout)))
        return EXIT_OK

    # --watch streams the engine's own 2 s status frames rather than polling, so
    # the display cadence matches the engine's sampling exactly.
    color = _use_color(sys.stdout)
    try:
        for frame in stream_events(events, timeout=5.0):
            if frame.get("type") != "status":
                continue
            status = frame.get("status", {})
            if args.json:
                _emit_json(status)
                continue
            sys.stdout.write("\033[2J\033[H" if color else "\n" + "=" * 80 + "\n")
            print(_render_status(status, color=color))
            sys.stdout.flush()
    except KeyboardInterrupt:
        return EXIT_OK
    return EXIT_OK


def cmd_sessions(args: argparse.Namespace) -> int:
    """``blucap sessions`` -- list recorded sessions."""
    control, _events = _resolve_sockets(args)
    try:
        with EngineClient(control) as client:
            sessions = client.call("sessions", limit=args.limit)
    except EngineUnavailable:
        # Sessions live on disk, so this is answerable without the engine. An
        # operator inspecting a rig after a crash should not be blocked by a
        # stopped service.
        config = load_config(args.config)
        sessions = [s.to_dict() for s in SessionStore(config.storage.root).list_summaries(limit=args.limit)]

    if args.json:
        _emit_json(sessions)
        return EXIT_OK

    color = _use_color(sys.stdout)
    rows = []
    for session in sessions:
        verdict = str(session.get("verdict", "?")).upper()
        rows.append(
            [
                session.get("session_id", "?"),
                _fmt(utc_iso(session.get("started_real_ns")), dash="-")[:19],
                _human_duration(session.get("duration_s")),
                str(session.get("mode", "-")),
                str(len(session.get("cameras") or [])),
                str(session.get("segments", 0)),
                str(session.get("frames", 0)),
                str(session.get("drops", 0)),
                _human_bytes(session.get("bytes_on_disk")),
                _paint(verdict, verdict, enabled=color),
                (session.get("note") or "")[:28],
            ]
        )
    print(
        _table(
            rows,
            ["session", "started (UTC)", "dur", "mode", "cams", "segs", "frames", "drops", "size", "verdict", "note"],
        )
    )
    return EXIT_OK


def cmd_verify(args: argparse.Namespace) -> int:
    """``blucap verify SESSION`` -- produce and evaluate the sync report."""
    from blucap.reports.verify import VerifyError, verdict_exit_code, verify_session, write_sync_report

    control, _events = _resolve_sockets(args)
    report: dict[str, Any] | None = None
    try:
        with EngineClient(control, timeout=120.0) as client:
            report = client.call("verify", session_id=args.session)
    except EngineUnavailable:
        config = load_config(args.config)
        store = SessionStore(config.storage.root)
        try:
            paths = store.paths(args.session)
        except ValueError as exc:
            print(f"blucap verify: {exc}", file=sys.stderr)
            return EXIT_USAGE
        try:
            report = verify_session(paths.root)
            write_sync_report(paths.sync_report, report)
        except VerifyError as exc:
            print(f"blucap verify: {exc}", file=sys.stderr)
            return EXIT_UNREADABLE

    assert report is not None
    if args.json:
        _emit_json(report)
        return verdict_exit_code(report)

    color = _use_color(sys.stdout)
    verdict = str(report.get("verdict", "?")).upper()
    print(f"session  : {report.get('session_id')}")
    print(f"mode     : {report.get('mode')}   duration: {_human_duration(report.get('duration_s'))}")
    print(f"started  : {report.get('started_iso')}")
    print(f"complete : {report.get('complete')}   stop reason: {report.get('stop_reason')}")
    clock = report.get("clock") or {}
    print(
        f"clock    : trust_at_start={clock.get('trust_at_start')} "
        f"ever_unsynchronized={clock.get('ever_unsynchronized')}"
    )

    rows = []
    for camera_id, camera in sorted((report.get("per_camera") or {}).items()):
        rows.append(
            [
                camera_id,
                str(camera.get("frames_recorded", 0)),
                str(camera.get("frames_from_sidecars", 0)),
                str(camera.get("drops_total", 0)),
                str(camera.get("drops_seq_gap", 0)),
                str(camera.get("drops_count_shortfall", 0)),
                _fmt(camera.get("measured_fps"), ".2f"),
                _fmt(camera.get("median_offset_us"), ".0f"),
                str(camera.get("restarts", 0)),
                str(camera.get("final_health", "-")),
            ]
        )
    print()
    print(
        _table(
            rows,
            ["camera", "frames", "sidecar", "drops", "seq_gap", "shortfall", "fps", "off_us", "rst", "health"],
        )
    )

    per_sensor = report.get("per_sensor") or {}
    if per_sensor:
        sensor_rows = []
        for sensor_id, item in sorted(per_sensor.items()):
            totals = item.get("totals") or {}
            fit = totals.get("final_time_fit") or {}
            residual = fit.get("residual_p95_ns")
            declared = item.get("samples_recorded")
            counted = item.get("samples_from_sidecars", 0)
            sensor_rows.append(
                [
                    sensor_id,
                    item.get("kind", "-"),
                    str(counted),
                    # The independent recount beside what the engine claimed: a
                    # disagreement here is the fault that matters most.
                    str(declared) if declared is not None else "-",
                    str(totals.get("counter_gaps", "-")),
                    _fmt(item.get("measured_hz"), ".2f"),
                    _fmt(fit.get("drift_ppm"), "+.2f"),
                    _fmt(residual / 1e6 if residual is not None else None, ".2f"),
                    str(len(item.get("fit_epochs_seen") or [])),
                ]
            )
        print()
        print(
            _table(
                sensor_rows,
                ["sensor", "kind", "sidecar", "manifest", "gaps", "hz", "drift_ppm",
                 "resid_p95_ms", "epochs"],
            )
        )

    spread = report.get("spread") or {}
    print()
    print(
        f"spread   : max={_fmt(spread.get('max_us'), '.0f')} us  "
        f"mean={_fmt(spread.get('mean_us'), '.0f')} us  "
        f"p99={_fmt(spread.get('p99_us'), '.0f')} us  "
        f"(warn {spread.get('warn_threshold_us')} / fail {spread.get('fail_threshold_us')})"
    )
    print(
        f"           over warn: {spread.get('samples_over_warn', 0)}  "
        f"over fail: {spread.get('samples_over_fail', 0)}  of {spread.get('samples', 0)} samples"
    )

    segments = report.get("segments") or []
    by_verdict: dict[str, int] = {}
    for segment in segments:
        by_verdict[segment.get("verdict", "?")] = by_verdict.get(segment.get("verdict", "?"), 0) + 1
    print(f"segments : {len(segments)}  " + "  ".join(f"{k}={v}" for k, v in sorted(by_verdict.items())))

    tainted = report.get("tainted_ranges") or []
    if tainted:
        print()
        print(f"tainted ranges ({len(tainted)}):")
        for rng in tainted[:10]:
            print(
                f"  {utc_iso(rng.get('start_real_ns'))} -> {utc_iso(rng.get('end_real_ns'))}  "
                f"{rng.get('reason')}  cameras={rng.get('cameras')}"
            )

    drops = report.get("drop_events") or []
    if drops:
        print()
        print(f"drop events ({len(drops)}, first 15):")
        for drop in drops[:15]:
            print(
                f"  {drop.get('iso')}  {drop.get('camera_id'):<14} seg={_fmt(drop.get('segment')):<4} "
                f"gap={drop.get('gap_size')}  {drop.get('source')}"
            )

    for failure in report.get("failures") or []:
        print(_paint(f"FAIL  {failure}", "FAILED", enabled=color))
    for taint in report.get("taints") or []:
        print(_paint(f"TAINT {taint}", "WARN", enabled=color))
    for warning in report.get("warnings") or []:
        print(_paint(f"WARN  {warning}", "WARN", enabled=color))

    print()
    print(f"verdict  : {_paint(verdict, verdict, enabled=color)}")
    return verdict_exit_code(report)


def cmd_doctor(args: argparse.Namespace) -> int:
    """``blucap doctor [--full]`` -- rig diagnostics."""
    from blucap.reports.doctor import LIVE_CAPTURE_SECONDS, run_doctor

    report: dict[str, Any] | None = None
    control, _events = _resolve_sockets(args)

    if args.capture_baseline:
        from blucap.engine.preflight import save_baseline
        from blucap.platform_info import collect_platform_info
        from blucap.reports.doctor import sync_baseline_from_live

        config = load_config(args.config)
        sync_block = None
        if args.full:
            # Capturing the timing baseline requires actually measuring the rig,
            # so --capture-baseline --full runs the live capture first. Without
            # --full only the software stack is recorded.
            print(f"measuring rig timing baseline ({int(LIVE_CAPTURE_SECONDS)} s live capture)...")
            measured = run_doctor(config, full=True, simulate=args.simulate)
            live = measured.get("live_capture") or {}
            if live.get("ran"):
                sync_block = sync_baseline_from_live(live)
            else:
                print(
                    f"  warning: live capture did not run ({live.get('error')}); "
                    "recording the software baseline only",
                    file=sys.stderr,
                )
        document = save_baseline(
            config.baseline.path, collect_platform_info(), note=args.note, sync=sync_block
        )
        if args.json:
            _emit_json(document)
        else:
            print(f"captured known-good baseline to {config.baseline.path}")
            for key, value in document["baseline_fields"].items():
                print(f"  {key:<20} {value}")
            if sync_block:
                print("  timing baseline (arrival offset from slot median):")
                for camera_id, offset in sorted(sync_block["per_camera_offset_us"].items()):
                    print(f"    {camera_id:<20} {offset:+9.1f} us")
                print(
                    f"    spread max {sync_block['spread_us']['max']:.0f} us -- future "
                    "'doctor --full' runs compare against these offsets, not an absolute threshold"
                )
        return EXIT_OK

    # Prefer the engine so that doctor observes the same process environment the
    # recordings run in; fall back to running locally when it is stopped.
    try:
        with EngineClient(control, timeout=120.0) as client:
            report = client.call("doctor", full=args.full)
    except EngineUnavailable:
        try:
            config = load_config(args.config)
        except ConfigError as exc:
            print(f"blucap doctor: {exc}", file=sys.stderr)
            return EXIT_USAGE
        report = run_doctor(config, full=args.full, simulate=args.simulate)

    assert report is not None
    if args.json:
        _emit_json(report)
        return EXIT_OK if report.get("passed") else EXIT_FAILURE

    color = _use_color(sys.stdout)
    print(f"blucap doctor ({report.get('mode')})  version {report.get('blucap_version')}")
    print()
    rows = []
    for check in report.get("checks") or []:
        if check["passed"]:
            status = _paint("PASS", "OK", enabled=color)
        elif check["fatal"]:
            status = _paint("FAIL", "FAILED", enabled=color)
        else:
            status = _paint("WARN", "WARN", enabled=color)
        rows.append([status, check["name"], check["summary"][:96]])
    print(_table(rows, ["result", "check", "detail"]))

    live = report.get("live_capture")
    if live and live.get("ran"):
        print()
        print(f"live capture ({live['seconds']:.0f} s, all cameras):")
        live_rows = []
        for camera_id, stats in sorted((live.get("per_camera") or {}).items()):
            live_rows.append(
                [
                    camera_id,
                    f"{stats['frames']}/{stats['expected_frames']}",
                    _fmt(stats.get("measured_fps"), ".2f"),
                    _fmt(stats.get("median_period_us"), ".1f"),
                    _fmt(stats.get("deviation_ppm"), "+.0f"),
                    str(stats.get("seq_gaps", 0)),
                ]
            )
        print(_table(live_rows, ["camera", "frames", "fps", "period_us", "ppm", "gaps"]))
        spread = live.get("spread") or {}
        print(
            f"  inter-camera spread: max={_fmt(spread.get('max_us'), '.0f')} us  "
            f"mean={_fmt(spread.get('mean_us'), '.0f')} us  "
            f"(warn {spread.get('warn_threshold_us')} / fail {spread.get('fail_threshold_us')})"
        )

    print()
    overall = "PASS" if report.get("passed") else "FAIL"
    print(f"overall: {_paint(overall, 'OK' if report.get('passed') else 'FAILED', enabled=color)}")
    return EXIT_OK if report.get("passed") else EXIT_FAILURE


def cmd_rm(args: argparse.Namespace) -> int:
    """``blucap rm SESSION`` -- delete a session after confirmation."""
    control, _events = _resolve_sockets(args)
    if not args.yes:
        if not sys.stdin.isatty():
            print(
                "blucap rm: refusing to delete without confirmation; pass --yes for scripted use",
                file=sys.stderr,
            )
            return EXIT_USAGE
        answer = input(f"permanently delete session {args.session} and all its video? [y/N] ")
        if answer.strip().lower() not in ("y", "yes"):
            print("aborted")
            return EXIT_OK
    try:
        with EngineClient(control) as client:
            result = client.call("rm", session_id=args.session, confirm=True)
    except EngineUnavailable:
        config = load_config(args.config)
        store = SessionStore(config.storage.root)
        try:
            freed = store.remove(args.session)
        except (ValueError, FileNotFoundError, OSError) as exc:
            print(f"blucap rm: {exc}", file=sys.stderr)
            return EXIT_FAILURE
        result = {"session_id": args.session, "freed_bytes": freed}
    if args.json:
        _emit_json(result)
    else:
        print(f"removed {result['session_id']} ({_human_bytes(result.get('freed_bytes'))} freed)")
    return EXIT_OK


def cmd_export_mcap(args: argparse.Namespace) -> int:
    """``blucap export-mcap SESSION`` -- remux a session into MCAP."""
    control, _events = _resolve_sockets(args)
    try:
        with EngineClient(control, timeout=3600.0) as client:
            result = client.call(
                "export_mcap", session_id=args.session, cameras=args.cameras, output=args.output
            )
    except EngineUnavailable:
        from blucap.export.mcap_export import export_session

        config = load_config(args.config)
        store = SessionStore(config.storage.root)
        paths = store.paths(args.session)
        result = export_session(
            paths.root, Path(args.output) if args.output else None, cameras=args.cameras
        ).to_dict()

    if args.json:
        _emit_json(result)
        return EXIT_OK
    print(f"exported {result['output_path']}")
    print(f"  messages: {result['total_messages']}  in {result['duration_s']:.1f}s")
    for camera_id, count in sorted((result.get("per_camera_messages") or {}).items()):
        print(f"    {camera_id:<16} {count}")
    for sensor_id, count in sorted((result.get("per_sensor_messages") or {}).items()):
        print(f"    {sensor_id:<16} {count}  (sensor)")
    for warning in result.get("warnings") or []:
        print(f"  WARN {warning}")
    return EXIT_OK


def _event_matches(event: Event, args: argparse.Namespace, min_rank: int, since_ns: int | None) -> bool:
    """Whether an event passes the ``blucap logs`` filters."""
    if event.severity.rank < min_rank:
        return False
    if args.camera and event.camera_id != args.camera:
        return False
    if args.session and event.session_id != args.session:
        return False
    if args.category and not any(str(event.category).startswith(c) for c in args.category):
        return False
    if since_ns is not None and event.ts_real_ns < since_ns:
        return False
    return True


def cmd_logs(args: argparse.Namespace) -> int:
    """``blucap logs`` -- read or follow the operational event log."""
    try:
        min_rank = Severity(args.severity.upper()).rank
    except ValueError:
        print(
            f"blucap logs: unknown severity {args.severity!r}; expected one of "
            f"{[s.value for s in Severity]}",
            file=sys.stderr,
        )
        return EXIT_USAGE

    since_ns = None
    if args.since:
        try:
            since_ns = parse_since(args.since)
        except ValueError as exc:
            print(f"blucap logs: {exc}", file=sys.stderr)
            return EXIT_USAGE

    color = _use_color(sys.stdout)

    def _print(event: Event) -> None:
        if args.json:
            sys.stdout.write(event.to_json() + "\n")
            sys.stdout.flush()
            return
        timestamp = (utc_iso(event.ts_real_ns) or "")[:23]
        severity = _paint(f"{event.severity:<8}", str(event.severity), enabled=color)
        camera = event.camera_id or "-"
        details = " ".join(
            f"{k}={json.dumps(v, default=str) if isinstance(v, (dict, list)) else v}"
            for k, v in event.details.items()
            if not k.startswith("_")
        )
        print(f"{timestamp} {severity} {str(event.category):<24} {camera:<14} {details}")

    # Historical events come from files; --follow additionally streams live.
    control, events_socket = _resolve_sockets(args)
    if not args.follow or args.since or args.session:
        for event in _read_historical_events(args):
            if _event_matches(event, args, min_rank, since_ns):
                _print(event)
        if not args.follow:
            return EXIT_OK

    try:
        for frame in stream_events(events_socket, timeout=5.0):
            if frame.get("type") != "event":
                continue
            try:
                event = Event.from_dict(frame["event"])
            except (ValueError, KeyError):
                continue
            if _event_matches(event, args, min_rank, since_ns):
                _print(event)
    except EngineUnavailable as exc:
        print(f"blucap logs: {exc}", file=sys.stderr)
        return EXIT_ENGINE_UNAVAILABLE
    except KeyboardInterrupt:
        return EXIT_OK
    return EXIT_OK


def _read_historical_events(args: argparse.Namespace) -> list[Event]:
    """Read events from disk: a specific session, or the engine-wide log."""
    from blucap.events import read_events

    try:
        config = load_config(args.config)
    except ConfigError:
        return []

    paths: list[Path] = []
    if args.session:
        try:
            paths.append(SessionStore(config.storage.root).paths(args.session).events)
        except ValueError:
            return []
    else:
        engine_log = config.runtime.engine_event_log
        for index in range(config.runtime.engine_event_log_backups, 0, -1):
            rotated = engine_log.with_suffix(engine_log.suffix + f".{index}")
            if rotated.exists():
                paths.append(rotated)
        if engine_log.exists():
            paths.append(engine_log)

    collected: list[Event] = []
    for path in paths:
        if path.exists():
            collected.extend(read_events(path))
    return collected


# -------------------------------------------------------------------- parser


def build_parser() -> argparse.ArgumentParser:
    """Construct the ``blucap`` argument parser."""
    parser = argparse.ArgumentParser(
        prog="blucap",
        description="blucap -- camera data collection client. Talks to blucap-engine over a Unix socket.",
        epilog=(
            "shift workflow:\n"
            "  blucap doctor --full        # verify the rig before the shift\n"
            "  blucap start --note '...'   # begin recording\n"
            "  blucap status --watch       # live dashboard\n"
            "  blucap stop                 # finalise\n"
            "  blucap verify SESSION       # non-zero exit if the data is not usable\n"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--version", action="version", version=f"blucap {__version__}")

    # The global options are attached to every subcommand as well as to the root
    # parser, so both `blucap --json status` and `blucap status --json` work.
    # argparse otherwise accepts them only before the subcommand, and
    # `blucap status --json` -- which is what anyone actually types -- fails with
    # "unrecognized arguments". Since the same dest is reused, a value given in
    # either position lands in the same attribute; argparse resolves the
    # subcommand's default last, so the subparser default must be SUPPRESS to
    # avoid clobbering a value given before the subcommand.
    common = argparse.ArgumentParser(add_help=False)
    for target, suppress in ((parser, False), (common, True)):
        default: Any = argparse.SUPPRESS if suppress else None
        target.add_argument(
            "--config", type=Path, default=default, help="path to config.yaml"
        )
        target.add_argument(
            "--socket", type=Path, default=default, help="override the control socket path"
        )
        target.add_argument(
            "--json",
            action="store_true",
            default=argparse.SUPPRESS if suppress else False,
            help="emit JSON instead of a human table",
        )

    sub = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")

    p_start = sub.add_parser("start", help="begin a recording session", parents=[common])
    p_start.add_argument("--note", default=None, help="operator note recorded in the manifest")
    p_start.add_argument("--camera", dest="cameras", action="append", default=None, help="record only this camera (repeatable)")
    p_start.set_defaults(func=cmd_start)

    p_stop = sub.add_parser("stop", help="finalise the active session", parents=[common])
    p_stop.set_defaults(func=cmd_stop)

    p_status = sub.add_parser("status", help="show engine status", parents=[common])
    p_status.add_argument("--watch", action="store_true", help="stream the engine's 2 s status frames")
    p_status.set_defaults(func=cmd_status)

    p_sessions = sub.add_parser("sessions", help="list recorded sessions", parents=[common])
    p_sessions.add_argument("--limit", type=int, default=None, help="show at most this many")
    p_sessions.set_defaults(func=cmd_sessions)

    p_verify = sub.add_parser("verify", help="verify a session and write sync_report.json", parents=[common])
    p_verify.add_argument("session", help="session id")
    p_verify.set_defaults(func=cmd_verify)

    p_doctor = sub.add_parser("doctor", help="diagnose the rig", parents=[common])
    p_doctor.add_argument("--full", action="store_true", help="also run a 10 s live capture on all cameras")
    p_doctor.add_argument("--simulate", action="store_true", help="skip hardware-only checks")
    p_doctor.add_argument(
        "--capture-baseline",
        action="store_true",
        help="record the current software stack as the known-good baseline",
    )
    p_doctor.add_argument("--note", default=None, help="note stored with a captured baseline")
    p_doctor.set_defaults(func=cmd_doctor)

    p_rm = sub.add_parser("rm", help="delete a session", parents=[common])
    p_rm.add_argument("session", help="session id")
    p_rm.add_argument("--yes", action="store_true", help="skip the confirmation prompt")
    p_rm.set_defaults(func=cmd_rm)

    p_export = sub.add_parser("export-mcap", help="remux a session into MCAP for Foxglove", parents=[common])
    p_export.add_argument("session", help="session id")
    p_export.add_argument("--camera", dest="cameras", action="append", default=None, help="export only this camera")
    p_export.add_argument("--output", default=None, help="output path (default: <session>/<id>.mcap)")
    p_export.set_defaults(func=cmd_export_mcap)

    p_logs = sub.add_parser("logs", help="read or follow the operational event log", parents=[common])
    p_logs.add_argument("--follow", "-f", action="store_true", help="stream live events")
    p_logs.add_argument("--severity", default="DEBUG", help="minimum severity (DEBUG/INFO/WARN/ERROR/CRITICAL)")
    p_logs.add_argument("--category", action="append", default=None, help="filter by category prefix (repeatable)")
    p_logs.add_argument("--camera", default=None, help="filter by camera id")
    p_logs.add_argument("--session", default=None, help="read a specific session's events.ndjson")
    p_logs.add_argument("--since", default=None, help="only events after this time (10m, 2h, or ISO-8601)")
    p_logs.set_defaults(func=cmd_logs)

    return parser


def main(argv: list[str] | None = None) -> int:
    """Run the CLI.

    Args:
        argv: Arguments, or None to read ``sys.argv``.

    Returns:
        Process exit code.
    """
    args = build_parser().parse_args(argv)
    try:
        return int(args.func(args))
    except EngineUnavailable as exc:
        print(f"blucap: {exc}", file=sys.stderr)
        return EXIT_ENGINE_UNAVAILABLE
    except EngineError as exc:
        print(f"blucap: {exc}", file=sys.stderr)
        if exc.data:
            print(f"  {json.dumps(exc.data, default=str)}", file=sys.stderr)
        return EXIT_FAILURE
    except ConfigError as exc:
        print(f"blucap: {exc}", file=sys.stderr)
        return EXIT_USAGE
    except KeyboardInterrupt:
        return EXIT_OK
    except BrokenPipeError:
        # Normal when piping into head/less.
        return EXIT_OK


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
