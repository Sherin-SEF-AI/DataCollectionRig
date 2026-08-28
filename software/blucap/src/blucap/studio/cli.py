"""Command line for BluCap Studio.

Two subcommands, both headless so they run over SSH and in CI:

``sessions``
    List what is on disk with each session's verdict and health, so you can see
    which recording is worth opening before opening it.

``extract``
    Decode a window into a portable frame dataset. ``--auto-window`` picks the
    window rather than making you find one by hand: it scores every candidate on
    GNSS speed and fix quality, because a dataset extracted from the ten minutes
    the vehicle spent parked is not useful, and that is what the start and end of
    a real drive look like.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from blucap.studio import __version__
from blucap.studio.data.catalog import Catalog, SessionInfo
from blucap.studio.data.extract import (
    DEFAULT_JPEG_QUALITY,
    WindowSpec,
    extract,
    plan_extraction,
)
from blucap.studio.data.frames import load_camera_tables
from blucap.studio.data.sensors import (
    GnssSample,
    SensorTable,
    load_gnss_table,
    load_imu_table,
)

__all__ = ["main", "build_parser"]

#: Frames scored per candidate window when auto-selecting.
_DEFAULT_COUNT = 1000


def _fmt(value: object | None, spec: str = "") -> str:
    """Render a value, or a dash when it is absent. Never substitutes zero."""
    if value is None:
        return "-"
    return format(value, spec)


def cmd_sessions(args: argparse.Namespace) -> int:
    """List sessions with verdict, duration and health."""
    catalog = Catalog([Path(args.root)] if args.root else None)
    if not catalog.roots:
        print("no session directories found", file=sys.stderr)
        return 1

    sessions = catalog.list_sessions()
    if not sessions:
        print(f"no sessions under {', '.join(str(r) for r in catalog.roots)}", file=sys.stderr)
        return 1

    print(f"{'session':34s} {'verdict':8s} {'dur':>8s} {'cams':>5s} {'segs':>6s} {'bad':>4s}  state")
    for info in sessions:
        if not info.is_readable:
            print(f"{info.session_id:34s} {'UNREAD':8s} {'-':>8s} {'-':>5s} {'-':>6s} {'-':>4s}  {info.error}")
            continue
        bad = len(info.unhealthy_segments)
        state = info.stop_reason or "-"
        if info.ever_unsynchronized:
            state += " clock-lost"
        print(
            f"{info.session_id:34s} {info.verdict:8s} "
            f"{_fmt(info.duration_s, '.1f'):>8s} {len(info.cameras):5d} "
            f"{len(info.segments):6d} {bad:4d}  {state}"
        )
    return 0


def _score_windows(
    gnss: SensorTable,
    start_mono_ns: int,
    end_mono_ns: int,
    window_ns: int,
) -> list[tuple[float, int, float, float]]:
    """Score candidate windows on motion and fix quality.

    A good extraction window has the vehicle actually moving with a solid fix.
    Returns ``(score, window_start_mono_ns, mean_kmh, fix_fraction)`` sorted best
    first. Score is mean speed weighted by fix quality, so a fast stretch with a
    degraded fix loses to a slightly slower one with clean positioning.
    """
    scored: list[tuple[float, int, float, float]] = []
    cursor = start_mono_ns
    while cursor + window_ns <= end_mono_ns:
        samples = [s for s in gnss.window(cursor, cursor + window_ns) if isinstance(s, GnssSample)]
        if samples:
            speeds = [s.ground_speed_ms for s in samples if s.ground_speed_ms is not None]
            fixes = sum(1 for s in samples if s.fix_type == 3 and s.fix_ok)
            fraction = fixes / len(samples)
            if speeds:
                mean_kmh = (sum(speeds) / len(speeds)) * 3.6
                scored.append((mean_kmh * fraction, cursor, mean_kmh, fraction))
        cursor += window_ns // 2  # half-window hop, so a good stretch is not straddled
    scored.sort(reverse=True)
    return scored


def _auto_window(
    info: SessionInfo,
    tables: dict,
    reference_camera: str,
    count: int,
) -> int:
    """Choose a start frame index over the liveliest stretch of the drive.

    Falls back to the middle of the recording when there is no GNSS to score
    with -- the middle is past the startup settle and before any shutdown, which
    is the best guess available without position data.
    """
    reference = tables[reference_camera]
    if len(reference) <= count:
        return reference.entries[0].frame_idx

    gnss = load_gnss_table(info.paths)
    if len(gnss) < 2:
        middle = (len(reference) - count) // 2
        return reference.entries[middle].frame_idx

    window_ns = int(count / 30.0 * 1e9)
    first, last = reference.first_mono_ns, reference.last_mono_ns
    assert first is not None and last is not None
    scored = _score_windows(gnss, first, last, window_ns)
    if not scored:
        middle = (len(reference) - count) // 2
        return reference.entries[middle].frame_idx

    _, best_mono, mean_kmh, fraction = scored[0]
    entry = reference.nearest_to_mono(best_mono)
    assert entry is not None
    print(
        f"auto-window: t={(best_mono - first) / 1e9:.0f}s into the recording, "
        f"mean {mean_kmh:.1f} km/h, {fraction * 100:.0f}% 3D fix"
    )
    return entry.frame_idx


def cmd_extract(args: argparse.Namespace) -> int:
    """Decode a window into a frame dataset."""
    catalog = Catalog([Path(args.root)] if args.root else None)
    info = catalog.find(args.session)
    if info is None:
        print(f"no session matching {args.session!r}", file=sys.stderr)
        return 1
    if not info.is_readable:
        print(f"{info.session_id}: {info.error}", file=sys.stderr)
        return 1
    if not info.cameras:
        print(f"{info.session_id}: manifest lists no cameras", file=sys.stderr)
        return 1

    reference = args.reference or info.default_reference_camera
    if reference is None or reference not in info.cameras:
        print(
            f"reference camera {reference!r} not in session; "
            f"have {', '.join(sorted(info.cameras))}",
            file=sys.stderr,
        )
        return 1

    print(f"session {info.session_id}  verdict={info.verdict}  reference={reference}")
    devices = {cid: cam.device for cid, cam in info.cameras.items() if cam.device}
    tables = load_camera_tables(info.paths, info.cameras, devices=devices)
    if reference not in tables:
        print(f"no sidecars for reference camera {reference}", file=sys.stderr)
        return 1
    for camera_id, table in sorted(tables.items()):
        print(f"  {camera_id:14s} {len(table):7d} frames")

    start = args.start
    if start is None:
        start = _auto_window(info, tables, reference, args.count)

    spec = WindowSpec(
        reference_camera=reference,
        start_frame_idx=start,
        count=args.count,
        jpeg_quality=args.quality,
    )
    try:
        plan = plan_extraction(info, tables, spec)
    except (KeyError, ValueError) as exc:
        print(f"cannot plan extraction: {exc}", file=sys.stderr)
        return 1

    print(
        f"window: {reference} frames {start}..{start + args.count - 1}, "
        f"{plan.duration_s:.3f} s, {plan.total_frames} stills from "
        f"{plan.segment_files} segment files"
    )

    if args.dry_run:
        for camera_id, camera_plan in sorted(plan.cameras.items()):
            segments = ", ".join(f"{index:05d}" for index in camera_plan.segments)
            print(f"  {camera_id:14s} {len(camera_plan.entries):5d} frames  segments {segments}")
        return 0

    output = Path(args.output)
    imu = load_imu_table(info.paths) if "imu0" in info.sensors else None
    gnss = load_gnss_table(info.paths) if "gnss0" in info.sensors else None

    def report(label: str, done: int, total: int) -> None:
        print(f"  [{done}/{total}] {label}", flush=True)

    result = extract(plan, tables, output, imu=imu, gnss=gnss, progress=report)

    print(f"\nwrote {result.total_written} stills to {output}")
    for camera_id in sorted(result.written):
        missing = result.missing.get(camera_id, 0)
        suffix = f"  ({missing} MISSING)" if missing else ""
        print(f"  {camera_id:14s} {result.written[camera_id]:5d}{suffix}")

    if result.pairing_issues:
        affected = [issue for issue in result.pairing_issues if issue.affects_extraction]
        headline = (
            f"{len(affected)} of {len(result.pairing_issues)} affect this window"
            if affected
            else f"{len(result.pairing_issues)} found, none affecting this window"
        )
        print(f"\nvideo/sidecar count mismatches: {headline}")
        for issue in result.pairing_issues:
            print(f"  {issue.describe()}")
    if result.errors:
        for camera_id, message in sorted(result.errors.items()):
            print(f"  ERROR {camera_id}: {message}", file=sys.stderr)

    return 0 if result.ok else 2


def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser."""
    parser = argparse.ArgumentParser(
        prog="blucap-studio",
        description="Inspect and extract from recorded BluCap sessions.",
    )
    parser.add_argument("--version", action="version", version=f"blucap-studio {__version__}")
    parser.add_argument("--root", help="session directory (default: search the usual roots)")
    sub = parser.add_subparsers(dest="command", required=True)

    listing = sub.add_parser("sessions", help="list sessions with their verdicts")
    listing.set_defaults(func=cmd_sessions)

    extractor = sub.add_parser("extract", help="decode a window into a frame dataset")
    extractor.add_argument("session", help="session id, or any unique substring of one")
    extractor.add_argument(
        "-o", "--output", required=True, help="destination directory for the dataset"
    )
    extractor.add_argument(
        "-n", "--count", type=int, default=_DEFAULT_COUNT, help="frames per camera"
    )
    extractor.add_argument(
        "-s",
        "--start",
        type=int,
        default=None,
        help="first reference frame index; omit to auto-select the liveliest window",
    )
    extractor.add_argument("-r", "--reference", default=None, help="reference camera")
    extractor.add_argument(
        "-q", "--quality", type=int, default=DEFAULT_JPEG_QUALITY, help="JPEG quality"
    )
    extractor.add_argument(
        "--dry-run", action="store_true", help="show the plan without decoding"
    )
    extractor.set_defaults(func=cmd_extract)
    return parser


def main(argv: list[str] | None = None) -> int:
    """Entry point.

    Args:
        argv: Argument vector, defaulting to ``sys.argv[1:]``.

    Returns:
        Process exit status.
    """
    args = build_parser().parse_args(argv)
    try:
        return int(args.func(args))
    except KeyboardInterrupt:
        print("\ninterrupted", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
