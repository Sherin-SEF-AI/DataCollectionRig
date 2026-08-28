"""``blucap-engine`` entry point.

Parses arguments, loads and validates the configuration, then hands control to
:class:`blucap.engine.engine.Engine`. Everything that can fail before the
asyncio loop starts -- a bad config, an unreadable baseline -- fails here with a
clear message and a non-zero exit, because systemd's ``Restart=on-failure``
would otherwise restart the engine into the same misconfiguration forever.
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import os
import sys
from pathlib import Path

from blucap.config import ConfigError, load_config
from blucap.logging_setup import configure_logging
from blucap.version import __version__

__all__ = ["main", "build_parser"]


def build_parser() -> argparse.ArgumentParser:
    """Construct the argument parser for ``blucap-engine``."""
    parser = argparse.ArgumentParser(
        prog="blucap-engine",
        description="blucap recording engine: owns all capture, serves the control socket.",
        epilog=(
            "The engine is normally started by systemd:\n"
            "  sudo systemctl start blucap-engine\n"
            "Run it directly only for development or with --simulate."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--version", action="version", version=f"blucap {__version__}")
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="path to config.yaml (default: $BLUCAP_CONFIG or /etc/blucap/config.yaml)",
    )
    parser.add_argument(
        "--simulate",
        action="store_true",
        help=(
            "run without capture hardware: videotestsrc replaces v4l2src and x264enc replaces "
            "the NVIDIA encoder, with identical caps (1920x1536 UYVY 30/1)"
        ),
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help=(
            "start even if the software stack differs from the recorded known-good baseline; "
            "the mismatch is logged as a WARN incident and recorded in the manifest"
        ),
    )
    parser.add_argument(
        "--socket-group",
        default="blucap",
        help="group that should own the control and event sockets (default: blucap)",
    )
    parser.add_argument(
        "--log-level",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        default=None,
        help="override the configured log level",
    )
    parser.add_argument(
        "--log-json", action="store_true", help="emit logs as JSON objects instead of human text"
    )
    parser.add_argument(
        "--inject-drops",
        metavar="CAM:RATE",
        action="append",
        default=[],
        help=(
            "fault injection: withhold one frame observation in RATE for camera CAM, "
            "producing a genuine v4l2 sequence gap that the production detector finds. "
            "Repeatable. Example: --inject-drops front_wide:100"
        ),
    )
    parser.add_argument(
        "--inject-spread",
        type=int,
        default=0,
        metavar="US",
        help=(
            "fault injection: add US microseconds of timestamp skew to every camera except the "
            "first, to drive the sync monitor past its warn/fail thresholds"
        ),
    )
    return parser


def _parse_injections(values: list[str]) -> dict[str, int]:
    """Parse ``--inject-drops CAM:RATE`` arguments.

    Args:
        values: Raw argument strings.

    Returns:
        Camera id to "one in N" rate.

    Raises:
        SystemExit: If an argument is malformed.
    """
    result: dict[str, int] = {}
    for value in values:
        camera, separator, rate = value.partition(":")
        if not separator or not camera or not rate.isdigit() or int(rate) < 1:
            raise SystemExit(
                f"blucap-engine: invalid --inject-drops {value!r}; expected CAM:RATE with RATE >= 1, "
                "e.g. front_wide:100"
            )
        result[camera] = int(rate)
    return result


def main(argv: list[str] | None = None) -> int:
    """Run the engine.

    Args:
        argv: Command-line arguments, or None to read ``sys.argv``.

    Returns:
        Process exit code.
    """
    args = build_parser().parse_args(argv)

    try:
        config = load_config(args.config)
    except ConfigError as exc:
        print(f"blucap-engine: {exc}", file=sys.stderr)
        return 2

    configure_logging(
        level=args.log_level or config.runtime.log_level,
        json_format=args.log_json or config.runtime.log_json,
    )
    log = logging.getLogger("blucap.engine")

    injections = _parse_injections(args.inject_drops)
    if injections or args.inject_spread:
        log.warning(
            "FAULT INJECTION ACTIVE: drops=%s spread_us=%s -- this session's data is deliberately "
            "degraded and must not be used for annotation",
            injections,
            args.inject_spread,
        )

    from blucap.engine.engine import Engine

    engine = Engine(
        config,
        simulate=args.simulate,
        force=args.force,
        socket_group=args.socket_group,
        inject_drops=injections,
        inject_spread_us=args.inject_spread,
    )

    # The loop is driven manually rather than through asyncio.run(), and the
    # process exits through os._exit. Both are deliberate. Measured on the target
    # rig with six cameras recording, from SIGTERM to the process being reaped:
    #
    #                                    hardware      simulate
    #   Engine._shutdown() ............. 1.69 s        1.64 s
    #   everything after it ............ 4.31 s        0.03 s
    #                                    -------       -------
    #   total .......................... 6.00 s        1.67 s
    #
    # The engine's own code is identical in both columns and finishes its
    # data-critical work -- EOS, segment finalisation, manifest, reports -- in
    # under 1.7 s, comfortably inside the 5 s budget. The hardware column's extra
    # 4.3 s is the kernel releasing six NVENC contexts and six V4L2 file
    # descriptors during exit_group(); simulate mode runs the same shutdown path
    # with x264enc and exits in 0.03 s, which isolates the cost to the NVIDIA
    # driver rather than to anything Python does.
    #
    # os._exit() and the manual loop remove what IS avoidable: asyncio.run()
    # joining its default thread-pool executor, and CPython's interpreter
    # teardown unwinding the GStreamer/NVIDIA state a second time. Together those
    # were worth ~8 s. What remains is kernel-side and cannot be shortened from
    # userspace -- tearing the pipelines down gracefully first was tried and is
    # strictly worse, because set_state(NULL) serialises on the single GLib
    # thread and costs ~8 s of its own.
    #
    # Consequence for deployment: the unit's TimeoutStopSec is 15 s, which covers
    # the full 6 s with margin. Every durable artefact is committed before the
    # slow part begins -- the manifest is written temp-file + rename + fsync,
    # sidecars are fsynced and closed, the event log is flushed -- so a stop that
    # is killed during driver teardown still loses nothing. Standard streams are
    # flushed explicitly because os._exit skips that.
    loop = asyncio.new_event_loop()
    try:
        asyncio.set_event_loop(loop)
        code = loop.run_until_complete(engine.run())
    except KeyboardInterrupt:
        code = 0

    for stream in (sys.stdout, sys.stderr):
        try:
            stream.flush()
        except (OSError, ValueError):
            pass
    os._exit(code)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
