"""``blucap-gui`` -- the single-window operator dashboard.

    blucap-gui                              # /etc/blucap/config.yaml
    blucap-gui --config ./sim/config.yaml   # a development engine
    blucap-gui --socket /tmp/bcs/control.sock

**This window is a viewer.** It starts and stops sessions by asking the engine
to, and it renders what the engine reports. It holds no session state of its
own, and closing it stops nothing: see :meth:`MainWindow.closeEvent` and the
package docstring in :mod:`blucap.gui`.

Everything blocking happens on a worker thread (:mod:`blucap.gui.bridge`) and
everything derived happens in pure functions (:mod:`blucap.gui.model`), which
leaves this module doing one job: wiring signals to widgets.

Exit codes:

==  ================================================
0   the window opened and was closed normally
2   usage or configuration error
==  ================================================

There is deliberately no "engine unavailable" exit code. A dashboard that
refuses to open because the engine is down is useless at exactly the moment an
operator needs to watch it come back; the window opens, shows the DISCONNECTED
banner, and keeps retrying.
"""

from __future__ import annotations

import argparse
import base64
import binascii
import signal
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Final

from PyQt6.QtGui import QImage
from PyQt6.QtWidgets import (
    QApplication,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QVBoxLayout,
    QWidget,
)

from blucap.config import BluCapConfig, ConfigError, SyncConfig, WatchdogConfig, load_config
from blucap.events import Severity
from blucap.gui.bridge import (
    QUICK_TIMEOUT_S,
    START_TIMEOUT_S,
    STOP_TIMEOUT_S,
    EventStreamThread,
    RpcChannel,
)
from blucap.gui.model import (
    ENCODER_UNAVAILABLE_NOTE,
    EVENT_FEED_CAP,
    PALETTE,
    SPARKLINE_WINDOW_S,
    ClockState,
    DiskState,
    sensor_tiles_from_status,
    EngineState,
    EventRow,
    SessionState,
    SparklineSeries,
    SystemState,
    ThermalState,
    camera_ids_from_status,
    camera_tile_state,
    cpu_from_ring,
    spread_from_ring,
)
from blucap.gui.widgets import (
    STYLESHEET,
    Banner,
    CameraTile,
    ClockBadge,
    DiskGauge,
    EngineBadge,
    EventFeed,
    ReferenceLine,
    SensorStrip,
    SessionControls,
    Sparkline,
    SystemStrip,
    TempStrip,
)
from blucap.version import __version__

__all__ = ["MainWindow", "build_parser", "main", "resolve_sockets"]

EXIT_OK: Final[int] = 0
EXIT_USAGE: Final[int] = 2

#: The rig is a six-camera rig, so the grid always has six slots. Configuring
#: fewer cameras pads the grid rather than reflowing it: a missing tile in a
#: known position is a far louder signal than a tidy grid of four.
_TILE_SLOTS: Final[int] = 6
_TILE_COLUMNS: Final[int] = 3

#: Only WARN and above reaches the feed. INFO is dominated by per-segment
#: bookkeeping (one ``session.segment`` per camera per segment, so twelve a
#: minute on this rig) which would bury the faults an operator is watching for.
_FEED_THRESHOLD: Final[Severity] = Severity.WARN

_DEFAULT_CONTROL_SOCKET: Final[Path] = Path("/run/blucap/control.sock")
_DEFAULT_EVENT_SOCKET: Final[Path] = Path("/run/blucap/events.sock")


def resolve_sockets(
    config_path: Path | None, socket_override: Path | None
) -> tuple[Path, Path, BluCapConfig | None]:
    """Determine the sockets to talk to, and load the config if it is there.

    Mirrors ``blucap``'s own resolution order -- explicit ``--socket``, then the
    config file, then the built-in default -- so the GUI and the CLI never
    disagree about which engine they are looking at.

    The config is also the source of the camera list, the sync thresholds drawn
    on the spread chart and the watchdog stall time used to colour frame age.
    Failing to load it is not fatal: an operator laptop pointed at a simulate
    engine has no ``/etc/blucap/config.yaml``, and the dashboard still works,
    just with the same defaults the engine itself would use.

    Args:
        config_path: Value of ``--config``, or None to auto-resolve.
        socket_override: Value of ``--socket``, or None.

    Returns:
        ``(control_socket, event_socket, config_or_None)``.

    Raises:
        ConfigError: If ``--config`` named a file that exists but is invalid.
            An explicitly named broken config is a usage error worth reporting,
            unlike a merely absent default one.
    """
    config: BluCapConfig | None = None
    try:
        config = load_config(config_path)
    except ConfigError:
        if config_path is not None:
            raise
        config = None

    if socket_override is not None:
        control = socket_override
        return control, control.parent / "events.sock", config
    if config is not None:
        return config.runtime.control_socket, config.runtime.event_socket, config
    return _DEFAULT_CONTROL_SOCKET, _DEFAULT_EVENT_SOCKET, config


class MainWindow(QMainWindow):
    """The dashboard window.

    Owns three threads' worth of plumbing (one event reader, two RPC channels)
    and a pile of widgets, and does nothing else. Every incoming frame is
    turned into a model object by :mod:`blucap.gui.model` and handed to a
    widget; every outgoing request is queued on an :class:`RpcChannel`.
    """

    def __init__(
        self,
        control_socket: Path,
        event_socket: Path,
        config: BluCapConfig | None = None,
        parent: QWidget | None = None,
    ) -> None:
        """Build the window and start the background threads.

        Args:
            control_socket: Path to ``control.sock``.
            event_socket: Path to ``events.sock``.
            config: Loaded configuration, or None to use engine defaults.
            parent: Qt parent.
        """
        super().__init__(parent)
        self._control_socket = control_socket
        self._sync_config: SyncConfig = config.sync if config is not None else SyncConfig()
        self._watchdog_config: WatchdogConfig = (
            config.watchdog if config is not None else WatchdogConfig()
        )
        self._configured_cameras: list[str] = (
            [camera.id for camera in config.cameras] if config is not None else []
        )

        self.setWindowTitle(f"blucap {__version__} — {control_socket}")
        self.resize(1600, 1000)

        self._spread_series = SparklineSeries(
            window_s=SPARKLINE_WINDOW_S, label="max inter-camera spread", unit="µs"
        )
        self._cpu_series = SparklineSeries(window_s=SPARKLINE_WINDOW_S, label="CPU", unit="%")

        self._tiles: dict[str, CameraTile] = {}
        self._pending_thumbnails: set[str] = set()

        self._build_ui()

        self._events_thread = EventStreamThread(event_socket, parent=self)
        self._events_thread.status_received.connect(self._on_status)
        self._events_thread.event_received.connect(self._on_event)
        self._events_thread.thumbnail_received.connect(self._on_thumbnail)
        self._events_thread.connected.connect(self._on_connected)
        self._events_thread.disconnected.connect(self._on_disconnected)

        # Two channels because calls on one channel serialise: a thumbnail
        # toggle must not sit behind a 60 s start.
        self._control_rpc = RpcChannel(control_socket, name="blucap-gui-control", parent=self)
        self._control_rpc.succeeded.connect(self._on_rpc_succeeded)
        self._control_rpc.failed.connect(self._on_rpc_failed)
        self._aux_rpc = RpcChannel(control_socket, name="blucap-gui-aux", parent=self)
        self._aux_rpc.succeeded.connect(self._on_rpc_succeeded)
        self._aux_rpc.failed.connect(self._on_rpc_failed)

        self._events_thread.start()

    # ------------------------------------------------------------------- ui

    def _build_ui(self) -> None:
        """Assemble the widget tree."""
        root = QWidget()
        outer = QVBoxLayout(root)
        outer.setContentsMargins(10, 10, 10, 10)
        outer.setSpacing(10)

        self.banner = Banner()
        self.banner.show_disconnected("connecting", 0.0)
        outer.addWidget(self.banner)

        header = QHBoxLayout()
        header.setSpacing(10)
        self.engine_badge = EngineBadge()
        self.clock_badge = ClockBadge()
        self.sensor_strip = SensorStrip()
        self.disk_gauge = DiskGauge()
        header.addWidget(self.engine_badge, 3)
        header.addWidget(self.clock_badge, 3)
        header.addWidget(self.sensor_strip, 3)
        header.addWidget(self.disk_gauge, 2)
        outer.addLayout(header)

        strips = QHBoxLayout()
        strips.setSpacing(10)
        self.temp_strip = TempStrip()
        self.system_strip = SystemStrip()
        strips.addWidget(self.temp_strip, 3)
        strips.addWidget(self.system_strip, 2)
        outer.addLayout(strips)

        body = QHBoxLayout()
        body.setSpacing(10)

        left = QVBoxLayout()
        left.setSpacing(10)
        self._camera_grid = QGridLayout()
        self._camera_grid.setSpacing(10)
        left.addLayout(self._camera_grid, 1)
        self.session_controls = SessionControls()
        self.session_controls.start_requested.connect(self._on_start_requested)
        self.session_controls.stop_requested.connect(self._on_stop_requested)
        left.addWidget(self.session_controls)
        body.addLayout(left, 3)

        right = QVBoxLayout()
        right.setSpacing(10)
        self.spread_chart = Sparkline(
            "max inter-camera spread",
            unit="µs",
            colour=PALETTE["accent"],
            references=(
                ReferenceLine(
                    f"warn {self._sync_config.warn_spread_us} µs",
                    float(self._sync_config.warn_spread_us),
                    PALETTE["warn"],
                ),
                ReferenceLine(
                    f"fail {self._sync_config.fail_spread_us} µs",
                    float(self._sync_config.fail_spread_us),
                    PALETTE["failed"],
                ),
            ),
        )
        self.spread_chart.set_note(
            "solid = sync.max_spread_us from live status · "
            "dashed = reconstructed from the metrics ring (per-camera median offsets, a lower bound)"
        )
        right.addWidget(self.spread_chart, 2)

        self.cpu_chart = Sparkline(
            "CPU utilisation",
            unit="%",
            colour=PALETTE["degraded"],
            y_max_fixed=100.0,
        )
        self.cpu_chart.set_note(ENCODER_UNAVAILABLE_NOTE)
        right.addWidget(self.cpu_chart, 2)

        feed_caption = QLabel(
            f"EVENTS — {_FEED_THRESHOLD.value} and above, newest first, "
            f"last {EVENT_FEED_CAP} shown. Live from connection; "
            "the complete record is the session's events.ndjson."
        )
        feed_caption.setObjectName("cardTitle")
        feed_caption.setWordWrap(True)
        right.addWidget(feed_caption)
        self.event_feed = EventFeed()
        right.addWidget(self.event_feed, 3)
        body.addLayout(right, 2)

        outer.addLayout(body, 1)
        self.setCentralWidget(root)

        self.spread_chart.set_series(self._spread_series)
        self.cpu_chart.set_series(self._cpu_series)
        self._rebuild_camera_grid(self._configured_cameras)
        self.session_controls.set_connected(False)

    def _rebuild_camera_grid(self, camera_ids: Sequence[str]) -> None:
        """(Re)create the six-slot tile grid for ``camera_ids``.

        Called once at startup from the config, and again only if the engine
        reports a camera the config did not mention -- which happens when the
        GUI runs without a config file at all. Rebuilding is cheap and rare.

        Args:
            camera_ids: Real camera ids, in display order. Padded to six slots.
        """
        while self._camera_grid.count():
            item = self._camera_grid.takeAt(0)
            widget = item.widget() if item is not None else None
            if widget is not None:
                widget.deleteLater()
        self._tiles.clear()

        slots: list[str | None] = list(camera_ids[:_TILE_SLOTS])
        slots.extend([None] * (_TILE_SLOTS - len(slots)))
        for index, camera_id in enumerate(slots):
            tile = CameraTile(camera_id or f"__slot{index}__", placeholder=camera_id is None)
            if camera_id is not None:
                tile.thumbnail_toggled.connect(self._on_thumbnail_toggled)
                self._tiles[camera_id] = tile
            self._camera_grid.addWidget(tile, index // _TILE_COLUMNS, index % _TILE_COLUMNS)

    # -------------------------------------------------------- event stream

    def _on_connected(self) -> None:
        """The event stream is delivering frames again."""
        self.banner.show_connected()
        self.session_controls.set_connected(True)
        # Repopulate the charts from the engine's own ring so a reconnect (or a
        # GUI started mid-session) shows history instead of an empty window.
        self._aux_rpc.call(
            "metrics_window", {"seconds": int(SPARKLINE_WINDOW_S)}, timeout=QUICK_TIMEOUT_S
        )

    def _on_disconnected(self, reason: str, retry_in_s: float) -> None:
        """The event stream is down; show the banner and disable control."""
        self.banner.show_disconnected(reason, retry_in_s)
        self.session_controls.set_connected(False)

    def _on_status(self, status: Mapping[str, Any]) -> None:
        """Render one status frame."""
        reported = camera_ids_from_status(status)
        if any(camera_id not in self._tiles for camera_id in reported):
            merged = list(dict.fromkeys([*self._tiles, *reported]))
            self._rebuild_camera_grid(merged)

        stall_ms = float(self._watchdog_config.stall_ms)
        for camera_id, tile in self._tiles.items():
            tile.set_state(camera_tile_state(status, camera_id), stall_ms=stall_ms)

        self.engine_badge.set_state(
            EngineState.from_status(status), socket_path=str(self._control_socket)
        )
        self.clock_badge.set_state(ClockState.from_status(status))
        self.sensor_strip.set_state(sensor_tiles_from_status(status))
        self.disk_gauge.set_state(DiskState.from_status(status))
        self.temp_strip.set_state(ThermalState.from_status(status))
        system = SystemState.from_status(status)
        self.system_strip.set_state(system)
        self.session_controls.set_session(SessionState.from_status(status))

        timestamp = status.get("ts_mono_ns")
        if isinstance(timestamp, (int, float)):
            sync = status.get("sync")
            spread = sync.get("max_spread_us") if isinstance(sync, Mapping) else None
            self._spread_series.append(int(timestamp), spread)
            self._cpu_series.append(int(timestamp), system.cpu_util_pct)
            self.spread_chart.refresh()
            self.cpu_chart.refresh()

    def _on_event(self, event: Mapping[str, Any]) -> None:
        """Add one operational event to the feed if it clears the threshold."""
        row = EventRow.from_frame(event)
        if row.rank >= _FEED_THRESHOLD.rank:
            self.event_feed.add_row(row)

    def _on_thumbnail(self, frame: Mapping[str, Any]) -> None:
        """Decode and show one preview frame.

        Frames for cameras whose preview is switched off are dropped: another
        client may have enabled thumbnails for a camera this operator is not
        watching, and the engine broadcasts to every subscriber.
        """
        camera_id = str(frame.get("camera_id", ""))
        tile = self._tiles.get(camera_id)
        if tile is None or not tile.thumbnails_enabled:
            return
        payload = frame.get("jpeg_b64")
        if not isinstance(payload, str):
            return
        try:
            raw = base64.b64decode(payload, validate=True)
        except (binascii.Error, ValueError):
            tile.set_preview_message("preview frame was not valid base64")
            return
        image = QImage()
        if not image.loadFromData(raw, "JPEG"):
            tile.set_preview_message("preview frame could not be decoded")
            return
        tile.set_thumbnail(image)

    # ---------------------------------------------------------------- rpc

    def _on_start_requested(self, note: str) -> None:
        """Ask the engine to start a session."""
        self.session_controls.set_busy(
            True, "starting — six pipelines must preroll, this takes 30-60 s…"
        )
        self._control_rpc.call(
            "start", {"note": note or None}, timeout=START_TIMEOUT_S, context="start"
        )

    def _on_stop_requested(self) -> None:
        """Ask the engine to finalise the session."""
        self.session_controls.set_busy(True, "stopping — flushing muxers and writing the manifest…")
        self._control_rpc.call("stop", timeout=STOP_TIMEOUT_S, context="stop")

    def _on_thumbnail_toggled(self, camera_id: str, enabled: bool) -> None:
        """Ask the engine to add or remove this camera's preview branch."""
        self._pending_thumbnails.add(camera_id)
        tile = self._tiles.get(camera_id)
        if tile is not None and enabled:
            tile.set_preview_message("waiting for preview frame…")
        self._aux_rpc.call(
            "thumbnails",
            {"camera": camera_id, "enabled": enabled},
            timeout=QUICK_TIMEOUT_S,
            context=camera_id,
        )

    def _on_rpc_succeeded(self, method: str, result: object, context: object) -> None:
        """Handle a successful control call."""
        if method == "start":
            session_id = result.get("session_id") if isinstance(result, Mapping) else None
            self.session_controls.set_busy(False, f"started session {session_id}")
        elif method == "stop":
            verdict = result.get("verdict") if isinstance(result, Mapping) else None
            session_id = result.get("session_id") if isinstance(result, Mapping) else None
            self.session_controls.set_busy(False, f"stopped {session_id} · verdict {verdict}")
        elif method == "metrics_window":
            self._seed_charts(result if isinstance(result, list) else [])
        elif method == "thumbnails":
            self._pending_thumbnails.discard(str(context))

    def _on_rpc_failed(self, method: str, message: str, context: object) -> None:
        """Handle a failed control call."""
        if method in ("start", "stop"):
            self.session_controls.set_busy(False)
            self.session_controls.set_message(f"{method} failed: {message}", error=True)
        elif method == "thumbnails":
            camera_id = str(context)
            self._pending_thumbnails.discard(camera_id)
            tile = self._tiles.get(camera_id)
            if tile is not None:
                # The engine refuses thumbnails for a camera with no live
                # pipeline, which is every camera while it is idle. Put the
                # switch back so it never claims a preview that is not coming.
                tile.set_thumbnails_enabled(False)
            self.session_controls.set_message(f"preview for {camera_id}: {message}", error=True)
        elif method == "metrics_window":
            # Charts simply start empty and fill from live frames; nothing to
            # report to the operator, who has a DISCONNECTED banner if it matters.
            self.spread_chart.set_note(
                "live only — the engine's metrics ring could not be read for seeding"
            )

    def _seed_charts(self, samples: list[Any]) -> None:
        """Seed both charts from the engine's 10-minute metrics ring.

        Args:
            samples: The ``metrics_window`` result, oldest first.
        """
        rows = [sample for sample in samples if isinstance(sample, Mapping)]
        self._spread_series.seed(spread_from_ring(rows))
        self._cpu_series.seed(cpu_from_ring(rows))
        self.spread_chart.refresh()
        self.cpu_chart.refresh()

    # ------------------------------------------------------------ shutdown

    def closeEvent(self, event: Any) -> None:  # noqa: N802 -- Qt override
        """Shut this process down. **This never stops a recording.**

        The only things torn down here are this process's own threads and
        sockets. There is no ``stop`` call on this path and no other way for
        this package to reach a session: the engine owns the pipelines, holds
        the file handles and is written to survive every client disconnecting
        (see :class:`blucap.engine.rpc.EventServer`). Closing this window is
        exactly as harmful to a recording as pressing Ctrl-C on
        ``blucap status --watch``, which is to say not at all.
        """
        self._events_thread.stop()
        self._control_rpc.shutdown()
        self._aux_rpc.shutdown()
        super().closeEvent(event)


def build_parser() -> argparse.ArgumentParser:
    """Construct the ``blucap-gui`` argument parser."""
    parser = argparse.ArgumentParser(
        prog="blucap-gui",
        description=(
            "blucap-gui -- operator dashboard for blucap-engine. A pure client: "
            "closing it never stops a recording."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "examples:\n"
            "  blucap-gui\n"
            "  blucap-gui --config /etc/blucap/config.yaml\n"
            "  blucap-gui --socket /tmp/bcs/control.sock\n"
        ),
    )
    parser.add_argument("--version", action="version", version=f"blucap-gui {__version__}")
    parser.add_argument("--config", type=Path, default=None, help="path to config.yaml")
    parser.add_argument(
        "--socket",
        type=Path,
        default=None,
        help="override the control socket path (events.sock is taken from the same directory)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run the dashboard.

    Args:
        argv: Arguments, or None to read ``sys.argv``.

    Returns:
        Process exit code.
    """
    args = build_parser().parse_args(argv)
    try:
        control, events, config = resolve_sockets(args.config, args.socket)
    except ConfigError as exc:
        print(f"blucap-gui: {exc}", file=sys.stderr)
        return EXIT_USAGE

    # Ctrl-C in the terminal that launched the GUI must close it. Qt's event
    # loop never returns to the interpreter, so Python's default SIGINT handler
    # would not run until the loop exited; restoring the OS default makes the
    # signal terminate the process directly. Safe here precisely because this
    # process owns no recording state to flush.
    signal.signal(signal.SIGINT, signal.SIG_DFL)

    application = QApplication(sys.argv[:1])
    application.setApplicationName("blucap-gui")
    application.setApplicationVersion(__version__)
    application.setStyleSheet(STYLESHEET)

    window = MainWindow(control, events, config)
    window.show()
    return int(application.exec()) or EXIT_OK


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
