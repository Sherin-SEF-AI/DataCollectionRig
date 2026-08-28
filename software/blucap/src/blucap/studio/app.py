"""The Studio main window: Blender's editor layout, applied to recorded data.

The arrangement is deliberately Blender 2.79's, because it is a good fit for
this problem and because it is the layout the rig's operators already know:

* an **info header** across the top carrying menus and global state,
* a **tool shelf** down the left as a stack of collapsible operator panels,
* the **viewport** in the centre with its own header along the *bottom*,
* an **outliner** top right listing everything the dataset contains,
* a **properties** editor below it, tabbed by an icon strip,
* a **timeline** across the bottom with one lane per data source.

The window owns no analysis. Every number it shows is computed in
:mod:`blucap.studio.data`, so the UI and the CLI cannot disagree.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Callable

from PyQt6.QtCore import Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QAction, QKeySequence, QPixmap
from PyQt6.QtWidgets import (
    QApplication,
    QButtonGroup,
    QComboBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSplitter,
    QStatusBar,
    QTabWidget,
    QToolButton,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from blucap.studio import __version__
from blucap.studio.data.catalog import Catalog
from blucap.studio.data.dataset import Dataset, load_dataset
from blucap.studio.data.source import DEFAULT_DECODE_WIDTH
from blucap.studio.icons import icon
from blucap.studio.theme import (
    DEFAULT_PALETTE,
    PALETTES,
    camera_colour,
    palette,
    state_colour,
    stylesheet,
)
from blucap.studio.miner import MinedEvent, MinerConfig, mine
from blucap.studio.perception.runner import MODEL_KINDS, ModelKind, PerceptionRunner
from blucap.studio.widgets import overlays
from blucap.studio.widgets.graph import Graph, Series
from blucap.studio.widgets.mapview import MapView
from blucap.studio.widgets.panel import DASH, FieldRow, Panel, value_label
from blucap.studio.widgets.syncview import SyncInspector
from blucap.studio.widgets.timeline import Timeline
from blucap.studio.widgets.viewport import LayoutMode, Viewport, clear_pixmap_cache
from blucap.studio.work import (
    DecodeWorker,
    ModelLoadWorker,
    SessionOpenWorker,
    SweepResult,
    SweepWorker,
)

__all__ = ["StudioWindow", "main"]


def _editor(title: str, icon_name: str | None = None) -> tuple[QFrame, QVBoxLayout, QHBoxLayout]:
    """Build a Blender-style editor pane with a header strip.

    Returns:
        ``(frame, body_layout, header_layout)``.
    """
    frame = QFrame()
    frame.setObjectName("editor")
    outer = QVBoxLayout(frame)
    outer.setContentsMargins(0, 0, 0, 0)
    outer.setSpacing(0)

    header = QWidget()
    header.setObjectName("editorHeader")
    header.setFixedHeight(22)
    header_layout = QHBoxLayout(header)
    header_layout.setContentsMargins(5, 0, 5, 0)
    header_layout.setSpacing(5)

    if icon_name:
        glyph = QLabel()
        glyph.setPixmap(icon(icon_name, 13).pixmap(13, 13))
        header_layout.addWidget(glyph)

    label = QLabel(title)
    label.setObjectName("editorTitle")
    header_layout.addWidget(label)
    header_layout.addStretch(1)

    outer.addWidget(header)
    body = QVBoxLayout()
    body.setContentsMargins(0, 0, 0, 0)
    body.setSpacing(0)
    outer.addLayout(body, 1)
    return frame, body, header_layout


def _tool_button(icon_name: str, tooltip: str, checkable: bool = False) -> QToolButton:
    """A compact icon-only button for a header strip."""
    button = QToolButton()
    button.setIcon(icon(icon_name, 15))
    button.setToolTip(tooltip)
    button.setCheckable(checkable)
    button.setAutoRaise(True)
    button.setFixedSize(22, 20)
    return button


class StudioWindow(QMainWindow):
    """The application window."""

    dataset_changed = pyqtSignal(object)

    def __init__(self, dataset_path: Path | None = None, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("BluCap Studio")
        self.resize(1720, 1000)

        self._dataset: Dataset | None = None
        self._catalog = Catalog()
        self._palette_name = DEFAULT_PALETTE
        self._playing = False
        self._loop = True

        self._perception = PerceptionRunner()
        self._loader: ModelLoadWorker | None = None
        self._sweeper: SweepWorker | None = None
        self._opener: SessionOpenWorker | None = None
        self._decoder: DecodeWorker | None = None
        self._sweep_metrics: dict[int, dict[str, float]] = {}
        self._events: list[MinedEvent] = []

        #: Wall-clock anchor for playback: the moment play was pressed, and the
        #: session time it was pressed at. Position is always derived from these
        #: rather than by counting frames, so a dropped frame cannot desynchronise
        #: the picture from the sensor readouts.
        self._play_wall_anchor = 0.0
        self._play_time_anchor = 0.0
        self._decoded_fps = 0.0
        self._decode_stamps: list[float] = []
        #: Instant currently on screen, which trails the playhead by one
        #: decode while playing.
        self._displayed_index = 0
        self._last_readout = 0.0

        self._play_timer = QTimer(self)
        self._play_timer.setTimerType(Qt.TimerType.PreciseTimer)
        self._play_timer.timeout.connect(self._advance)

        self._build_ui()
        self._build_menus()
        self.setStyleSheet(stylesheet(self._palette_name))
        self.viewport.add_overlay(self._paint_overlays)
        self._refresh_perception_panel()

        if dataset_path is not None:
            self.open_dataset(dataset_path)
        else:
            self._refresh_dataset_combo()

    # ------------------------------------------------------------------ UI
    def _build_ui(self) -> None:
        """Assemble the editor panes."""
        central = QWidget()
        root = QVBoxLayout(central)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        root.addWidget(self._build_info_header())

        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.setChildrenCollapsible(True)
        splitter.addWidget(self._build_tool_shelf())
        splitter.addWidget(self._build_centre())
        splitter.addWidget(self._build_right_column())
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setStretchFactor(2, 0)
        splitter.setSizes([228, 1100, 392])
        root.addWidget(splitter, 1)

        self.setCentralWidget(central)

        status = QStatusBar()
        self._status_left = QLabel("ready")
        self._status_right = QLabel("")
        status.addWidget(self._status_left, 1)
        status.addPermanentWidget(self._status_right)
        self.setStatusBar(status)

    def _build_info_header(self) -> QWidget:
        """Top strip: dataset selector, playback state, counters."""
        header = QWidget()
        header.setObjectName("infoHeader")
        header.setFixedHeight(26)
        layout = QHBoxLayout(header)
        layout.setContentsMargins(6, 0, 8, 0)
        layout.setSpacing(6)

        mark = QLabel()
        mark.setPixmap(icon("camera_six", 16).pixmap(16, 16))
        layout.addWidget(mark)
        title = QLabel("BluCap Studio")
        title.setObjectName("title")
        layout.addWidget(title)

        layout.addSpacing(10)
        layout.addWidget(QLabel("Dataset"))
        self._dataset_combo = QComboBox()
        self._dataset_combo.setMinimumWidth(300)
        self._dataset_combo.activated.connect(self._on_dataset_selected)
        layout.addWidget(self._dataset_combo)

        browse = QPushButton("Open…")
        browse.setIcon(icon("session", 14))
        browse.clicked.connect(self._choose_dataset)
        layout.addWidget(browse)

        self._open_progress = QProgressBar()
        self._open_progress.setMaximumWidth(190)
        self._open_progress.setVisible(False)
        layout.addWidget(self._open_progress)

        layout.addStretch(1)

        self._device_badge = QLabel()
        self._device_badge.setProperty("mono", "true")
        self._device_badge.setProperty("dim", "true")
        layout.addWidget(self._device_badge)

        self._stats = QLabel("no dataset")
        self._stats.setObjectName("stats")
        layout.addWidget(self._stats)
        return header

    def _build_tool_shelf(self) -> QWidget:
        """Left column: collapsible operator panels."""
        frame, body, _ = _editor("Tools", "settings")

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        inner = QWidget()
        column = QVBoxLayout(inner)
        column.setContentsMargins(5, 5, 5, 5)
        column.setSpacing(5)

        column.addWidget(self._build_view_panel())
        column.addWidget(self._build_overlay_panel())
        column.addWidget(self._build_playback_panel())
        column.addWidget(self._build_perception_panel())
        column.addWidget(self._build_miner_panel())
        column.addWidget(self._build_export_panel())
        column.addStretch(1)

        scroll.setWidget(inner)
        body.addWidget(scroll)
        frame.setMinimumWidth(200)
        frame.setMaximumWidth(340)
        return frame

    def _build_view_panel(self) -> Panel:
        panel = Panel("View", "grid_six")
        row = QWidget()
        row_layout = QHBoxLayout(row)
        row_layout.setContentsMargins(0, 0, 0, 0)
        row_layout.setSpacing(3)

        self._mode_group = QButtonGroup(self)
        self._mode_group.setExclusive(True)
        for mode, glyph, tip in (
            (LayoutMode.SINGLE, "grid_one", "Single view"),
            (LayoutMode.GRID, "grid_six", "2 × 3 grid"),
            (LayoutMode.MONTAGE, "montage", "Montage: one large, rest as strip"),
        ):
            button = QPushButton()
            button.setIcon(icon(glyph, 15))
            button.setCheckable(True)
            button.setToolTip(tip)
            button.setProperty("flat", "true")
            button.setFixedHeight(22)
            button.clicked.connect(lambda _checked, m=mode: self._set_layout(m))
            self._mode_group.addButton(button)
            row_layout.addWidget(button)
            if mode is LayoutMode.GRID:
                button.setChecked(True)
        panel.add(row)

        self._camera_combo = QComboBox()
        self._camera_combo.activated.connect(
            lambda: self.viewport.set_primary(self._camera_combo.currentText())
        )
        panel.add(FieldRow("Camera", self._camera_combo))

        self._labels_box = panel.add_checkbox("Tile labels", True)
        self._labels_box.toggled.connect(self.viewport_set_labels)
        self._offsets_box = panel.add_checkbox("Sync offsets", True)
        self._offsets_box.toggled.connect(self.viewport_set_offsets)
        return panel

    def _build_overlay_panel(self) -> Panel:
        panel = Panel("Overlays", "overlay")
        caption = QLabel("Image-space only — this rig has no calibration.")
        caption.setWordWrap(True)
        caption.setProperty("mute", "true")
        panel.add(caption)

        self._overlay_boxes: dict[str, object] = {}
        for key, label in (
            ("detect", "Detections"),
            ("drivable", "Drivable area"),
            ("lane", "Lane markings"),
            ("depth", "Depth (relative)"),
        ):
            box = panel.add_checkbox(label, False)
            box.toggled.connect(lambda checked, k=key: self._on_overlay_toggled(k, checked))
            self._overlay_boxes[key] = box

        self._drivable_only = panel.add_checkbox("Drivable classes only", False)
        self._drivable_only.toggled.connect(lambda _v: self.viewport.update())
        self._overlay_note = QLabel("")
        self._overlay_note.setWordWrap(True)
        self._overlay_note.setProperty("mute", "true")
        panel.add(self._overlay_note)
        return panel

    def _build_playback_panel(self) -> Panel:
        panel = Panel("Playback", "play")
        row = QWidget()
        row_layout = QHBoxLayout(row)
        row_layout.setContentsMargins(0, 0, 0, 0)
        row_layout.setSpacing(2)
        for glyph, tip, slot in (
            ("jump_start", "First frame", lambda: self.seek(0)),
            ("step_prev", "Previous frame", lambda: self.seek(self.current_index() - 1)),
            ("play", "Play / pause  (Space)", self.toggle_play),
            ("step_next", "Next frame", lambda: self.seek(self.current_index() + 1)),
            ("jump_end", "Last frame", lambda: self.seek(len(self._dataset or []) - 1)),
        ):
            button = _tool_button(glyph, tip)
            button.clicked.connect(slot)
            row_layout.addWidget(button)
            if glyph == "play":
                self._play_button = button
        loop_button = _tool_button("loop", "Loop playback", checkable=True)
        loop_button.setChecked(True)
        loop_button.toggled.connect(lambda checked: setattr(self, "_loop", checked))
        row_layout.addWidget(loop_button)
        row_layout.addStretch(1)
        panel.add(row)

        self._speed_combo = panel.add_choice("Speed", ["0.25×", "0.5×", "1×", "2×", "4×"])
        self._speed_combo.setCurrentText("1×")
        self._speed_combo.activated.connect(self._apply_speed)
        self._frame_row = panel.add_row("Frame")
        self._time_row = panel.add_row("Time")
        return panel

    def _build_perception_panel(self) -> Panel:
        panel = Panel("Perception", "detector", collapsed=True)
        self._backend_row = panel.add_row("Backend")
        self._backend_row.set_value("probing…")
        self._model_rows: dict[str, FieldRow] = {}
        for key, label in (
            ("detect", "Detector"),
            ("drivable", "Drivable"),
            ("lane", "Lane"),
            ("depth", "Depth"),
        ):
            self._model_rows[key] = panel.add_row(label)
            self._model_rows[key].set_value(None)
        self._run_perception = panel.add_button("Run on current frame", "detector")
        self._run_perception.setEnabled(False)
        self._run_perception.clicked.connect(self._analyse_current)
        self._run_all_perception = panel.add_button("Load all models", "chip")
        self._run_all_perception.setEnabled(False)
        self._run_all_perception.clicked.connect(self._load_all_models)
        return panel

    def _load_all_models(self) -> None:
        """Build and load every model, reporting progress in the status bar."""
        if self._loader is not None and self._loader.isRunning():
            return
        self._loader = ModelLoadWorker(self._perception, MODEL_KINDS)
        self._loader.progress.connect(
            lambda kind, message: self._status_left.setText(f"{kind}: {message}")
        )
        self._loader.finished_loading.connect(self._on_model_loaded)
        self._loader.all_done.connect(
            lambda: self._status_left.setText("model loading finished")
        )
        self._loader.start()
        self._refresh_perception_panel()

    def _build_miner_panel(self) -> Panel:
        panel = Panel("Edge-case miner", "miner", collapsed=True)
        caption = QLabel(
            "Ranks instants against the window's own distribution: braking, "
            "swerve, road shock, speed and heading change, fix quality, and "
            "camera spread past one frame period."
        )
        caption.setWordWrap(True)
        caption.setProperty("mute", "true")
        panel.add(caption)

        self._mine_button = panel.add_button("Mine dataset", "anomaly", primary=True)
        self._mine_button.setEnabled(False)
        self._mine_button.clicked.connect(self._run_miner)

        self._sweep_button = panel.add_button("Add vision signals (sweep)", "detector")
        self._sweep_button.setEnabled(False)
        self._sweep_button.clicked.connect(self._run_sweep)

        self._sweep_progress = QProgressBar()
        self._sweep_progress.setVisible(False)
        panel.add(self._sweep_progress)

        self._mine_count = panel.add_row("Found")
        self._mine_vision = panel.add_row("Vision")
        self._mine_vision.set_value("not swept")
        return panel

    def _build_export_panel(self) -> Panel:
        panel = Panel("Export", "export", collapsed=True)
        self._export_buttons = {
            "montage": panel.add_button("Save montage (PNG)", "montage"),
            "csv": panel.add_button("Export sync table (CSV)", "checksum"),
        }
        for button in self._export_buttons.values():
            button.setEnabled(False)
        self._export_buttons["montage"].clicked.connect(self._export_montage)
        self._export_buttons["csv"].clicked.connect(self._export_sync_csv)
        return panel

    def _build_centre(self) -> QWidget:
        """Viewport with a bottom header, over the timeline."""
        splitter = QSplitter(Qt.Orientation.Vertical)

        frame = QFrame()
        frame.setObjectName("editor")
        layout = QVBoxLayout(frame)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        self.viewport = Viewport()
        self.viewport.primary_changed.connect(self._on_primary_changed)
        layout.addWidget(self.viewport, 1)

        # Blender 2.79 puts the 3D view's header at the bottom of the pane.
        footer = QWidget()
        footer.setObjectName("editorFooter")
        footer.setFixedHeight(23)
        footer_layout = QHBoxLayout(footer)
        footer_layout.setContentsMargins(6, 0, 6, 0)
        footer_layout.setSpacing(6)

        glyph = QLabel()
        glyph.setPixmap(icon("camera", 13).pixmap(13, 13))
        footer_layout.addWidget(glyph)
        self._viewport_label = QLabel("Viewport")
        self._viewport_label.setObjectName("editorTitle")
        footer_layout.addWidget(self._viewport_label)
        footer_layout.addStretch(1)
        self._viewport_readout = QLabel("")
        self._viewport_readout.setProperty("mono", "true")
        self._viewport_readout.setProperty("dim", "true")
        footer_layout.addWidget(self._viewport_readout)
        layout.addWidget(footer)

        splitter.addWidget(frame)

        timeline_frame, timeline_body, timeline_header = _editor("Timeline", "clock")
        fit = _tool_button("grid_one", "Zoom to fit")
        fit.clicked.connect(lambda: self.timeline.zoom_to_fit())
        timeline_header.addWidget(fit)

        self.timeline = Timeline()
        self.timeline.seeked.connect(self.seek)
        timeline_body.addWidget(self.timeline)
        splitter.addWidget(timeline_frame)

        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 0)
        splitter.setSizes([700, 190])
        return splitter

    def _build_right_column(self) -> QWidget:
        """Outliner above, properties below."""
        splitter = QSplitter(Qt.Orientation.Vertical)

        outliner_frame, outliner_body, _ = _editor("Outliner", "session")
        self.outliner = QTreeWidget()
        self.outliner.setHeaderHidden(True)
        self.outliner.setIndentation(12)
        self.outliner.itemClicked.connect(self._on_outliner_click)
        outliner_body.addWidget(self.outliner)
        splitter.addWidget(outliner_frame)

        props_frame, props_body, _ = _editor("Properties", "settings")
        self.properties = QTabWidget()
        self.properties.setTabPosition(QTabWidget.TabPosition.North)
        self.properties.tabBar().setObjectName("propTabs")
        self._build_property_tabs()
        props_body.addWidget(self.properties)
        splitter.addWidget(props_frame)

        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([250, 640])
        return splitter

    def _build_property_tabs(self) -> None:
        """Icon-tabbed property pages."""
        self._prop_rows: dict[str, FieldRow] = {}

        def page(rows: list[tuple[str, str]]) -> QWidget:
            container = QWidget()
            layout = QVBoxLayout(container)
            layout.setContentsMargins(7, 7, 7, 7)
            layout.setSpacing(4)
            for key, label in rows:
                row = FieldRow(label)
                self._prop_rows[key] = row
                layout.addWidget(row)
            layout.addStretch(1)
            return container

        session_page = page([
            ("session_id", "Session"),
            ("verdict", "Verdict"),
            ("complete", "Complete"),
            ("clock", "Clock trust"),
            ("reference", "Reference cam"),
            ("window", "Window"),
            ("duration", "Duration"),
            ("frames", "Frames/cam"),
            ("quality", "JPEG quality"),
        ])
        self.properties.addTab(session_page, icon("session", 15), "")
        self.properties.setTabToolTip(0, "Session")

        camera_page = page([
            ("cam_id", "Camera"),
            ("cam_device", "Device"),
            ("cam_frame", "Frame idx"),
            ("cam_mono", "mono_ns"),
            ("cam_offset", "Offset"),
            ("cam_file", "File"),
        ])
        warn = QLabel("Position labels are convention, not a measurement — check the device path.")
        warn.setWordWrap(True)
        warn.setProperty("mute", "true")
        camera_page.layout().insertWidget(camera_page.layout().count() - 1, warn)
        self.properties.addTab(camera_page, icon("camera", 15), "")
        self.properties.setTabToolTip(1, "Camera")

        sync_container = QWidget()
        sync_layout = QVBoxLayout(sync_container)
        sync_layout.setContentsMargins(3, 3, 3, 3)
        sync_layout.setSpacing(3)
        self.sync_inspector = SyncInspector()
        sync_layout.addWidget(self.sync_inspector)
        self.properties.addTab(sync_container, icon("sync", 15), "")
        self.properties.setTabToolTip(2, "Sync")

        sensors_container = QWidget()
        sensors_layout = QVBoxLayout(sensors_container)
        sensors_layout.setContentsMargins(3, 3, 3, 3)
        sensors_layout.setSpacing(3)
        self.accel_graph = Graph("acceleration", "m/s²")
        self.gyro_graph = Graph("angular rate", "rad/s")
        self.speed_graph = Graph("ground speed", "km/h")
        for graph in (self.accel_graph, self.gyro_graph, self.speed_graph):
            graph.scrubbed.connect(self._seek_time)
            sensors_layout.addWidget(graph)
        self.properties.addTab(sensors_container, icon("imu", 15), "")
        self.properties.setTabToolTip(3, "Sensors")

        map_container = QWidget()
        map_layout = QVBoxLayout(map_container)
        map_layout.setContentsMargins(3, 3, 3, 3)
        map_layout.setSpacing(3)
        self.mapview = MapView()
        self.mapview.picked.connect(self._seek_time)
        map_layout.addWidget(self.mapview, 4)
        # Satellite count and the accuracy figures live on separate axes: 22
        # satellites against a 1.2 PDOP on one scale flattens the PDOP trace
        # into the baseline, which is where a degrading fix would show.
        self.sv_graph = Graph("satellites used", "count")
        self.sv_graph.setMaximumHeight(86)
        self.accuracy_graph = Graph("fix quality", "m / pdop")
        self.accuracy_graph.setMaximumHeight(86)
        for graph in (self.sv_graph, self.accuracy_graph):
            graph.scrubbed.connect(self._seek_time)
            map_layout.addWidget(graph, 1)
        self.properties.addTab(map_container, icon("gnss", 15), "")
        self.properties.setTabToolTip(4, "GNSS")

    def _build_menus(self) -> None:
        """Menu bar."""
        bar = self.menuBar()

        file_menu = bar.addMenu("&File")
        open_action = QAction(icon("session", 14), "Open Dataset…", self)
        open_action.setShortcut(QKeySequence.StandardKey.Open)
        open_action.triggered.connect(self._choose_dataset)
        file_menu.addAction(open_action)

        session_action = QAction(icon("camera_six", 14), "Open Whole Session…", self)
        session_action.setShortcut("Ctrl+Shift+O")
        session_action.setToolTip(
            "Play a full session straight from its H.265, with no extraction step"
        )
        session_action.triggered.connect(lambda: self.open_live_session())
        file_menu.addAction(session_action)
        file_menu.addSeparator()
        quit_action = QAction("Quit", self)
        quit_action.setShortcut(QKeySequence.StandardKey.Quit)
        quit_action.triggered.connect(self.close)
        file_menu.addAction(quit_action)

        view_menu = bar.addMenu("&View")
        for mode, label in (
            (LayoutMode.SINGLE, "Single"),
            (LayoutMode.GRID, "Grid 2 × 3"),
            (LayoutMode.MONTAGE, "Montage"),
        ):
            action = QAction(label, self)
            action.triggered.connect(lambda _c, m=mode: self._set_layout(m))
            view_menu.addAction(action)
        view_menu.addSeparator()
        theme_menu = view_menu.addMenu("Theme")
        for name, pal in PALETTES.items():
            action = QAction(pal.label, self)
            action.triggered.connect(lambda _c, n=name: self.set_palette(n))
            theme_menu.addAction(action)

        play_menu = bar.addMenu("&Playback")
        play_action = QAction("Play / Pause", self)
        play_action.setShortcut(Qt.Key.Key_Space)
        play_action.triggered.connect(self.toggle_play)
        play_menu.addAction(play_action)

        help_menu = bar.addMenu("&Help")
        about = QAction("About", self)
        about.triggered.connect(self._about)
        help_menu.addAction(about)

    # -------------------------------------------------------------- dataset
    def _refresh_dataset_combo(self) -> None:
        """Populate the dataset picker from the usual locations."""
        self._dataset_combo.blockSignals(True)
        self._dataset_combo.clear()
        self._known_datasets: list[Path] = []
        for root in (Path.home() / "blucap-studio-data", Path.cwd()):
            if not root.is_dir():
                continue
            for candidate in sorted(root.iterdir()):
                if candidate.is_dir() and (candidate / "index" / "frames.csv").is_file():
                    self._known_datasets.append(candidate)
                    self._dataset_combo.addItem(f"{candidate.parent.name}/{candidate.name}")
        if not self._known_datasets:
            self._dataset_combo.addItem("no datasets found — use Open…")
        self._dataset_combo.blockSignals(False)

    def _on_dataset_selected(self, index: int) -> None:
        if 0 <= index < len(getattr(self, "_known_datasets", [])):
            self.open_dataset(self._known_datasets[index])

    def _choose_dataset(self) -> None:
        start = Path.home() / "blucap-studio-data"
        chosen = QFileDialog.getExistingDirectory(
            self, "Open Studio dataset", str(start if start.is_dir() else Path.home())
        )
        if chosen:
            self.open_dataset(Path(chosen))

    def open_dataset(self, path: Path) -> None:
        """Load an extracted dataset and rebind every view.

        Args:
            path: Directory produced by ``blucap-studio extract``.
        """
        try:
            dataset = load_dataset(path)
        except (FileNotFoundError, OSError, ValueError) as exc:
            QMessageBox.warning(self, "Cannot open dataset", str(exc))
            return
        self._attach_dataset(dataset, label=str(path))

    def open_live_session(self, session_id: str | None = None) -> None:
        """Open a whole session for direct playback, off the UI thread.

        Args:
            session_id: Which session, or ``None`` to ask.
        """
        if self._opener is not None and self._opener.isRunning():
            self._status_left.setText("already opening a session…")
            return

        sessions = [info for info in self._catalog.list_sessions() if info.is_readable]
        if not sessions:
            QMessageBox.information(
                self, "No sessions", "No readable sessions found under "
                + ", ".join(str(root) for root in self._catalog.roots)
            )
            return

        info = None
        if session_id:
            info = next((s for s in sessions if session_id in s.session_id), None)
        if info is None:
            labels = [
                f"{s.session_id}   {s.verdict}   "
                f"{'' if s.duration_s is None else format(s.duration_s / 60, '.1f') + ' min'}   "
                f"{len(s.cameras)} cams"
                for s in sessions
            ]
            choice, ok = QInputDialog.getItem(
                self, "Open session", "Play a whole session directly:", labels, 0, False
            )
            if not ok:
                return
            info = sessions[labels.index(choice)]

        self._open_progress.setVisible(True)
        self._open_progress.setRange(0, 100)
        self._open_progress.setValue(0)
        self._status_left.setText(f"opening {info.session_id}…")

        self._opener = SessionOpenWorker(info, decode_width=DEFAULT_DECODE_WIDTH)
        self._opener.progress.connect(self._on_open_progress)
        self._opener.failed.connect(self._on_open_failed)
        self._opener.opened.connect(
            lambda dataset: self._attach_dataset(dataset, label=info.session_id)
        )
        self._opener.start()

    def _stop_decoder(self) -> None:
        """Shut the decode thread down cleanly.

        Waited on rather than terminated: killing a thread mid-decode leaves the
        VideoCapture holding file handles and, with the GStreamer path, can wedge
        the hardware decoder until the process restarts.
        """
        if self._decoder is None:
            return
        self._decoder.stop()
        self._decoder.wait(3000)
        self._decoder = None

    def _on_open_progress(self, message: str, fraction: float) -> None:
        self._open_progress.setValue(int(fraction * 100))
        self._status_left.setText(message)

    def _on_open_failed(self, message: str) -> None:
        self._open_progress.setVisible(False)
        QMessageBox.warning(self, "Cannot open session", message)
        self._status_left.setText(message)

    def _attach_dataset(self, dataset: Dataset, *, label: str) -> None:
        """Bind a dataset -- extracted or live -- to every view."""
        self._stop_playback()
        self._stop_decoder()
        if self._dataset is not None and self._dataset is not dataset:
            self._dataset.close()

        clear_pixmap_cache()
        self.viewport.clear_images()
        self._open_progress.setVisible(False)

        self._dataset = dataset
        self._decoder = DecodeWorker(dataset)
        self._decoder.ready.connect(self._on_frames_ready)
        self._decoder.start()

        kind = "session" if dataset.live else "dataset"
        self.setWindowTitle(f"BluCap Studio — {dataset.session_id} ({kind})")

        self.viewport.set_cameras(dataset.cameras, dataset.camera_devices)
        self.viewport.set_primary(dataset.reference_camera)
        self.timeline.set_dataset(dataset)
        self.sync_inspector.set_dataset(dataset)
        self.mapview.set_dataset(dataset)

        self._camera_combo.clear()
        self._camera_combo.addItems(dataset.cameras)
        self._camera_combo.setCurrentText(dataset.reference_camera)

        self._populate_outliner()
        self._populate_session_properties()
        self._populate_sensor_graphs()

        for button in self._export_buttons.values():
            button.setEnabled(True)
        self._mine_button.setEnabled(True)
        self._sweep_button.setEnabled(self._perception.backend.available)
        self._run_perception.setEnabled(True)
        self._run_all_perception.setEnabled(True)
        self._perception.clear_cache()
        self._sweep_metrics = {}
        self._events = []

        self._refresh_dataset_combo()
        if not dataset.live:
            for index, known in enumerate(self._known_datasets):
                if str(known) == label:
                    self._dataset_combo.setCurrentIndex(index)
                    break
        else:
            # A non-editable combo ignores setCurrentText, so the live session
            # has to be inserted as a real entry to show in the picker.
            entry = f"[session] {dataset.session_id}"
            if self._dataset_combo.findText(entry) < 0:
                self._dataset_combo.insertItem(0, entry)
                self._known_datasets.insert(0, dataset.root)
            self._dataset_combo.setCurrentIndex(self._dataset_combo.findText(entry))

        self.seek(0)
        self.dataset_changed.emit(dataset)
        source = dataset.source.describe if dataset.source is not None else "no source"
        self._status_left.setText(
            f"loaded {label} — {len(dataset)} instants, "
            f"{dataset.duration_s / 60:.1f} min, {source}"
        )

    def _populate_outliner(self) -> None:
        """Rebuild the tree of everything in the dataset."""
        self.outliner.clear()
        if self._dataset is None:
            return
        dataset = self._dataset

        root = QTreeWidgetItem([dataset.session_id])
        root.setIcon(0, icon("session", 14))
        self.outliner.addTopLevelItem(root)

        cameras = QTreeWidgetItem([f"Cameras ({len(dataset.cameras)})"])
        cameras.setIcon(0, icon("camera_six", 14))
        root.addChild(cameras)
        devices = dataset.camera_devices
        for camera_id in dataset.cameras:
            count = len(dataset.frames_by_camera.get(camera_id, []))
            item = QTreeWidgetItem([f"{camera_id}   {count}"])
            item.setIcon(0, icon("camera", 14, colour=camera_colour(camera_id)))
            item.setToolTip(0, devices.get(camera_id) or "device unknown")
            item.setData(0, Qt.ItemDataRole.UserRole, ("camera", camera_id))
            cameras.addChild(item)

        sensors = QTreeWidgetItem(["Sensors"])
        sensors.setIcon(0, icon("chip", 14))
        root.addChild(sensors)
        if dataset.imu:
            item = QTreeWidgetItem([f"imu0   {len(dataset.imu)} @100 Hz"])
            item.setIcon(0, icon("imu", 14))
            item.setData(0, Qt.ItemDataRole.UserRole, ("tab", 3))
            sensors.addChild(item)
        if dataset.gnss:
            fixes = sum(1 for record in dataset.gnss if record.has_position)
            item = QTreeWidgetItem([f"gnss0   {fixes}/{len(dataset.gnss)} fix"])
            item.setIcon(0, icon("gnss", 14))
            item.setData(0, Qt.ItemDataRole.UserRole, ("tab", 4))
            sensors.addChild(item)

        sync = QTreeWidgetItem([f"Sync groups ({len(dataset)})"])
        sync.setIcon(0, icon("sync", 14))
        sync.setData(0, Qt.ItemDataRole.UserRole, ("tab", 2))
        root.addChild(sync)

        self._mined_root = QTreeWidgetItem(["Mined events (0)"])
        self._mined_root.setIcon(0, icon("miner", 14))
        root.addChild(self._mined_root)

        root.setExpanded(True)
        cameras.setExpanded(True)
        sensors.setExpanded(True)

    def _populate_session_properties(self) -> None:
        """Fill the session tab from the extraction provenance."""
        if self._dataset is None:
            return
        dataset = self._dataset
        provenance = dataset.provenance

        self._prop_rows["session_id"].set_value(dataset.session_id)
        verdict = str(provenance.get("session_verdict", "unknown"))
        self._prop_rows["verdict"].set_value(verdict)
        self._prop_rows["verdict"].set_colour(state_colour(verdict, self._palette_name))
        self._prop_rows["complete"].set_value(str(provenance.get("session_complete", "–")))
        self._prop_rows["clock"].set_value(provenance.get("clock_trust") or None)
        self._prop_rows["reference"].set_value(dataset.reference_camera)
        start = provenance.get("start_frame_idx")
        count = provenance.get("requested_frames")
        self._prop_rows["window"].set_value(
            f"{start}..{start + count - 1}" if start is not None and count else None
        )
        self._prop_rows["duration"].set_value(f"{dataset.duration_s:.3f} s")
        self._prop_rows["frames"].set_value(str(len(dataset)))
        self._prop_rows["quality"].set_value(str(provenance.get("jpeg_quality", "–")))

    #: Most points a sensor trace keeps in memory.
    #:
    #: A 44-minute session holds 265,843 IMU samples. Six accelerometer and
    #: gyroscope traces built from all of them is 1.6 million Python tuples --
    #: hundreds of megabytes, for detail no screen can show. Thinning to 12,000
    #: keeps roughly six samples per pixel column on a wide display, which is
    #: still more than the plot's own min/max decimation will use.
    _MAX_TRACE_POINTS = 12_000

    def _thin(self, records: list, value):
        """Build a trace, keeping at most :data:`_MAX_TRACE_POINTS` points.

        Thinning takes every *n*-th sample rather than averaging: these traces
        are read for transients -- a pothole, a brake -- and an average would
        smooth away the very features being looked for. The plot widget applies
        a further min/max reduction at paint time, which preserves the envelope
        of whatever survives here.
        """
        count = len(records)
        if not count:
            return []
        step = max(1, count // self._MAX_TRACE_POINTS)
        return [
            (records[i].session_t_ns / 1e9, value(records[i]))
            for i in range(0, count, step)
        ]

    def _populate_sensor_graphs(self) -> None:
        """Build the IMU and GNSS traces."""
        if self._dataset is None:
            return
        dataset = self._dataset
        pal = palette(self._palette_name)

        accel = [
            Series(
                name, colour,
                self._thin(dataset.imu, lambda r, a=axis: r.accel[a] if r.accel else None),
            )
            for axis, (name, colour) in enumerate(
                (("ax", "#e8913c"), ("ay", "#5cb85c"), ("az", "#6f8ad1"))
            )
        ]
        self.accel_graph.set_series(accel)
        self.accel_graph.set_time_range(0.0, dataset.duration_s)

        gyro = [
            Series(
                name, colour,
                self._thin(dataset.imu, lambda r, a=axis: r.gyro[a] if r.gyro else None),
            )
            for axis, (name, colour) in enumerate(
                (("gx", "#e8913c"), ("gy", "#5cb85c"), ("gz", "#a97bd0"))
            )
        ]
        self.gyro_graph.set_series(gyro)
        self.gyro_graph.set_time_range(0.0, dataset.duration_s)

        self.speed_graph.set_series([
            Series("speed", pal["ACCENT"],
                   self._thin(dataset.gnss, lambda r: r.speed_kmh), fill=True)
        ])
        self.speed_graph.set_time_range(0.0, dataset.duration_s)

        self.sv_graph.set_series([
            Series("num_sv", "#5cb85c",
                   self._thin(dataset.gnss,
                              lambda r: float(r.num_sv) if r.num_sv is not None else None),
                   fill=True)
        ])
        self.sv_graph.set_time_range(0.0, dataset.duration_s)

        self.accuracy_graph.set_series([
            Series("pdop", "#d9a23c", self._thin(dataset.gnss, lambda r: r.pdop)),
            Series("h_acc m", "#4ec9c9", self._thin(dataset.gnss, lambda r: r.h_acc_m)),
        ])
        self.accuracy_graph.set_time_range(0.0, dataset.duration_s)

    # -------------------------------------------------------------- playback
    def current_index(self) -> int:
        """Current group index."""
        return self.timeline.current()

    #: While playing a multi-camera layout, secondary tiles are refreshed only
    #: every Nth instant.
    #:
    #: Six 1920x1536 H.265 streams need 180 decodes a second for realtime, and
    #: software decode on this Orin sustains about 110 in total -- measured 27.9
    #: instants/s for one camera against 1.6 for six. Decoding all six every
    #: frame therefore cannot keep up, and worse, falling behind makes each
    #: subsequent request skip further, which costs *more* decode because H.265
    #: must still decode the frames it skips.
    #:
    #: Refreshing the focused camera every frame and the other five every sixth
    #: brings the load to roughly 30 + 25 decodes a second, which does fit. The
    #: view you are actually watching is smooth; the surrounding context updates
    #: five times a second, which is ample for noticing a vehicle entering from
    #: the side. Every tile still shows its own true capture time.
    _SECONDARY_STRIDE = 6

    def _visible_cameras(self, index: int | None = None) -> list[str]:
        """Cameras that need decoding for the current layout and instant.

        Args:
            index: Instant being requested, used to stagger secondary cameras.
                ``None`` means "all of them", which is what a paused view or a
                deliberate seek wants.
        """
        if self._dataset is None:
            return []

        primary = self.viewport.primary() or self._dataset.cameras[0]
        if self.viewport.mode() is LayoutMode.SINGLE:
            return [primary]

        others = [c for c in self._dataset.cameras if c != primary]
        if index is None or not self._playing:
            return [primary, *others]
        if index % self._SECONDARY_STRIDE == 0:
            return [primary, *others]
        return [primary]

    def _on_frames_ready(self, group_index: int, images: dict) -> None:
        """Paint frames the decoder finished, and request the next instant.

        Frames are painted even when the playhead has already moved past them.
        Decoding six streams takes longer than one frame period, so a decode is
        *always* slightly late; requiring it to match the current index exactly
        meant nothing was ever painted and playback showed a frozen picture.

        The picture therefore trails the playhead by one decode -- reported as
        ``lag`` in the viewport footer, and typically well under a tenth of a
        second. What does not drift is the *relationship* between the picture and
        the sensors: the frames, the GNSS values and the IMU values shown all
        come from ``group_index``, the instant that was actually decoded, so they
        remain exactly consistent with one another however far behind wall-clock
        they are.
        """
        dataset = self._dataset
        if dataset is None or not images:
            return

        group = dataset.groups[group_index]
        self.viewport.set_group(group, images)
        self._displayed_index = group_index

        now = time.monotonic()
        # Throttle the readouts. The graphs, map and sync inspector each repaint
        # on a playhead move, and refreshing all of them for every decoded frame
        # competes with the decoder for the very CPU it needs. Ten hertz is
        # faster than the eye tracks a moving cursor and costs a third as much.
        if now - self._last_readout >= 0.1 or not self._playing:
            self._last_readout = now
            self._update_sensor_readout(group)
            self._update_stats()

        self._decode_stamps.append(now)
        while self._decode_stamps and now - self._decode_stamps[0] > 2.0:
            self._decode_stamps.pop(0)
        self._decoded_fps = len(self._decode_stamps) / 2.0

        # Chain the next request while playing, so the decoder is never idle
        # waiting for a timer tick it is already behind.
        if self._playing and self._decoder is not None:
            target = self.current_index()
            if target != group_index:
                self._decoder.request(target, self._visible_cameras(target))

    def seek(self, index: int) -> None:
        """Show a group by index."""
        if self._dataset is None or not len(self._dataset.groups):
            return
        index = max(0, min(index, len(self._dataset) - 1))
        group = self._dataset.groups[index]

        self.timeline.set_current(index)
        self.viewport.set_group(group)
        if self._decoder is not None:
            self._decoder.request(index, self._visible_cameras(index))

        self._frame_row.set_value(f"{index} / {len(self._dataset) - 1}")
        self._time_row.set_value(f"{group.session_t_s:.3f} s")
        if not self._playing:
            self._update_camera_properties()
            self._update_stats()
            self._update_sensor_readout(group)

        # Overlays are recomputed while scrubbing but not while playing: even at
        # 40 ms a model cannot keep up with a 33 ms frame budget across six
        # tiles, and a player that stutters is worse than one whose overlays
        # pause. Cached results still paint during playback.
        if not self._playing and self._enabled_overlays():
            self._analyse_current()

    def _seek_time(self, t_seconds: float) -> None:
        """Seek by time in seconds."""
        if self._dataset is None:
            return
        group = self._dataset.group_at_time(int(t_seconds * 1e9))
        if group is not None:
            self.seek(group.index)

    def toggle_play(self) -> None:
        """Start or stop playback."""
        if self._dataset is None:
            return
        if self._playing:
            self._stop_playback()
            return

        self._playing = True
        self._play_button.setIcon(icon("pause", 15))
        self._anchor_playback()
        # Tick faster than the frame rate so the wall-clock position is sampled
        # finely; the tick itself is cheap because it only computes an index.
        self._play_timer.start(10)

    def _stop_playback(self) -> None:
        """Halt playback and reset the transport button."""
        self._play_timer.stop()
        if self._playing:
            self._playing = False
            self._play_button.setIcon(icon("play", 15))

    def _anchor_playback(self) -> None:
        """Pin the wall clock to the current position."""
        if self._dataset is None:
            return
        self._play_wall_anchor = time.monotonic()
        self._play_time_anchor = self._dataset.groups[self.current_index()].session_t_s

    def _speed(self) -> float:
        """Playback speed multiplier from the combo."""
        try:
            return float(self._speed_combo.currentText().rstrip("×"))
        except ValueError:
            return 1.0

    def _apply_speed(self) -> None:
        """Re-anchor so a speed change takes effect from here, not retroactively."""
        if self._playing:
            self._anchor_playback()

    def _advance(self) -> None:
        """Timer tick: move the playhead to wherever the wall clock says.

        Position is computed from elapsed real time, never by incrementing a
        frame counter. That is what keeps a 44-minute session playing at true
        speed on a machine that cannot decode six streams at 30 fps: frames are
        skipped, time is not. It also means the GNSS and IMU values shown always
        belong to the instant on screen, because both are looked up from the same
        wall-clock-derived index.
        """
        dataset = self._dataset
        if dataset is None or not len(dataset.groups):
            return

        elapsed = (time.monotonic() - self._play_wall_anchor) * self._speed()
        target = self._play_time_anchor + elapsed

        if target >= dataset.duration_s:
            if not self._loop:
                self._stop_playback()
                self.seek(len(dataset) - 1)
                return
            self._play_wall_anchor = time.monotonic()
            self._play_time_anchor = 0.0
            target = 0.0

        index = dataset.group_index_at_time(int(target * 1e9))
        if index is None or index == self.current_index():
            return

        # Deliberately *not* seek(). A full seek repaints the viewport, the
        # timeline, the sync inspector and five graphs, and rebuilds the camera
        # property rows. Doing that thirty times a second starved the decode
        # thread so badly that playback managed six frames a second on a stream
        # that decodes at ninety.
        #
        # While playing, a tick only moves the playhead and asks for pixels.
        # Everything else is refreshed when frames actually arrive, at whatever
        # rate the decoder sustains.
        self.timeline.set_current(index)
        if self._decoder is not None:
            self._decoder.request(index, self._visible_cameras(index))

    # -------------------------------------------------------------- helpers
    def _set_layout(self, mode: LayoutMode) -> None:
        self.viewport.set_mode(mode)
        self._viewport_label.setText(
            {"single": "Viewport — single", "grid": "Viewport — 2 × 3", "montage": "Viewport — montage"}[
                str(mode)
            ]
        )

    def viewport_set_labels(self, visible: bool) -> None:
        """Toggle tile captions."""
        self.viewport.set_labels_visible(visible)

    def viewport_set_offsets(self, visible: bool) -> None:
        """Toggle per-tile offset readouts."""
        self.viewport.set_offsets_visible(visible)

    def _on_primary_changed(self, camera_id: str) -> None:
        self._camera_combo.setCurrentText(camera_id)
        self._update_camera_properties()

    def _on_outliner_click(self, item: QTreeWidgetItem, column: int) -> None:
        payload = item.data(0, Qt.ItemDataRole.UserRole)
        if not payload:
            return
        kind, value = payload
        if kind == "camera":
            self.viewport.set_primary(value)
            self.properties.setCurrentIndex(1)
        elif kind == "tab":
            self.properties.setCurrentIndex(value)
        elif kind == "frame":
            self.seek(int(value))

    def _update_camera_properties(self) -> None:
        """Fill the camera tab for the focused camera at the current frame."""
        if self._dataset is None or not self._dataset.groups:
            return
        camera_id = self.viewport.primary()
        group = self._dataset.groups[self.current_index()]
        frame = group.frames.get(camera_id)

        self._prop_rows["cam_id"].set_value(camera_id)
        self._prop_rows["cam_device"].set_value(self._dataset.camera_devices.get(camera_id))
        if frame is None:
            for key in ("cam_frame", "cam_mono", "cam_offset", "cam_file"):
                self._prop_rows[key].set_value(None)
            return
        offset = group.offsets_us.get(camera_id)
        self._prop_rows["cam_frame"].set_value(str(frame.frame_idx))
        self._prop_rows["cam_mono"].set_value(str(frame.mono_ns))
        self._prop_rows["cam_offset"].set_value(
            f"{offset:+.1f} µs" if offset is not None else None
        )
        # An extracted frame is a file; a live one is a position inside a
        # segment. Show whichever this actually is rather than inventing a name.
        if frame.path is not None:
            self._prop_rows["cam_file"].set_value(frame.path.name)
        elif frame.segment_index is not None:
            self._prop_rows["cam_file"].set_value(
                f"seg {frame.segment_index:05d} +{frame.frame_in_segment}"
            )
        else:
            self._prop_rows["cam_file"].set_value(None)

    def _update_sensor_readout(self, group) -> None:
        """Move the sensor views to the instant actually on screen."""
        if self._dataset is None:
            return
        t = group.session_t_s
        self.sync_inspector.set_playhead(t)
        self.mapview.set_current_time(t)
        for graph in (
            self.accel_graph, self.gyro_graph, self.speed_graph,
            self.sv_graph, self.accuracy_graph,
        ):
            graph.set_playhead(t)

    def _update_stats(self) -> None:
        """Refresh the header counters and the viewport footer readout."""
        if self._dataset is None:
            self._stats.setText("no dataset")
            return
        dataset = self._dataset
        group = dataset.groups[self.current_index()]
        decoded = (
            f"  decode:{self._decoded_fps:4.1f}fps" if self._playing and dataset.live else ""
        )
        self._stats.setText(
            f"cams:{len(dataset.cameras)}  frames:{len(dataset)}  "
            f"{dataset.frame_rate:.2f}fps  imu:{len(dataset.imu)}  "
            f"gnss:{len(dataset.gnss)}{decoded}"
        )
        lag = ""
        if dataset.live and self._playing:
            behind = group.session_t_s - dataset.groups[self._displayed_index].session_t_s
            if behind > 0.001:
                lag = f"   lag={behind * 1000:4.0f}ms"
        self._viewport_readout.setText(
            f"t={group.session_t_s:7.3f}s   spread={group.spread_us:8.1f}µs   "
            f"ref={group.reference_frame_idx}{lag}"
        )
        colour = palette(self._palette_name)["ERR"] if not group.usable else ""
        self._status_right.setText(
            "spread over one frame period" if not group.usable else ""
        )
        if colour:
            self._status_right.setStyleSheet(f"color: {colour};")

    # ----------------------------------------------------------- perception
    def _refresh_perception_panel(self) -> None:
        """Reflect backend and per-model status in the tool shelf."""
        backend = self._perception.backend
        self._backend_row.set_value(backend.describe())
        self._backend_row.set_colour(
            palette(self._palette_name)["OK" if backend.gpu else "WARN"]
            if backend.available
            else palette(self._palette_name)["ERR"]
        )
        self._device_badge.setText(backend.device if backend.available else "no accelerator")

        for kind in MODEL_KINDS:
            status = self._perception.status(kind)
            row = self._model_rows[kind]
            row.set_value(status.describe())
            row.set_colour(
                state_colour(
                    {"ready": "ok", "loading": "running", "unavailable": "failed"}.get(
                        status.state, "queued"
                    ),
                    self._palette_name,
                )
            )
            box = self._overlay_boxes[kind]
            box.setEnabled(status.available)
            if not status.available:
                box.setToolTip(status.detail)

    def _enabled_overlays(self) -> tuple[ModelKind, ...]:
        """Which overlays the user has switched on."""
        return tuple(
            kind for kind in MODEL_KINDS if self._overlay_boxes[kind].isChecked()
        )

    def _on_overlay_toggled(self, kind: str, checked: bool) -> None:
        """Load the model on first enable, then analyse the current frame."""
        if not checked:
            self._update_overlay_note()
            self.viewport.update()
            return

        status = self._perception.status(kind)  # type: ignore[arg-type]
        if status.ready:
            self._analyse_current()
            self._update_overlay_note()
            return

        if self._loader is not None and self._loader.isRunning():
            self._status_left.setText("already loading a model…")
            return

        self._status_left.setText(f"loading {kind}…")
        self._loader = ModelLoadWorker(self._perception, [kind])  # type: ignore[list-item]
        self._loader.progress.connect(
            lambda k, message: self._status_left.setText(f"{k}: {message}")
        )
        self._loader.finished_loading.connect(self._on_model_loaded)
        self._loader.all_done.connect(self._analyse_current)
        self._loader.start()
        self._refresh_perception_panel()

    def _on_model_loaded(self, kind: str, ok: bool, detail: str) -> None:
        """Update the panel and the toggle after a load attempt."""
        self._refresh_perception_panel()
        if ok:
            self._status_left.setText(f"{kind} ready — {detail}")
            self._sweep_button.setEnabled(self._dataset is not None)
        else:
            self._status_left.setText(f"{kind} unavailable — {detail}")
            self._overlay_boxes[kind].setChecked(False)
        self._update_overlay_note()

    def _update_overlay_note(self) -> None:
        """Show the quality caveats of whichever overlays are active."""
        notes = []
        for kind in self._enabled_overlays():
            note = self._perception.status(kind).note
            if note:
                notes.append(f"{kind}: {note}")
        self._overlay_note.setText("\n".join(notes))

    def _analyse_current(self) -> None:
        """Run enabled models on the cameras currently visible.

        Runs on the UI thread: a single frame is tens of milliseconds once the
        engine exists, and pushing it to a worker would add more latency in
        scheduling than it saves. Engine *building* is what goes to a thread.
        """
        kinds = self._enabled_overlays()
        if not kinds or self._dataset is None or not self._dataset.groups:
            self.viewport.update()
            return

        import cv2

        group = self._dataset.groups[self.current_index()]
        cameras = (
            [self.viewport.primary()]
            if self.viewport.mode() is LayoutMode.SINGLE
            else list(self._dataset.cameras)
        )

        for camera_id in cameras:
            frame = group.frames.get(camera_id)
            if frame is None:
                continue
            if self._perception.cached(camera_id, frame.frame_idx) is not None:
                cached = self._perception.cached(camera_id, frame.frame_idx)
                if cached is not None and all(cached.has(k) for k in kinds):
                    continue
            image = self._image_for(frame)
            if image is None:
                continue
            self._perception.analyse(image, camera_id, frame.frame_idx, kinds)

        self._refresh_perception_panel()
        self.viewport.update()

    def _image_for(self, frame):
        """Pixels for a frame, whether it is a still on disk or inside a segment.

        A live session has no ``path``, so perception is run on the same decoded
        buffer the viewport is showing. That buffer is 1280 px wide, which is
        above every model's own input size -- 960 for detection, 768 for
        segmentation, 256 for depth -- so nothing is lost by not re-reading the
        full 1920 px frame.
        """
        if self._dataset is None or self._dataset.source is None:
            return None
        from blucap.studio.data.source import FrameRequest

        return self._dataset.source.fetch(
            FrameRequest(
                camera_id=frame.camera_id,
                frame_idx=frame.frame_idx,
                segment_index=frame.segment_index,
                frame_in_segment=frame.frame_in_segment,
                path=frame.path,
            )
        )

    def _paint_overlays(self, painter, rect, camera_id: str, group) -> None:
        """Viewport overlay callback: draw whatever has been computed."""
        kinds = self._enabled_overlays()
        if not kinds:
            return
        frame = group.frames.get(camera_id)
        if frame is None:
            return
        analysis = self._perception.cached(camera_id, frame.frame_idx)
        if analysis is None:
            return

        # Source size maps model coordinates into the tile. It must be the size
        # the models actually ran on, which differs between an extracted still
        # (1920x1536) and a live session (decoded to 1280 wide). Taking it from
        # a produced mask is exact; the sensor's own aspect is the fallback.
        source = None
        if analysis.segmentation is not None:
            source = analysis.segmentation.labels.shape[:2]
        elif analysis.depth is not None:
            source = analysis.depth.inverse_depth.shape[:2]
        if source is None:
            cached = self.viewport.image_for(camera_id)
            source = cached.shape[:2] if cached is not None else (1536, 1920)

        for kind in overlays.OVERLAY_ORDER:
            if kind not in kinds:
                continue
            if kind == "depth":
                overlays.draw_depth(painter, rect, analysis, source)
            elif kind == "drivable":
                overlays.draw_segmentation(
                    painter, rect, analysis, source,
                    drivable_only=self._drivable_only.isChecked(),
                )
            elif kind == "lane":
                overlays.draw_lanes(painter, rect, analysis, source)
            elif kind == "detect":
                overlays.draw_detections(painter, rect, analysis, source)

    # --------------------------------------------------------------- miner
    def _run_miner(self) -> None:
        """Score the dataset and populate the outliner and timeline."""
        if self._dataset is None:
            return
        self._events = mine(
            self._dataset,
            config=MinerConfig(),
            vision=self._sweep_metrics or None,
        )
        self._populate_mined_events()
        self._status_left.setText(
            f"mined {len(self._events)} events from {len(self._dataset)} instants"
        )

    def _populate_mined_events(self) -> None:
        """Fill the outliner branch and mark the timeline."""
        self._mined_root.takeChildren()
        counts: dict[str, int] = {}
        for event in self._events:
            counts[event.category] = counts.get(event.category, 0) + 1
            item = QTreeWidgetItem([event.summary()])
            item.setIcon(0, icon("anomaly", 14, colour=event.colour))
            item.setData(0, Qt.ItemDataRole.UserRole, ("frame", event.group_index))
            item.setToolTip(0, "\n".join(signal.describe() for signal in event.signals))
            self._mined_root.addChild(item)

        self._mined_root.setText(0, f"Mined events ({len(self._events)})")
        self._mined_root.setExpanded(True)
        self._mine_count.set_value(
            ", ".join(f"{name} {count}" for name, count in sorted(counts.items()))
            or "none"
        )
        self.timeline.set_marks(
            {event.group_index: event.colour for event in self._events}
        )

    def _run_sweep(self) -> None:
        """Run perception across the dataset to add vision signals to mining."""
        if self._dataset is None:
            return
        if self._sweeper is not None and self._sweeper.isRunning():
            self._sweeper.cancel()
            self._status_left.setText("cancelling sweep…")
            return

        kinds = self._enabled_overlays()
        if not kinds:
            QMessageBox.information(
                self,
                "Nothing to sweep",
                "Enable at least one overlay first — the sweep runs the models "
                "you have switched on.",
            )
            return

        # Stride 3 at 30 fps is a sample every 100 ms, which is finer than the
        # 5 Hz GNSS signals it will be mined alongside, at a third of the cost.
        self._sweeper = SweepWorker(
            self._perception, self._dataset, self._dataset.reference_camera, kinds, stride=3
        )
        self._sweep_progress.setVisible(True)
        self._sweep_progress.setRange(0, 100)
        self._sweeper.progress.connect(
            lambda done, total: self._sweep_progress.setValue(int(100 * done / max(1, total)))
        )
        self._sweeper.finished_sweep.connect(self._on_sweep_done)
        self._sweep_button.setText("Cancel sweep")
        self._sweeper.start()

    def _on_sweep_done(self, result: SweepResult) -> None:
        """Store sweep metrics and re-mine with them."""
        self._sweep_metrics = result.metrics
        self._sweep_progress.setVisible(False)
        self._sweep_button.setText("Add vision signals (sweep)")
        self._mine_vision.set_value(
            f"{result.analysed} frames" + (" (cancelled)" if result.cancelled else "")
        )
        self._status_left.setText(
            f"sweep analysed {result.analysed} frames; re-mining with vision signals"
        )
        self._run_miner()

    def set_palette(self, name: str) -> None:
        """Switch theme across every custom widget."""
        self._palette_name = name
        self.setStyleSheet(stylesheet(name))
        self.viewport.set_palette_name(name)
        self.timeline.set_palette_name(name)
        self.sync_inspector.set_palette_name(name)
        self.mapview.set_palette_name(name)
        for graph in (self.accel_graph, self.gyro_graph, self.speed_graph, self.sv_graph, self.accuracy_graph):
            graph.set_palette_name(name)
        self._populate_session_properties()

    # -------------------------------------------------------------- exports
    def _export_montage(self) -> None:
        """Save the current viewport as a PNG."""
        if self._dataset is None:
            return
        target, _ = QFileDialog.getSaveFileName(
            self, "Save montage", str(Path.home() / "montage.png"), "PNG (*.png)"
        )
        if not target:
            return
        pixmap = self.viewport.grab()
        if pixmap.save(target):
            self._status_left.setText(f"saved {target}")
        else:
            QMessageBox.warning(self, "Export failed", f"Could not write {target}")

    def _export_sync_csv(self) -> None:
        """Copy the dataset's sync table somewhere convenient."""
        if self._dataset is None:
            return
        source = self._dataset.root / "index" / "sync_groups.csv"
        target, _ = QFileDialog.getSaveFileName(
            self, "Export sync table", str(Path.home() / "sync_groups.csv"), "CSV (*.csv)"
        )
        if not target:
            return
        try:
            Path(target).write_bytes(source.read_bytes())
            self._status_left.setText(f"exported {target}")
        except OSError as exc:
            QMessageBox.warning(self, "Export failed", str(exc))

    def _about(self) -> None:
        QMessageBox.about(
            self,
            "BluCap Studio",
            f"<b>BluCap Studio {__version__}</b><br><br>"
            "Offline inspection of six-camera BluCap sessions.<br><br>"
            "The cameras are free-running: every cross-camera and cross-sensor "
            "join in this application is made on <tt>mono_ns</tt>, never on frame "
            "index. No camera calibration exists for this rig, so all overlays "
            "are image-space only.",
        )

    def closeEvent(self, event) -> None:  # noqa: N802
        """Stop every worker before the window goes away.

        Qt destroys the widget as soon as this returns; a decode thread still
        touching a VideoCapture at that point crashes the process on exit.
        """
        self._stop_playback()
        self._stop_decoder()
        for worker in (self._opener, self._loader, self._sweeper):
            if worker is not None and worker.isRunning():
                if hasattr(worker, "cancel"):
                    worker.cancel()
                worker.wait(3000)
        self._perception.unload()
        if self._dataset is not None:
            self._dataset.close()
        super().closeEvent(event)

    def keyPressEvent(self, event) -> None:  # noqa: N802
        if event.key() == Qt.Key.Key_Space:
            self.toggle_play()
        elif event.key() == Qt.Key.Key_Left:
            self.seek(self.current_index() - 1)
        elif event.key() == Qt.Key.Key_Right:
            self.seek(self.current_index() + 1)
        elif event.key() == Qt.Key.Key_Home:
            self.seek(0)
        elif event.key() == Qt.Key.Key_End:
            self.seek(len(self._dataset or []) - 1)
        else:
            super().keyPressEvent(event)


def main(argv: list[str] | None = None) -> int:
    """Entry point for ``blucap-studio-gui``.

    Args:
        argv: Argument vector; the first positional is an optional dataset path.

    Returns:
        Process exit status.
    """
    argv = list(sys.argv if argv is None else argv)
    app = QApplication(argv)
    app.setApplicationName("BluCap Studio")

    dataset_path: Path | None = None
    for candidate in argv[1:]:
        if not candidate.startswith("-"):
            dataset_path = Path(candidate)
            break

    window = StudioWindow(dataset_path)
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
