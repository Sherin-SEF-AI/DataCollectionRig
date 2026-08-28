"""Presentation widgets. Layout and painting only, no I/O and no protocol.

Every widget takes an already-derived state object from :mod:`blucap.gui.model`
and renders it. None of them opens a socket, parses a frame or decides what a
value means, which keeps the interesting logic testable without a display and
keeps these classes short enough to audit by eye.

The two charts are drawn with plain :class:`~PyQt6.QtGui.QPainter`. A chart
library would be a second rendering stack, a packaging problem on aarch64 and
several megabytes of dependency, for two line charts on a dashboard that has to
stay light enough to run beside six hardware encoders.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final

from PyQt6.QtCore import QPointF, QRectF, QSize, Qt
from PyQt6.QtCore import pyqtSignal as Signal
from PyQt6.QtGui import QColor, QFont, QImage, QPainter, QPen, QPixmap
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QPushButton,
    QSizePolicy,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from blucap.gui.model import (
    DASH,
    ENCODER_UNAVAILABLE_NOTE,
    EVENT_FEED_CAP,
    PALETTE,
    CameraTileState,
    ClockState,
    DiskState,
    SensorTileState,
    EngineState,
    EventRow,
    SessionState,
    SparklineSeries,
    SystemState,
    ThermalState,
    fmt_optional,
)

__all__ = [
    "Banner",
    "CameraTile",
    "ClockBadge",
    "SensorStrip",
    "DiskGauge",
    "EngineBadge",
    "EventFeed",
    "ReferenceLine",
    "SessionControls",
    "Sparkline",
    "SystemStrip",
    "TempStrip",
    "STYLESHEET",
]

#: Longest gap between consecutive chart points that is drawn as a continuous
#: line. The engine emits status every 2 s, so a wider gap means frames were
#: missed -- a reconnect, or an engine that stalled -- and joining across it
#: would draw a straight line through time in which nothing was measured.
_CHART_GAP_S: Final[float] = 8.0

#: Narrowest time axis a chart will draw. Below this the first few samples
#: would be spread across the full width and every jitter would look like an
#: excursion.
_MIN_AXIS_S: Final[float] = 60.0

#: Thumbnail box height. Previews exist to confirm a lens is not blocked or
#: blinded, which does not need pixels; the engine downscales to 320x240 and
#: sends at 1 fps precisely so a dashboard never decodes a full stream.
_THUMBNAIL_HEIGHT: Final[int] = 132

#: Application stylesheet. One dark theme in one place; widgets set only the
#: colours that carry meaning (health, severity, thresholds) programmatically.
STYLESHEET: Final[str] = f"""
/* Colour and font cascade to everything; the window paints the background.
   A `background-color` on the bare QWidget selector would apply to QLabel too,
   and every label would then paint an opaque rectangle of window background
   over the card it sits on. */
QWidget {{
    color: {PALETTE["text"]};
    font-size: 12px;
}}
QMainWindow, QDialog {{ background-color: {PALETTE["bg"]}; }}
QLabel {{ background: transparent; }}
QFrame#card {{
    background-color: {PALETTE["panel"]};
    border: 1px solid {PALETTE["border"]};
    border-radius: 6px;
}}
QFrame#tile {{
    background-color: {PALETTE["panel"]};
    border: 1px solid {PALETTE["border"]};
    border-radius: 6px;
}}
QLabel#cardTitle {{
    color: {PALETTE["muted"]};
    font-size: 11px;
    font-weight: bold;
    letter-spacing: 1px;
}}
QLabel#muted {{ color: {PALETTE["muted"]}; }}
QLabel#tileId {{ font-size: 14px; font-weight: bold; }}
QLabel#metricValue {{ font-size: 13px; }}
QLineEdit {{
    background-color: {PALETTE["panel_alt"]};
    border: 1px solid {PALETTE["border"]};
    border-radius: 4px;
    padding: 6px;
    selection-background-color: {PALETTE["accent"]};
}}
QPushButton {{
    background-color: {PALETTE["panel_alt"]};
    border: 1px solid {PALETTE["border"]};
    border-radius: 4px;
    padding: 7px 14px;
}}
QPushButton:hover:!disabled {{ border-color: {PALETTE["accent"]}; }}
QPushButton:disabled {{ color: {PALETTE["muted"]}; }}
QPushButton#start:enabled {{ background-color: #1d4d2b; border-color: {PALETTE["ok"]}; font-weight: bold; }}
QPushButton#stop:enabled {{ background-color: #5a2320; border-color: {PALETTE["failed"]}; font-weight: bold; }}
QPushButton#thumb {{ padding: 3px 8px; font-size: 11px; }}
QPushButton#thumb:checked {{ border-color: {PALETTE["accent"]}; color: {PALETTE["accent"]}; }}
QTableWidget {{
    background-color: {PALETTE["panel"]};
    border: 1px solid {PALETTE["border"]};
    border-radius: 6px;
    gridline-color: {PALETTE["panel"]};
}}
QHeaderView::section {{
    background-color: {PALETTE["panel_alt"]};
    color: {PALETTE["muted"]};
    border: 0px;
    padding: 4px;
}}
QScrollBar:vertical {{ background: {PALETTE["panel"]}; width: 10px; }}
QScrollBar::handle:vertical {{ background: {PALETTE["border"]}; border-radius: 5px; }}
QScrollBar::add-line, QScrollBar::sub-line {{ height: 0px; }}
"""


class Banner(QLabel):
    """The DISCONNECTED strip across the top of the window.

    Visible whenever the event stream is down. It states the reason and when
    the next attempt happens, so an operator can tell "engine stopped" from
    "socket permissions" without opening a terminal.
    """

    def __init__(self, parent: QWidget | None = None) -> None:
        """Create the banner, initially hidden."""
        super().__init__(parent)
        self.setWordWrap(True)
        self.setStyleSheet(
            f"background-color: #4a1512; color: {PALETTE['critical']}; "
            f"border: 1px solid {PALETTE['failed']}; border-radius: 4px; "
            "padding: 7px; font-weight: bold;"
        )
        self.hide()

    def show_disconnected(self, reason: str, retry_in_s: float) -> None:
        """Display the disconnected state.

        Args:
            reason: One-line explanation from the reader thread.
            retry_in_s: Seconds until the next reconnect attempt.
        """
        self.setText(
            f"DISCONNECTED from engine — {reason}. Retrying in {retry_in_s:.1f} s. "
            "Any recording already running is unaffected: this window is a viewer."
        )
        self.show()

    def show_connected(self) -> None:
        """Hide the banner."""
        self.hide()


class CameraTile(QFrame):
    """One camera's live state, plus its optional preview.

    Renders :class:`~blucap.gui.model.CameraTileState`, which is ``present=False``
    whenever the camera is missing from the status document. That is the normal
    case for an idle engine (``"cameras": {}``) and for a camera the engine has
    disabled, so the tile must be readable in that state rather than showing a
    grid of zeros.

    Signals:
        thumbnail_toggled: ``(camera_id, enabled)`` when the operator flips the
            preview switch. The window turns that into a ``thumbnails`` RPC;
            the tile does not talk to the engine itself.
    """

    thumbnail_toggled = Signal(str, bool)

    def __init__(self, camera_id: str, *, placeholder: bool = False, parent: QWidget | None = None) -> None:
        """Create a tile.

        Args:
            camera_id: The configured camera id this tile is bound to.
            placeholder: ``True`` for a slot padding the six-tile grid on a rig
                configured with fewer cameras. Placeholders never offer a
                preview toggle, because there is nothing to preview.
            parent: Qt parent.
        """
        super().__init__(parent)
        self.setObjectName("tile")
        self.camera_id = camera_id
        self._placeholder = placeholder
        self._border_colour = ""
        self._dot_colour = ""

        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 8, 10, 8)
        layout.setSpacing(5)

        header = QHBoxLayout()
        header.setSpacing(7)
        self._dot = QLabel()
        self._dot.setFixedSize(11, 11)
        header.addWidget(self._dot)
        self._name = QLabel(camera_id if not placeholder else "— empty slot —")
        self._name.setObjectName("tileId")
        header.addWidget(self._name)
        header.addStretch(1)
        self._health = QLabel("ABSENT")
        self._health.setObjectName("metricValue")
        header.addWidget(self._health)
        layout.addLayout(header)

        self._detail = QLabel("not reported by engine")
        self._detail.setObjectName("muted")
        layout.addWidget(self._detail)

        metrics = QGridLayout()
        metrics.setContentsMargins(0, 2, 0, 2)
        metrics.setHorizontalSpacing(10)
        metrics.setVerticalSpacing(3)
        self._values: dict[str, QLabel] = {}
        for column, (key, caption) in enumerate(
            (("fps", "fps (60s)"), ("drops", "drops"), ("offset", "slot offset"), ("age", "last frame"))
        ):
            caption_label = QLabel(caption)
            caption_label.setObjectName("muted")
            value_label = QLabel(DASH)
            value_label.setObjectName("metricValue")
            metrics.addWidget(caption_label, 0, column)
            metrics.addWidget(value_label, 1, column)
            self._values[key] = value_label
        layout.addLayout(metrics)

        self._preview = QLabel()
        self._preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._preview.setFixedHeight(_THUMBNAIL_HEIGHT)
        self._preview.setStyleSheet(
            f"background-color: #0b0d11; border: 1px solid {PALETTE['border']}; "
            f"border-radius: 4px; color: {PALETTE['muted']};"
        )
        self._preview.setText("waiting for preview frame…")
        self._preview.hide()
        layout.addWidget(self._preview)

        # Collect slack here so a tall grid cell does not stretch the gaps
        # between the metric rows, which makes the numbers wander vertically
        # between tiles and defeats scanning the grid at a glance.
        layout.addStretch(1)

        footer = QHBoxLayout()
        footer.setContentsMargins(0, 0, 0, 0)
        self._toggle = QPushButton("preview")
        self._toggle.setObjectName("thumb")
        self._toggle.setCheckable(True)
        self._toggle.setEnabled(not placeholder)
        self._toggle.setToolTip(
            "Ask the engine to add a downscaled JPEG branch for this camera only.\n"
            "Off by default; the GUI never decodes a full stream."
        )
        self._toggle.clicked.connect(self._on_toggled)
        footer.addWidget(self._toggle)
        footer.addStretch(1)
        layout.addLayout(footer)

        self.set_state(CameraTileState(camera_id=camera_id, present=False), stall_ms=500.0)

    def _on_toggled(self, checked: bool) -> None:
        """Relay the preview switch to the window."""
        self._preview.setVisible(checked)
        if checked:
            self._preview.setText("waiting for preview frame…")
        else:
            self._preview.clear()
        self.thumbnail_toggled.emit(self.camera_id, checked)

    @property
    def thumbnails_enabled(self) -> bool:
        """Whether the operator has the preview switched on."""
        return self._toggle.isChecked()

    def set_thumbnails_enabled(self, enabled: bool) -> None:
        """Force the switch state without re-emitting the signal.

        Used to put the switch back when the engine refuses -- ``thumbnails``
        fails for a camera with no live pipeline, which is every camera while
        the engine is idle.
        """
        self._toggle.setChecked(enabled)
        self._preview.setVisible(enabled)
        if not enabled:
            self._preview.clear()

    def set_preview_message(self, message: str) -> None:
        """Show text in the preview box instead of an image."""
        self._preview.setText(message)

    def set_thumbnail(self, image: QImage) -> None:
        """Render one decoded preview frame, scaled to the tile.

        Args:
            image: The decoded JPEG. Scaling happens here rather than in the
                engine so the engine's preview branch stays one fixed size.
        """
        if not self._toggle.isChecked():
            return
        pixmap = QPixmap.fromImage(image).scaled(
            self._preview.width(),
            self._preview.height(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        self._preview.setPixmap(pixmap)

    def set_state(self, state: CameraTileState, *, stall_ms: float) -> None:
        """Update every field from a derived tile state.

        Args:
            state: The projection of one status frame for this camera.
            stall_ms: ``watchdog.stall_ms``, used to colour the frame age.
        """
        colour = state.health_colour
        if colour != self._dot_colour:
            self._dot_colour = colour
            self._dot.setStyleSheet(f"background-color: {colour}; border-radius: 5px;")
            self._health.setStyleSheet(f"color: {colour}; font-weight: bold;")
        border = colour if state.present and state.health_text != "OK" else PALETTE["border"]
        if border != self._border_colour:
            self._border_colour = border
            self.setStyleSheet(
                f"QFrame#tile {{ background-color: {PALETTE['panel']}; "
                f"border: 1px solid {border}; border-radius: 6px; }}"
            )

        if not state.present and self._toggle.isChecked():
            # The camera has gone: the session stopped, or the engine disabled
            # it. Either way the engine has dropped this camera from its
            # thumbnail set (it clears the set when a session ends), so no
            # further frames are coming. Leaving the switch on -- and the last
            # frame on screen -- would show a still image of the past next to a
            # live dashboard, which is the most dangerous thing a camera tile
            # can do. Follow the engine and switch off.
            self.set_thumbnails_enabled(False)

        self._health.setText(state.health_text)
        self._detail.setText("" if self._placeholder and not state.present else state.detail_text())
        self._values["fps"].setText(state.fps_text())
        self._values["drops"].setText(state.drops_text())
        self._values["offset"].setText(state.offset_text())
        self._values["age"].setText(state.age_text())
        self._values["age"].setStyleSheet(f"color: {state.age_colour(stall_ms)};")
        drops_colour = (
            PALETTE["warn"] if state.present and (state.drops_60s or 0) > 0 else PALETTE["text"]
        )
        self._values["drops"].setStyleSheet(f"color: {drops_colour};")


class _GaugeBar(QWidget):
    """The filled bar inside :class:`DiskGauge`."""

    def __init__(self, parent: QWidget | None = None) -> None:
        """Create an empty bar."""
        super().__init__(parent)
        self._fraction = 0.0
        self._colour = PALETTE["muted"]
        self.setFixedHeight(12)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

    def set_value(self, fraction: float, colour: str) -> None:
        """Set fill fraction in ``[0, 1]`` and its colour."""
        self._fraction = max(0.0, min(1.0, fraction))
        self._colour = colour
        self.update()

    def paintEvent(self, event: object) -> None:  # noqa: D102, N802 -- Qt override
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        rect = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(PALETTE["panel_alt"]))
        painter.drawRoundedRect(rect, 6.0, 6.0)
        if self._fraction > 0.0:
            filled = QRectF(rect)
            filled.setWidth(max(rect.width() * self._fraction, 6.0))
            painter.setBrush(QColor(self._colour))
            painter.drawRoundedRect(filled, 6.0, 6.0)
        painter.end()


class DiskGauge(QFrame):
    """Free space, time remaining and the engine's own disk verdict.

    "Time remaining" is the engine's estimate at the configured bitrate, not a
    number computed here: the engine knows the encoder settings and the
    autostop reserve, and two independent estimates that disagree would be
    worse than one.
    """

    def __init__(self, parent: QWidget | None = None) -> None:
        """Create the gauge."""
        super().__init__(parent)
        self.setObjectName("card")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 8, 10, 10)
        layout.setSpacing(5)

        heading = QHBoxLayout()
        title = QLabel("DISK")
        title.setObjectName("cardTitle")
        heading.addWidget(title)
        heading.addStretch(1)
        self._level = QLabel(DASH)
        heading.addWidget(self._level)
        layout.addLayout(heading)

        self._free = QLabel(f"{DASH} GB free")
        self._free.setStyleSheet("font-size: 18px; font-weight: bold;")
        layout.addWidget(self._free)

        self._bar = _GaugeBar()
        layout.addWidget(self._bar)

        self._remaining = QLabel(f"{DASH} remaining")
        layout.addWidget(self._remaining)
        self._thresholds = QLabel("")
        self._thresholds.setObjectName("muted")
        layout.addWidget(self._thresholds)

    def set_state(self, state: DiskState) -> None:
        """Update from the ``disk`` block of a status frame."""
        colour = state.colour
        self._free.setText(state.free_text())
        self._free.setStyleSheet(f"font-size: 18px; font-weight: bold; color: {colour};")
        self._bar.set_value(state.fill_fraction(), colour)
        self._remaining.setText(state.remaining_text())
        self._level.setText(state.level.upper())
        self._level.setStyleSheet(f"color: {colour}; font-weight: bold;")
        self._thresholds.setText(
            f"warn {fmt_optional(state.warn_free_gb, '.0f')} GB · "
            f"autostop {fmt_optional(state.autostop_free_gb, '.1f')} GB"
        )


class TempStrip(QFrame):
    """Every thermal zone against the configured warn/critical thresholds.

    The hottest zone is highlighted because that is the one the engine's
    thermal watchdog will act on, and on an Orin the zone that gets there first
    is not always the obvious one.
    """

    def __init__(self, parent: QWidget | None = None) -> None:
        """Create the strip."""
        super().__init__(parent)
        self.setObjectName("card")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 8, 10, 10)
        layout.setSpacing(6)

        heading = QHBoxLayout()
        title = QLabel("THERMAL")
        title.setObjectName("cardTitle")
        heading.addWidget(title)
        heading.addStretch(1)
        self._thresholds = QLabel("")
        self._thresholds.setObjectName("muted")
        heading.addWidget(self._thresholds)
        layout.addLayout(heading)

        self._row = QHBoxLayout()
        self._row.setSpacing(6)
        layout.addLayout(self._row)
        self._empty = QLabel("no thermal zones reported")
        self._empty.setObjectName("muted")
        layout.addWidget(self._empty)
        self._chips: dict[str, QLabel] = {}

    def set_state(self, state: ThermalState) -> None:
        """Update from the ``thermal`` block of a status frame."""
        self._thresholds.setText(state.threshold_text())
        self._empty.setVisible(not state.zones)

        names = {zone.name for zone in state.zones}
        for name in list(self._chips):
            if name not in names:
                chip = self._chips.pop(name)
                self._row.removeWidget(chip)
                chip.deleteLater()

        hottest = state.hottest
        for zone in state.zones:
            chip = self._chips.get(zone.name)
            if chip is None:
                chip = QLabel()
                chip.setAlignment(Qt.AlignmentFlag.AlignCenter)
                self._row.addWidget(chip)
                self._chips[zone.name] = chip
            is_hottest = hottest is not None and zone.name == hottest.name
            label = zone.name.removesuffix("-thermal")
            chip.setText(f"{label}\n{zone.celsius:.1f} °C")
            weight = "bold" if is_hottest else "normal"
            background = PALETTE["panel_alt"] if is_hottest else "transparent"
            width = 2 if is_hottest else 1
            chip.setStyleSheet(
                f"color: {zone.colour}; background-color: {background}; font-weight: {weight};"
                f" border: {width}px solid {zone.colour if is_hottest else PALETTE['border']};"
                " border-radius: 4px; padding: 4px 6px;"
            )


class ClockBadge(QFrame):
    """Whether wall-clock timestamps in this recording can be trusted.

    Worth its own badge: inter-camera synchronisation is measured on
    CLOCK_MONOTONIC and survives any clock problem, but aligning a session
    against an external log needs absolute time, and that is only as good as
    the ``trust`` level here says it is.
    """

    def __init__(self, parent: QWidget | None = None) -> None:
        """Create the badge."""
        super().__init__(parent)
        self.setObjectName("card")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 8, 10, 10)
        layout.setSpacing(4)
        title = QLabel("CLOCK")
        title.setObjectName("cardTitle")
        layout.addWidget(title)
        self._headline = QLabel("CLOCK UNKNOWN")
        self._headline.setStyleSheet("font-size: 14px; font-weight: bold;")
        layout.addWidget(self._headline)
        self._detail = QLabel("")
        self._detail.setObjectName("muted")
        self._detail.setWordWrap(True)
        layout.addWidget(self._detail)

    def set_state(self, state: ClockState) -> None:
        """Update from the ``clock`` block of a status frame."""
        self._headline.setText(state.headline())
        self._headline.setStyleSheet(f"font-size: 14px; font-weight: bold; color: {state.colour};")
        self._detail.setText(state.detail())


class SensorStrip(QFrame):
    """One row per serial sensor, or nothing at all when none is configured.

    Exists to close a specific gap. Every other panel on this dashboard can be
    green while a GNSS receiver sits with no satellite fix or an IMU cable
    works loose, because neither condition touches disk, thermals, the clock or
    the cameras. An operator reads an all-green dashboard and drives away. This
    strip is the only place those two failures are visible before the session
    is over and ``blucap verify`` says so too late.

    The strip hides itself entirely on a camera-only rig rather than showing an
    empty box, so it costs nothing where it has nothing to report.
    """

    def __init__(self, parent: QWidget | None = None) -> None:
        """Create the strip."""
        super().__init__(parent)
        self.setObjectName("card")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 8, 10, 10)
        layout.setSpacing(4)
        title = QLabel("SENSORS")
        title.setObjectName("cardTitle")
        layout.addWidget(title)
        self._rows = QVBoxLayout()
        self._rows.setSpacing(6)
        layout.addLayout(self._rows)
        self._labels: dict[str, tuple[QLabel, QLabel]] = {}
        self.setVisible(False)

    def set_state(self, tiles: list[SensorTileState]) -> None:
        """Update from the ``sensors`` block of a status frame."""
        if not tiles:
            self.setVisible(False)
            return
        self.setVisible(True)
        for tile in tiles:
            pair = self._labels.get(tile.sensor_id)
            if pair is None:
                headline = QLabel()
                headline.setStyleSheet("font-size: 13px; font-weight: bold;")
                detail = QLabel()
                detail.setObjectName("muted")
                detail.setWordWrap(True)
                self._rows.addWidget(headline)
                self._rows.addWidget(detail)
                pair = (headline, detail)
                self._labels[tile.sensor_id] = pair
            headline, detail = pair
            headline.setText(tile.headline())
            headline.setStyleSheet(
                f"font-size: 13px; font-weight: bold; color: {tile.colour};"
            )
            detail.setText(tile.detail())


class EngineBadge(QFrame):
    """Engine identity, uptime and its rolled-up health state."""

    def __init__(self, parent: QWidget | None = None) -> None:
        """Create the badge."""
        super().__init__(parent)
        self.setObjectName("card")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 8, 10, 10)
        layout.setSpacing(4)

        heading = QHBoxLayout()
        title = QLabel("ENGINE")
        title.setObjectName("cardTitle")
        heading.addWidget(title)
        heading.addStretch(1)
        self._health = QLabel(DASH)
        self._health.setStyleSheet("font-weight: bold;")
        heading.addWidget(self._health)
        layout.addLayout(heading)

        self._headline = QLabel("waiting for engine…")
        self._headline.setStyleSheet("font-size: 14px; font-weight: bold;")
        layout.addWidget(self._headline)
        self._detail = QLabel("")
        self._detail.setObjectName("muted")
        self._detail.setWordWrap(True)
        layout.addWidget(self._detail)

    def set_state(self, state: EngineState, *, socket_path: str) -> None:
        """Update from the ``engine`` block of a status frame.

        Args:
            state: Derived engine state.
            socket_path: Control socket this window is attached to, shown so an
                operator on a rig with more than one engine can tell which.
        """
        self._headline.setText(state.summary())
        self._health.setText(state.health)
        self._health.setStyleSheet(f"color: {state.health_colour}; font-weight: bold;")
        self._detail.setText(f"pid {fmt_optional(state.pid)} · {socket_path}")


class SystemStrip(QFrame):
    """SoC utilisation and memory, with unmeasured metrics shown as dashes.

    NVENC and EMC utilisation appear here permanently dashed on this platform
    (see :class:`~blucap.gui.model.SystemState`). Keeping the rows visible
    rather than hiding them is the point: an operator asked to check encoder
    load should be told the platform does not report it, not left wondering
    where the field went.
    """

    def __init__(self, parent: QWidget | None = None) -> None:
        """Create the strip."""
        super().__init__(parent)
        self.setObjectName("card")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 8, 10, 10)
        layout.setSpacing(6)

        heading = QHBoxLayout()
        title = QLabel("SYSTEM")
        title.setObjectName("cardTitle")
        heading.addWidget(title)
        heading.addStretch(1)
        self._provider = QLabel("")
        self._provider.setObjectName("muted")
        heading.addWidget(self._provider)
        layout.addLayout(heading)

        grid = QGridLayout()
        grid.setHorizontalSpacing(14)
        grid.setVerticalSpacing(2)
        self._values: dict[str, QLabel] = {}
        fields = (
            ("cpu", "CPU"),
            ("gpu", "GPU"),
            ("encoder", "NVENC"),
            ("emc", "EMC"),
            ("ram", "RAM"),
        )
        for column, (key, caption) in enumerate(fields):
            caption_label = QLabel(caption)
            caption_label.setObjectName("muted")
            value_label = QLabel(DASH)
            value_label.setObjectName("metricValue")
            grid.addWidget(caption_label, 0, column)
            grid.addWidget(value_label, 1, column)
            self._values[key] = value_label
        layout.addLayout(grid)

        self._unavailable = QLabel("")
        self._unavailable.setObjectName("muted")
        self._unavailable.setWordWrap(True)
        layout.addWidget(self._unavailable)

    def set_state(self, state: SystemState) -> None:
        """Update from the ``system`` block of a status frame."""
        self._values["cpu"].setText(state.cpu_text())
        self._values["gpu"].setText(state.gpu_text())
        self._values["encoder"].setText(state.encoder_text())
        self._values["emc"].setText(state.emc_text())
        self._values["ram"].setText(state.ram_text())
        for key in ("encoder", "emc"):
            unavailable = self._values[key].text() == DASH
            self._values[key].setStyleSheet(
                f"color: {PALETTE['muted'] if unavailable else PALETTE['text']};"
            )
            if unavailable:
                self._values[key].setToolTip(ENCODER_UNAVAILABLE_NOTE)
        self._provider.setText(state.provider_text())
        self._provider.setStyleSheet(
            f"color: {PALETTE['warn'] if state.metrics_degraded else PALETTE['muted']};"
        )
        missing = [
            name
            for name, text in (("NVENC", state.encoder_text()), ("EMC", state.emc_text()))
            if text == DASH
        ]
        self._unavailable.setText(
            f"{' and '.join(missing)} not reported by tegrastats on L4T R39" if missing else ""
        )


class SessionControls(QFrame):
    """START / STOP and the operator note that goes into the manifest.

    Button state follows ``session.recording`` from the engine, never a local
    guess: if another client (the CLI, a shift script) started the session,
    this window shows STOP as the live action.

    Signals:
        start_requested: ``(note)`` -- the note is passed straight to
            ``start(note=...)`` and lands in the session manifest.
        stop_requested: The operator asked to finalise the session.
    """

    start_requested = Signal(str)
    stop_requested = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        """Create the controls."""
        super().__init__(parent)
        self.setObjectName("card")
        self._busy = False
        self._recording = False
        self._connected = False

        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 8, 10, 10)
        layout.setSpacing(7)
        title = QLabel("SESSION")
        title.setObjectName("cardTitle")
        layout.addWidget(title)

        self._summary = QLabel("waiting for engine…")
        self._summary.setStyleSheet("font-size: 13px;")
        self._summary.setWordWrap(True)
        layout.addWidget(self._summary)

        self._note = QLineEdit()
        self._note.setPlaceholderText("session note — recorded in the manifest, e.g. 'route 7 morning'")
        self._note.returnPressed.connect(self._on_start)
        layout.addWidget(self._note)

        buttons = QHBoxLayout()
        buttons.setSpacing(8)
        self._start = QPushButton("START")
        self._start.setObjectName("start")
        self._start.clicked.connect(self._on_start)
        buttons.addWidget(self._start)
        self._stop = QPushButton("STOP")
        self._stop.setObjectName("stop")
        self._stop.clicked.connect(self.stop_requested)
        buttons.addWidget(self._stop)
        layout.addLayout(buttons)

        self._status = QLabel("")
        self._status.setObjectName("muted")
        self._status.setWordWrap(True)
        layout.addWidget(self._status)
        self._refresh_buttons()

    def _on_start(self) -> None:
        """Emit the start request with the current note."""
        if self._start.isEnabled():
            self.start_requested.emit(self._note.text().strip())

    def note(self) -> str:
        """The current note text."""
        return self._note.text().strip()

    def set_session(self, state: SessionState) -> None:
        """Reflect the engine's session block."""
        self._recording = state.recording
        self._summary.setText(state.summary())
        self._summary.setStyleSheet(
            f"font-size: 13px; color: {PALETTE['ok'] if state.recording else PALETTE['text']};"
        )
        # Show the engine's note while recording so the operator can see what
        # was actually recorded, including a note set by another client.
        if state.recording and state.note and not self._note.hasFocus():
            self._note.setText(state.note)
        self._refresh_buttons()

    def set_connected(self, connected: bool) -> None:
        """Enable or disable the controls with the engine connection."""
        self._connected = connected
        if not connected:
            self._summary.setText("engine unreachable")
        self._refresh_buttons()

    def set_busy(self, busy: bool, message: str = "") -> None:
        """Show the in-flight state of a control call.

        ``start`` legitimately takes 30-60 s while six pipelines preroll, so the
        operator needs to see that the request is running rather than lost.
        """
        self._busy = busy
        self._status.setText(message)
        self._status.setStyleSheet(f"color: {PALETTE['accent'] if busy else PALETTE['muted']};")
        self._refresh_buttons()

    def set_message(self, message: str, *, error: bool = False) -> None:
        """Show a completion or failure message under the buttons."""
        self._status.setText(message)
        self._status.setStyleSheet(f"color: {PALETTE['failed'] if error else PALETTE['muted']};")

    def _refresh_buttons(self) -> None:
        """Apply the current recording/busy/connected state to the buttons."""
        usable = self._connected and not self._busy
        self._start.setEnabled(usable and not self._recording)
        self._stop.setEnabled(usable and self._recording)
        self._note.setEnabled(not self._recording and not self._busy)


class EventFeed(QTableWidget):
    """WARN-and-above events, newest first, hard-bounded.

    The cap exists because this window is expected to stay open for a twelve
    hour shift next to a recording engine. A rig with a failing GMSL link can
    emit events continuously, so an unbounded feed is a memory leak with a
    schedule. Rows past the cap are dropped from the bottom -- the oldest
    events are also the ones already written to ``events.ndjson``, which is the
    durable record; this widget is a live view, not an archive.
    """

    _COLUMNS: Final[tuple[str, ...]] = ("time", "severity", "category", "camera", "details")

    def __init__(self, *, cap: int = EVENT_FEED_CAP, parent: QWidget | None = None) -> None:
        """Create the feed.

        Args:
            cap: Maximum retained rows.
            parent: Qt parent.
        """
        super().__init__(0, len(self._COLUMNS), parent)
        self.cap = cap
        self.setHorizontalHeaderLabels(list(self._COLUMNS))
        self.verticalHeader().setVisible(False)
        self.setShowGrid(False)
        self.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.setWordWrap(False)
        header = self.horizontalHeader()
        for index in range(len(self._COLUMNS) - 1):
            header.setSectionResizeMode(index, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(len(self._COLUMNS) - 1, QHeaderView.ResizeMode.Stretch)
        self.setMinimumHeight(160)

    def add_row(self, row: EventRow) -> None:
        """Insert one event at the top and enforce the cap.

        Args:
            row: The parsed event.
        """
        self.insertRow(0)
        stamp = time.strftime("%H:%M:%S", time.localtime(row.ts_real_ns / 1e9))
        colour = QColor(row.colour)
        for column, text in enumerate(
            (stamp, row.severity_text, row.category, row.camera_id or "-", row.details)
        ):
            item = QTableWidgetItem(text)
            item.setForeground(colour)
            item.setToolTip(text)
            self.setItem(0, column, item)
        while self.rowCount() > self.cap:
            self.removeRow(self.rowCount() - 1)

    def clear_rows(self) -> None:
        """Drop every row."""
        self.setRowCount(0)


@dataclass(frozen=True, slots=True)
class ReferenceLine:
    """A threshold drawn across a :class:`Sparkline`.

    Attributes:
        label: Text drawn at the line.
        value: Y value in the series' units.
        colour: Line colour.
    """

    label: str
    value: float
    colour: str


class Sparkline(QWidget):
    """A time-series line chart drawn with :class:`~PyQt6.QtGui.QPainter`.

    Deliberately small: axis at zero, a fixed-width time window so the chart
    scrolls rather than stretches, optional threshold lines, and the current
    value called out. Three things it does that a default chart would not:

    * **Gaps stay gaps.** Consecutive points more than :data:`_CHART_GAP_S`
      apart are not joined, because the engine emits every 2 s and a wider gap
      means data was missed, not that the value moved smoothly across it.
    * **Reconstructed points are dashed.** Points seeded from the metrics ring
      are estimates (see :func:`~blucap.gui.model.spread_from_ring`), and must
      not look like measurements.
    * **Thresholds enter the scale as they become relevant.** The lowest
      threshold is always on scale so headroom is visible; a higher one is
      included once the data has reached the one below it, so a 10 ms failure
      threshold does not flatten a chart that lives at 6 ms.
    """

    def __init__(
        self,
        title: str,
        *,
        unit: str = "",
        colour: str = PALETTE["accent"],
        references: Sequence[ReferenceLine] = (),
        y_max_fixed: float | None = None,
        value_spec: str = ".0f",
        parent: QWidget | None = None,
    ) -> None:
        """Create a chart.

        Args:
            title: Heading drawn top-left.
            unit: Unit suffix for the current-value readout.
            colour: Line colour.
            references: Threshold lines.
            y_max_fixed: Pin the Y axis (used for percentages, where a chart
                that rescales to a 3% range exaggerates noise into drama).
            value_spec: Format spec for the current value.
            parent: Qt parent.
        """
        super().__init__(parent)
        self._title = title
        self._unit = unit
        self._colour = QColor(colour)
        self._references = tuple(references)
        self._y_max_fixed = y_max_fixed
        self._value_spec = value_spec
        self._series: SparklineSeries | None = None
        self._note = ""
        self.setMinimumHeight(150)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

    def sizeHint(self) -> QSize:  # noqa: N802 -- Qt override
        """Preferred size."""
        return QSize(420, 170)

    def set_series(self, series: SparklineSeries) -> None:
        """Bind the buffer this chart draws. Held by reference, not copied."""
        self._series = series
        self.update()

    def set_note(self, note: str) -> None:
        """Set the footnote drawn under the chart."""
        self._note = note
        self.update()

    def refresh(self) -> None:
        """Request a repaint after the bound series changed."""
        self.update()

    def _y_maximum(self, data_max: float) -> float:
        """Choose the Y axis top for this frame's data."""
        if self._y_max_fixed is not None:
            return self._y_max_fixed
        ceiling = data_max
        include_next = True
        for reference in sorted(self._references, key=lambda item: item.value):
            if include_next:
                ceiling = max(ceiling, reference.value)
            include_next = data_max >= reference.value
        return ceiling * 1.15 if ceiling > 0 else 1.0

    def paintEvent(self, event: object) -> None:  # noqa: D102, N802 -- Qt override
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        full = QRectF(self.rect())
        painter.fillRect(full, QColor(PALETTE["panel"]))
        painter.setPen(QPen(QColor(PALETTE["border"]), 1))
        painter.drawRoundedRect(full.adjusted(0.5, 0.5, -0.5, -0.5), 6.0, 6.0)

        small = QFont(painter.font())
        small.setPointSizeF(max(7.0, small.pointSizeF() - 1.5))

        title_font = QFont(painter.font())
        title_font.setBold(True)
        painter.setFont(title_font)
        painter.setPen(QColor(PALETTE["text"]))
        painter.drawText(QRectF(10, 6, full.width() - 20, 16), int(Qt.AlignmentFlag.AlignLeft), self._title)

        note_height = 14.0 if self._note else 0.0
        plot = QRectF(48, 28, max(full.width() - 66, 10), max(full.height() - 44 - note_height, 10))

        if self._note:
            painter.setFont(small)
            painter.setPen(QColor(PALETTE["muted"]))
            painter.drawText(
                QRectF(10, full.height() - note_height - 4, full.width() - 20, note_height),
                int(Qt.AlignmentFlag.AlignLeft),
                self._note,
            )

        points = self._series.points if self._series is not None else ()
        if not points:
            painter.setFont(small)
            painter.setPen(QColor(PALETTE["muted"]))
            painter.drawText(plot, int(Qt.AlignmentFlag.AlignCenter), "no samples yet")
            painter.end()
            return

        # The time axis grows with the data up to the buffer's window, then
        # scrolls. A chart pinned to ten minutes from the first sample spends
        # its first ten minutes as a mostly empty box with everything crushed
        # against the right edge, which is when an operator is most likely to
        # be looking at it. The axis label always states the real span, so the
        # chart never implies more history than it has.
        window_s = self._series.window_s if self._series is not None else 600.0
        newest_ns = points[-1].ts_mono_ns
        axis_s = max(min(self._series.span_s() if self._series else 0.0, window_s), _MIN_AXIS_S)
        oldest_ns = newest_ns - int(axis_s * 1e9)
        span_ns = max(newest_ns - oldest_ns, 1)
        data_max = max(point.value for point in points)
        y_max = max(self._y_maximum(data_max), 1e-9)

        def to_x(ts_mono_ns: int) -> float:
            fraction = (ts_mono_ns - oldest_ns) / span_ns
            return plot.left() + max(0.0, min(1.0, fraction)) * plot.width()

        def to_y(value: float) -> float:
            fraction = max(0.0, min(1.0, value / y_max))
            return plot.bottom() - fraction * plot.height()

        painter.setFont(small)
        for fraction in (0.0, 0.5, 1.0):
            y = plot.bottom() - fraction * plot.height()
            painter.setPen(QPen(QColor(PALETTE["border"]), 1, Qt.PenStyle.DotLine))
            painter.drawLine(QPointF(plot.left(), y), QPointF(plot.right(), y))
            painter.setPen(QColor(PALETTE["muted"]))
            painter.drawText(
                QRectF(4, y - 7, 40, 14),
                int(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter),
                format(y_max * fraction, self._value_spec),
            )

        for reference in self._references:
            if reference.value > y_max:
                continue
            y = to_y(reference.value)
            painter.setPen(QPen(QColor(reference.colour), 1, Qt.PenStyle.DashLine))
            painter.drawLine(QPointF(plot.left(), y), QPointF(plot.right(), y))
            painter.setPen(QColor(reference.colour))
            painter.drawText(
                QRectF(plot.right() - 92, y - 13, 90, 12),
                int(Qt.AlignmentFlag.AlignRight),
                reference.label,
            )

        solid = QPen(self._colour, 1.6)
        dashed = QPen(self._colour.darker(130), 1.4, Qt.PenStyle.DashLine)
        for previous, current in zip(points, points[1:]):
            if (current.ts_mono_ns - previous.ts_mono_ns) / 1e9 > _CHART_GAP_S:
                continue
            painter.setPen(dashed if (previous.estimated or current.estimated) else solid)
            painter.drawLine(
                QPointF(to_x(previous.ts_mono_ns), to_y(previous.value)),
                QPointF(to_x(current.ts_mono_ns), to_y(current.value)),
            )

        latest = points[-1]
        painter.setBrush(self._colour)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.drawEllipse(QPointF(to_x(latest.ts_mono_ns), to_y(latest.value)), 2.6, 2.6)

        value_font = QFont(painter.font())
        value_font.setBold(True)
        value_font.setPointSizeF(value_font.pointSizeF() + 2.0)
        painter.setFont(value_font)
        painter.setPen(self._colour)
        painter.drawText(
            QRectF(plot.left(), 4, plot.width(), 18),
            int(Qt.AlignmentFlag.AlignRight),
            f"{format(latest.value, self._value_spec)} {self._unit}".strip(),
        )

        painter.setFont(small)
        painter.setPen(QColor(PALETTE["muted"]))
        painter.drawText(
            QRectF(plot.left(), plot.bottom() + 1, plot.width(), 13),
            int(Qt.AlignmentFlag.AlignLeft),
            f"-{axis_s / 60:.1f} min" if axis_s < window_s else f"-{window_s / 60:.0f} min",
        )
        painter.drawText(
            QRectF(plot.left(), plot.bottom() + 1, plot.width(), 13),
            int(Qt.AlignmentFlag.AlignRight),
            "now",
        )
        painter.end()
