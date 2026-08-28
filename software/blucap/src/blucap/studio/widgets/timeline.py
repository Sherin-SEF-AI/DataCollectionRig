"""The timeline: Blender's frame ruler, with one track per data source.

Blender's timeline is a ruler plus a playhead. This adds a lane for every camera
and sensor, and that is where the rig's central quirk becomes visible: the six
camera lanes do not line up. Each lane draws a tick at every frame's true
``mono_ns``, so at a tight zoom you can watch the phases drift apart and back --
the thing a frame-index-based tool would render as six identical rows.

Sensor lanes are drawn as density rather than individual ticks: at 100 Hz the
IMU would be a solid bar, which says nothing. A shaded magnitude trace shows
where the vehicle actually did something.
"""

from __future__ import annotations

import bisect
from dataclasses import dataclass
from typing import Sequence

from PyQt6.QtCore import QPointF, QRectF, Qt, pyqtSignal
from PyQt6.QtGui import QColor, QFont, QPainter, QPainterPath, QPen
from PyQt6.QtWidgets import QSizePolicy, QWidget

from blucap.studio.data.dataset import Dataset
from blucap.studio.theme import DEFAULT_PALETTE, camera_colour, palette

__all__ = ["Timeline"]


#: Human-friendly tick spacings in seconds, from sub-frame to a quarter hour.
#: Beyond the last entry the step doubles, so no span can outrun the table.
_TICK_STEPS: tuple[float, ...] = (
    0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0, 15.0, 30.0,
    60.0, 120.0, 300.0, 600.0, 900.0,
)


def _tick_step(target: float) -> float:
    """Smallest friendly tick spacing at least as large as ``target``.

    Always returns something sensible. An earlier version fell back to one
    second when the target exceeded its table, which on a 44-minute view meant
    thousands of labels per repaint.
    """
    for candidate in _TICK_STEPS:
        if candidate >= target:
            return candidate
    step = _TICK_STEPS[-1]
    while step < target:
        step *= 2.0
    return step


def _format_time(seconds: float, step: float) -> str:
    """Label a ruler tick, at a precision the tick spacing justifies.

    A 44-minute session labelled in bare seconds is unreadable -- "1500s" tells
    you far less than "25:00" about where you are in a drive -- while a
    half-second zoom needs the fraction. The step decides which.
    """
    if step >= 60.0:
        return f"{int(seconds) // 60}:{int(seconds) % 60:02d}"
    if step >= 1.0:
        if seconds >= 60.0:
            return f"{int(seconds) // 60}:{int(seconds) % 60:02d}"
        return f"{seconds:g}s"
    return f"{seconds:.2f}s".rstrip("0").rstrip(".") + ("" if seconds else "s")


@dataclass(slots=True)
class _Lane:
    """One horizontal track."""

    key: str
    label: str
    colour: str
    kind: str  # "camera" | "signal" | "event"


class Timeline(QWidget):
    """Scrubbable timeline over an extracted dataset.

    Signals:
        seeked: Emitted with a group index when the user scrubs.
        range_changed: Emitted with ``(start_s, end_s)`` when the zoom changes.
    """

    seeked = pyqtSignal(int)
    range_changed = pyqtSignal(float, float)

    _RULER_H = 18
    _LANE_H = 13
    _LABEL_W = 92
    _PAD = 4

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._dataset: Dataset | None = None
        self._lanes: list[_Lane] = []
        self._current = 0
        self._view_start = 0.0
        self._view_end = 1.0
        self._palette_name = DEFAULT_PALETTE
        self._dragging = False
        self._marks: dict[int, str] = {}
        self._axes: dict[str, list[int]] = {}

        self.setMinimumHeight(self._RULER_H + 8 * self._LANE_H + 12)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

    # --------------------------------------------------------------- setup
    def set_dataset(self, dataset: Dataset | None) -> None:
        """Bind a dataset and rebuild the lanes."""
        self._dataset = dataset
        self._lanes = []
        self._marks = {}
        self._axes = {}
        if dataset is not None:
            for camera_id in dataset.cameras:
                self._lanes.append(_Lane(camera_id, camera_id, camera_colour(camera_id), "camera"))
            if dataset.imu:
                self._lanes.append(_Lane("imu0", "imu0 |a|", "#d9a23c", "signal"))
            if dataset.gnss:
                self._lanes.append(_Lane("gnss0", "gnss0 km/h", "#4ec9c9", "signal"))
            self._view_start = 0.0
            self._view_end = max(dataset.duration_s, 0.001)
            self._current = 0
        self.setMinimumHeight(self._RULER_H + max(1, len(self._lanes)) * self._LANE_H + 14)
        self.update()

    def set_current(self, index: int) -> None:
        """Move the playhead to a group index."""
        if self._dataset is None:
            return
        index = max(0, min(index, len(self._dataset) - 1))
        if index != self._current:
            self._current = index
            self._ensure_visible()
            self.update()

    def current(self) -> int:
        """Current group index."""
        return self._current

    def set_marks(self, marks: dict[int, str]) -> None:
        """Annotate group indices with a colour, e.g. mined edge cases."""
        self._marks = dict(marks)
        self.update()

    def set_palette_name(self, name: str) -> None:
        """Switch theme."""
        self._palette_name = name
        self.update()

    def view_range(self) -> tuple[float, float]:
        """Visible time span in seconds."""
        return self._view_start, self._view_end

    def set_view_range(self, start: float, end: float) -> None:
        """Zoom to a time span, clamped to the dataset."""
        if self._dataset is None:
            return
        duration = self._dataset.duration_s
        span = max(0.05, min(end - start, duration))
        start = max(0.0, min(start, duration - span))
        self._view_start, self._view_end = start, start + span
        self.range_changed.emit(self._view_start, self._view_end)
        self.update()

    def zoom_to_fit(self) -> None:
        """Show the whole dataset."""
        if self._dataset is not None:
            self.set_view_range(0.0, self._dataset.duration_s)

    def _ensure_visible(self) -> None:
        """Scroll so the playhead stays on screen while playing."""
        if self._dataset is None:
            return
        t = self._dataset.groups[self._current].session_t_s
        span = self._view_end - self._view_start
        if t < self._view_start or t > self._view_end:
            self.set_view_range(t - span / 2, t + span / 2)

    # --------------------------------------------------------------- geometry
    def _track_rect(self) -> QRectF:
        """Pixel area the ruler and lanes occupy."""
        return QRectF(
            self._LABEL_W,
            self._PAD,
            max(1.0, self.width() - self._LABEL_W - self._PAD),
            max(1.0, self.height() - self._PAD * 2),
        )

    def _x_of(self, t: float, rect: QRectF) -> float:
        span = max(1e-6, self._view_end - self._view_start)
        return rect.left() + (t - self._view_start) / span * rect.width()

    def _t_of(self, x: float, rect: QRectF) -> float:
        span = max(1e-6, self._view_end - self._view_start)
        return self._view_start + (x - rect.left()) / max(1.0, rect.width()) * span

    # --------------------------------------------------------------- events
    def _seek_to_x(self, x: float) -> None:
        if self._dataset is None:
            return
        t = self._t_of(x, self._track_rect())
        group = self._dataset.group_at_time(int(t * 1e9))
        if group is not None and group.index != self._current:
            self._current = group.index
            self.seeked.emit(group.index)
            self.update()

    def mousePressEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton:
            self._dragging = True
            self._seek_to_x(event.position().x())

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        if self._dragging:
            self._seek_to_x(event.position().x())

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        self._dragging = False

    def wheelEvent(self, event) -> None:  # noqa: N802
        """Wheel zooms about the cursor, as Blender's timeline does."""
        if self._dataset is None:
            return
        rect = self._track_rect()
        anchor = self._t_of(event.position().x(), rect)
        factor = 0.82 if event.angleDelta().y() > 0 else 1.22
        span = (self._view_end - self._view_start) * factor
        fraction = (anchor - self._view_start) / max(1e-6, self._view_end - self._view_start)
        self.set_view_range(anchor - span * fraction, anchor - span * fraction + span)

    def keyPressEvent(self, event) -> None:  # noqa: N802
        step = 10 if event.modifiers() & Qt.KeyboardModifier.ShiftModifier else 1
        if event.key() == Qt.Key.Key_Left:
            self.set_current(self._current - step)
            self.seeked.emit(self._current)
        elif event.key() == Qt.Key.Key_Right:
            self.set_current(self._current + step)
            self.seeked.emit(self._current)
        else:
            super().keyPressEvent(event)

    # --------------------------------------------------------------- paint
    def paintEvent(self, event) -> None:  # noqa: N802
        pal = palette(self._palette_name)
        p = QPainter(self)
        try:
            p.setRenderHint(QPainter.RenderHint.Antialiasing, False)
            p.fillRect(self.rect(), QColor(pal["BG_AREA"]))
            rect = self._track_rect()

            if self._dataset is None or not self._lanes:
                p.setPen(QColor(pal["TEXT_MUTE"]))
                p.drawText(QRectF(self.rect()), Qt.AlignmentFlag.AlignCenter, "no dataset")
                return

            font = QFont(); font.setPixelSize(9); p.setFont(font)
            self._draw_ruler(p, rect, pal)
            self._draw_lanes(p, rect, pal)
            self._draw_marks(p, rect, pal)
            self._draw_playhead(p, rect, pal)
        finally:
            p.end()

    def _draw_ruler(self, p: QPainter, rect: QRectF, pal) -> None:
        """Time ticks along the top."""
        import math

        ruler = QRectF(rect.left(), rect.top(), rect.width(), self._RULER_H)
        p.fillRect(ruler, QColor(pal["BG_HEADER"]))

        span = self._view_end - self._view_start
        # Choose a step that yields roughly one label per 90 px.
        #
        # The candidate list must reach far enough for the whole session. When
        # it did not, this fell through to a 1-second step on a 2660-second
        # view and drew 2,670 labels per repaint -- 182 ms, which throttled
        # playback to six frames a second all by itself.
        target = span / max(1.0, rect.width() / 90.0)
        step = _tick_step(target)

        t = math.ceil(self._view_start / step) * step
        while t <= self._view_end:
            x = self._x_of(t, rect)
            p.setPen(QPen(QColor(pal["BORDER_SOFT"]), 1))
            p.drawLine(QPointF(x, ruler.top()), QPointF(x, rect.bottom()))
            p.setPen(QColor(pal["TEXT_DIM"]))
            p.drawText(QRectF(x + 2, ruler.top(), 62, self._RULER_H),
                       Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                       _format_time(t, step))
            t += step

        p.setPen(QPen(QColor(pal["BORDER"]), 1))
        p.drawLine(QPointF(rect.left(), ruler.bottom()), QPointF(rect.right(), ruler.bottom()))

    def _draw_lanes(self, p: QPainter, rect: QRectF, pal) -> None:
        """One row per camera and sensor."""
        assert self._dataset is not None
        font = p.font()
        y = rect.top() + self._RULER_H + 1

        for lane in self._lanes:
            lane_rect = QRectF(rect.left(), y, rect.width(), self._LANE_H - 1)
            p.fillRect(lane_rect, QColor(pal["BG_ROW_ALT"]))

            p.setPen(QColor(pal["TEXT_DIM"]))
            p.drawText(
                QRectF(2, y, self._LABEL_W - 6, self._LANE_H),
                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                lane.label,
            )

            if lane.kind == "camera":
                self._draw_camera_lane(p, lane, lane_rect)
            else:
                self._draw_signal_lane(p, lane, lane_rect, pal)
            y += self._LANE_H

    def _draw_camera_lane(self, p: QPainter, lane: _Lane, rect: QRectF) -> None:
        """A tick at each frame's true capture time.

        Zoomed out, individual ticks cannot separate, so the lane becomes a
        solid bar -- 80,000 overlapping ticks would be a misleading solid block
        that implies denser coverage than exists, and would take longer to draw
        than the whole rest of the window.

        The visible range is found with a binary search over the frame times,
        never by filtering the frame list: on a 44-minute session that list is
        80,000 entries per camera and is materialised lazily, so scanning it
        would build every frame object on every repaint.
        """
        assert self._dataset is not None
        frames = self._dataset.frames_by_camera.get(lane.key)
        if frames is None or not len(frames):
            return

        start_ns = int(self._view_start * 1e9)
        end_ns = int(self._view_end * 1e9)
        if hasattr(frames, "indices_between"):
            first, last = frames.indices_between(start_ns, end_ns)
            times = frames.session_t_ns
        else:
            import numpy as np

            times = np.fromiter(
                (f.session_t_ns for f in frames), dtype=np.int64, count=len(frames)
            )
            first = int(np.searchsorted(times, start_ns, "left"))
            last = int(np.searchsorted(times, end_ns, "right"))
        if last <= first:
            return

        colour = QColor(lane.colour)
        count = last - first

        if count > rect.width() / 2.5:
            colour.setAlpha(150)
            left = self._x_of(float(times[first]) / 1e9, rect)
            right = self._x_of(float(times[last - 1]) / 1e9, rect)
            p.fillRect(
                QRectF(left, rect.top() + 3, max(1.0, right - left), rect.height() - 6),
                colour,
            )
            return

        p.setPen(QPen(colour, 1))
        for index in range(first, last):
            x = self._x_of(float(times[index]) / 1e9, rect)
            p.drawLine(QPointF(x, rect.top() + 2), QPointF(x, rect.bottom() - 2))

    def _signal_points(self, lane: _Lane) -> list[tuple[float, float]]:
        """Visible sensor samples for a lane, clipped and thinned.

        Clipped by binary search and thinned to at most a few hundred points.
        At 100 Hz a 44-minute session is 265,843 IMU samples; building that list
        on every repaint was the single most expensive thing the timeline did,
        and the lane is only a few hundred pixels wide.
        """
        assert self._dataset is not None
        records = self._dataset.imu if lane.key == "imu0" else self._dataset.gnss
        if not records:
            return []

        axis = self._cached_axis(lane.key, records)
        start_ns = int(self._view_start * 1e9)
        end_ns = int(self._view_end * 1e9)
        first = bisect.bisect_left(axis, start_ns)
        last = bisect.bisect_right(axis, end_ns)
        if last - first < 2:
            return []

        step = max(1, (last - first) // 400)
        points: list[tuple[float, float]] = []
        for index in range(first, last, step):
            record = records[index]
            value = (
                record.accel_magnitude if lane.key == "imu0" else record.speed_kmh
            )
            if value is not None:
                points.append((record.session_t_ns / 1e9, value))
        return points

    def _cached_axis(self, key: str, records) -> list[int]:
        """Timestamps for a sensor, built once per dataset."""
        axis = self._axes.get(key)
        if axis is None or len(axis) != len(records):
            axis = [r.session_t_ns for r in records]
            self._axes[key] = axis
        return axis

    def _draw_signal_lane(self, p: QPainter, lane: _Lane, rect: QRectF, pal) -> None:
        """A filled magnitude trace for a sensor channel."""
        assert self._dataset is not None
        points = self._signal_points(lane)
        if len(points) < 2:
            return

        values = [v for _, v in points]
        low, high = min(values), max(values)
        if high - low < 1e-9:
            high = low + 1.0

        path = QPainterPath()
        path.moveTo(self._x_of(points[0][0], rect), rect.bottom())
        for t, value in points:
            height = (value - low) / (high - low) * (rect.height() - 3)
            path.lineTo(self._x_of(t, rect), rect.bottom() - height)
        path.lineTo(self._x_of(points[-1][0], rect), rect.bottom())
        path.closeSubpath()

        shade = QColor(lane.colour)
        shade.setAlpha(120)
        p.fillPath(path, shade)
        p.setPen(QPen(QColor(lane.colour), 1))
        p.setBrush(Qt.BrushStyle.NoBrush)

    def _draw_marks(self, p: QPainter, rect: QRectF, pal) -> None:
        """Mined-event markers along the ruler."""
        assert self._dataset is not None
        if not self._marks:
            return
        for index, colour in self._marks.items():
            if not 0 <= index < len(self._dataset):
                continue
            t = self._dataset.groups[index].session_t_s
            if not (self._view_start <= t <= self._view_end):
                continue
            x = self._x_of(t, rect)
            p.setPen(QPen(QColor(colour), 2))
            p.drawLine(QPointF(x, rect.top()), QPointF(x, rect.top() + 5))

    def _draw_playhead(self, p: QPainter, rect: QRectF, pal) -> None:
        """The current-frame marker and its readout."""
        assert self._dataset is not None
        group = self._dataset.groups[self._current]
        t = group.session_t_s
        if not (self._view_start <= t <= self._view_end):
            return
        x = self._x_of(t, rect)

        p.setPen(QPen(QColor(pal["ACTIVE"]), 1))
        p.drawLine(QPointF(x, rect.top()), QPointF(x, rect.bottom()))

        label = f"{self._current}  {t:.3f}s"
        width = 9 * len(label) * 0.62 + 8
        box = QRectF(min(x + 3, rect.right() - width), rect.top() + 1, width, self._RULER_H - 3)
        p.fillRect(box, QColor(pal["ACTIVE"]))
        p.setPen(QColor(pal["BG_WINDOW"]))
        p.drawText(box, Qt.AlignmentFlag.AlignCenter, label)
