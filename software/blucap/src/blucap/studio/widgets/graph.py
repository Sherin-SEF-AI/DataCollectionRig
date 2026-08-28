"""A compact multi-series plot, drawn with QPainter.

The project ships no plotting library, and adding one to an aarch64 Jetson for a
handful of line charts is a poor trade. This widget covers what Studio needs:
several series on a shared time axis, a playhead locked to the timeline, gaps
where data is genuinely absent, and a crosshair readout.

The one rule it enforces throughout: **a missing sample breaks the line.** A
status-only IMU packet carries no acceleration, and a GNSS epoch without a fix
carries no accuracy. Interpolating across those would draw a continuous trace
over data that does not exist, so ``None`` starts a new subpath instead.
"""

from __future__ import annotations

import bisect
from dataclasses import dataclass, field
from typing import Sequence

from PyQt6.QtCore import QPointF, QRectF, Qt, pyqtSignal
from PyQt6.QtGui import QColor, QFont, QFontMetrics, QPainter, QPainterPath, QPen
from PyQt6.QtWidgets import QSizePolicy, QWidget

from blucap.studio.theme import DEFAULT_PALETTE, palette

__all__ = ["Series", "Graph"]


@dataclass(slots=True)
class Series:
    """One named trace.

    Attributes:
        name: Legend label.
        colour: Line colour.
        points: ``(t_seconds, value)`` pairs. A ``None`` value marks a gap and
            breaks the line rather than being drawn as zero.
        width: Stroke width.
        fill: Whether to shade beneath the trace, for single-series plots where
            the area aids reading magnitude.
        visible: Whether to draw it.
    """

    name: str
    colour: str
    points: Sequence[tuple[float, float | None]] = field(default_factory=list)
    width: float = 1.3
    fill: bool = False
    visible: bool = True

    def value_range(self) -> tuple[float, float] | None:
        """Min and max of the present values, or ``None`` when all are absent."""
        values = [value for _, value in self.points if value is not None]
        if not values:
            return None
        return min(values), max(values)

    def value_at(self, t: float) -> float | None:
        """Nearest present value to a time, or ``None`` when there is none.

        Binary search, not a scan: this runs on every mouse move over the plot,
        and a linear pass across 265,843 IMU samples made the crosshair lag
        behind the pointer.
        """
        points = self.points
        if not points:
            return None
        position = bisect.bisect_left([t for t, _ in points], t) if len(points) < 64 else None
        if position is None:
            # Avoid rebuilding the key list for long series.
            low, high = 0, len(points) - 1
            while low < high:
                mid = (low + high) // 2
                if points[mid][0] < t:
                    low = mid + 1
                else:
                    high = mid
            position = low

        # Walk outwards for the nearest sample that is actually present.
        for offset in range(0, 8):
            for candidate in (position - offset, position + offset):
                if 0 <= candidate < len(points) and points[candidate][1] is not None:
                    return points[candidate][1]
        return None


def _nice_step(span: float, target_ticks: int = 4) -> float:
    """A round step near ``span / target_ticks``, from the 1/2/5 sequence."""
    if span <= 0:
        return 1.0
    import math

    raw = span / max(1, target_ticks)
    magnitude = 10 ** math.floor(math.log10(raw))
    for multiple in (1.0, 2.0, 5.0, 10.0):
        if raw <= multiple * magnitude:
            return multiple * magnitude
    return 10.0 * magnitude


class Graph(QWidget):
    """A time-series plot with a playhead and crosshair.

    Args:
        title: Caption drawn top-left.
        unit: Unit suffix for the y-axis labels.
        parent: Optional parent.

    Signals:
        scrubbed: Emitted with a time in seconds when the user clicks or drags,
            so a plot can drive the playhead like the timeline does.
    """

    scrubbed = pyqtSignal(float)

    #: Left gutter for y labels, and bottom gutter for x labels.
    _PAD_LEFT = 46
    _PAD_BOTTOM = 15
    #: Height of one header row. The header is one row for the title, plus a
    #: second when a legend is shown -- sharing a row makes a long title and a
    #: six-entry legend overlap, which is worse than either alone.
    _HEADER_ROW = 13
    _PAD_RIGHT = 6
    #: Points per pixel column above which min/max decimation kicks in.
    #: Below this the exact samples are cheap enough to stroke directly.
    _DECIMATE_FACTOR = 3

    def __init__(self, title: str = "", unit: str = "", parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._title = title
        self._unit = unit
        self._series: list[Series] = []
        self._t_min = 0.0
        self._t_max = 1.0
        self._y_min: float | None = None
        self._y_max: float | None = None
        self._fixed_y: tuple[float, float] | None = None
        self._playhead: float | None = None
        self._hover: float | None = None
        self._palette_name = DEFAULT_PALETTE
        self._show_legend = True

        self.setMinimumHeight(74)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setMouseTracking(True)

    # --------------------------------------------------------------- setup
    def set_series(self, series: Sequence[Series]) -> None:
        """Replace every trace and rescale."""
        self._series = list(series)
        self._rescale()
        self.update()

    def set_time_range(self, t_min: float, t_max: float) -> None:
        """Fix the x-axis span, so several graphs share one timeline."""
        self._t_min, self._t_max = t_min, max(t_max, t_min + 1e-6)
        self.update()

    def set_y_range(self, low: float | None, high: float | None) -> None:
        """Pin the y-axis, or pass ``None, None`` to auto-scale.

        Pinning matters for channels with a meaningful absolute scale -- gravity
        on the accelerometer, zero on a signed rate -- where auto-scaling would
        make a still vehicle's noise look like violent motion.
        """
        self._fixed_y = None if low is None or high is None else (low, high)
        self._rescale()
        self.update()

    def set_playhead(self, t: float | None) -> None:
        """Move the playhead marker."""
        if t != self._playhead:
            self._playhead = t
            self.update()

    def set_legend_visible(self, visible: bool) -> None:
        """Show or hide the inline legend."""
        self._show_legend = visible
        self.update()

    def set_palette_name(self, name: str) -> None:
        """Switch theme."""
        self._palette_name = name
        self.update()

    def _rescale(self) -> None:
        """Recompute the y-axis from the visible traces."""
        if self._fixed_y is not None:
            self._y_min, self._y_max = self._fixed_y
            return
        ranges = [s.value_range() for s in self._series if s.visible]
        present = [r for r in ranges if r is not None]
        if not present:
            self._y_min = self._y_max = None
            return
        low = min(r[0] for r in present)
        high = max(r[1] for r in present)
        if high - low < 1e-9:
            low, high = low - 0.5, high + 0.5
        margin = (high - low) * 0.08
        self._y_min, self._y_max = low - margin, high + margin

    # --------------------------------------------------------------- geometry
    def _legend_entries(self) -> list[Series]:
        """Traces that earn a legend entry; fewer than two needs no legend."""
        visible = [s for s in self._series if s.visible and s.points]
        return visible if len(visible) >= 2 and self._show_legend else []

    def _header_height(self) -> int:
        """Total top gutter: title row, plus a legend row when one is shown."""
        rows = 1 if self._title else 0
        if self._legend_entries():
            rows += 1
        return max(4, rows * self._HEADER_ROW)

    def _plot_rect(self) -> QRectF:
        """Pixel rectangle the traces are drawn inside."""
        top = self._header_height()
        return QRectF(
            self._PAD_LEFT,
            top,
            max(1.0, self.width() - self._PAD_LEFT - self._PAD_RIGHT),
            max(1.0, self.height() - top - self._PAD_BOTTOM),
        )

    def _x_of(self, t: float, rect: QRectF) -> float:
        """Map a time to a pixel x."""
        span = self._t_max - self._t_min
        return rect.left() + (t - self._t_min) / span * rect.width()

    def _t_of(self, x: float, rect: QRectF) -> float:
        """Map a pixel x back to a time."""
        span = self._t_max - self._t_min
        return self._t_min + (x - rect.left()) / max(1.0, rect.width()) * span

    def _y_of(self, value: float, rect: QRectF) -> float:
        """Map a value to a pixel y."""
        if self._y_min is None or self._y_max is None:
            return rect.center().y()
        span = self._y_max - self._y_min
        return rect.bottom() - (value - self._y_min) / span * rect.height()

    # --------------------------------------------------------------- events
    def mouseMoveEvent(self, event) -> None:  # noqa: N802 - Qt naming
        rect = self._plot_rect()
        self._hover = self._t_of(event.position().x(), rect) if rect.contains(event.position()) else None
        if event.buttons() & Qt.MouseButton.LeftButton and self._hover is not None:
            self.scrubbed.emit(self._hover)
        self.update()

    def mousePressEvent(self, event) -> None:  # noqa: N802
        rect = self._plot_rect()
        if rect.contains(event.position()):
            self.scrubbed.emit(self._t_of(event.position().x(), rect))

    def leaveEvent(self, event) -> None:  # noqa: N802
        self._hover = None
        self.update()

    # --------------------------------------------------------------- paint
    def paintEvent(self, event) -> None:  # noqa: N802
        pal = palette(self._palette_name)
        p = QPainter(self)
        try:
            p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            rect = self._plot_rect()

            p.fillRect(self.rect(), QColor(pal["BG_INPUT"]))
            p.setPen(QPen(QColor(pal["BORDER"]), 1))
            p.drawRect(rect)

            font = QFont(); font.setPixelSize(9)
            p.setFont(font)

            self._draw_grid(p, rect, pal)
            self._draw_series(p, rect)
            self._draw_playhead(p, rect, pal)
            self._draw_title(p, rect, pal)
            if self._show_legend:
                self._draw_legend(p, rect, pal)
        finally:
            p.end()

    def _draw_grid(self, p: QPainter, rect: QRectF, pal) -> None:
        """Horizontal value gridlines with labels, plus a zero line if in range."""
        if self._y_min is None or self._y_max is None:
            p.setPen(QColor(pal["TEXT_MUTE"]))
            p.drawText(rect, Qt.AlignmentFlag.AlignCenter, "no data")
            return

        step = _nice_step(self._y_max - self._y_min)
        import math

        start = math.ceil(self._y_min / step) * step
        value = start
        metrics = QFontMetrics(p.font())
        while value <= self._y_max:
            y = self._y_of(value, rect)
            is_zero = abs(value) < step * 1e-6
            p.setPen(QPen(QColor(pal["BORDER_SOFT"] if is_zero else pal["BORDER"]), 1))
            p.drawLine(QPointF(rect.left(), y), QPointF(rect.right(), y))
            p.setPen(QColor(pal["TEXT_MUTE"]))
            label = f"{value:g}"
            p.drawText(
                QRectF(0, y - 7, self._PAD_LEFT - 4, 14),
                Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                label,
            )
            value += step

        # Time ticks along the bottom.
        t_step = _nice_step(self._t_max - self._t_min, 6)
        t = math.ceil(self._t_min / t_step) * t_step
        while t <= self._t_max:
            x = self._x_of(t, rect)
            p.setPen(QPen(QColor(pal["BORDER"]), 1))
            p.drawLine(QPointF(x, rect.top()), QPointF(x, rect.bottom()))
            p.setPen(QColor(pal["TEXT_MUTE"]))
            p.drawText(
                QRectF(x - 24, rect.bottom() + 1, 48, self._PAD_BOTTOM),
                Qt.AlignmentFlag.AlignCenter,
                f"{t:g}s",
            )
            t += t_step

    def _visible_points(
        self, series: Series, rect: QRectF
    ) -> Sequence[tuple[float, float | None]]:
        """Points to actually stroke: clipped to the view, then decimated.

        A 44-minute session carries 265,843 IMU samples. Building a
        ``QPainterPath`` from all of them, for six traces, takes long enough to
        stall the window on every repaint -- and it is wasted work, because the
        plot is at most a couple of thousand pixels wide.

        Two reductions. First the series is clipped to the visible time range, so
        a zoomed-in view pays only for what it shows. Then, if more than a few
        points still land on each pixel column, each column is reduced to its
        **minimum and maximum**. Averaging would flatten exactly the transient
        spikes -- a pothole, a hard brake -- that this plot exists to reveal;
        min/max preserves the envelope, so a one-sample spike is still a full
        height excursion.
        """
        points = series.points
        if not points:
            return points

        # Clip to view. The series is time-ordered, so this is a bisect.
        times = [t for t, _ in points]
        low = bisect.bisect_left(times, self._t_min) - 1
        high = bisect.bisect_right(times, self._t_max) + 1
        window = points[max(0, low) : min(len(points), high)]
        if not window:
            return window

        columns = max(64, int(rect.width()))
        if len(window) <= columns * self._DECIMATE_FACTOR:
            return window

        span = max(1e-9, self._t_max - self._t_min)
        reduced: list[tuple[float, float | None]] = []
        current_column = -1
        low_point: tuple[float, float] | None = None
        high_point: tuple[float, float] | None = None
        saw_gap = False

        def flush() -> None:
            if low_point is None or high_point is None:
                return
            first, second = sorted((low_point, high_point), key=lambda item: item[0])
            reduced.append(first)
            if second != first:
                reduced.append(second)
            if saw_gap:
                reduced.append((second[0], None))

        for t, value in window:
            column = int((t - self._t_min) / span * columns)
            if column != current_column:
                flush()
                current_column, low_point, high_point, saw_gap = column, None, None, False
            if value is None:
                saw_gap = True
                continue
            if low_point is None or value < low_point[1]:
                low_point = (t, value)
            if high_point is None or value > high_point[1]:
                high_point = (t, value)
        flush()
        return reduced

    def _draw_series(self, p: QPainter, rect: QRectF) -> None:
        """Stroke each visible trace, breaking the line at absent samples."""
        if self._y_min is None:
            return
        p.setClipRect(rect)
        for series in self._series:
            if not series.visible or not series.points:
                continue
            path = QPainterPath()
            started = False
            for t, value in self._visible_points(series, rect):
                if value is None:
                    started = False
                    continue
                point = QPointF(self._x_of(t, rect), self._y_of(value, rect))
                if started:
                    path.lineTo(point)
                else:
                    path.moveTo(point)
                    started = True

            if series.fill and not path.isEmpty():
                area = QPainterPath(path)
                bounds = path.boundingRect()
                area.lineTo(QPointF(bounds.right(), rect.bottom()))
                area.lineTo(QPointF(bounds.left(), rect.bottom()))
                area.closeSubpath()
                shade = QColor(series.colour)
                shade.setAlpha(46)
                p.fillPath(area, shade)

            p.setPen(QPen(QColor(series.colour), series.width))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawPath(path)
        p.setClipping(False)

    def _draw_playhead(self, p: QPainter, rect: QRectF, pal) -> None:
        """The current-frame marker, and the hover crosshair with a readout."""
        for value, colour, solid in (
            (self._hover, pal["TEXT_MUTE"], False),
            (self._playhead, pal["ACTIVE"], True),
        ):
            if value is None or not (self._t_min <= value <= self._t_max):
                continue
            x = self._x_of(value, rect)
            pen = QPen(QColor(colour), 1)
            if not solid:
                pen.setStyle(Qt.PenStyle.DashLine)
            p.setPen(pen)
            p.drawLine(QPointF(x, rect.top()), QPointF(x, rect.bottom()))

        if self._hover is None or self._y_min is None:
            return
        readings = [
            (s, s.value_at(self._hover)) for s in self._series if s.visible and s.points
        ]
        readings = [(s, v) for s, v in readings if v is not None]
        if not readings:
            return
        text = "  ".join(f"{s.name} {v:.3g}" for s, v in readings[:4])
        p.setPen(QColor(pal["TEXT"]))
        p.drawText(
            QRectF(rect.left() + 3, rect.top() + 1, rect.width() - 6, 12),
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
            f"{self._hover:.3f}s  {text}",
        )

    def _draw_title(self, p: QPainter, rect: QRectF, pal) -> None:
        """Caption and unit, on the first header row."""
        if not self._title:
            return
        p.setPen(QColor(pal["TEXT_DIM"]))
        label = f"{self._title}  [{self._unit}]" if self._unit else self._title
        p.drawText(
            QRectF(2, 0, self.width() - 4, self._HEADER_ROW),
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
            label,
        )

    def _draw_legend(self, p: QPainter, rect: QRectF, pal) -> None:
        """Legend on its own header row, left-aligned under the title.

        Kept out of the plot area entirely: drawn inside it, the legend either
        sits on top of a trace or collides with the axis labels, and both make
        the chart harder to read than having no legend at all.
        """
        entries = self._legend_entries()
        if not entries:
            return
        metrics = QFontMetrics(p.font())
        row = self._HEADER_ROW if self._title else 0
        y = row + self._HEADER_ROW / 2
        x = self._PAD_LEFT
        limit = self.width() - self._PAD_RIGHT

        for series in entries:
            width = metrics.horizontalAdvance(series.name)
            if x + width + 16 > limit:
                # Out of room: say how many are unlabelled rather than
                # overlapping entries into an unreadable smear.
                p.setPen(QColor(pal["TEXT_MUTE"]))
                p.drawText(QRectF(x, row, limit - x, self._HEADER_ROW),
                           Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, "…")
                return
            p.setPen(QColor(series.colour))
            p.drawLine(QPointF(x, y), QPointF(x + 8, y))
            p.drawText(
                QRectF(x + 11, row, width, self._HEADER_ROW),
                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                series.name,
            )
            x += width + 22
