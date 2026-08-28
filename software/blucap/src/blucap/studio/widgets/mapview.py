"""The route map: the GNSS track, drawn without a tile server.

No basemap is fetched. The rig records in the field, the application must work
with no network, and a downloaded tile would add nothing this view needs -- the
question it answers is "where was the vehicle within this window, and how fast",
not "what is the name of that road".

Coordinates are projected to a local east/north plane centred on the track. Over
a 33-second window that is a few hundred metres, where the flat-earth
approximation is accurate to well under the receiver's own 2 m horizontal
accuracy, so the shape is honest. A scale bar is drawn so distances can be read
off rather than guessed.
"""

from __future__ import annotations

import math
from typing import Sequence

from PyQt6.QtCore import QPointF, QRectF, Qt, pyqtSignal
from PyQt6.QtGui import QColor, QFont, QPainter, QPainterPath, QPen
from PyQt6.QtWidgets import QSizePolicy, QWidget

from blucap.studio.data.dataset import Dataset, GnssRecord
from blucap.studio.theme import DEFAULT_PALETTE, palette

__all__ = ["MapView"]

#: Mean earth radius, for the local equirectangular projection.
_EARTH_R = 6_371_000.0


class MapView(QWidget):
    """Plan view of the vehicle track, coloured by speed.

    Signals:
        picked: Emitted with a time in seconds when a point is clicked.
    """

    _PAD = 18

    picked = pyqtSignal(float)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._dataset: Dataset | None = None
        self._points: list[tuple[float, float, GnssRecord]] = []
        self._xy: list[tuple[float, float]] = []
        self._current_t = 0.0
        self._palette_name = DEFAULT_PALETTE
        self._colour_by_speed = True

        self.setMinimumSize(150, 130)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

    # --------------------------------------------------------------- setup
    def set_dataset(self, dataset: Dataset | None) -> None:
        """Bind a dataset and project its track."""
        self._dataset = dataset
        self._points = dataset.track_points() if dataset else []
        self._project()
        self.update()

    def set_current_time(self, t_seconds: float) -> None:
        """Move the vehicle marker."""
        self._current_t = t_seconds
        self.update()

    def set_colour_by_speed(self, enabled: bool) -> None:
        """Colour the trace by speed, or draw it in one colour."""
        self._colour_by_speed = enabled
        self.update()

    def set_palette_name(self, name: str) -> None:
        """Switch theme."""
        self._palette_name = name
        self.update()

    def _project(self) -> None:
        """Equirectangular projection to metres about the track centroid."""
        self._xy = []
        if not self._points:
            return
        lat0 = sum(lat for lat, _, _ in self._points) / len(self._points)
        lon0 = sum(lon for _, lon, _ in self._points) / len(self._points)
        cos_lat = math.cos(math.radians(lat0))
        for lat, lon, _ in self._points:
            east = math.radians(lon - lon0) * _EARTH_R * cos_lat
            north = math.radians(lat - lat0) * _EARTH_R
            self._xy.append((east, north))

    # --------------------------------------------------------------- geometry
    def _transform(self) -> tuple[float, float, float, QRectF] | None:
        """Return ``(scale, offset_x, offset_y, rect)`` or ``None`` if empty."""
        if not self._xy:
            return None
        rect = QRectF(self.rect()).adjusted(self._PAD, self._PAD, -self._PAD, -self._PAD)
        xs = [x for x, _ in self._xy]
        ys = [y for _, y in self._xy]
        width = max(xs) - min(xs)
        height = max(ys) - min(ys)
        # A stationary vehicle collapses the extent; fall back to a 20 m box so
        # the marker stays visible instead of dividing by zero.
        width = max(width, 20.0)
        height = max(height, 20.0)
        scale = min(rect.width() / width, rect.height() / height)
        centre_x = (max(xs) + min(xs)) / 2
        centre_y = (max(ys) + min(ys)) / 2
        return scale, centre_x, centre_y, rect

    def _to_screen(self, east: float, north: float, transform) -> QPointF:
        scale, cx, cy, rect = transform
        return QPointF(
            rect.center().x() + (east - cx) * scale,
            rect.center().y() - (north - cy) * scale,  # north is up
        )

    def mousePressEvent(self, event) -> None:  # noqa: N802
        transform = self._transform()
        if transform is None:
            return
        best_index, best_distance = -1, float("inf")
        for index, (east, north) in enumerate(self._xy):
            point = self._to_screen(east, north, transform)
            distance = (point - event.position()).manhattanLength()
            if distance < best_distance:
                best_distance, best_index = distance, index
        if best_index >= 0 and best_distance < 30:
            self.picked.emit(self._points[best_index][2].session_t_ns / 1e9)

    # --------------------------------------------------------------- paint
    def paintEvent(self, event) -> None:  # noqa: N802
        pal = palette(self._palette_name)
        p = QPainter(self)
        try:
            p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            p.fillRect(self.rect(), QColor(pal["BG_INPUT"]))

            transform = self._transform()
            if transform is None:
                p.setPen(QColor(pal["TEXT_MUTE"]))
                p.drawText(
                    QRectF(self.rect()),
                    Qt.AlignmentFlag.AlignCenter,
                    "no GNSS fix in this window",
                )
                return

            font = QFont(); font.setPixelSize(9); p.setFont(font)
            self._draw_track(p, transform, pal)
            self._draw_marker(p, transform, pal)
            self._draw_scale_bar(p, transform, pal)
            self._draw_readout(p, pal)
        finally:
            p.end()

    def _draw_track(self, p: QPainter, transform, pal) -> None:
        """The path, optionally coloured by speed segment by segment."""
        if not self._colour_by_speed:
            path = QPainterPath()
            path.moveTo(self._to_screen(*self._xy[0], transform))
            for east, north in self._xy[1:]:
                path.lineTo(self._to_screen(east, north, transform))
            p.setPen(QPen(QColor(pal["ACCENT"]), 2.0))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawPath(path)
            return

        speeds = [r.speed_kmh or 0.0 for _, _, r in self._points]
        fastest = max(speeds) or 1.0
        for index in range(len(self._xy) - 1):
            start = self._to_screen(*self._xy[index], transform)
            end = self._to_screen(*self._xy[index + 1], transform)
            # Cool at rest, warm at speed: a stop stands out from a cruise.
            ratio = min(1.0, speeds[index] / fastest)
            colour = QColor()
            colour.setHsvF(0.58 - 0.58 * ratio, 0.72, 0.95)
            p.setPen(QPen(colour, 2.4))
            p.drawLine(start, end)

    def _draw_marker(self, p: QPainter, transform, pal) -> None:
        """Vehicle position and heading at the playhead."""
        if not self._points:
            return
        index = min(
            range(len(self._points)),
            key=lambda i: abs(self._points[i][2].session_t_ns / 1e9 - self._current_t),
        )
        record = self._points[index][2]
        centre = self._to_screen(*self._xy[index], transform)

        heading = record.heading_deg
        if heading is not None:
            angle = math.radians(heading)
            nose = QPointF(centre.x() + math.sin(angle) * 11, centre.y() - math.cos(angle) * 11)
            left = QPointF(
                centre.x() + math.sin(angle + 2.5) * 7, centre.y() - math.cos(angle + 2.5) * 7
            )
            right = QPointF(
                centre.x() + math.sin(angle - 2.5) * 7, centre.y() - math.cos(angle - 2.5) * 7
            )
            path = QPainterPath()
            path.moveTo(nose)
            path.lineTo(left)
            path.lineTo(right)
            path.closeSubpath()
            p.setPen(QPen(QColor(pal["BG_WINDOW"]), 1))
            p.setBrush(QColor(pal["ACTIVE"]))
            p.drawPath(path)
        else:
            p.setPen(QPen(QColor(pal["BG_WINDOW"]), 1))
            p.setBrush(QColor(pal["ACTIVE"]))
            p.drawEllipse(centre, 5, 5)

    def _draw_scale_bar(self, p: QPainter, transform, pal) -> None:
        """A bar of a round metre length, so distance is readable."""
        scale, _, _, rect = transform
        for metres in (200, 100, 50, 20, 10, 5):
            pixels = metres * scale
            if pixels <= rect.width() * 0.42:
                break
        else:
            return
        y = rect.bottom() + 6
        x0 = rect.left()
        p.setPen(QPen(QColor(pal["TEXT_DIM"]), 1))
        p.drawLine(QPointF(x0, y), QPointF(x0 + pixels, y))
        p.drawLine(QPointF(x0, y - 3), QPointF(x0, y + 3))
        p.drawLine(QPointF(x0 + pixels, y - 3), QPointF(x0 + pixels, y + 3))
        p.drawText(QRectF(x0, y - 15, pixels, 12), Qt.AlignmentFlag.AlignCenter, f"{metres} m")

    def _draw_readout(self, p: QPainter, pal) -> None:
        """Speed, satellites and accuracy at the playhead."""
        if self._dataset is None:
            return
        record = self._dataset.nearest_gnss(int(self._current_t * 1e9))
        if record is None:
            return
        speed = f"{record.speed_kmh:.1f} km/h" if record.speed_kmh is not None else "–"
        accuracy = f"±{record.h_acc_m:.1f} m" if record.h_acc_m is not None else "±–"
        satellites = f"{record.num_sv} sv" if record.num_sv is not None else "– sv"
        fix = {0: "no fix", 2: "2D", 3: "3D", 4: "3D+DR"}.get(record.fix_type or 0, "?")

        p.setPen(QColor(pal["TEXT_DIM"] if record.fix_ok else pal["WARN"]))
        p.drawText(
            QRectF(4, 2, self.width() - 8, 13),
            Qt.AlignmentFlag.AlignLeft,
            f"{speed}   {satellites}   {accuracy}   {fix}",
        )
