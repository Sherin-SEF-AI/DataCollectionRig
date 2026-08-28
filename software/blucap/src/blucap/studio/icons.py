"""A bespoke icon set, drawn with QPainter. No stock glyphs, no emoji, no fonts.

One visual language so the set reads as a family at 16 px in a dense toolbar:

* 24x24 design grid, every coordinate snapped to it
* 1.7 px strokes, round caps and joins
* geometry built only from rectangles, circles, polylines and arcs
* **exactly one accent-coloured element per icon** -- a node, a spark, a fill.
  That single warm mark is what makes each glyph identifiable when it is too
  small to read as a picture.

Icons are rendered on demand and cached per (name, size, colour), because a
tree with a few hundred rows asks for the same glyph repeatedly and repainting
vector art each time is wasted work.

Usage::

    from blucap.studio.icons import icon
    button.setIcon(icon("sync", 16))
"""

from __future__ import annotations

from functools import lru_cache
from typing import Callable, Final

from PyQt6.QtCore import QPointF, QRectF, Qt
from PyQt6.QtGui import QColor, QIcon, QPainter, QPainterPath, QPen, QPixmap

from blucap.studio.theme import DEFAULT_PALETTE, palette

__all__ = ["icon", "pixmap", "icon_names", "GRID"]

#: The design grid every glyph is drawn on.
GRID: Final[float] = 24.0

_STROKE: Final[float] = 1.7


def _pen(p: QPainter, colour: str, width: float = _STROKE) -> None:
    """Set a round-capped stroke pen and clear the brush."""
    pen = QPen(QColor(colour))
    pen.setWidthF(width)
    pen.setCapStyle(Qt.PenCapStyle.RoundCap)
    pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
    p.setPen(pen)
    p.setBrush(Qt.BrushStyle.NoBrush)


def _dot(p: QPainter, x: float, y: float, r: float, colour: str) -> None:
    """Filled circle: the accent mark in most glyphs."""
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(QColor(colour))
    p.drawEllipse(QPointF(x, y), r, r)


def _fill(p: QPainter, path: QPainterPath, colour: str, alpha: int = 255) -> None:
    """Filled region, used for masks and solid states."""
    col = QColor(colour)
    col.setAlpha(alpha)
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(col)
    p.drawPath(path)


def _poly(points: list[tuple[float, float]], close: bool = False) -> QPainterPath:
    """Build a polyline path from grid coordinates."""
    path = QPainterPath()
    path.moveTo(*points[0])
    for x, y in points[1:]:
        path.lineTo(x, y)
    if close:
        path.closeSubpath()
    return path


# --------------------------------------------------------------------- glyphs
# Each takes (painter, foreground, accent). Coordinates are on the 24x24 grid.


def _session(p: QPainter, fg: str, ac: str) -> None:
    """A drive: folder with a route line through it."""
    _pen(p, fg)
    p.drawPath(_poly([(3, 7), (9.5, 7), (11, 9), (21, 9), (21, 19), (3, 19)], close=True))
    _pen(p, ac)
    p.drawPath(_poly([(6, 16), (10, 12.5), (14, 15.5), (18, 11.5)]))
    _dot(p, 18, 11.5, 1.6, ac)


def _camera(p: QPainter, fg: str, ac: str) -> None:
    """Camera body with a lens; the lens core is the accent."""
    _pen(p, fg)
    p.drawRoundedRect(QRectF(2.5, 6.5, 19, 12), 2.5, 2.5)
    p.drawLine(QPointF(7.5, 6.5), QPointF(9, 4))
    p.drawLine(QPointF(9, 4), QPointF(14, 4))
    p.drawEllipse(QPointF(12, 12.5), 4.0, 4.0)
    _dot(p, 12, 12.5, 1.9, ac)


def _camera_six(p: QPainter, fg: str, ac: str) -> None:
    """Six cameras: the rig. Top-left tile is the accent."""
    _pen(p, fg)
    for row in range(2):
        for col in range(3):
            p.drawRoundedRect(QRectF(2.5 + col * 6.6, 6 + row * 6.4, 5.6, 5.4), 1.2, 1.2)
    _fill(p, _poly([(2.5, 6), (8.1, 6), (8.1, 11.4), (2.5, 11.4)], close=True), ac)


def _frames(p: QPainter, fg: str, ac: str) -> None:
    """A frame plus the stack behind it."""
    _pen(p, fg)
    p.drawRoundedRect(QRectF(3, 5, 12, 12), 2, 2)
    p.drawLine(QPointF(17.5, 7), QPointF(17.5, 19))
    p.drawLine(QPointF(20.5, 9), QPointF(20.5, 17))
    _pen(p, ac)
    p.drawPath(_poly([(6, 13.5), (9, 9), (12, 13.5)]))


def _sync(p: QPainter, fg: str, ac: str) -> None:
    """Two offset pulse trains: the inter-camera phase problem itself."""
    _pen(p, fg)
    p.drawPath(_poly([(3, 9), (6, 9), (6, 5.5), (9, 5.5), (9, 9), (12, 9)]))
    p.drawPath(_poly([(12, 9), (15, 9), (15, 5.5), (18, 5.5), (18, 9), (21, 9)]))
    _pen(p, ac)
    p.drawPath(_poly([(3, 18.5), (7.6, 18.5), (7.6, 15), (10.6, 15), (10.6, 18.5), (13.6, 18.5)]))
    _dot(p, 7.6, 15, 1.5, ac)


def _spread(p: QPainter, fg: str, ac: str) -> None:
    """Six ticks scattered about a centre line; the centre tick is accent."""
    _pen(p, fg)
    p.drawLine(QPointF(12, 3.5), QPointF(12, 20.5))
    offsets = [(-7.5, 6.5), (-3.5, 9.5), (4.5, 12.5), (-5.5, 15.5), (6.5, 18.5)]
    for dx, y in offsets:
        p.drawLine(QPointF(12 + dx, y), QPointF(12, y))
        _dot(p, 12 + dx, y, 1.15, fg)
    _dot(p, 16.5, 12.5, 1.8, ac)


def _imu(p: QPainter, fg: str, ac: str) -> None:
    """Three orthogonal axes: the inertial frame. Z is the accent."""
    _pen(p, fg)
    p.drawLine(QPointF(12, 13), QPointF(4, 17.5))
    p.drawLine(QPointF(12, 13), QPointF(20, 17.5))
    _pen(p, ac)
    p.drawLine(QPointF(12, 13), QPointF(12, 4.5))
    _dot(p, 12, 4.5, 1.9, ac)
    _dot(p, 12, 13, 1.3, fg)


def _gnss(p: QPainter, fg: str, ac: str) -> None:
    """Satellite arcs over a ground node."""
    _pen(p, fg)
    p.drawArc(QRectF(4.5, 2.5, 15, 15), 20 * 16, 140 * 16)
    p.drawArc(QRectF(7.5, 5.5, 9, 9), 20 * 16, 140 * 16)
    p.drawLine(QPointF(12, 15), QPointF(12, 19.5))
    p.drawLine(QPointF(8, 19.5), QPointF(16, 19.5))
    _dot(p, 12, 15, 2.1, ac)


def _route(p: QPainter, fg: str, ac: str) -> None:
    """A winding track with a start node and an accent endpoint."""
    path = QPainterPath()
    path.moveTo(4.5, 19)
    path.cubicTo(10, 19, 6, 12, 11.5, 12)
    path.cubicTo(17, 12, 14, 5.5, 19.5, 5.5)
    _pen(p, fg)
    p.drawPath(path)
    _dot(p, 4.5, 19, 1.5, fg)
    _dot(p, 19.5, 5.5, 2.2, ac)


def _telemetry(p: QPainter, fg: str, ac: str) -> None:
    """Axes with a trace; the peak carries the accent node."""
    _pen(p, fg)
    p.drawLine(QPointF(3.5, 19), QPointF(20.5, 19))
    p.drawLine(QPointF(3.5, 19), QPointF(3.5, 5))
    _pen(p, ac)
    p.drawPath(_poly([(6, 15.5), (9.5, 11), (13, 14), (16.5, 6.5)]))
    _dot(p, 16.5, 6.5, 1.9, ac)


def _waveform(p: QPainter, fg: str, ac: str) -> None:
    """Vertical bars of varying height: an oscillating channel."""
    heights = [4.0, 7.5, 11.0, 6.0, 9.0, 4.5, 7.0]
    _pen(p, fg, 1.6)
    for index, height in enumerate(heights):
        x = 3.5 + index * 2.9
        if index == 2:
            continue
        p.drawLine(QPointF(x, 12 - height / 2), QPointF(x, 12 + height / 2))
    _pen(p, ac, 1.9)
    p.drawLine(QPointF(3.5 + 2 * 2.9, 12 - 5.5), QPointF(3.5 + 2 * 2.9, 12 + 5.5))


def _detector(p: QPainter, fg: str, ac: str) -> None:
    """Reticle corners around a target: object detection."""
    _pen(p, fg)
    corners = [
        [(4, 9), (4, 5.5), (7.5, 5.5)],
        [(16.5, 5.5), (20, 5.5), (20, 9)],
        [(20, 15), (20, 18.5), (16.5, 18.5)],
        [(7.5, 18.5), (4, 18.5), (4, 15)],
    ]
    for corner in corners:
        p.drawPath(_poly(corner))
    _dot(p, 12, 12, 2.4, ac)


def _boxes(p: QPainter, fg: str, ac: str) -> None:
    """Two overlapping bounding boxes; the front one is accent."""
    _pen(p, fg)
    p.drawRect(QRectF(3.5, 7.5, 11, 9))
    _pen(p, ac)
    p.drawRect(QRectF(10, 11, 10.5, 8))
    _dot(p, 10, 11, 1.4, ac)


def _drivable(p: QPainter, fg: str, ac: str) -> None:
    """Road converging to a horizon, with the surface filled in accent."""
    _pen(p, fg)
    p.drawLine(QPointF(3, 20), QPointF(9.5, 5))
    p.drawLine(QPointF(21, 20), QPointF(14.5, 5))
    surface = _poly([(4.5, 20), (9.9, 7.5), (14.1, 7.5), (19.5, 20)], close=True)
    _fill(p, surface, ac, alpha=115)
    _pen(p, ac)
    p.drawLine(QPointF(12, 9), QPointF(12, 12))
    p.drawLine(QPointF(12, 15), QPointF(12, 19))


def _lane(p: QPainter, fg: str, ac: str) -> None:
    """Two lane edges with a dashed centre in accent."""
    _pen(p, fg)
    p.drawLine(QPointF(4, 20.5), QPointF(9, 4))
    p.drawLine(QPointF(20, 20.5), QPointF(15, 4))
    _pen(p, ac, 1.9)
    p.drawLine(QPointF(12, 5.5), QPointF(12, 8.5))
    p.drawLine(QPointF(12, 11), QPointF(12, 14.5))
    p.drawLine(QPointF(12, 17), QPointF(12, 20.5))


def _depth(p: QPainter, fg: str, ac: str) -> None:
    """Nested frames receding, nearest filled: a depth stack."""
    _pen(p, fg)
    p.drawRect(QRectF(3.5, 4.5, 17, 15))
    p.drawRect(QRectF(6.5, 7.5, 11, 9))
    inner = _poly([(9.5, 10.5), (14.5, 10.5), (14.5, 13.5), (9.5, 13.5)], close=True)
    _fill(p, inner, ac)


def _miner(p: QPainter, fg: str, ac: str) -> None:
    """A scatter with one outlier picked out in accent."""
    _pen(p, fg)
    p.drawLine(QPointF(3.5, 19.5), QPointF(20.5, 19.5))
    p.drawLine(QPointF(3.5, 19.5), QPointF(3.5, 4))
    for x, y in ((7, 16), (9.5, 14.5), (12, 15.5), (14.5, 13.8), (17, 15)):
        _dot(p, x, y, 1.25, fg)
    _dot(p, 16.5, 6.5, 2.5, ac)
    _pen(p, ac, 1.3)
    p.drawEllipse(QPointF(16.5, 6.5), 4.3, 4.3)


def _anomaly(p: QPainter, fg: str, ac: str) -> None:
    """Flat trace broken by a spike."""
    _pen(p, fg)
    p.drawPath(_poly([(3, 15), (8, 15)]))
    p.drawPath(_poly([(16, 15), (21, 15)]))
    _pen(p, ac, 1.9)
    p.drawPath(_poly([(8, 15), (10.5, 15), (12, 6), (13.5, 19), (15, 15), (16, 15)]))


def _annotate(p: QPainter, fg: str, ac: str) -> None:
    """A box being drawn, with a pen nib at the corner."""
    _pen(p, fg)
    p.drawRect(QRectF(3.5, 8.5, 11.5, 10))
    for x, y in ((3.5, 8.5), (15, 8.5), (3.5, 18.5), (15, 18.5)):
        _dot(p, x, y, 1.25, fg)
    _pen(p, ac)
    p.drawPath(_poly([(14, 9.5), (20.5, 3.5)]))
    _fill(p, _poly([(19, 2.5), (21.5, 5), (19.6, 6.4), (17.6, 4.4)], close=True), ac)


def _export(p: QPainter, fg: str, ac: str) -> None:
    """Tray with an arrow leaving it."""
    _pen(p, fg)
    p.drawPath(_poly([(4, 13), (4, 19.5), (20, 19.5), (20, 13)]))
    _pen(p, ac)
    p.drawLine(QPointF(12, 3.5), QPointF(12, 14))
    p.drawPath(_poly([(8.5, 10.5), (12, 14), (15.5, 10.5)]))


def _checksum(p: QPainter, fg: str, ac: str) -> None:
    """Document with a tick: verified bytes."""
    _pen(p, fg)
    p.drawPath(_poly([(5, 3.5), (14.5, 3.5), (19, 8), (19, 20.5), (5, 20.5)], close=True))
    p.drawPath(_poly([(14.5, 3.5), (14.5, 8), (19, 8)]))
    _pen(p, ac, 2.0)
    p.drawPath(_poly([(8, 14.5), (10.8, 17.3), (16, 11.5)]))


def _clock(p: QPainter, fg: str, ac: str) -> None:
    """Dial with hands; the minute hand is accent."""
    _pen(p, fg)
    p.drawEllipse(QPointF(12, 12), 8.5, 8.5)
    p.drawLine(QPointF(12, 12), QPointF(12, 7.5))
    _pen(p, ac)
    p.drawLine(QPointF(12, 12), QPointF(16, 14))
    _dot(p, 12, 12, 1.4, ac)


def _chip(p: QPainter, fg: str, ac: str) -> None:
    """SoC with legs: the compute device badge."""
    _pen(p, fg)
    p.drawRoundedRect(QRectF(6, 6, 12, 12), 1.5, 1.5)
    for offset in (9.5, 12, 14.5):
        p.drawLine(QPointF(offset, 3.5), QPointF(offset, 6))
        p.drawLine(QPointF(offset, 18), QPointF(offset, 20.5))
        p.drawLine(QPointF(3.5, offset), QPointF(6, offset))
        p.drawLine(QPointF(18, offset), QPointF(20.5, offset))
    _fill(p, _poly([(9.5, 9.5), (14.5, 9.5), (14.5, 14.5), (9.5, 14.5)], close=True), ac)


def _grid_one(p: QPainter, fg: str, ac: str) -> None:
    """Single-view layout."""
    _pen(p, fg)
    p.drawRoundedRect(QRectF(3.5, 5.5, 17, 13), 1.5, 1.5)
    _dot(p, 12, 12, 2.2, ac)


def _grid_six(p: QPainter, fg: str, ac: str) -> None:
    """Two-by-three layout; the active cell is accent."""
    _pen(p, fg)
    for row in range(2):
        for col in range(3):
            p.drawRoundedRect(QRectF(3.5 + col * 5.9, 6.5 + row * 5.9, 5.1, 5.1), 1.0, 1.0)
    _fill(p, _poly([(3.5, 6.5), (8.6, 6.5), (8.6, 11.6), (3.5, 11.6)], close=True), ac)


def _montage(p: QPainter, fg: str, ac: str) -> None:
    """One large view with a strip of thumbnails."""
    _pen(p, fg)
    p.drawRoundedRect(QRectF(3.5, 5.5, 12, 13), 1.5, 1.5)
    for index in range(3):
        p.drawRoundedRect(QRectF(17, 5.5 + index * 4.5, 3.5, 3.6), 0.8, 0.8)
    _dot(p, 9.5, 12, 2.1, ac)


def _play(p: QPainter, fg: str, ac: str) -> None:
    """Transport: play."""
    _fill(p, _poly([(7.5, 4.5), (19, 12), (7.5, 19.5)], close=True), ac)


def _pause(p: QPainter, fg: str, ac: str) -> None:
    """Transport: pause."""
    _fill(p, _poly([(7, 5), (10.5, 5), (10.5, 19), (7, 19)], close=True), ac)
    _fill(p, _poly([(13.5, 5), (17, 5), (17, 19), (13.5, 19)], close=True), fg)


def _stop(p: QPainter, fg: str, ac: str) -> None:
    """Transport: stop."""
    _fill(p, _poly([(6.5, 6.5), (17.5, 6.5), (17.5, 17.5), (6.5, 17.5)], close=True), ac)


def _step_next(p: QPainter, fg: str, ac: str) -> None:
    """Transport: next frame."""
    _fill(p, _poly([(6, 5), (15.5, 12), (6, 19)], close=True), ac)
    _pen(p, fg, 2.0)
    p.drawLine(QPointF(18, 5), QPointF(18, 19))


def _step_prev(p: QPainter, fg: str, ac: str) -> None:
    """Transport: previous frame."""
    _fill(p, _poly([(18, 5), (8.5, 12), (18, 19)], close=True), ac)
    _pen(p, fg, 2.0)
    p.drawLine(QPointF(6, 5), QPointF(6, 19))


def _jump_start(p: QPainter, fg: str, ac: str) -> None:
    """Transport: jump to first frame."""
    _fill(p, _poly([(20, 5), (11, 12), (20, 19)], close=True), fg)
    _fill(p, _poly([(13, 5), (7.5, 12), (13, 19)], close=True), ac)
    _pen(p, fg, 2.0)
    p.drawLine(QPointF(5, 5), QPointF(5, 19))


def _jump_end(p: QPainter, fg: str, ac: str) -> None:
    """Transport: jump to last frame."""
    _fill(p, _poly([(4, 5), (13, 12), (4, 19)], close=True), fg)
    _fill(p, _poly([(11, 5), (16.5, 12), (11, 19)], close=True), ac)
    _pen(p, fg, 2.0)
    p.drawLine(QPointF(19, 5), QPointF(19, 19))


def _loop(p: QPainter, fg: str, ac: str) -> None:
    """Transport: loop playback."""
    _pen(p, fg)
    p.drawArc(QRectF(4, 5.5, 16, 13), 30 * 16, 300 * 16)
    _fill(p, _poly([(16.5, 3.5), (21, 7), (15.5, 9)], close=True), ac)


def _settings(p: QPainter, fg: str, ac: str) -> None:
    """Sliders, not a cog: this UI configures values, not machinery."""
    _pen(p, fg)
    for y in (7.5, 12, 16.5):
        p.drawLine(QPointF(4, y), QPointF(20, y))
    _dot(p, 9, 7.5, 2.3, fg)
    _dot(p, 15.5, 12, 2.3, ac)
    _dot(p, 7.5, 16.5, 2.3, fg)


def _search(p: QPainter, fg: str, ac: str) -> None:
    """Lens with an accent core: the command palette."""
    _pen(p, fg)
    p.drawEllipse(QPointF(10.5, 10.5), 6.2, 6.2)
    p.drawLine(QPointF(15, 15), QPointF(20, 20))
    _dot(p, 10.5, 10.5, 2.0, ac)


def _warn(p: QPainter, fg: str, ac: str) -> None:
    """Triangle with a bar: a warning state."""
    _pen(p, ac)
    p.drawPath(_poly([(12, 4), (21, 19.5), (3, 19.5)], close=True))
    _pen(p, ac, 2.0)
    p.drawLine(QPointF(12, 10), QPointF(12, 14.5))
    _dot(p, 12, 17.2, 1.2, ac)


def _ok(p: QPainter, fg: str, ac: str) -> None:
    """Ring with a tick: a healthy state."""
    _pen(p, fg)
    p.drawEllipse(QPointF(12, 12), 8.5, 8.5)
    _pen(p, ac, 2.1)
    p.drawPath(_poly([(7.5, 12.3), (10.6, 15.4), (16.5, 8.8)]))


def _error(p: QPainter, fg: str, ac: str) -> None:
    """Ring with a cross: a failed state."""
    _pen(p, fg)
    p.drawEllipse(QPointF(12, 12), 8.5, 8.5)
    _pen(p, ac, 2.1)
    p.drawLine(QPointF(8.8, 8.8), QPointF(15.2, 15.2))
    p.drawLine(QPointF(15.2, 8.8), QPointF(8.8, 15.2))


def _overlay(p: QPainter, fg: str, ac: str) -> None:
    """Stacked translucent sheets: the overlay toggle group."""
    _pen(p, fg)
    p.drawPath(_poly([(12, 3.5), (21, 8.5), (12, 13.5), (3, 8.5)], close=True))
    _pen(p, ac)
    p.drawPath(_poly([(3, 13), (12, 18), (21, 13)]))
    _dot(p, 12, 18, 1.5, ac)


def _disk(p: QPainter, fg: str, ac: str) -> None:
    """Platters: the dataset on disk."""
    _pen(p, fg)
    p.drawEllipse(QRectF(3.5, 5, 17, 5.4))
    p.drawPath(_poly([(3.5, 7.7), (3.5, 16.3)]))
    p.drawPath(_poly([(20.5, 7.7), (20.5, 16.3)]))
    p.drawArc(QRectF(3.5, 13.6, 17, 5.4), 180 * 16, 180 * 16)
    _dot(p, 12, 7.7, 1.7, ac)


_GLYPHS: Final[dict[str, Callable[[QPainter, str, str], None]]] = {
    "session": _session,
    "camera": _camera,
    "camera_six": _camera_six,
    "frames": _frames,
    "sync": _sync,
    "spread": _spread,
    "imu": _imu,
    "gnss": _gnss,
    "route": _route,
    "telemetry": _telemetry,
    "waveform": _waveform,
    "detector": _detector,
    "boxes": _boxes,
    "drivable": _drivable,
    "lane": _lane,
    "depth": _depth,
    "miner": _miner,
    "anomaly": _anomaly,
    "annotate": _annotate,
    "export": _export,
    "checksum": _checksum,
    "clock": _clock,
    "chip": _chip,
    "grid_one": _grid_one,
    "grid_six": _grid_six,
    "montage": _montage,
    "play": _play,
    "pause": _pause,
    "stop": _stop,
    "step_next": _step_next,
    "step_prev": _step_prev,
    "jump_start": _jump_start,
    "jump_end": _jump_end,
    "loop": _loop,
    "settings": _settings,
    "search": _search,
    "warn": _warn,
    "ok": _ok,
    "error": _error,
    "overlay": _overlay,
    "disk": _disk,
}


def icon_names() -> list[str]:
    """Every glyph name in the set, sorted."""
    return sorted(_GLYPHS)


@lru_cache(maxsize=512)
def pixmap(name: str, size: int = 16, colour: str | None = None, accent: str | None = None) -> QPixmap:
    """Render one glyph.

    Args:
        name: Glyph name from :func:`icon_names`.
        size: Square pixel size. Glyphs are drawn on a 24 px grid and scaled.
        colour: Stroke colour. Defaults to the palette's text colour.
        accent: Accent colour for the single warm element. Defaults to the
            palette accent.

    Returns:
        A transparent-background pixmap.

    Raises:
        KeyError: If the glyph does not exist. Silently returning a blank icon
            would ship a toolbar with invisible buttons.
    """
    if name not in _GLYPHS:
        raise KeyError(f"unknown icon {name!r}; have {', '.join(icon_names())}")

    active = palette(DEFAULT_PALETTE)
    fg = colour or active["TEXT"]
    ac = accent or active["ACCENT"]

    canvas = QPixmap(size, size)
    canvas.fill(QColor(0, 0, 0, 0))

    p = QPainter(canvas)
    try:
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        scale = size / GRID
        p.scale(scale, scale)
        _GLYPHS[name](p, fg, ac)
    finally:
        p.end()
    return canvas


@lru_cache(maxsize=512)
def icon(name: str, size: int = 16, colour: str | None = None, accent: str | None = None) -> QIcon:
    """Render one glyph as a :class:`QIcon`.

    Args:
        name: Glyph name.
        size: Square pixel size.
        colour: Stroke colour, defaulting to the palette text colour.
        accent: Accent colour, defaulting to the palette accent.

    Returns:
        The icon, cached per argument combination.
    """
    return QIcon(pixmap(name, size, colour, accent))
