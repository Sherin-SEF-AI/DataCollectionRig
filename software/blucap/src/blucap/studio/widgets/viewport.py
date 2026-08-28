"""The viewport: the six camera views, and whatever is drawn over them.

Blender puts the 3D view in the centre with its header along the bottom; this is
the same arrangement, with camera tiles in place of the scene.

Three layout modes, because the six views answer different questions:

* ``single`` -- one camera filling the pane, for looking at detail.
* ``grid`` -- two by three, the whole rig at once, which is how you notice that
  one camera is dark or mislabelled.
* ``montage`` -- one large view with the other five as a strip, for following a
  subject while keeping peripheral context.

Every tile is labelled with its camera id, its device path and its offset from
the reference instant. The device path is there because the friendly names are
convention: if ``left`` is showing the right-hand kerb, the label is what lets
you catch it.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Callable, Final, Mapping, Sequence

from PyQt6.QtCore import QPointF, QRectF, Qt, pyqtSignal
from PyQt6.QtGui import QColor, QFont, QImage, QPainter, QPen, QPixmap
from PyQt6.QtWidgets import QSizePolicy, QWidget

from blucap.studio.data.dataset import DatasetGroup
from blucap.studio.theme import DEFAULT_PALETTE, camera_colour, palette

__all__ = ["LayoutMode", "OverlayPainter", "Viewport", "clear_pixmap_cache"]


class LayoutMode(StrEnum):
    """How the tiles are arranged."""

    SINGLE = "single"
    GRID = "grid"
    MONTAGE = "montage"


#: An overlay draws into a tile. It receives the painter, the tile rectangle in
#: widget coordinates, the camera id and the group being shown, and must confine
#: itself to that rectangle. Overlays are image-space only: no calibration
#: exists on this rig, so nothing here can claim metric ground positions.
OverlayPainter = Callable[[QPainter, QRectF, str, DatasetGroup], None]


@dataclass(frozen=True, slots=True)
class Tile:
    """One drawn camera view.

    Attributes:
        camera_id: Which camera.
        rect: Where it was drawn, in widget coordinates.
    """

    camera_id: str
    rect: QRectF


#: Converted pixmaps, keyed by camera and frame index.
_PIXMAPS: "OrderedDict[tuple[str, int], QPixmap]" = OrderedDict()

#: How many converted pixmaps to retain.
#:
#: A pixmap of a 1280-wide frame costs roughly as much as the frame itself, so
#: this is kept to a few multiples of the tile count rather than a deep history.
#: Playback never looks backwards, and scrubbing re-decodes fast enough that a
#: large pixmap cache buys very little for a lot of resident memory.
_PIXMAP_CACHE_SIZE: Final[int] = 18


def _to_pixmap(camera_id: str, frame_idx: int, image) -> QPixmap:
    """Convert a decoded BGR frame to a pixmap, caching the result.

    The copy is deliberate. :class:`~PyQt6.QtGui.QImage` wraps the numpy buffer
    without owning it, so without detaching here the pixmap would reference
    memory the decoder is free to reuse for the next frame -- which shows up as
    torn or swapped images under load, and eventually as a crash.
    """
    key = (camera_id, frame_idx)
    hit = _PIXMAPS.get(key)
    if hit is not None:
        _PIXMAPS.move_to_end(key)
        return hit

    import numpy as np

    contiguous = np.ascontiguousarray(image)
    height, width = contiguous.shape[:2]
    qimage = QImage(
        contiguous.data, width, height, width * 3, QImage.Format.Format_BGR888
    ).copy()
    pixmap = QPixmap.fromImage(qimage)

    _PIXMAPS[key] = pixmap
    _PIXMAPS.move_to_end(key)
    while len(_PIXMAPS) > _PIXMAP_CACHE_SIZE:
        _PIXMAPS.popitem(last=False)
    return pixmap


def clear_pixmap_cache() -> None:
    """Drop cached pixmaps, e.g. after switching dataset."""
    _PIXMAPS.clear()


class Viewport(QWidget):
    """Displays one synchronised instant across the cameras.

    Signals:
        tile_clicked: Emitted with a camera id when a tile is clicked.
        primary_changed: Emitted when the focused camera changes.
    """

    tile_clicked = pyqtSignal(str)
    primary_changed = pyqtSignal(str)

    _GUTTER = 2
    _LABEL_H = 17

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._group: DatasetGroup | None = None
        self._images: dict = {}
        self._cameras: list[str] = []
        self._devices: Mapping[str, str | None] = {}
        self._mode = LayoutMode.GRID
        self._primary = ""
        self._overlays: list[OverlayPainter] = []
        self._tiles: list[Tile] = []
        self._palette_name = DEFAULT_PALETTE
        self._show_labels = True
        self._show_offsets = True

        self.setMinimumSize(320, 240)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setAutoFillBackground(False)

    # --------------------------------------------------------------- setup
    def set_cameras(self, cameras: Sequence[str], devices: Mapping[str, str | None] | None = None) -> None:
        """Set which cameras to show and in what order."""
        self._cameras = list(cameras)
        self._devices = dict(devices or {})
        if self._primary not in self._cameras and self._cameras:
            self._primary = self._cameras[0]
            self.primary_changed.emit(self._primary)
        self.update()

    def set_group(self, group: DatasetGroup | None, images: dict | None = None) -> None:
        """Show a synchronised instant.

        Args:
            group: The instant, or ``None`` to clear.
            images: ``camera_id -> BGR frame``. Cameras absent from this map keep
                whatever was last shown for them, so a decoder that dropped one
                camera under load leaves a slightly stale tile rather than a hole
                -- the tile's own offset readout still states the true capture
                time, so nothing is misrepresented.
        """
        self._group = group
        if images:
            self._images.update(images)
        self.update()

    def clear_images(self) -> None:
        """Forget every held frame, e.g. when the dataset changes."""
        self._images.clear()

    def image_for(self, camera_id: str):
        """The frame currently held for a camera, or ``None``.

        Lets overlays learn the resolution the models saw without re-decoding.
        """
        return self._images.get(camera_id)

    def set_mode(self, mode: LayoutMode) -> None:
        """Switch layout."""
        if mode != self._mode:
            self._mode = mode
            self.update()

    def mode(self) -> LayoutMode:
        """Current layout."""
        return self._mode

    def set_primary(self, camera_id: str) -> None:
        """Focus a camera, used by single and montage layouts."""
        if camera_id and camera_id != self._primary:
            self._primary = camera_id
            self.primary_changed.emit(camera_id)
            self.update()

    def primary(self) -> str:
        """The focused camera."""
        return self._primary

    def add_overlay(self, painter: OverlayPainter) -> None:
        """Register an overlay to draw over every tile."""
        self._overlays.append(painter)
        self.update()

    def clear_overlays(self) -> None:
        """Remove all overlays."""
        self._overlays.clear()
        self.update()

    def set_labels_visible(self, visible: bool) -> None:
        """Show or hide the per-tile caption."""
        self._show_labels = visible
        self.update()

    def set_offsets_visible(self, visible: bool) -> None:
        """Show or hide the per-tile sync offset readout."""
        self._show_offsets = visible
        self.update()

    def set_palette_name(self, name: str) -> None:
        """Switch theme."""
        self._palette_name = name
        self.update()

    # --------------------------------------------------------------- layout
    def _layout_tiles(self) -> list[Tile]:
        """Compute tile rectangles for the current mode."""
        if not self._cameras:
            return []
        area = QRectF(self.rect())
        gutter = self._GUTTER

        if self._mode is LayoutMode.SINGLE:
            return [Tile(self._primary or self._cameras[0], area)]

        if self._mode is LayoutMode.GRID:
            columns = 3 if len(self._cameras) > 4 else 2
            rows = (len(self._cameras) + columns - 1) // columns
            width = (area.width() - gutter * (columns - 1)) / columns
            height = (area.height() - gutter * (rows - 1)) / rows
            tiles = []
            for index, camera_id in enumerate(self._cameras):
                row, col = divmod(index, columns)
                tiles.append(
                    Tile(
                        camera_id,
                        QRectF(
                            area.left() + col * (width + gutter),
                            area.top() + row * (height + gutter),
                            width,
                            height,
                        ),
                    )
                )
            return tiles

        # Montage: primary on the left, the rest as a vertical strip.
        others = [c for c in self._cameras if c != self._primary]
        strip_width = min(area.width() * 0.24, 260.0)
        main = QRectF(area.left(), area.top(), area.width() - strip_width - gutter, area.height())
        tiles = [Tile(self._primary or self._cameras[0], main)]
        if others:
            height = (area.height() - gutter * (len(others) - 1)) / len(others)
            for index, camera_id in enumerate(others):
                tiles.append(
                    Tile(
                        camera_id,
                        QRectF(
                            main.right() + gutter,
                            area.top() + index * (height + gutter),
                            strip_width,
                            height,
                        ),
                    )
                )
        return tiles

    # --------------------------------------------------------------- events
    def mousePressEvent(self, event) -> None:  # noqa: N802
        for tile in self._tiles:
            if tile.rect.contains(event.position()):
                self.tile_clicked.emit(tile.camera_id)
                if self._mode is not LayoutMode.SINGLE:
                    self.set_primary(tile.camera_id)
                return

    def mouseDoubleClickEvent(self, event) -> None:  # noqa: N802
        """Double-click toggles between the grid and a single view."""
        for tile in self._tiles:
            if tile.rect.contains(event.position()):
                self.set_primary(tile.camera_id)
                self.set_mode(
                    LayoutMode.GRID if self._mode is LayoutMode.SINGLE else LayoutMode.SINGLE
                )
                return

    # --------------------------------------------------------------- paint
    def paintEvent(self, event) -> None:  # noqa: N802
        pal = palette(self._palette_name)
        p = QPainter(self)
        try:
            p.fillRect(self.rect(), QColor(pal["VIEWPORT"]))
            self._tiles = self._layout_tiles()

            if self._group is None:
                p.setPen(QColor(pal["TEXT_MUTE"]))
                p.drawText(
                    QRectF(self.rect()),
                    Qt.AlignmentFlag.AlignCenter,
                    "No dataset loaded.\nFile ▸ Open Dataset, or extract one from a session.",
                )
                return

            for tile in self._tiles:
                self._draw_tile(p, tile, pal)
        finally:
            p.end()

    def _draw_tile(self, p: QPainter, tile: Tile, pal) -> None:
        """Draw one camera view, its overlays and its caption."""
        rect = tile.rect
        p.fillRect(rect, QColor(pal["BG_WINDOW"]))

        assert self._group is not None
        frame = self._group.frames.get(tile.camera_id)
        image_rect = rect

        if frame is None:
            p.setPen(QColor(pal["TEXT_MUTE"]))
            p.drawText(rect, Qt.AlignmentFlag.AlignCenter, f"{tile.camera_id}\nno frame")
        else:
            image = self._images.get(tile.camera_id)
            pixmap = (
                _to_pixmap(tile.camera_id, frame.frame_idx, image)
                if image is not None
                else QPixmap()
            )
            if pixmap.isNull():
                p.setPen(QColor(pal["ERR"]))
                p.drawText(rect, Qt.AlignmentFlag.AlignCenter, f"{tile.camera_id}\ndecoding…")
            else:
                # Letterbox: preserve aspect, because stretching a 1.25:1 sensor
                # into a 4:3 tile silently distorts every measurement made by eye.
                scale = min(rect.width() / pixmap.width(), rect.height() / pixmap.height())
                width, height = pixmap.width() * scale, pixmap.height() * scale
                image_rect = QRectF(
                    rect.left() + (rect.width() - width) / 2,
                    rect.top() + (rect.height() - height) / 2,
                    width,
                    height,
                )
                p.drawPixmap(image_rect, pixmap, QRectF(pixmap.rect()))

        for overlay in self._overlays:
            p.save()
            p.setClipRect(image_rect)
            try:
                overlay(p, image_rect, tile.camera_id, self._group)
            finally:
                p.restore()

        colour = camera_colour(tile.camera_id)
        is_primary = tile.camera_id == self._primary and self._mode is not LayoutMode.SINGLE
        p.setPen(QPen(QColor(pal["ACTIVE"] if is_primary else colour), 2 if is_primary else 1))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawRect(rect.adjusted(0.5, 0.5, -0.5, -0.5))

        if self._show_labels:
            self._draw_caption(p, rect, tile.camera_id, colour, pal)

    def _draw_caption(self, p: QPainter, rect: QRectF, camera_id: str, colour: str, pal) -> None:
        """Caption strip: camera id, device path and sync offset."""
        strip = QRectF(rect.left(), rect.top(), rect.width(), self._LABEL_H)
        backdrop = QColor(pal["BG_WINDOW"])
        backdrop.setAlpha(205)
        p.fillRect(strip, backdrop)

        font = QFont(); font.setPixelSize(10); font.setBold(True)
        p.setFont(font)
        p.setPen(QColor(colour))
        p.drawText(strip.adjusted(5, 0, -4, 0), Qt.AlignmentFlag.AlignVCenter, camera_id)

        font.setBold(False)
        p.setFont(font)
        device = self._devices.get(camera_id)
        if device and rect.width() > 240:
            p.setPen(QColor(pal["TEXT_MUTE"]))
            p.drawText(
                strip.adjusted(5 + 92, 0, -4, 0), Qt.AlignmentFlag.AlignVCenter, device
            )

        if self._show_offsets and self._group is not None:
            offset = self._group.offsets_us.get(camera_id)
            if offset is not None:
                # Colour by magnitude against half a frame period: green is
                # within a comfortable match, amber approaching the limit of
                # what nearest-neighbour can do, red past a whole frame.
                magnitude = abs(offset)
                tone = pal["OK"] if magnitude < 8000 else pal["WARN"] if magnitude < 16667 else pal["ERR"]
                p.setPen(QColor(tone))
                p.drawText(
                    strip.adjusted(4, 0, -5, 0),
                    Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                    f"{offset:+.1f} µs",
                )
