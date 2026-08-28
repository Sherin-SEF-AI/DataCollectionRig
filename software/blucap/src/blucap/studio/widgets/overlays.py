"""Overlay painters that draw perception output over a viewport tile.

Each painter receives the tile rectangle in widget coordinates and the source
image size, and maps model output into it. The mapping is a plain scale: the
viewport letterboxes the frame, so the rectangle it hands over already has the
source aspect ratio.

**Everything drawn here is image-space.** No calibration exists for this rig, so
nothing is projected to a ground plane and no overlay implies a distance. Where
a model's output has a known weakness -- a partially-trained segmenter, a
classical lane detector, relative-only depth -- the viewport footer says so
rather than the overlay looking authoritative.
"""

from __future__ import annotations

from typing import Callable, Sequence

from PyQt6.QtCore import QPointF, QRectF, Qt
from PyQt6.QtGui import QColor, QFont, QImage, QPainter, QPen, QPixmap

from blucap.studio.perception.runner import FrameAnalysis
from blucap.studio.perception.segment import CLASS_COLOURS, NOT_EVALUATED

__all__ = [
    "draw_detections",
    "draw_segmentation",
    "draw_lanes",
    "draw_depth",
    "OVERLAY_ORDER",
]

#: Painting order. Masks go down first so boxes and lines stay legible on top.
OVERLAY_ORDER: tuple[str, ...] = ("depth", "drivable", "lane", "detect")


def _mapper(rect: QRectF, source_size: tuple[int, int]) -> Callable[[float, float], QPointF]:
    """Return a function mapping source pixels into the tile rectangle."""
    height, width = source_size
    scale_x = rect.width() / max(1, width)
    scale_y = rect.height() / max(1, height)

    def to_widget(x: float, y: float) -> QPointF:
        return QPointF(rect.left() + x * scale_x, rect.top() + y * scale_y)

    return to_widget


def _label_scale(rect: QRectF) -> float:
    """Font scale so labels stay readable in a small grid tile.

    A tile in a 2x3 grid is a third the width of a single view; using one fixed
    font size makes labels either illegible there or overbearing here.
    """
    return max(0.55, min(1.4, rect.width() / 700.0))


def draw_detections(
    painter: QPainter,
    rect: QRectF,
    analysis: FrameAnalysis,
    source_size: tuple[int, int],
    *,
    min_score: float = 0.0,
) -> None:
    """Draw bounding boxes and labels.

    Args:
        painter: Active painter, already clipped to the tile.
        rect: Tile rectangle in widget coordinates.
        analysis: Frame analysis holding the detections.
        source_size: ``(height, width)`` of the source image.
        min_score: Skip detections below this confidence.
    """
    if not analysis.detections:
        return
    to_widget = _mapper(rect, source_size)
    scale = _label_scale(rect)

    font = QFont()
    font.setPixelSize(max(8, int(12 * scale)))
    font.setBold(True)
    painter.setFont(font)

    for detection in analysis.detections:
        if detection.score < min_score:
            continue
        top_left = to_widget(detection.x1, detection.y1)
        bottom_right = to_widget(detection.x2, detection.y2)
        box = QRectF(top_left, bottom_right)

        colour = QColor(detection.colour)
        painter.setPen(QPen(colour, max(1.0, 1.8 * scale)))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRect(box)

        text = f"{detection.label} {detection.score:.2f}"
        metrics = painter.fontMetrics()
        text_width = metrics.horizontalAdvance(text) + 6
        text_height = metrics.height()
        # Put the caption inside the box when it would otherwise run off the
        # top of the tile, so a detection at the frame edge stays labelled.
        top = box.top() - text_height
        if top < rect.top():
            top = box.top()
        badge = QRectF(box.left(), top, text_width, text_height)

        backdrop = QColor(colour)
        backdrop.setAlpha(210)
        painter.fillRect(badge, backdrop)
        painter.setPen(QColor(20, 20, 20))
        painter.drawText(badge, Qt.AlignmentFlag.AlignCenter, text)


def draw_segmentation(
    painter: QPainter,
    rect: QRectF,
    analysis: FrameAnalysis,
    source_size: tuple[int, int],
    *,
    alpha: int = 110,
    drivable_only: bool = False,
) -> None:
    """Composite the class map over the tile.

    Unevaluated pixels stay fully transparent, so the ego region shows the
    original frame rather than a colour implying a prediction.

    Args:
        painter: Active painter.
        rect: Tile rectangle.
        analysis: Frame analysis holding the segmentation.
        source_size: ``(height, width)`` of the source image.
        alpha: Overlay opacity, 0-255.
        drivable_only: Shade just the drivable classes, which is the clearer
            view when the question is "where could the vehicle go".
    """
    result = analysis.segmentation
    if result is None:
        return

    import numpy as np

    labels = result.labels
    height, width = labels.shape
    rgba = np.zeros((height, width, 4), dtype=np.uint8)

    if drivable_only:
        mask = result.drivable_mask()
        rgba[mask] = (*CLASS_COLOURS[0], alpha)
    else:
        palette = np.zeros((256, 4), dtype=np.uint8)
        for class_id, colour in enumerate(CLASS_COLOURS):
            palette[class_id] = (*colour, alpha)
        palette[NOT_EVALUATED] = (0, 0, 0, 0)
        rgba = palette[labels]

    # QImage does not copy, so the buffer must outlive the draw call; the
    # explicit copy() below detaches it before `rgba` goes out of scope.
    contiguous = np.ascontiguousarray(rgba)
    image = QImage(
        contiguous.data, width, height, width * 4, QImage.Format.Format_RGBA8888
    ).copy()
    painter.drawPixmap(rect, QPixmap.fromImage(image), QRectF(image.rect()))


def draw_lanes(
    painter: QPainter,
    rect: QRectF,
    analysis: FrameAnalysis,
    source_size: tuple[int, int],
) -> None:
    """Draw detected marking segments, coloured by side."""
    result = analysis.lanes
    if result is None or not result.segments:
        return
    to_widget = _mapper(rect, source_size)
    scale = _label_scale(rect)

    colours = {"left": "#e8c33c", "right": "#4ec9c9", "unknown": "#9d9d9d"}
    for segment in result.segments:
        painter.setPen(QPen(QColor(colours[segment.side]), max(1.5, 2.6 * scale)))
        painter.drawLine(
            to_widget(segment.x1, segment.y1), to_widget(segment.x2, segment.y2)
        )


def draw_depth(
    painter: QPainter,
    rect: QRectF,
    analysis: FrameAnalysis,
    source_size: tuple[int, int],
    *,
    alpha: int = 150,
) -> None:
    """Composite the relative depth map over the tile."""
    result = analysis.depth
    if result is None:
        return

    import numpy as np

    colours = result.colourise()
    height, width = colours.shape[:2]
    rgba = np.dstack([colours, np.full((height, width, 1), alpha, dtype=np.uint8)])
    contiguous = np.ascontiguousarray(rgba)
    image = QImage(
        contiguous.data, width, height, width * 4, QImage.Format.Format_RGBA8888
    ).copy()
    painter.drawPixmap(rect, QPixmap.fromImage(image), QRectF(image.rect()))
