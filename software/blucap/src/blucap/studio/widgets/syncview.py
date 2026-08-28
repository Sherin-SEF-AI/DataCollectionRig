"""The sync inspector: what the six free-running cameras are actually doing.

This is the panel that settles an open question about the rig. Two project
documents disagree: the July hand-off calls the ~28 ms inter-camera spread a
*fixed* per-camera delivery offset, while the August verification calls it a
stable ~24 ms stagger. Measured across 2411 sync samples of the reference
session, per-camera offsets average about zero with a 4.4-13.5 ms standard
deviation and wander over +/-22 ms -- consistent with neither description.

So this widget asserts nothing. It plots each camera's measured offset against
time and lets the shape answer: flat lines would mean a calibratable bias,
drifting lines mean nearest-neighbour matching is the best available and its
residual is irreducible.

The histogram beside it shows the six-way spread distribution against one frame
period, which is the practical ceiling: past that, at least one camera is nearer
to the neighbouring reference frame than to this one.
"""

from __future__ import annotations

import statistics
from typing import Sequence

from PyQt6.QtCore import QPointF, QRectF, Qt
from PyQt6.QtGui import QColor, QFont, QPainter, QPen
from PyQt6.QtWidgets import (
    QCheckBox,
    QHBoxLayout,
    QLabel,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from blucap.studio.data.dataset import Dataset
from blucap.studio.theme import DEFAULT_PALETTE, camera_colour, palette
from blucap.studio.widgets.graph import Graph, Series

__all__ = ["SpreadHistogram", "SyncInspector"]

#: One frame period at 30 fps, in microseconds. The reference line everywhere
#: in this module.
FRAME_PERIOD_US = 33333.0


class SpreadHistogram(QWidget):
    """Distribution of six-way spread, with percentile markers."""

    _PAD_LEFT = 34
    _PAD_BOTTOM = 16
    _PAD_TOP = 14

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._values: list[float] = []
        self._bins: list[int] = []
        self._bin_width = 1.0
        self._palette_name = DEFAULT_PALETTE
        self.setMinimumHeight(96)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

    def set_values(self, values: Sequence[float], bins: int = 36) -> None:
        """Bin a set of spread measurements, in microseconds."""
        self._values = sorted(values)
        self._bins = []
        if not self._values:
            self.update()
            return
        high = max(max(self._values), FRAME_PERIOD_US * 1.05)
        self._bin_width = high / bins
        counts = [0] * bins
        for value in self._values:
            index = min(bins - 1, int(value / self._bin_width))
            counts[index] += 1
        self._bins = counts
        self.update()

    def set_palette_name(self, name: str) -> None:
        """Switch theme."""
        self._palette_name = name
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802
        pal = palette(self._palette_name)
        p = QPainter(self)
        try:
            p.setRenderHint(QPainter.RenderHint.Antialiasing, False)
            p.fillRect(self.rect(), QColor(pal["BG_INPUT"]))
            font = QFont(); font.setPixelSize(9); p.setFont(font)

            rect = QRectF(
                self._PAD_LEFT,
                self._PAD_TOP,
                max(1.0, self.width() - self._PAD_LEFT - 8),
                max(1.0, self.height() - self._PAD_TOP - self._PAD_BOTTOM),
            )
            p.setPen(QColor(pal["TEXT_DIM"]))
            p.drawText(QRectF(2, 0, self.width(), self._PAD_TOP),
                       Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                       "six-camera spread distribution  [µs]")

            if not self._bins:
                p.setPen(QColor(pal["TEXT_MUTE"]))
                p.drawText(rect, Qt.AlignmentFlag.AlignCenter, "no groups")
                return

            peak = max(self._bins) or 1
            span = self._bin_width * len(self._bins)
            width = rect.width() / len(self._bins)

            for index, count in enumerate(self._bins):
                if not count:
                    continue
                height = count / peak * rect.height()
                left = rect.left() + index * width
                centre = (index + 0.5) * self._bin_width
                # Bars past one frame period are the ones that matter: colour
                # them so the tail is visible without reading the axis.
                colour = QColor(pal["ERR"] if centre > FRAME_PERIOD_US else pal["ACCENT"])
                p.fillRect(QRectF(left, rect.bottom() - height, max(1.0, width - 1), height), colour)

            frame_x = rect.left() + FRAME_PERIOD_US / span * rect.width()
            if rect.left() <= frame_x <= rect.right():
                pen = QPen(QColor(pal["WARN"]), 1)
                pen.setStyle(Qt.PenStyle.DashLine)
                p.setPen(pen)
                p.drawLine(QPointF(frame_x, rect.top()), QPointF(frame_x, rect.bottom()))
                p.setPen(QColor(pal["WARN"]))
                p.drawText(QRectF(frame_x + 3, rect.top(), 78, 11),
                           Qt.AlignmentFlag.AlignLeft, "1 frame")

            count = len(self._values)
            median = statistics.median(self._values)
            p95 = self._values[min(count - 1, int(0.95 * count))]
            over = sum(1 for value in self._values if value > FRAME_PERIOD_US)
            p.setPen(QColor(pal["TEXT_DIM"]))
            p.drawText(
                QRectF(rect.left(), rect.bottom() + 1, rect.width(), self._PAD_BOTTOM),
                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                f"n={count}  median {median:.0f}  p95 {p95:.0f}  "
                f"max {self._values[-1]:.0f}  over 1 frame: {over}",
            )
        finally:
            p.end()


def unwrap_offset(offset_us: float, period_us: float = FRAME_PERIOD_US) -> float:
    """Fold a nearest-neighbour offset into ``±half`` a frame period.

    Nearest-neighbour matching aliases. When a camera's phase sits near the
    half-frame boundary, the nearest frame flips between the one before and the
    one after the reference instant, and the reported offset jumps by a whole
    frame period. Plotted raw, that reads as violent jitter; what it actually
    shows is a stable phase sitting near the boundary.

    Folding by whole periods recovers the underlying phase. Both views are
    worth having: the raw offset *is* the error you incur if you use the matched
    frame, while the unwrapped offset is the physical relationship between the
    two cameras.

    Args:
        offset_us: Signed offset in microseconds.
        period_us: Frame period in microseconds.

    Returns:
        The offset shifted by whole periods into ``[-period/2, +period/2]``.
    """
    folded = (offset_us + period_us / 2) % period_us - period_us / 2
    return folded


class SyncInspector(QWidget):
    """Per-camera offset over time, plus the spread distribution."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._dataset: Dataset | None = None
        self._unwrap = False

        layout = QVBoxLayout(self)
        layout.setContentsMargins(3, 3, 3, 3)
        layout.setSpacing(3)

        controls = QWidget()
        controls.setMinimumHeight(24)
        controls_layout = QHBoxLayout(controls)
        controls_layout.setContentsMargins(3, 2, 3, 2)
        controls_layout.setSpacing(6)
        self._unwrap_box = QCheckBox("Unwrap to ±½ frame")
        self._unwrap_box.setToolTip(
            "Nearest-neighbour matching jumps a whole frame period when a "
            "camera's phase crosses the half-frame boundary. Unwrapping folds "
            "those jumps out to show the underlying phase relationship."
        )
        self._unwrap_box.toggled.connect(self._on_unwrap_toggled)
        controls_layout.addWidget(self._unwrap_box)
        self._summary = QLabel("")
        self._summary.setProperty("mono", "true")
        self._summary.setProperty("dim", "true")
        controls_layout.addStretch(1)
        controls_layout.addWidget(self._summary)
        layout.addWidget(controls)

        self.offsets = Graph("per-camera offset from reference", "µs")
        self.offsets.setMinimumHeight(130)
        layout.addWidget(self.offsets, 3)

        self.histogram = SpreadHistogram()
        layout.addWidget(self.histogram, 2)

        self.spread = Graph("six-camera spread", "µs")
        self.spread.setMinimumHeight(90)
        layout.addWidget(self.spread, 2)

    def _on_unwrap_toggled(self, enabled: bool) -> None:
        """Redraw the offset plot in the chosen representation."""
        self._unwrap = enabled
        self._rebuild_offsets()

    def _rebuild_offsets(self) -> None:
        """Rebuild the per-camera offset traces and the summary line."""
        dataset = self._dataset
        if dataset is None or not dataset.groups:
            self.offsets.set_series([])
            self._summary.setText("")
            return

        series = []
        medians: list[str] = []
        for camera_id in dataset.cameras:
            values = [group.offsets_us.get(camera_id) for group in dataset.groups]
            if self._unwrap:
                values = [None if v is None else unwrap_offset(v) for v in values]
            points = [
                (group.session_t_s, value) for group, value in zip(dataset.groups, values)
            ]
            series.append(Series(camera_id, camera_colour(camera_id), points, width=1.2))
            present = [v for v in values if v is not None]
            if present and camera_id != dataset.reference_camera:
                # Abbreviate to the first letters of each name part, so six
                # cameras fit on one line: front_narrow -> fn, rear_wide -> rw.
                short = "".join(part[0] for part in camera_id.split("_"))[:2]
                medians.append(f"{short}{statistics.median(present):+.0f}")

        self.offsets.set_series(series)
        self.offsets.set_time_range(0.0, dataset.duration_s)
        if self._unwrap:
            self.offsets.set_y_range(-FRAME_PERIOD_US / 2 * 1.1, FRAME_PERIOD_US / 2 * 1.1)
        else:
            self.offsets.set_y_range(None, None)
        self._summary.setText("median µs  " + " ".join(medians))

    def set_dataset(self, dataset: Dataset | None) -> None:
        """Bind a dataset and rebuild every plot."""
        self._dataset = dataset
        if dataset is None or not dataset.groups:
            self.offsets.set_series([])
            self.spread.set_series([])
            self.histogram.set_values([])
            self._summary.setText("")
            return

        self._rebuild_offsets()

        spreads = [group.spread_us for group in dataset.groups]
        self.spread.set_series(
            [
                Series(
                    "spread",
                    palette(DEFAULT_PALETTE)["ACCENT"],
                    [(g.session_t_s, g.spread_us) for g in dataset.groups],
                    fill=True,
                )
            ]
        )
        self.spread.set_time_range(0.0, dataset.duration_s)
        self.histogram.set_values(spreads)

    def set_playhead(self, t_seconds: float) -> None:
        """Move the playhead on both time plots."""
        self.offsets.set_playhead(t_seconds)
        self.spread.set_playhead(t_seconds)

    def set_palette_name(self, name: str) -> None:
        """Switch theme."""
        self.offsets.set_palette_name(name)
        self.spread.set_palette_name(name)
        self.histogram.set_palette_name(name)
