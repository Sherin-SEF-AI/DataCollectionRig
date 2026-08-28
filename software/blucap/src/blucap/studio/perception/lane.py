"""Lane-marking detection, classical rather than learned.

**This is not a neural network, and it is labelled as such throughout the UI.**
No pretrained lane model was obtainable as a downloadable ONNX at a stable URL
when this was written, and the alternative -- shipping a learned lane detector
trained on rectilinear highway footage and running it on 128.7-degree fisheye
city video -- would produce confident, wrong lanes. A classical detector that
finds the markings actually present in the pixels is the more honest tool here,
and on these roads it is arguably the better one: Bengaluru lane markings are
intermittent, and a model trained on CULane expects continuous ones.

The method:

1. Restrict the search to road surface. When a drivable mask is supplied, that
   is the region; otherwise a trapezoid covering the lower-middle of the frame.
2. Top-hat morphology to isolate thin bright structures on a darker ground,
   which is what a painted marking is. This rejects large bright regions --
   sky, buildings, vehicle roofs -- that a plain threshold would keep.
3. Adaptive threshold, then a probabilistic Hough transform for segments.
4. Reject near-horizontal segments, which are kerbs, shadows and expansion
   joints rather than lane markings.

Segments are returned, not fitted lane polynomials. On a fisheye lens a real
lane is a curve, and fitting a straight lane to it would be a claim the optics
do not support.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final, Sequence

import numpy as np

__all__ = ["LaneSegment", "LaneResult", "LaneDetector"]

#: Segments flatter than this are discarded, in degrees from horizontal.
_MIN_ANGLE_DEG: Final[float] = 18.0


@dataclass(frozen=True, slots=True)
class LaneSegment:
    """One detected marking segment, in source-image pixels.

    Attributes:
        x1, y1, x2, y2: Endpoints.
        side: ``left``, ``right`` or ``unknown``, from the segment's slope and
            position relative to the frame centre.
    """

    x1: float
    y1: float
    x2: float
    y2: float
    side: str

    @property
    def length(self) -> float:
        """Segment length in pixels."""
        return float(np.hypot(self.x2 - self.x1, self.y2 - self.y1))

    @property
    def angle_deg(self) -> float:
        """Angle from horizontal, in degrees, always positive."""
        return abs(float(np.degrees(np.arctan2(self.y2 - self.y1, self.x2 - self.x1))))


@dataclass(frozen=True, slots=True)
class LaneResult:
    """Detected markings for one frame.

    Attributes:
        segments: Every accepted segment.
        roi_used: Whether a drivable mask constrained the search, as opposed to
            the fallback trapezoid.
    """

    segments: tuple[LaneSegment, ...]
    roi_used: bool

    @property
    def count(self) -> int:
        """How many segments were found."""
        return len(self.segments)

    @property
    def total_length(self) -> float:
        """Summed segment length, a rough measure of marking continuity.

        The edge-case miner uses the drop in this value: a stretch of road where
        markings vanish is exactly the kind of scene worth flagging.
        """
        return float(sum(segment.length for segment in self.segments))

    def by_side(self, side: str) -> tuple[LaneSegment, ...]:
        """Segments assigned to one side."""
        return tuple(segment for segment in self.segments if segment.side == side)


class LaneDetector:
    """Classical lane-marking detector.

    Args:
        canny_low: Lower hysteresis threshold, retained for the edge pass.
        hough_threshold: Minimum Hough accumulator votes.
        min_length_frac: Minimum segment length as a fraction of frame height.
        max_gap_frac: Maximum gap to bridge, as a fraction of frame height.
    """

    def __init__(
        self,
        *,
        hough_threshold: int = 42,
        min_length_frac: float = 0.035,
        max_gap_frac: float = 0.030,
    ) -> None:
        self.hough_threshold = hough_threshold
        self.min_length_frac = min_length_frac
        self.max_gap_frac = max_gap_frac

    @staticmethod
    def describe() -> str:
        """One-line summary for the UI."""
        return "classical · top-hat + Hough · no model"

    @staticmethod
    def quality_note() -> str:
        """The caveat that must accompany any display of this output."""
        return (
            "Classical detector, not a learned model — no pretrained lane ONNX "
            "was obtainable. Finds painted markings present in the pixels; it "
            "does not infer lanes where markings are absent."
        )

    def _fallback_roi(self, shape: tuple[int, int]) -> np.ndarray:
        """A trapezoid over the lower-middle of the frame.

        Used when no segmentation mask is available. Deliberately conservative:
        it excludes the bonnet band and the outer thirds near the horizon, where
        fisheye distortion is worst.
        """
        import cv2

        height, width = shape
        mask = np.zeros((height, width), dtype=np.uint8)
        polygon = np.array(
            [[
                (int(0.04 * width), int(0.76 * height)),
                (int(0.36 * width), int(0.40 * height)),
                (int(0.64 * width), int(0.40 * height)),
                (int(0.96 * width), int(0.76 * height)),
            ]],
            dtype=np.int32,
        )
        cv2.fillPoly(mask, polygon, 255)
        return mask

    def detect(
        self,
        image: np.ndarray,
        drivable_mask: np.ndarray | None = None,
    ) -> LaneResult:
        """Detect lane markings in a BGR image.

        Args:
            image: ``(H, W, 3)`` uint8 BGR frame.
            drivable_mask: Optional boolean mask of road surface, from
                :class:`~blucap.studio.perception.segment.Segmenter`. Supplying
                it sharply reduces false positives from buildings and foliage.

        Returns:
            The detected segments.
        """
        import cv2

        height, width = image.shape[:2]
        grey = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        if drivable_mask is not None and drivable_mask.any():
            roi = (drivable_mask.astype(np.uint8)) * 255
            # Grow slightly: markings sit at the boundary of the drivable
            # region, so a tight mask clips the very pixels being looked for.
            roi = cv2.dilate(roi, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25)))
            roi_used = True
        else:
            roi = self._fallback_roi((height, width))
            roi_used = False

        # Top-hat isolates thin bright structures. The kernel is scaled to the
        # frame so the same detector works on a 1920-wide frame and a thumbnail.
        thickness = max(5, int(round(width * 0.010)) | 1)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (thickness, thickness))
        tophat = cv2.morphologyEx(grey, cv2.MORPH_TOPHAT, kernel)
        tophat = cv2.bitwise_and(tophat, tophat, mask=roi)

        blurred = cv2.GaussianBlur(tophat, (5, 5), 0)
        # Otsu on the top-hat response adapts to lighting: an underpass and open
        # sun in the same session need different absolute thresholds.
        _, binary = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
        edges = cv2.Canny(binary, 50, 150)

        lines = cv2.HoughLinesP(
            edges,
            rho=1,
            theta=np.pi / 180.0,
            threshold=self.hough_threshold,
            minLineLength=int(height * self.min_length_frac),
            maxLineGap=int(height * self.max_gap_frac),
        )
        if lines is None:
            return LaneResult(segments=(), roi_used=roi_used)

        centre_x = width / 2.0
        segments: list[LaneSegment] = []
        for line in lines[:, 0, :]:
            x1, y1, x2, y2 = (float(v) for v in line)
            angle = abs(np.degrees(np.arctan2(y2 - y1, x2 - x1)))
            # Fold to 0-90: direction along the segment is arbitrary.
            angle = min(angle, 180.0 - angle)
            if angle < _MIN_ANGLE_DEG:
                continue

            slope = (y2 - y1) / (x2 - x1) if abs(x2 - x1) > 1e-6 else float("inf")
            midpoint = (x1 + x2) / 2.0
            if midpoint < centre_x and (slope < 0 or slope == float("inf")):
                side = "left"
            elif midpoint >= centre_x and (slope > 0 or slope == float("inf")):
                side = "right"
            else:
                side = "unknown"

            segments.append(LaneSegment(x1, y1, x2, y2, side))

        segments.sort(key=lambda segment: segment.length, reverse=True)
        return LaneResult(segments=tuple(segments), roi_used=roi_used)
