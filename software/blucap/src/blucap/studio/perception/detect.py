"""Object detection over extracted frames.

The model is a YOLO-family single-stage detector exported to ONNX and built into
a TensorRT engine on first use. The one on this machine was distilled on
Bengaluru dashcam footage, which makes it a far closer domain match to this
recording than a COCO checkpoint -- it carries an ``autorickshaw`` class, and
the streets in this session are full of them.

**Class count is read from the engine, not from a sidecar file.** The
``export.json`` next to the ONNX claims nine classes, but the engine's output
tensor has twelve channels, i.e. four box parameters plus *eight* classes -- the
ONNX predates that export. Trusting the JSON would shift every class label by
one from ``traffic_light`` onwards. The tensor is the ground truth.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Final, Sequence

import numpy as np

from blucap.studio.perception.engine import EngineError, TensorRTEngine

__all__ = [
    "Detection",
    "Detector",
    "CLASS_NAMES_8",
    "CLASS_NAMES_9",
    "DEFAULT_MODEL_PATHS",
    "class_names_for",
]

#: The eight-class road set this detector was distilled onto.
CLASS_NAMES_8: Final[tuple[str, ...]] = (
    "person", "bicycle", "car", "motorcycle", "bus", "truck", "traffic_light", "stop_sign",
)

#: The nine-class set, which adds the class that matters most on these roads.
CLASS_NAMES_9: Final[tuple[str, ...]] = CLASS_NAMES_8 + ("autorickshaw",)

#: Per-class colours, chosen so vulnerable road users read warm and vehicles cool.
CLASS_COLOURS: Final[dict[str, str]] = {
    "person": "#f4564a",
    "bicycle": "#e8913c",
    "motorcycle": "#e8c33c",
    "autorickshaw": "#d9a23c",
    "car": "#4ec9c9",
    "bus": "#6f8ad1",
    "truck": "#a97bd0",
    "traffic_light": "#5cb85c",
    "stop_sign": "#c4453c",
}

#: Candidate models, best domain match first.
DEFAULT_MODEL_PATHS: Final[tuple[Path, ...]] = (
    Path("/home/blurabbit/Documents/dashcam-videos/work/export/best.onnx"),
    Path("/home/blurabbit/SentigonV2/SentigonV2/yolo26m.onnx"),
)


def class_names_for(count: int) -> tuple[str, ...]:
    """Names for a model with ``count`` classes.

    Args:
        count: Number of class channels the engine emits.

    Returns:
        The matching name tuple, or generated ``class_N`` names when the count
        matches no known set -- an unlabelled box is honest, a mislabelled one
        is not.
    """
    if count == len(CLASS_NAMES_8):
        return CLASS_NAMES_8
    if count == len(CLASS_NAMES_9):
        return CLASS_NAMES_9
    return tuple(f"class_{index}" for index in range(count))


@dataclass(frozen=True, slots=True)
class Detection:
    """One detected object, in the coordinates of the source image.

    Attributes:
        x1, y1, x2, y2: Box corners in source-image pixels.
        score: Confidence in ``[0, 1]``.
        class_id: Index into the model's class list.
        label: Human-readable class name.
    """

    x1: float
    y1: float
    x2: float
    y2: float
    score: float
    class_id: int
    label: str

    @property
    def width(self) -> float:
        """Box width in pixels."""
        return self.x2 - self.x1

    @property
    def height(self) -> float:
        """Box height in pixels."""
        return self.y2 - self.y1

    @property
    def area(self) -> float:
        """Box area in square pixels."""
        return max(0.0, self.width) * max(0.0, self.height)

    @property
    def colour(self) -> str:
        """Overlay colour for this class."""
        return CLASS_COLOURS.get(self.label, "#e6e6e6")


def _letterbox(image: np.ndarray, size: int) -> tuple[np.ndarray, float, int, int]:
    """Resize preserving aspect, padding to a square.

    Stretching a 1.25:1 frame into a square would distort every box the model
    produces, so the image is scaled by one factor and centred on a grey field.

    Returns:
        ``(padded, scale, pad_x, pad_y)`` for mapping boxes back.
    """
    import cv2

    height, width = image.shape[:2]
    scale = min(size / width, size / height)
    new_w, new_h = int(round(width * scale)), int(round(height * scale))
    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    canvas = np.full((size, size, 3), 114, dtype=np.uint8)
    pad_x, pad_y = (size - new_w) // 2, (size - new_h) // 2
    canvas[pad_y : pad_y + new_h, pad_x : pad_x + new_w] = resized
    return canvas, scale, pad_x, pad_y


def _nms(boxes: np.ndarray, scores: np.ndarray, threshold: float) -> list[int]:
    """Greedy non-maximum suppression.

    Written out rather than calling ``cv2.dnn.NMSBoxes`` so the behaviour is the
    same regardless of which OpenCV build is installed.

    Args:
        boxes: ``(N, 4)`` as ``x1, y1, x2, y2``.
        scores: ``(N,)`` confidences.
        threshold: IoU above which the weaker box is dropped.

    Returns:
        Indices of the boxes to keep, strongest first.
    """
    if len(boxes) == 0:
        return []
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    order = scores.argsort()[::-1]

    keep: list[int] = []
    while order.size > 0:
        current = int(order[0])
        keep.append(current)
        if order.size == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(x1[current], x1[rest])
        yy1 = np.maximum(y1[current], y1[rest])
        xx2 = np.minimum(x2[current], x2[rest])
        yy2 = np.minimum(y2[current], y2[rest])
        overlap = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        union = areas[current] + areas[rest] - overlap
        iou = np.where(union > 0, overlap / union, 0.0)
        order = rest[iou <= threshold]
    return keep


class Detector:
    """A loaded detection engine.

    Args:
        model_path: ONNX to build from. Defaults to the first of
            :data:`DEFAULT_MODEL_PATHS` that exists.
        conf_threshold: Minimum confidence to report.
        iou_threshold: NMS IoU threshold.

    Raises:
        EngineError: If no model is available or the engine cannot be built.
    """

    def __init__(
        self,
        model_path: Path | None = None,
        *,
        conf_threshold: float = 0.30,
        iou_threshold: float = 0.50,
    ) -> None:
        if model_path is None:
            model_path = next((p for p in DEFAULT_MODEL_PATHS if p.is_file()), None)
        if model_path is None:
            raise EngineError(
                "no detection model found; looked for "
                + ", ".join(str(p) for p in DEFAULT_MODEL_PATHS)
            )

        self.model_path = Path(model_path)
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold

        self._engine = TensorRTEngine(self.model_path)
        shape = self._engine.input_shape
        if len(shape) != 4:
            raise EngineError(f"expected a 4D detector input, got {shape}")
        self._size = int(shape[2])

        output = self._engine.output_shapes[0]
        # (1, 4 + nc, anchors) is the YOLOv8/11 export layout.
        self._channels = int(output[1])
        self._num_classes = self._channels - 4
        if self._num_classes < 1:
            raise EngineError(f"output {output} has no class channels")
        self.class_names = class_names_for(self._num_classes)

    @property
    def input_size(self) -> int:
        """Square input edge in pixels."""
        return self._size

    @property
    def num_classes(self) -> int:
        """Number of classes the engine emits."""
        return self._num_classes

    def describe(self) -> str:
        """One-line summary for the UI."""
        return f"{self.model_path.stem} · {self._size}px · {self._num_classes} classes"

    def detect(self, image: np.ndarray) -> list[Detection]:
        """Detect objects in a BGR image.

        Args:
            image: ``(H, W, 3)`` uint8 BGR frame, as ``cv2.imread`` returns.

        Returns:
            Detections in source-image coordinates, strongest first.
        """
        padded, scale, pad_x, pad_y = _letterbox(image, self._size)
        # BGR to RGB, HWC to CHW, 0-255 to 0-1.
        blob = padded[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255.0

        raw = self._engine.infer(blob)[0]
        predictions = np.asarray(raw[0], dtype=np.float32)  # (4 + nc, anchors)
        if predictions.shape[0] != self._channels:
            predictions = predictions.T

        boxes_xywh = predictions[:4].T
        class_scores = predictions[4:].T
        best_class = class_scores.argmax(axis=1)
        best_score = class_scores[np.arange(len(best_class)), best_class]

        mask = best_score >= self.conf_threshold
        if not mask.any():
            return []
        boxes_xywh = boxes_xywh[mask]
        best_class = best_class[mask]
        best_score = best_score[mask]

        # Centre/size to corners, then undo the letterbox.
        cx, cy, w, h = boxes_xywh[:, 0], boxes_xywh[:, 1], boxes_xywh[:, 2], boxes_xywh[:, 3]
        x1 = (cx - w / 2 - pad_x) / scale
        y1 = (cy - h / 2 - pad_y) / scale
        x2 = (cx + w / 2 - pad_x) / scale
        y2 = (cy + h / 2 - pad_y) / scale

        height, width = image.shape[:2]
        x1 = np.clip(x1, 0, width)
        y1 = np.clip(y1, 0, height)
        x2 = np.clip(x2, 0, width)
        y2 = np.clip(y2, 0, height)

        corners = np.stack([x1, y1, x2, y2], axis=1)
        keep = _nms(corners, best_score, self.iou_threshold)

        results: list[Detection] = []
        for index in keep:
            class_id = int(best_class[index])
            results.append(
                Detection(
                    x1=float(corners[index, 0]),
                    y1=float(corners[index, 1]),
                    x2=float(corners[index, 2]),
                    y2=float(corners[index, 3]),
                    score=float(best_score[index]),
                    class_id=class_id,
                    label=self.class_names[class_id]
                    if class_id < len(self.class_names)
                    else f"class_{class_id}",
                )
            )
        return results

    def close(self) -> None:
        """Release the engine."""
        self._engine.close()

    def __enter__(self) -> Detector:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()
