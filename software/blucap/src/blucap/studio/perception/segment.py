"""Drivable-area segmentation over extracted frames.

The model is PIDNet-S, collapsed to eight classes, exported to ONNX and built
into a TensorRT engine on first use. Its three road classes -- ``drivable``,
``alt_drivable`` and ``nondrivable`` -- are the ones this view exists for.

**Two honest caveats travel with every mask this produces:**

1. The checkpoint is a partially-trained smoke run, roughly 0.42 mIoU overall
   and 0.73 IoU on ``drivable``. Its output is indicative, not authoritative.
2. It was trained on IDD at 1024x512 -- forward-facing, rectilinear. This rig's
   wide cameras are 128.7-degree fisheye at 1920x1536. That is a real domain
   gap, and the mask degrades most towards the frame edges where the fisheye
   distortion is strongest.

Neither is a reason to hide the output; both are reasons to label it. There is
also no camera calibration on this rig, so the mask stays in image space and no
ground-plane or bird's-eye projection is offered.

Preprocessing matches the training pipeline exactly -- ImageNet normalisation
and a letterbox that pads bottom and right rather than centring. Centring the
image would shift every pixel relative to the geometry the model learned.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Final

import numpy as np

from blucap.studio.perception.engine import EngineError, TensorRTEngine

__all__ = [
    "SegmentationResult",
    "Segmenter",
    "CLASS_NAMES",
    "CLASS_COLOURS",
    "DRIVABLE_IDS",
    "DEFAULT_MODEL_PATHS",
]

#: The eight collapsed classes, in train-id order.
CLASS_NAMES: Final[tuple[str, ...]] = (
    "drivable",
    "alt_drivable",
    "nondrivable",
    "vru",
    "twowheeler",
    "vehicle",
    "structure",
    "background",
)

#: RGB display colours, following the Cityscapes convention so the output is
#: recognisable to anyone who has looked at a segmentation map before.
CLASS_COLOURS: Final[tuple[tuple[int, int, int], ...]] = (
    (128, 64, 128),   # drivable      road purple
    (81, 0, 81),      # alt_drivable  darker road
    (244, 35, 232),   # nondrivable   sidewalk magenta
    (220, 20, 60),    # vru           crimson
    (0, 0, 230),      # twowheeler    blue
    (0, 0, 142),      # vehicle       dark blue
    (153, 153, 153),  # structure     grey
    (107, 142, 35),   # background    olive
)

#: Class ids that count as surface the vehicle could occupy.
DRIVABLE_IDS: Final[tuple[int, ...]] = (0, 1)

#: Label written where the model was never asked to predict, i.e. the ego region
#: below :data:`DEFAULT_ROI_BOTTOM`. Distinct from every real class so an
#: unevaluated pixel can never be mistaken for a confident background call.
NOT_EVALUATED: Final[int] = 255

#: Fraction of frame height fed to the model, measured from the top.
#:
#: Below roughly 0.75 these frames are bonnet and windscreen, and the windscreen
#: carries a bright mirror image of the whole scene. Handing that to the model
#: costs real accuracy: on a representative frame, including it drops the
#: drivable fraction from 19.6% to 8.2%, because the reflected street is
#: confidently segmented as vehicles and structure sitting where the road should
#: be. Cropping is not cosmetic -- it removes an input the model cannot help but
#: get wrong.
DEFAULT_ROI_BOTTOM: Final[float] = 0.75

#: ImageNet statistics, matching the training preprocessing.
_MEAN: Final[np.ndarray] = np.asarray((0.485, 0.456, 0.406), dtype=np.float32)
_STD: Final[np.ndarray] = np.asarray((0.229, 0.224, 0.225), dtype=np.float32)

DEFAULT_MODEL_PATHS: Final[tuple[Path, ...]] = (
    Path("/mnt/nvme/idd/export/seg_20260720-105202_seg_smoke.onnx"),
)


@dataclass(frozen=True, slots=True)
class SegmentationResult:
    """A label map at the source image's resolution.

    Attributes:
        labels: ``(H, W)`` uint8 of class ids, at source resolution.
        drivable_fraction: Share of pixels classified drivable or alt_drivable.
        class_fractions: Share of pixels per class id.
        native_shape: The label resolution the model actually produced, before
            upsampling. Reported because the model predicts at one eighth
            resolution, and a mask shown at full size is smoother than the
            evidence behind it.
        roi_bottom: Fraction of frame height that was actually evaluated. Pixels
            below it hold :data:`NOT_EVALUATED`.
    """

    labels: np.ndarray
    drivable_fraction: float
    class_fractions: dict[str, float]
    native_shape: tuple[int, int]
    roi_bottom: float = 1.0

    @property
    def evaluated_mask(self) -> np.ndarray:
        """Pixels the model actually classified."""
        return self.labels != NOT_EVALUATED

    def mask_for(self, class_ids: tuple[int, ...]) -> np.ndarray:
        """Boolean mask selecting the given classes."""
        result = np.zeros(self.labels.shape, dtype=bool)
        for class_id in class_ids:
            result |= self.labels == class_id
        return result

    def drivable_mask(self) -> np.ndarray:
        """Boolean mask of drivable plus alternative-drivable surface."""
        return self.mask_for(DRIVABLE_IDS)

    def colourise(self) -> np.ndarray:
        """Render the label map as an RGB image.

        Unevaluated pixels come back black and are meant to be composited with
        zero weight, so the ego region shows the original image untouched
        rather than a colour implying a prediction.
        """
        palette = np.zeros((256, 3), dtype=np.uint8)
        for class_id, colour in enumerate(CLASS_COLOURS):
            palette[class_id] = colour
        return palette[self.labels]


class Segmenter:
    """A loaded segmentation engine.

    Args:
        model_path: ONNX to build from. Defaults to the first of
            :data:`DEFAULT_MODEL_PATHS` that exists.

    Raises:
        EngineError: If no model is available or the engine cannot be built.
    """

    def __init__(self, model_path: Path | None = None) -> None:
        if model_path is None:
            model_path = next((p for p in DEFAULT_MODEL_PATHS if p.is_file()), None)
        if model_path is None:
            raise EngineError(
                "no segmentation model found; looked for "
                + ", ".join(str(p) for p in DEFAULT_MODEL_PATHS)
            )

        self.model_path = Path(model_path)
        self._engine = TensorRTEngine(self.model_path)

        shape = self._engine.input_shape
        if len(shape) != 4:
            raise EngineError(f"expected a 4D segmentation input, got {shape}")
        self._in_h, self._in_w = int(shape[2]), int(shape[3])

        output = self._engine.output_shapes[0]
        self._num_classes = int(output[1])

    @property
    def input_size(self) -> tuple[int, int]:
        """``(height, width)`` the engine expects."""
        return self._in_h, self._in_w

    @property
    def num_classes(self) -> int:
        """Number of classes the engine emits."""
        return self._num_classes

    def describe(self) -> str:
        """One-line summary for the UI."""
        return (
            f"{self.model_path.stem[:22]} · {self._in_w}×{self._in_h} · "
            f"{self._num_classes} classes"
        )

    @staticmethod
    def quality_note() -> str:
        """The caveat that must accompany any display of this output."""
        return (
            "Partially-trained checkpoint (≈0.42 mIoU) trained on IDD 1024×512 "
            "rectilinear; these cameras are 128.7° fisheye. Indicative only, "
            "image-space, worst at frame edges."
        )

    def segment(
        self, image: np.ndarray, *, roi_bottom: float | None = None
    ) -> SegmentationResult:
        """Segment a BGR image.

        Args:
            image: ``(H, W, 3)`` uint8 BGR frame.
            roi_bottom: Fraction of frame height to evaluate, from the top.
                Defaults to :data:`DEFAULT_ROI_BOTTOM`, which excludes the
                bonnet and the reflective windscreen. Pass ``1.0`` to evaluate
                the whole frame.

        Returns:
            The label map at source resolution, with :data:`NOT_EVALUATED`
            below the ROI. Class fractions are computed over the evaluated
            region only -- dividing by the whole frame would make every class
            look rarer purely because the bonnet was excluded.
        """
        import cv2

        full_height, width = image.shape[:2]
        fraction = DEFAULT_ROI_BOTTOM if roi_bottom is None else float(roi_bottom)
        fraction = max(0.1, min(1.0, fraction))
        roi_rows = max(1, int(round(full_height * fraction)))
        image = image[:roi_rows]

        height = image.shape[0]
        scale = min(self._in_w / width, self._in_h / height)
        new_w = max(1, int(round(width * scale)))
        new_h = max(1, int(round(height * scale)))
        interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
        resized = cv2.resize(image, (new_w, new_h), interpolation=interp)

        # Pad bottom and right only, matching the training letterbox. Padding
        # is the ImageNet mean so the filler is neutral to the normalisation.
        fill = tuple(int(round(255 * channel)) for channel in reversed(_MEAN.tolist()))
        canvas = cv2.copyMakeBorder(
            resized, 0, self._in_h - new_h, 0, self._in_w - new_w,
            cv2.BORDER_CONSTANT, value=fill,
        )

        rgb = canvas[:, :, ::-1].astype(np.float32) / 255.0
        rgb = (rgb - _MEAN) / _STD
        blob = np.ascontiguousarray(rgb.transpose(2, 0, 1))[None]

        logits = np.asarray(self._engine.infer(blob)[0][0], dtype=np.float32)
        native = logits.shape[1], logits.shape[2]
        labels_small = logits.argmax(axis=0).astype(np.uint8)

        # Back to input geometry, then crop the padding, then to source size.
        labels_input = cv2.resize(
            labels_small, (self._in_w, self._in_h), interpolation=cv2.INTER_NEAREST
        )
        labels_cropped = labels_input[:new_h, :new_w]
        labels_roi = cv2.resize(labels_cropped, (width, height), interpolation=cv2.INTER_NEAREST)

        if roi_rows < full_height:
            labels = np.full((full_height, width), NOT_EVALUATED, dtype=np.uint8)
            labels[:roi_rows] = labels_roi
        else:
            labels = labels_roi

        evaluated = max(1, int(labels_roi.size))
        fractions = {
            CLASS_NAMES[class_id] if class_id < len(CLASS_NAMES) else f"class_{class_id}":
            float((labels_roi == class_id).sum()) / evaluated
            for class_id in range(self._num_classes)
        }
        drivable = sum(
            fractions.get(CLASS_NAMES[class_id], 0.0)
            for class_id in DRIVABLE_IDS
            if class_id < len(CLASS_NAMES)
        )

        return SegmentationResult(
            labels=labels,
            drivable_fraction=drivable,
            class_fractions=fractions,
            native_shape=native,
            roi_bottom=fraction,
        )

    def close(self) -> None:
        """Release the engine."""
        self._engine.close()

    def __enter__(self) -> Segmenter:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()
