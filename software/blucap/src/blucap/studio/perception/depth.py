"""Monocular relative depth over extracted frames.

The model is MiDaS v2.1 small, downloaded as ONNX and built into a TensorRT
engine on first use. It was chosen over the larger transformer alternatives for
one practical reason: it is a plain convolutional network, so TensorRT builds it
in a reasonable time on this Orin and runs it fast enough to sweep a dataset.

**What this output is, precisely.** MiDaS predicts *inverse relative* depth, up
to an unknown scale and shift. Larger values are nearer. It cannot tell you that
something is twelve metres away -- only that it is nearer than something else in
the same frame. Nothing here converts it to metres, and it must not be used as
if it had.

That limitation compounds with this rig's: there is no camera calibration, so
even a metrically-scaled depth map could not be projected to the ground plane.
The output is therefore a per-pixel ordering, useful for seeing structure and
for feeding the edge-case miner a "how close is the nearest thing ahead" signal
that is comparable *within* a camera over time, and for nothing else.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Final

import numpy as np

from blucap.studio.perception.engine import EngineError, TensorRTEngine

__all__ = ["DepthResult", "DepthEstimator", "DEFAULT_MODEL_PATHS"]

#: ImageNet statistics, which MiDaS expects.
_MEAN: Final[np.ndarray] = np.asarray((0.485, 0.456, 0.406), dtype=np.float32)
_STD: Final[np.ndarray] = np.asarray((0.229, 0.224, 0.225), dtype=np.float32)

DEFAULT_MODEL_PATHS: Final[tuple[Path, ...]] = (
    Path.home() / "blucap-studio-models" / "midas_small.onnx",
)


@dataclass(frozen=True, slots=True)
class DepthResult:
    """A relative inverse-depth map at the source resolution.

    Attributes:
        inverse_depth: ``(H, W)`` float32. Larger is nearer. Arbitrary units.
        normalised: ``(H, W)`` float32 scaled to ``[0, 1]`` within this frame.
            Per-frame normalisation makes the map legible but means values are
            **not comparable between frames**; use :attr:`raw_range` when a
            comparison is needed.
        raw_range: ``(min, max)`` of :attr:`inverse_depth` before normalising.
        native_shape: Resolution the model predicted at, before upsampling.
    """

    inverse_depth: np.ndarray
    normalised: np.ndarray
    raw_range: tuple[float, float]
    native_shape: tuple[int, int]

    def colourise(self) -> np.ndarray:
        """Render as an RGB image, near warm and far cool.

        Uses an explicit ramp rather than a library colourmap so the rendering
        does not depend on which OpenCV build is installed.
        """
        value = np.clip(self.normalised, 0.0, 1.0)
        # Turbo-like ramp: deep blue (far) -> cyan -> green -> yellow -> red (near).
        stops = np.asarray(
            [
                (48, 18, 100),
                (32, 120, 190),
                (60, 190, 150),
                (200, 220, 60),
                (240, 120, 40),
                (170, 20, 20),
            ],
            dtype=np.float32,
        )
        positions = np.linspace(0.0, 1.0, len(stops))
        flat = value.reshape(-1)
        red = np.interp(flat, positions, stops[:, 0])
        green = np.interp(flat, positions, stops[:, 1])
        blue = np.interp(flat, positions, stops[:, 2])
        rgb = np.stack([red, green, blue], axis=1).reshape(*value.shape, 3)
        return rgb.astype(np.uint8)

    def nearest_fraction(self, quantile: float = 0.98) -> float:
        """A robust "how near is the nearest thing" scalar.

        Args:
            quantile: Upper quantile to report, avoiding single-pixel outliers.

        Returns:
            The quantile of the raw inverse depth. Comparable across frames from
            the same camera; not comparable across cameras, whose optics differ.
        """
        return float(np.quantile(self.inverse_depth, quantile))


class DepthEstimator:
    """A loaded depth engine.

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
                "no depth model found; expected "
                + ", ".join(str(p) for p in DEFAULT_MODEL_PATHS)
            )

        self.model_path = Path(model_path)
        self._engine = TensorRTEngine(self.model_path)
        shape = self._engine.input_shape
        if len(shape) != 4:
            raise EngineError(f"expected a 4D depth input, got {shape}")
        self._in_h, self._in_w = int(shape[2]), int(shape[3])

    @property
    def input_size(self) -> tuple[int, int]:
        """``(height, width)`` the engine expects."""
        return self._in_h, self._in_w

    def describe(self) -> str:
        """One-line summary for the UI."""
        return f"{self.model_path.stem} · {self._in_w}×{self._in_h} · relative"

    @staticmethod
    def quality_note() -> str:
        """The caveat that must accompany any display of this output."""
        return (
            "Relative inverse depth, unknown scale and shift — larger is nearer. "
            "Not metric, and with no camera calibration it cannot be made metric."
        )

    def estimate(self, image: np.ndarray) -> DepthResult:
        """Estimate relative depth for a BGR image.

        Args:
            image: ``(H, W, 3)`` uint8 BGR frame.

        Returns:
            The depth map upsampled to the source resolution.
        """
        import cv2

        height, width = image.shape[:2]
        # MiDaS is trained on square-ish resized input and is tolerant of a
        # stretch, so the frame is resized rather than letterboxed: padding
        # would put a large constant region into a network that has no notion
        # of "no data" and would happily assign it a depth.
        resized = cv2.resize(image, (self._in_w, self._in_h), interpolation=cv2.INTER_AREA)
        rgb = resized[:, :, ::-1].astype(np.float32) / 255.0
        rgb = (rgb - _MEAN) / _STD
        blob = np.ascontiguousarray(rgb.transpose(2, 0, 1))[None]

        raw = np.asarray(self._engine.infer(blob)[0], dtype=np.float32)
        prediction = np.squeeze(raw)
        if prediction.ndim != 2:
            raise EngineError(f"unexpected depth output shape {raw.shape}")
        native = prediction.shape

        inverse = cv2.resize(prediction, (width, height), interpolation=cv2.INTER_CUBIC)
        low = float(inverse.min())
        high = float(inverse.max())
        span = high - low
        # A flat prediction has no ordering to show; a constant 0.5 is the
        # honest rendering rather than amplifying floating-point noise.
        normalised = (inverse - low) / span if span > 1e-9 else np.full_like(inverse, 0.5)

        return DepthResult(
            inverse_depth=inverse,
            normalised=normalised.astype(np.float32),
            raw_range=(low, high),
            native_shape=(int(native[0]), int(native[1])),
        )

    def close(self) -> None:
        """Release the engine."""
        self._engine.close()

    def __enter__(self) -> DepthEstimator:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()
