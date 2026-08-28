"""Perception orchestration: lazy model loading, per-frame caching, capabilities.

Models are loaded the first time they are asked for, not at startup. Building a
TensorRT engine from ONNX takes minutes on this Orin, and a user who only wants
to scrub video should never pay that. Once built, engines are cached on disk, so
the cost is paid once per model per machine.

Results are cached per ``(camera, frame, model)``. Scrubbing back and forth over
the same few frames is the normal way this application is used, and re-running a
detector on a frame that has not changed is pure waste.

Every model here is optional and independently degradable. A missing ONNX, a
failed engine build or an absent CUDA runtime disables one toggle and leaves the
rest working -- the application must stay useful on a machine where perception
cannot run at all.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Final, Literal

import numpy as np

from blucap.studio.perception.depth import DepthEstimator, DepthResult
from blucap.studio.perception.detect import Detection, Detector
from blucap.studio.perception.engine import Backend, EngineError, probe_backend
from blucap.studio.perception.lane import LaneDetector, LaneResult
from blucap.studio.perception.segment import SegmentationResult, Segmenter

__all__ = [
    "ModelKind",
    "ModelStatus",
    "FrameAnalysis",
    "PerceptionRunner",
    "MODEL_KINDS",
]

ModelKind = Literal["detect", "drivable", "lane", "depth"]

#: Every model this runner can manage, in display order.
MODEL_KINDS: Final[tuple[ModelKind, ...]] = ("detect", "drivable", "lane", "depth")

#: How many frame analyses to keep. Six cameras across a comfortable scrub range.
_CACHE_SIZE: Final[int] = 96


@dataclass(slots=True)
class ModelStatus:
    """Whether one model is usable, and why not when it is not.

    Attributes:
        kind: Which model.
        state: ``unloaded``, ``ready``, ``loading`` or ``unavailable``.
        detail: Description when ready, or the failure reason when not.
        note: Quality caveat that must be shown alongside its output.
    """

    kind: ModelKind
    state: str = "unloaded"
    detail: str = ""
    note: str = ""

    @property
    def ready(self) -> bool:
        """Whether inference can run."""
        return self.state == "ready"

    @property
    def available(self) -> bool:
        """Whether it could become ready, i.e. has not failed."""
        return self.state in {"unloaded", "loading", "ready"}

    def describe(self) -> str:
        """One-line summary for the UI."""
        if self.state == "ready":
            return self.detail
        if self.state == "unavailable":
            return f"unavailable — {self.detail}"
        return self.state


@dataclass(slots=True)
class FrameAnalysis:
    """Everything computed for one frame.

    Attributes:
        camera_id: Which camera.
        frame_idx: Which frame.
        detections: Objects found, or ``None`` if detection was not run.
        segmentation: Label map, or ``None``.
        lanes: Marking segments, or ``None``.
        depth: Relative depth, or ``None``.
        timings_ms: Wall-clock per model, for the status bar.
    """

    camera_id: str
    frame_idx: int
    detections: list[Detection] | None = None
    segmentation: SegmentationResult | None = None
    lanes: LaneResult | None = None
    depth: DepthResult | None = None
    timings_ms: dict[str, float] = field(default_factory=dict)

    def has(self, kind: ModelKind) -> bool:
        """Whether a given model's output is present."""
        return getattr(self, {"detect": "detections", "drivable": "segmentation",
                              "lane": "lanes", "depth": "depth"}[kind]) is not None

    @property
    def total_ms(self) -> float:
        """Sum of every model's time for this frame."""
        return sum(self.timings_ms.values())


class PerceptionRunner:
    """Owns the models and the result cache.

    Args:
        backend: Pre-probed backend, or ``None`` to probe now.
    """

    def __init__(self, backend: Backend | None = None) -> None:
        self.backend = backend or probe_backend()
        self._status: dict[ModelKind, ModelStatus] = {
            kind: ModelStatus(kind) for kind in MODEL_KINDS
        }
        self._detector: Detector | None = None
        self._segmenter: Segmenter | None = None
        self._depth: DepthEstimator | None = None
        self._lane: LaneDetector | None = None
        self._cache: OrderedDict[tuple[str, int], FrameAnalysis] = OrderedDict()

        if not self.backend.available:
            for kind in MODEL_KINDS:
                # The classical lane detector needs no accelerator, so it stays
                # usable on a machine with no inference runtime at all.
                if kind == "lane":
                    continue
                self._status[kind].state = "unavailable"
                self._status[kind].detail = self.backend.detail

    # ------------------------------------------------------------- status
    def status(self, kind: ModelKind) -> ModelStatus:
        """Status of one model."""
        return self._status[kind]

    def statuses(self) -> dict[ModelKind, ModelStatus]:
        """Status of every model."""
        return dict(self._status)

    # ------------------------------------------------------------- loading
    def ensure_loaded(self, kind: ModelKind) -> bool:
        """Load a model if it is not already loaded.

        Building an engine from ONNX takes minutes on first use; this call
        blocks for that time, so callers should run it off the UI thread.

        Args:
            kind: Which model.

        Returns:
            True when the model is ready. Never raises: a failed load marks the
            model unavailable with a reason and leaves everything else working.
        """
        status = self._status[kind]
        if status.state == "ready":
            return True
        if status.state == "unavailable":
            return False

        status.state = "loading"
        try:
            if kind == "detect":
                self._detector = Detector()
                status.detail = self._detector.describe()
                status.note = (
                    "Distilled on Bengaluru dashcam footage — close domain match."
                )
            elif kind == "drivable":
                self._segmenter = Segmenter()
                status.detail = self._segmenter.describe()
                status.note = Segmenter.quality_note()
            elif kind == "depth":
                self._depth = DepthEstimator()
                status.detail = self._depth.describe()
                status.note = DepthEstimator.quality_note()
            elif kind == "lane":
                self._lane = LaneDetector()
                status.detail = LaneDetector.describe()
                status.note = LaneDetector.quality_note()
            else:  # pragma: no cover - ModelKind is exhaustive
                raise EngineError(f"unknown model {kind!r}")
            status.state = "ready"
            return True
        except (EngineError, OSError, ValueError, ImportError) as exc:
            status.state = "unavailable"
            status.detail = str(exc)
            return False

    def unload(self) -> None:
        """Release every engine and clear the cache."""
        for model in (self._detector, self._segmenter, self._depth):
            if model is not None:
                model.close()
        self._detector = self._segmenter = self._depth = None
        self._lane = None
        for status in self._status.values():
            if status.state == "ready":
                status.state = "unloaded"
        self._cache.clear()

    # ------------------------------------------------------------- running
    def cached(self, camera_id: str, frame_idx: int) -> FrameAnalysis | None:
        """Return a cached analysis, if one exists."""
        key = (camera_id, frame_idx)
        analysis = self._cache.get(key)
        if analysis is not None:
            self._cache.move_to_end(key)
        return analysis

    def clear_cache(self) -> None:
        """Drop every cached analysis."""
        self._cache.clear()

    def analyse(
        self,
        image: np.ndarray,
        camera_id: str,
        frame_idx: int,
        kinds: tuple[ModelKind, ...],
        *,
        reuse: bool = True,
    ) -> FrameAnalysis:
        """Run the requested models on one frame.

        Args:
            image: BGR frame.
            camera_id: Owning camera, part of the cache key.
            frame_idx: Frame index, part of the cache key.
            kinds: Which models to run. Models that are not ready and cannot be
                loaded are skipped silently -- their status already records why.
            reuse: Reuse cached per-model results when present.

        Returns:
            The analysis, with only the requested models populated.
        """
        import time

        key = (camera_id, frame_idx)
        analysis = self._cache.get(key) if reuse else None
        if analysis is None:
            analysis = FrameAnalysis(camera_id=camera_id, frame_idx=frame_idx)

        # Drivable runs before lane: the mask constrains the lane search, which
        # is what keeps the classical detector off buildings and foliage.
        ordered = [k for k in ("detect", "drivable", "lane", "depth") if k in kinds]

        for kind in ordered:
            if reuse and analysis.has(kind):
                continue
            if not self.ensure_loaded(kind):
                continue
            start = time.perf_counter()
            try:
                if kind == "detect" and self._detector is not None:
                    analysis.detections = self._detector.detect(image)
                elif kind == "drivable" and self._segmenter is not None:
                    analysis.segmentation = self._segmenter.segment(image)
                elif kind == "lane" and self._lane is not None:
                    mask = (
                        analysis.segmentation.drivable_mask()
                        if analysis.segmentation is not None
                        else None
                    )
                    analysis.lanes = self._lane.detect(image, mask)
                elif kind == "depth" and self._depth is not None:
                    analysis.depth = self._depth.estimate(image)
            except (EngineError, ValueError) as exc:
                # One model failing at inference time must not lose the others'
                # results, so the failure is recorded and the loop continues.
                self._status[kind].state = "unavailable"
                self._status[kind].detail = f"inference failed: {exc}"
                continue
            analysis.timings_ms[kind] = (time.perf_counter() - start) * 1000.0

        self._cache[key] = analysis
        self._cache.move_to_end(key)
        while len(self._cache) > _CACHE_SIZE:
            self._cache.popitem(last=False)
        return analysis
