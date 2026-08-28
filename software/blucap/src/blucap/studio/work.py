"""Background jobs, so the UI never blocks on inference or engine building.

Building a TensorRT engine from ONNX takes minutes on this Orin, and a
whole-dataset perception sweep takes longer still. Both must run off the GUI
thread or the window stops repainting and the desktop marks it unresponsive.

Two workers, both :class:`~PyQt6.QtCore.QThread` subclasses because that is the
pattern the existing ``blucap.gui.bridge`` already uses and consistency across
the codebase is worth more than a marginally tidier API here.

Cancellation is cooperative: workers check a flag between frames rather than
being killed. A CUDA context torn down mid-inference can leave the driver in a
state that takes a process restart to clear, which is a far worse outcome than
waiting for the current frame to finish.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from PyQt6.QtCore import QMutex, QThread, QWaitCondition, pyqtSignal

from blucap.studio.data.dataset import Dataset
from blucap.studio.perception.runner import FrameAnalysis, ModelKind, PerceptionRunner

__all__ = [
    "ModelLoadWorker",
    "SweepWorker",
    "SweepResult",
    "DecodeWorker",
    "SessionOpenWorker",
]


class DecodeWorker(QThread):
    """Decodes the frames for one instant, off the UI thread, latest wins.

    The rule this enforces is what keeps playback honest. Decoding six 1920x1536
    H.265 streams costs about 112 frames per second in total on this machine --
    below the 180 needed for six-way realtime. A queue would therefore grow
    without bound, the picture would drift further behind the sensor readouts
    every second, and memory would climb until something failed.

    So there is no queue. A request that arrives while one is in flight
    *replaces* any pending request. Frames that cannot be decoded in time are
    never decoded at all, and the display simply shows the next instant it
    manages to produce.

    That is why the controller drives position from the **wall clock** rather
    than by counting frames: dropping a frame changes what is on screen, never
    where the playhead is, so the GNSS and IMU readouts stay exactly aligned with
    the picture regardless of how far behind the decoder falls.

    Signals:
        ready: ``(group_index, {camera_id: BGR frame})``.
    """

    ready = pyqtSignal(int, object)

    def __init__(self, dataset: Dataset, parent=None) -> None:
        super().__init__(parent)
        self._dataset = dataset
        self._condition = QWaitCondition()
        self._mutex = QMutex()
        self._pending: tuple[int, tuple[str, ...]] | None = None
        self._stopping = False
        self._busy = False

    def request(self, group_index: int, cameras: Sequence[str]) -> None:
        """Ask for an instant, replacing anything not yet started."""
        self._mutex.lock()
        try:
            self._pending = (group_index, tuple(cameras))
            self._condition.wakeAll()
        finally:
            self._mutex.unlock()

    @property
    def busy(self) -> bool:
        """Whether a decode is currently running."""
        return self._busy

    def stop(self) -> None:
        """Ask the worker to finish and wake it."""
        self._mutex.lock()
        try:
            self._stopping = True
            self._pending = None
            self._condition.wakeAll()
        finally:
            self._mutex.unlock()

    def run(self) -> None:
        """Serve requests until stopped."""
        from blucap.studio.data.source import FrameRequest

        while True:
            self._mutex.lock()
            try:
                while self._pending is None and not self._stopping:
                    self._condition.wait(self._mutex)
                if self._stopping:
                    return
                group_index, cameras = self._pending
                self._pending = None
                self._busy = True
            finally:
                self._mutex.unlock()

            try:
                group = self._dataset.groups[group_index]
                source = self._dataset.source
                if source is None:
                    continue
                requests = [
                    FrameRequest(
                        camera_id=camera_id,
                        frame_idx=frame.frame_idx,
                        segment_index=frame.segment_index,
                        frame_in_segment=frame.frame_in_segment,
                        path=frame.path,
                    )
                    for camera_id in cameras
                    if (frame := group.frames.get(camera_id)) is not None
                ]
                images = source.fetch_many(requests)
                self.ready.emit(group_index, images)
            except Exception:  # noqa: BLE001 - a bad frame must not kill playback
                self.ready.emit(group_index, {})
            finally:
                self._busy = False


class SessionOpenWorker(QThread):
    """Opens a whole session off the UI thread.

    First open of a 44-minute session parses 270 sidecar CSVs and 279,000 sensor
    rows, which takes about 14 seconds; a cached re-open takes about 3.5. Neither
    is acceptable on the UI thread, so both happen here behind a progress bar.

    Signals:
        progress: ``(message, fraction)``.
        opened: The :class:`~blucap.studio.data.dataset.Dataset`, or ``None``.
        failed: Why it could not be opened.
    """

    progress = pyqtSignal(str, float)
    opened = pyqtSignal(object)
    failed = pyqtSignal(str)

    def __init__(self, session_info, *, decode_width: int, parent=None) -> None:
        super().__init__(parent)
        self._info = session_info
        self._decode_width = decode_width

    def run(self) -> None:
        """Open the session."""
        from blucap.studio.data.live import open_session

        try:
            dataset = open_session(
                self._info,
                decode_width=self._decode_width,
                progress=lambda message, fraction: self.progress.emit(message, fraction),
            )
        except (ValueError, OSError, KeyError) as exc:
            self.failed.emit(f"{type(exc).__name__}: {exc}")
            return
        self.opened.emit(dataset)


class ModelLoadWorker(QThread):
    """Loads one or more models, building engines if needed.

    Args:
        runner: The perception runner to load into.
        kinds: Which models to load.

    Signals:
        progress: ``(kind, message)`` as each model is attempted.
        finished_loading: ``(kind, ok, detail)`` per model.
        all_done: Emitted once every requested model has been attempted.
    """

    progress = pyqtSignal(str, str)
    finished_loading = pyqtSignal(str, bool, str)
    all_done = pyqtSignal()

    def __init__(self, runner: PerceptionRunner, kinds: Sequence[ModelKind]) -> None:
        super().__init__()
        self._runner = runner
        self._kinds = tuple(kinds)

    def run(self) -> None:
        """Load each model in turn."""
        for kind in self._kinds:
            status = self._runner.status(kind)
            if status.ready:
                self.finished_loading.emit(kind, True, status.detail)
                continue
            self.progress.emit(
                kind,
                "building TensorRT engine — first use only, a few minutes"
                if kind != "lane"
                else "starting",
            )
            ok = self._runner.ensure_loaded(kind)
            self.finished_loading.emit(kind, ok, self._runner.status(kind).describe())
        self.all_done.emit()


@dataclass(slots=True)
class SweepResult:
    """Per-group perception metrics from a dataset sweep.

    Attributes:
        metrics: ``group_index -> {metric: value}``, in the shape the miner's
            vision signals expect.
        analysed: How many groups were processed.
        cancelled: Whether the sweep stopped early.
    """

    metrics: dict[int, dict[str, float]]
    analysed: int
    cancelled: bool


class SweepWorker(QThread):
    """Runs perception across a dataset, one camera, producing miner metrics.

    Only the reference camera is swept by default. Running all six multiplies
    the cost by six for signals -- object crowding, drivable collapse -- that are
    about the scene, not the viewpoint.

    Args:
        runner: Loaded perception runner.
        dataset: Dataset to sweep.
        camera_id: Which camera's frames to analyse.
        kinds: Which models to run.
        stride: Analyse every ``stride``-th group. A stride above one trades
            temporal resolution for time; the miner interpolates the gaps with
            the series median rather than inventing values.

    Signals:
        progress: ``(done, total)``.
        finished_sweep: The :class:`SweepResult`.
    """

    progress = pyqtSignal(int, int)
    finished_sweep = pyqtSignal(object)

    def __init__(
        self,
        runner: PerceptionRunner,
        dataset: Dataset,
        camera_id: str,
        kinds: Sequence[ModelKind],
        *,
        stride: int = 1,
    ) -> None:
        super().__init__()
        self._runner = runner
        self._dataset = dataset
        self._camera_id = camera_id
        self._kinds = tuple(kinds)
        self._stride = max(1, stride)
        self._cancelled = False

    def cancel(self) -> None:
        """Ask the sweep to stop after the current frame."""
        self._cancelled = True

    def _metrics(self, analysis: FrameAnalysis, area: float) -> dict[str, float]:
        """Reduce one analysis to the scalars the miner scores."""
        values: dict[str, float] = {}

        if analysis.detections is not None:
            values["detections"] = float(len(analysis.detections))
            # Vulnerable road users close to the camera are large in frame.
            # Summed box area is a crude proximity proxy, but it is the only one
            # available without calibration, and it is monotonic in closeness.
            vru = [
                detection
                for detection in analysis.detections
                if detection.label in {"person", "bicycle", "motorcycle"}
            ]
            values["vru_area"] = float(sum(d.area for d in vru)) / max(1.0, area)

        if analysis.segmentation is not None:
            # Scored as a deficit so that "less drivable surface than usual" is
            # the high value, matching every other signal's high-is-unusual rule.
            values["drivable_deficit"] = 1.0 - analysis.segmentation.drivable_fraction

        if analysis.lanes is not None:
            values["marking_deficit"] = -analysis.lanes.total_length

        if analysis.depth is not None:
            values["near_depth"] = analysis.depth.nearest_fraction()

        return values

    def run(self) -> None:
        """Sweep the dataset."""
        import cv2

        indices = list(range(0, len(self._dataset.groups), self._stride))
        total = len(indices)
        metrics: dict[int, dict[str, float]] = {}
        done = 0

        for index in indices:
            if self._cancelled:
                break
            group = self._dataset.groups[index]
            frame = group.frames.get(self._camera_id)
            if frame is None:
                done += 1
                continue
            image = cv2.imread(str(frame.path))
            if image is None:
                done += 1
                continue

            analysis = self._runner.analyse(
                image, self._camera_id, frame.frame_idx, self._kinds
            )
            area = float(image.shape[0] * image.shape[1])
            metrics[index] = self._metrics(analysis, area)

            done += 1
            if done % 5 == 0 or done == total:
                self.progress.emit(done, total)

        self.finished_sweep.emit(
            SweepResult(metrics=metrics, analysed=len(metrics), cancelled=self._cancelled)
        )
