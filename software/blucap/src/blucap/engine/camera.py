"""Per-camera pipeline ownership and frame accounting.

This module is split along the thread boundary described in
:mod:`blucap.engine.glib_bridge`, and the split is enforced by construction:

* :class:`CameraPipeline` is touched **only from the GLib thread** (plus the
  GStreamer streaming thread inside the pad probe). It owns the ``Gst`` objects
  and it never reads engine state. Everything it observes leaves as a frozen
  message.
* :class:`SegmentAssembler` and :class:`CameraRuntime` live **only on the
  asyncio loop**. They own counters, sidecar writers and segment records, and
  they never touch a ``Gst`` object.

Frame accounting comes from a pad probe on the **v4l2src source pad** -- the
true capture point, upstream of conversion and encoding. Each buffer yields
``frame_idx``, the v4l2 sequence (``GstBuffer.offset``), the PTS,
``CLOCK_MONOTONIC`` and ``CLOCK_REALTIME``. Python never touches frame data;
the probe reads five integers off the buffer header and returns.

Exact segment attribution
-------------------------
The probe sits upstream of ``splitmuxsink``, so a frame is observed a few
milliseconds before the muxer decides which file it belongs to. Naively writing
each frame into "whatever segment is currently open" therefore misfiles the
handful of frames straddling every boundary, which would desynchronise
``frames_<cam>_<seg>.csv`` from ``<seg>.mp4`` and corrupt the MCAP export's
frame-to-timestamp pairing.

``splitmuxsink`` posts ``splitmuxsink-fragment-opened`` with a ``running-time``
on the *same timeline as the buffer PTS* -- verified on hardware: the first
fragment opened at 396404786 ns while the first probed buffer carried
PTS 396404786 ns. :class:`SegmentAssembler` exploits that: frames are held in a
short bounded queue and released to a segment only once the boundary that
follows them is known, so every frame lands in exactly the right sidecar.

Note that segments are keyframe-aligned, so their durations vary around
``segment_seconds`` rather than matching it exactly. Measured with
``max-size-time=2 s`` and a 1 s GOP, boundaries fell at 0.396 s, 1.430 s,
2.430 s and 4.430 s. The manifest records the real boundaries.
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Callable, Final

from blucap.config import BluCapConfig, CameraConfig
from blucap.engine.glib_bridge import GLibBridge
from blucap.engine.pipeline import (
    FRAGMENT_CLOSED_MESSAGE,
    FRAGMENT_OPENED_MESSAGE,
    PipelineElements,
    build_pipeline_description,
    encoder_profile,
    segment_index_from_location,
)
from blucap.sidecar import FrameRecord, SidecarWriter

if TYPE_CHECKING:  # pragma: no cover - typing only
    from pathlib import Path

__all__ = [
    "FrameMessage",
    "BusMessage",
    "SegmentMessage",
    "EncodedMessage",
    "ThumbnailMessage",
    "InjectionState",
    "DropEvent",
    "CameraPipeline",
    "SegmentAssembler",
    "CameraRuntime",
    "CameraState",
]

#: Frames held before release. Must exceed the probe-to-muxer latency (encoder
#: queue plus parser, a handful of frames) with margin, while staying small
#: enough that an unclean shutdown loses at most a fraction of a second of
#: sidecar rows. One second at 30 fps.
_ASSEMBLER_LAG_FRAMES: Final[int] = 30

#: Sequence value meaning "the driver did not populate GstBuffer.offset".
_NO_SEQUENCE: Final[int] = -1

#: ``GST_CLOCK_TIME_NONE``; PTS/offset fields carry this when unset.
_CLOCK_TIME_NONE: Final[int] = 0xFFFFFFFFFFFFFFFF


@dataclass(frozen=True, slots=True)
class FrameMessage:
    """One buffer observed at the source pad. Crosses the thread boundary."""

    camera_id: str
    v4l2_sequence: int
    pts_ns: int
    mono_ns: int
    real_ns: int


@dataclass(frozen=True, slots=True)
class EncodedMessage:
    """Periodic count of access units that actually reached the muxer.

    The recording branch uses a ``leaky=downstream`` queue so that a slow
    encoder or a stalled disk drops buffers instead of back-pressuring
    ``v4l2src`` -- back-pressure there would disturb the hardware trigger
    cadence for *every* camera, turning one camera's problem into six.

    The consequence is that a frame can be captured (and therefore written to
    the sidecar) yet never encoded. Without this counter that loss is invisible:
    the sidecar claims a frame the video does not contain, and the annotation
    team discovers the disagreement rather than the engine reporting it.

    Counted at the parser source pad, which is the last point before the muxer,
    and reported once per second per camera rather than per buffer to keep the
    thread-boundary message rate down.
    """

    camera_id: str
    encoded_total: int
    mono_ns: int


@dataclass(frozen=True, slots=True)
class BusMessage:
    """A GStreamer bus error, warning or state change, attributed to a camera."""

    camera_id: str
    kind: str  # "error" | "warning" | "eos" | "state"
    source: str
    code: int | None
    message: str
    debug: str | None
    mono_ns: int


@dataclass(frozen=True, slots=True)
class SegmentMessage:
    """A ``splitmuxsink`` fragment opening or closing."""

    camera_id: str
    kind: str  # "opened" | "closed"
    location: str
    segment_index: int | None
    running_time_ns: int
    mono_ns: int
    real_ns: int


@dataclass(frozen=True, slots=True)
class ThumbnailMessage:
    """One JPEG preview frame pulled from the thumbnail appsink."""

    camera_id: str
    jpeg: bytes
    mono_ns: int
    real_ns: int


@dataclass(frozen=True, slots=True)
class InjectionState:
    """Synthetic fault injection parameters for one camera.

    Published to the pipeline side by replacing the whole object in a single
    attribute assignment, which is atomic in CPython. Nothing is mutated in
    place, so the probe never observes a half-updated state and no lock is
    needed on the streaming thread.

    Attributes:
        drop_one_in: Suppress every Nth frame at the probe, or 0 to disable.
            The buffer still flows to the encoder; only the *observation* is
            withheld, so the v4l2 sequence acquires a genuine gap and the real
            seq-gap detector fires. Injection therefore exercises the production
            detection path rather than a test-only branch.
        spread_us: Microseconds added to this camera's reported monotonic
            timestamps, to drive the sync monitor out of tolerance.
    """

    drop_one_in: int = 0
    spread_us: int = 0

    @property
    def active(self) -> bool:
        """Whether any injection is enabled."""
        return self.drop_one_in > 0 or self.spread_us != 0

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe form for ``status()`` and the manifest."""
        return {"drop_one_in": self.drop_one_in, "spread_us": self.spread_us}


@dataclass(frozen=True, slots=True)
class DropEvent:
    """A detected frame loss, ready to be turned into an event record."""

    camera_id: str
    expected_seq: int
    got_seq: int
    gap_size: int
    frame_idx: int
    segment: int | None
    running_drop_total: int
    source: str  # "seq_gap" | "count_shortfall"
    startup_settling: bool
    mono_ns: int


class CameraState:
    """Lifecycle states of a camera runtime."""

    IDLE: Final[str] = "idle"
    STARTING: Final[str] = "starting"
    RUNNING: Final[str] = "running"
    RESTARTING: Final[str] = "restarting"
    STOPPING: Final[str] = "stopping"
    STOPPED: Final[str] = "stopped"
    DISABLED: Final[str] = "disabled"
    ERROR: Final[str] = "error"


class CameraPipeline:
    """Owns one camera's ``Gst.Pipeline``. GLib-thread only.

    Every observation leaves through :class:`GLibBridge` as a frozen message.
    This object holds no engine state and reads none.
    """

    def __init__(
        self,
        camera: CameraConfig,
        config: BluCapConfig,
        bridge: GLibBridge,
        *,
        location_pattern: str,
        simulate: bool,
        on_frame: Callable[[FrameMessage], None],
        on_bus: Callable[[BusMessage], None],
        on_segment: Callable[[SegmentMessage], None],
        on_encoded: Callable[[EncodedMessage], None] | None = None,
        on_thumbnail: Callable[[ThumbnailMessage], None] | None = None,
        device_override: str | None = None,
    ) -> None:
        """Prepare a pipeline description. Nothing is built until :meth:`build`.

        Args:
            camera: Camera configuration.
            config: Full engine configuration.
            bridge: The GLib/asyncio bridge used to deliver messages.
            location_pattern: ``splitmuxsink`` location pattern.
            simulate: Build the simulate pipeline.
            on_frame: asyncio-side handler for frame observations.
            on_bus: asyncio-side handler for bus messages.
            on_segment: asyncio-side handler for segment transitions.
            on_thumbnail: asyncio-side handler for preview frames.
            device_override: Override the configured device node.
        """
        self._camera = camera
        self._config = config
        self._bridge = bridge
        self._simulate = simulate
        self._names = PipelineElements(camera.id)
        self._profile = encoder_profile(
            simulate=simulate,
            codec=config.encoder.codec,
            capture_timestamps=config.clocks.capture_timestamps,
        )
        self._on_frame = on_frame
        self._on_bus = on_bus
        self._on_segment = on_segment
        self._on_encoded = on_encoded
        self._on_thumbnail = on_thumbnail
        self._encoded_total = 0
        self._encoded_probe_id: int | None = None
        self._encoded_pad: Any | None = None

        self._description = build_pipeline_description(
            camera,
            config,
            location_pattern=location_pattern,
            simulate=simulate,
            thumbnails=True,
            device_override=device_override,
        )

        self._pipeline: Any | None = None
        self._bus: Any | None = None
        self._bus_watch_id: int | None = None
        self._probe_id: int | None = None
        self._source_pad: Any | None = None
        self._negotiated_caps: str | None = None

        # Lock-free publish target; replaced wholesale, never mutated.
        self.injection: InjectionState = InjectionState()
        self._probe_counter = 0

    @property
    def description(self) -> str:
        """The parse-launch description, reproducible with ``gst-launch-1.0``."""
        return self._description

    @property
    def negotiated_caps(self) -> str | None:
        """Caps actually negotiated on the source pad, once known."""
        return self._negotiated_caps

    @property
    def profile_snapshot(self) -> dict[str, Any]:
        """Encoder profile description for the manifest."""
        return self._profile.to_dict()

    # ------------------------------------------------------------ GLib thread

    def build(self) -> None:
        """Parse and construct the pipeline, attach the probe and the bus watch.

        Raises:
            RuntimeError: If the description fails to parse or required elements
                are missing from the constructed pipeline.
        """
        gst = self._bridge.gst
        try:
            pipeline = gst.parse_launch(self._description)
        except Exception as exc:  # noqa: BLE001 -- GLib.Error subclasses vary
            raise RuntimeError(
                f"camera {self._camera.id}: failed to build pipeline: {exc}\n"
                f"  pipeline was: {self._description}"
            ) from exc

        source = pipeline.get_by_name(self._names.source)
        if source is None:
            raise RuntimeError(f"camera {self._camera.id}: source element {self._names.source!r} not found")
        pad = source.get_static_pad("src")
        if pad is None:
            raise RuntimeError(f"camera {self._camera.id}: source element has no src pad")

        self._probe_id = pad.add_probe(gst.PadProbeType.BUFFER, self._pad_probe)
        self._source_pad = pad

        # Count what actually reaches the muxer, so frames lost to the leaky
        # record queue are reported rather than silently absent from the video.
        parser = pipeline.get_by_name(self._names.parser)
        if parser is not None:
            encoded_pad = parser.get_static_pad("src")
            if encoded_pad is not None:
                self._encoded_pad = encoded_pad
                self._encoded_probe_id = encoded_pad.add_probe(
                    gst.PadProbeType.BUFFER, self._encoded_probe
                )

        bus = pipeline.get_bus()
        self._bus_watch_id = bus.add_watch(0, self._on_bus_message, None)

        self._pipeline = pipeline
        self._bus = bus

    def _pad_probe(self, pad: Any, info: Any) -> Any:
        """Pad probe on the v4l2src source pad. Runs on the streaming thread.

        Reads five integers off the buffer header and posts them. It must not
        block: this thread is the capture path, and stalling it stalls the
        camera. It deliberately never touches buffer *data*.
        """
        gst = self._bridge.gst
        try:
            buffer = info.get_buffer()
            if buffer is None:
                return gst.PadProbeReturn.OK

            self._probe_counter += 1
            injection = self.injection  # single atomic read of an immutable object

            if injection.drop_one_in > 0 and self._probe_counter % injection.drop_one_in == 0:
                # Withhold the observation only. The buffer continues downstream,
                # so the recording is intact while the v4l2 sequence acquires a
                # real gap that the production detector will find.
                return gst.PadProbeReturn.OK

            mono_ns = time.clock_gettime_ns(time.CLOCK_MONOTONIC)
            real_ns = time.clock_gettime_ns(time.CLOCK_REALTIME)
            if injection.spread_us:
                mono_ns += injection.spread_us * 1000

            offset = buffer.offset
            sequence = _NO_SEQUENCE if offset == _CLOCK_TIME_NONE else int(offset)
            pts = buffer.pts
            pts_ns = -1 if pts == _CLOCK_TIME_NONE else int(pts)

            self._bridge.to_asyncio(
                self._on_frame,
                FrameMessage(
                    camera_id=self._camera.id,
                    v4l2_sequence=sequence,
                    pts_ns=pts_ns,
                    mono_ns=mono_ns,
                    real_ns=real_ns,
                ),
            )
        except Exception:  # noqa: BLE001 -- a probe must never break the stream
            pass
        return gst.PadProbeReturn.OK

    def _encoded_probe(self, pad: Any, info: Any) -> Any:
        """Count access units leaving the parser. Runs on the streaming thread.

        Reports once per second's worth of frames rather than per buffer: the
        engine only needs the running total, and posting 30 messages a second
        per camera across the thread boundary would be pure overhead.
        """
        gst = self._bridge.gst
        try:
            self._encoded_total += 1
            if self._on_encoded is not None and self._encoded_total % self._camera.framerate == 0:
                self._bridge.to_asyncio(
                    self._on_encoded,
                    EncodedMessage(
                        camera_id=self._camera.id,
                        encoded_total=self._encoded_total,
                        mono_ns=time.clock_gettime_ns(time.CLOCK_MONOTONIC),
                    ),
                )
        except Exception:  # noqa: BLE001 -- a probe must never break the stream
            pass
        return gst.PadProbeReturn.OK

    def _on_bus_message(self, bus: Any, message: Any, _user_data: Any) -> bool:
        """Bus watch. Runs on the GLib thread; translates and forwards."""
        gst = self._bridge.gst
        try:
            mono_ns = time.clock_gettime_ns(time.CLOCK_MONOTONIC)
            kind = message.type

            if kind == gst.MessageType.ERROR:
                error, debug = message.parse_error()
                self._bridge.to_asyncio(
                    self._on_bus,
                    BusMessage(
                        camera_id=self._camera.id,
                        kind="error",
                        source=message.src.get_name() if message.src else "unknown",
                        code=error.code,
                        message=error.message,
                        debug=debug,
                        mono_ns=mono_ns,
                    ),
                )
            elif kind == gst.MessageType.WARNING:
                error, debug = message.parse_warning()
                self._bridge.to_asyncio(
                    self._on_bus,
                    BusMessage(
                        camera_id=self._camera.id,
                        kind="warning",
                        source=message.src.get_name() if message.src else "unknown",
                        code=error.code,
                        message=error.message,
                        debug=debug,
                        mono_ns=mono_ns,
                    ),
                )
            elif kind == gst.MessageType.EOS:
                self._bridge.to_asyncio(
                    self._on_bus,
                    BusMessage(
                        camera_id=self._camera.id,
                        kind="eos",
                        source="pipeline",
                        code=None,
                        message="end of stream",
                        debug=None,
                        mono_ns=mono_ns,
                    ),
                )
            elif kind == gst.MessageType.ELEMENT:
                self._handle_element_message(message, mono_ns)
            elif kind == gst.MessageType.STATE_CHANGED and message.src is self._pipeline:
                old, new, _pending = message.parse_state_changed()
                if new == gst.State.PLAYING and self._negotiated_caps is None:
                    self._capture_negotiated_caps()
                self._bridge.to_asyncio(
                    self._on_bus,
                    BusMessage(
                        camera_id=self._camera.id,
                        kind="state",
                        source="pipeline",
                        code=None,
                        message=f"{old.value_nick}->{new.value_nick}",
                        debug=self._negotiated_caps,
                        mono_ns=mono_ns,
                    ),
                )
        except Exception:  # noqa: BLE001 -- never let a bus watch die
            pass
        return True  # keep the watch installed

    def _handle_element_message(self, message: Any, mono_ns: int) -> None:
        """Translate ``splitmuxsink`` fragment messages into segment messages."""
        structure = message.get_structure()
        if structure is None:
            return
        name = structure.get_name()
        if name not in (FRAGMENT_OPENED_MESSAGE, FRAGMENT_CLOSED_MESSAGE):
            return

        location = structure.get_string("location") or ""
        ok, running_time = structure.get_uint64("running-time")
        self._bridge.to_asyncio(
            self._on_segment,
            SegmentMessage(
                camera_id=self._camera.id,
                kind="opened" if name == FRAGMENT_OPENED_MESSAGE else "closed",
                location=location,
                segment_index=segment_index_from_location(location),
                running_time_ns=int(running_time) if ok else -1,
                mono_ns=mono_ns,
                real_ns=time.clock_gettime_ns(time.CLOCK_REALTIME),
            ),
        )

    def _capture_negotiated_caps(self) -> None:
        """Record the caps actually negotiated on the source pad.

        This is the clamp check's evidence: V4L2 silently returns 1920 for an
        over-large request, so the only trustworthy statement about the format
        is what the pad actually negotiated.
        """
        if self._source_pad is None:
            return
        caps = self._source_pad.get_current_caps()
        if caps is not None:
            self._negotiated_caps = caps.to_string()

    def apply_shared_clock(self, clock: Any) -> None:
        """Pin this pipeline to the clock shared by every camera.

        With one pipeline per camera, each would otherwise select its own clock
        instance. Sharing a single ``Gst.Clock`` guarantees all cameras measure
        against the same time source, which is what makes their PTS values
        comparable at all.

        Deliberately does **not** force a shared base time. That was tried and
        removed: a common base time even a few hundred milliseconds in the
        future gives live sources a negative running time, and preroll never
        completes -- session start hung. Inter-camera alignment on this rig comes
        from the deserializer's hardware trigger, and the sync monitor's job is
        to *measure* that alignment, not to manufacture it. Note the corollary
        for simulate mode: ``videotestsrc`` instances are free-running with no
        common trigger, so simulate sessions show a genuine steady inter-camera
        offset and cannot demonstrate hardware-quality synchronisation.

        Must be called after :meth:`build` and before the pipeline goes PLAYING.

        Args:
            clock: The shared ``Gst.Clock``.
        """
        if self._pipeline is None:
            return
        self._pipeline.use_clock(clock)

    def set_state(self, state_name: str, *, timeout_ns: int = 5_000_000_000) -> str:
        """Change the pipeline state and wait for the transition to settle.

        Args:
            state_name: One of ``null``, ``ready``, ``paused``, ``playing``.
            timeout_ns: How long to wait for an asynchronous transition.

        Returns:
            The resulting state change return as a string.

        Raises:
            RuntimeError: If the pipeline is not built or the state is unknown.
        """
        if self._pipeline is None:
            raise RuntimeError(f"camera {self._camera.id}: pipeline is not built")
        gst = self._bridge.gst
        target = {
            "null": gst.State.NULL,
            "ready": gst.State.READY,
            "paused": gst.State.PAUSED,
            "playing": gst.State.PLAYING,
        }.get(state_name)
        if target is None:
            raise RuntimeError(f"unknown pipeline state {state_name!r}")

        result = self._pipeline.set_state(target)
        if result == gst.StateChangeReturn.ASYNC:
            result, _current, _pending = self._pipeline.get_state(timeout_ns)
        if target == gst.State.PLAYING and self._negotiated_caps is None:
            self._capture_negotiated_caps()
        return result.value_nick if hasattr(result, "value_nick") else str(result)

    def request_state(self, state_name: str) -> str:
        """Ask for a state change and return immediately without waiting.

        Paired with :meth:`await_state`, this is what lets all six cameras
        preroll *concurrently*. :meth:`set_state` blocks the GLib thread until
        the transition completes, and because every camera's request is
        marshalled onto that one thread, using it would serialise startup: with
        six 1920x1536 encoders the first camera would be recording seconds
        before the last one began.

        Args:
            state_name: One of ``null``, ``ready``, ``paused``, ``playing``.

        Returns:
            The immediate state-change return as a string.

        Raises:
            RuntimeError: If the pipeline is not built or the state is unknown.
        """
        if self._pipeline is None:
            raise RuntimeError(f"camera {self._camera.id}: pipeline is not built")
        gst = self._bridge.gst
        target = {
            "null": gst.State.NULL,
            "ready": gst.State.READY,
            "paused": gst.State.PAUSED,
            "playing": gst.State.PLAYING,
        }.get(state_name)
        if target is None:
            raise RuntimeError(f"unknown pipeline state {state_name!r}")
        result = self._pipeline.set_state(target)
        return result.value_nick if hasattr(result, "value_nick") else str(result)

    def await_state(self, timeout_ns: int = 20_000_000_000) -> str:
        """Block until a previously requested state change settles.

        Args:
            timeout_ns: How long to wait.

        Returns:
            The state-change return as a string.
        """
        if self._pipeline is None:
            return "failure"
        result, _current, _pending = self._pipeline.get_state(timeout_ns)
        if self._negotiated_caps is None:
            self._capture_negotiated_caps()
        return result.value_nick if hasattr(result, "value_nick") else str(result)

    def send_eos(self) -> bool:
        """Send EOS so ``splitmuxsink`` finalises the current segment.

        Returns:
            True if the event was accepted by the pipeline.
        """
        if self._pipeline is None:
            return False
        gst = self._bridge.gst
        return bool(self._pipeline.send_event(gst.Event.new_eos()))

    def set_thumbnails(self, enabled: bool) -> None:
        """Open or close the thumbnail valve.

        The branch is compiled in permanently and gated by a valve rather than
        added dynamically, because dynamic pad surgery on a live pipeline is a
        well-known deadlock source and this runs unattended in a vehicle.
        """
        if self._pipeline is None:
            return
        valve = self._pipeline.get_by_name(self._names.thumb_valve)
        if valve is not None:
            valve.set_property("drop", not enabled)

    def pull_thumbnail(self) -> None:
        """Pull one JPEG from the thumbnail appsink if one is waiting.

        Called from the GLib thread on a timer while previews are enabled. Uses
        a non-blocking pull so an idle branch costs nothing.
        """
        if self._pipeline is None or self._on_thumbnail is None:
            return
        sink = self._pipeline.get_by_name(self._names.thumb_sink)
        if sink is None:
            return
        try:
            sample = sink.try_pull_sample(0)
        except Exception:  # noqa: BLE001
            return
        if sample is None:
            return
        buffer = sample.get_buffer()
        if buffer is None:
            return
        ok, mapinfo = buffer.map(self._bridge.gst.MapFlags.READ)
        if not ok:
            return
        try:
            payload = bytes(mapinfo.data)
        finally:
            buffer.unmap(mapinfo)
        self._bridge.to_asyncio(
            self._on_thumbnail,
            ThumbnailMessage(
                camera_id=self._camera.id,
                jpeg=payload,
                mono_ns=time.clock_gettime_ns(time.CLOCK_MONOTONIC),
                real_ns=time.clock_gettime_ns(time.CLOCK_REALTIME),
            ),
        )

    def teardown(self) -> None:
        """Stop the pipeline and release every GStreamer resource.

        Safe to call repeatedly and safe to call on a partially built pipeline,
        because it runs on the shutdown path where earlier failures are likely.
        """
        if self._bus is not None:
            try:
                self._bus.remove_watch()
            except Exception:  # noqa: BLE001
                pass
            self._bus = None
        if self._source_pad is not None and self._probe_id is not None:
            try:
                self._source_pad.remove_probe(self._probe_id)
            except Exception:  # noqa: BLE001
                pass
            self._probe_id = None
            self._source_pad = None
        if self._encoded_pad is not None and self._encoded_probe_id is not None:
            try:
                self._encoded_pad.remove_probe(self._encoded_probe_id)
            except Exception:  # noqa: BLE001
                pass
            self._encoded_probe_id = None
            self._encoded_pad = None
        if self._pipeline is not None:
            try:
                self._pipeline.set_state(self._bridge.gst.State.NULL)
            except Exception:  # noqa: BLE001
                pass
            self._pipeline = None


@dataclass(slots=True)
class _PendingFrame:
    """A probed frame awaiting segment attribution."""

    sequence: int
    pts_ns: int
    mono_ns: int
    real_ns: int


class SegmentAssembler:
    """Maps probed frames onto ``splitmuxsink`` segments exactly.

    The probe runs upstream of the muxer, so at the moment a frame is observed
    the engine does not yet know whether the muxer will place it in the current
    segment or the next one. Frames are therefore buffered until either the
    following boundary is known or the buffer exceeds its lag, at which point
    attribution is unambiguous.

    Asyncio-thread only.
    """

    def __init__(self, camera_id: str, *, lag_frames: int = _ASSEMBLER_LAG_FRAMES) -> None:
        """Create an assembler.

        Args:
            camera_id: Camera this assembler serves.
            lag_frames: How many frames to hold before releasing them to the
                current segment when no new boundary has arrived.
        """
        self._camera_id = camera_id
        self._lag_frames = lag_frames
        self._pending: deque[_PendingFrame] = deque()
        self._current_segment: int | None = None
        self._next_segment: int | None = None
        self._next_boundary_ns: int | None = None
        self._frame_idx = 0

    @property
    def current_segment(self) -> int | None:
        """Segment frames are currently being attributed to."""
        return self._current_segment

    def add_frame(self, message: FrameMessage) -> list[FrameRecord]:
        """Buffer a probed frame and release any that can now be attributed.

        Args:
            message: The frame observation.

        Returns:
            Frame records whose segment is now known, in capture order.
        """
        self._pending.append(
            _PendingFrame(
                sequence=message.v4l2_sequence,
                pts_ns=message.pts_ns,
                mono_ns=message.mono_ns,
                real_ns=message.real_ns,
            )
        )
        return self._release(force=False)

    def on_segment_opened(self, index: int, running_time_ns: int) -> list[FrameRecord]:
        """Record a new segment boundary and release frames it disambiguates.

        Args:
            index: Index of the segment that just opened.
            running_time_ns: Running time of the boundary, on the same timeline
                as the buffer PTS.

        Returns:
            Frame records that belong to the segment before this boundary.
        """
        if self._current_segment is None:
            # First fragment: everything seen so far belongs to it.
            self._current_segment = index
            self._next_segment = None
            self._next_boundary_ns = None
            return self._release(force=False)

        self._next_segment = index
        self._next_boundary_ns = running_time_ns
        return self._release(force=False)

    def _release(self, *, force: bool) -> list[FrameRecord]:
        """Release frames whose segment attribution is settled."""
        released: list[FrameRecord] = []
        while self._pending:
            frame = self._pending[0]
            segment = self._attribute(frame)
            if segment is None and not force:
                break
            if segment is None:
                # force: nothing else will arrive, use the best known segment.
                segment = self._current_segment if self._current_segment is not None else 0
            self._pending.popleft()
            released.append(
                FrameRecord(
                    camera_id=self._camera_id,
                    frame_idx=self._frame_idx,
                    v4l2_sequence=frame.sequence,
                    pts_ns=frame.pts_ns,
                    mono_ns=frame.mono_ns,
                    real_ns=frame.real_ns,
                    segment_index=segment,
                )
            )
            self._frame_idx += 1
        return released

    def _attribute(self, frame: _PendingFrame) -> int | None:
        """Decide which segment a pending frame belongs to.

        Returns:
            The segment index, or None when the decision must wait for the next
            boundary message.
        """
        if self._current_segment is None:
            # No fragment has opened yet; hold unless the queue is over its lag,
            # which would mean splitmuxsink never reported one.
            return 0 if len(self._pending) > self._lag_frames else None

        if self._next_boundary_ns is not None and self._next_segment is not None:
            if frame.pts_ns >= 0 and frame.pts_ns >= self._next_boundary_ns:
                # This frame is past the boundary: promote and re-evaluate.
                self._current_segment = self._next_segment
                self._next_segment = None
                self._next_boundary_ns = None
                return self._current_segment
            return self._current_segment

        # No pending boundary: release once the lag has been absorbed, so a
        # boundary that is about to arrive still gets the chance to claim the
        # frame.
        if len(self._pending) > self._lag_frames:
            return self._current_segment
        return None

    def flush(self) -> list[FrameRecord]:
        """Release every held frame at shutdown."""
        return self._release(force=True)


class CameraRuntime:
    """Per-camera state on the asyncio side: counters, drops, sidecars.

    Owns everything the engine reports about one camera and performs both
    frame-loss detection paths:

    * **Primary** -- gaps in the v4l2 sequence observed at the source pad. Each
      gap is an immediate ``camera.frame_drop`` with ``source=seq_gap``.
    * **Secondary** -- a per-second expected-versus-observed count. A shortfall
      with no sequence gap means loss below the driver's own counter and is
      reported with ``source=count_shortfall``.
    """

    def __init__(
        self,
        camera: CameraConfig,
        config: BluCapConfig,
        *,
        camera_dir: Path,
    ) -> None:
        """Create the runtime state for one camera.

        Args:
            camera: Camera configuration.
            config: Full engine configuration.
            camera_dir: Directory for this camera's segments and sidecars.
        """
        self.camera = camera
        self.config = config
        self.state: str = CameraState.IDLE
        self.assembler = SegmentAssembler(camera.id)
        self.sidecar = SidecarWriter(camera.id, camera_dir)

        self.frames_recorded = 0
        self.drops_seq_gap = 0
        self.drops_count_shortfall = 0
        self.startup_drops = 0
        self.restarts = 0
        self.disabled_reason: str | None = None
        #: Access units that actually reached the muxer, from the parser probe.
        self.frames_encoded = 0
        #: Captured frames the leaky record queue discarded before encoding.
        self.drops_encoder_backlog = 0
        self._reported_encoder_backlog = 0

        self.first_frame_mono_ns: int | None = None
        self.last_frame_mono_ns: int | None = None
        self.last_sequence: int | None = None
        self.negotiated_caps: str | None = None

        # Cumulative shortfall accounting, anchored past the settling window.
        self._shortfall_anchor_mono_ns: int | None = None
        self._shortfall_anchor_frames = 0
        self._shortfall_anchor_gaps = 0
        self._last_shortfall_check_ns = 0
        self._recent_frame_mono: deque[int] = deque(maxlen=90)
        self._fps_window: deque[tuple[int, int]] = deque()

    # ------------------------------------------------------------- accounting

    @property
    def drops_total(self) -> int:
        """All accountable frame losses, excluding the startup settling window.

        Includes encoder-backlog losses: a frame the sensor delivered but which
        never made it into the video is just as absent from the deliverable as
        one the driver lost, and the annotation team cannot tell the difference
        from the data alone.
        """
        return self.drops_seq_gap + self.drops_count_shortfall + self.drops_encoder_backlog

    def observe_encoded(self, message: "EncodedMessage") -> DropEvent | None:
        """Account for access units that reached the muxer.

        Args:
            message: Running encoded total reported by the parser probe.

        Returns:
            A drop event when newly discovered encoder-backlog loss exceeds the
            reporting threshold, else None.
        """
        self.frames_encoded = message.encoded_total
        if self.state != CameraState.RUNNING or self.is_settling:
            return None

        # Frames still in flight between the source probe and the parser are not
        # losses, so allow the record queue's depth plus margin before counting.
        in_flight_allowance = 16
        backlog = self.frames_recorded - self.frames_encoded - in_flight_allowance
        new_loss = backlog - self._reported_encoder_backlog
        if new_loss < self.config.detection.min_shortfall_frames:
            return None

        self._reported_encoder_backlog += new_loss
        self.drops_encoder_backlog += new_loss
        return DropEvent(
            camera_id=self.camera.id,
            expected_seq=self.frames_recorded,
            got_seq=self.frames_encoded,
            gap_size=new_loss,
            frame_idx=self.frames_recorded,
            segment=self.assembler.current_segment,
            running_drop_total=self.drops_total,
            source="encoder_backlog",
            startup_settling=False,
            mono_ns=message.mono_ns,
        )

    @property
    def is_settling(self) -> bool:
        """Whether the camera is still inside its startup settling window."""
        if self.first_frame_mono_ns is None or self.last_frame_mono_ns is None:
            return True
        settle_ns = self.config.detection.startup_settle_ms * 1_000_000
        return (self.last_frame_mono_ns - self.first_frame_mono_ns) < settle_ns

    def observe_frame(self, message: FrameMessage) -> tuple[list[FrameRecord], DropEvent | None]:
        """Account for one probed frame.

        Args:
            message: The frame observation from the pad probe.

        Returns:
            A tuple of frame records ready for the sidecar and an optional
            sequence-gap drop event.
        """
        settling_before = self.is_settling
        if self.first_frame_mono_ns is None:
            self.first_frame_mono_ns = message.mono_ns
        self.last_frame_mono_ns = message.mono_ns
        self.frames_recorded += 1
        self._recent_frame_mono.append(message.mono_ns)
        self._fps_window.append((message.mono_ns, 1))
        self._trim_fps_window(message.mono_ns)

        drop: DropEvent | None = None
        sequence = message.v4l2_sequence
        if sequence != _NO_SEQUENCE:
            if self.last_sequence is not None and sequence > self.last_sequence + 1:
                gap = sequence - self.last_sequence - 1
                # A settling drop is real and is still logged, but it is a
                # deterministic GMSL link-lock artefact rather than a data
                # quality fault, so it does not count toward the verdict.
                if settling_before:
                    self.startup_drops += gap
                else:
                    self.drops_seq_gap += gap
                drop = DropEvent(
                    camera_id=self.camera.id,
                    expected_seq=self.last_sequence + 1,
                    got_seq=sequence,
                    gap_size=gap,
                    frame_idx=self.frames_recorded - 1,
                    segment=self.assembler.current_segment,
                    running_drop_total=self.drops_seq_gap,
                    source="seq_gap",
                    startup_settling=settling_before,
                    mono_ns=message.mono_ns,
                )
            if self.last_sequence is None or sequence > self.last_sequence:
                self.last_sequence = sequence

        records = self.assembler.add_frame(message)
        return records, drop

    def check_count_shortfall(self, now_mono_ns: int) -> DropEvent | None:
        """Check for frame loss the v4l2 sequence counter cannot see.

        A shortfall with no matching sequence gap means the loss happened below
        the driver's own counter, so this is the only detector that can find it.

        The comparison is **cumulative, not per-second**. An independent
        per-second bucket looks correct but is not: capture jitter routinely
        puts 28 frames in one second and 32 in the next, and a per-second check
        reports the 28 as loss while silently discarding the 32. Measured in
        simulate mode that produced 35 phantom drops per camera over 60 s on
        cameras whose *average* rate was 30.02 fps -- a fabricated fault, which
        is exactly what this system must never do.

        Instead, the running deficit is
        ``expected_total - observed_total - drops_already_attributed``, and only
        the *growth* of that deficit beyond tolerance is reported. Jitter
        cancels out because a surplus second shrinks the deficit again; only
        sustained, genuine loss accumulates.

        Args:
            now_mono_ns: Current monotonic time.

        Returns:
            A drop event when new unaccounted loss is detected, else None.
        """
        if self.state != CameraState.RUNNING or self.is_settling:
            return None

        # Anchor the accounting at the end of the startup settling window, so
        # the GMSL link-lock transient never contaminates the deficit.
        if self._shortfall_anchor_mono_ns is None:
            self._shortfall_anchor_mono_ns = now_mono_ns
            self._shortfall_anchor_frames = self.frames_recorded
            self._shortfall_anchor_gaps = self.drops_seq_gap
            self._last_shortfall_check_ns = now_mono_ns
            return None

        if now_mono_ns - self._last_shortfall_check_ns < 1_000_000_000:
            return None
        self._last_shortfall_check_ns = now_mono_ns

        elapsed_ns = now_mono_ns - self._shortfall_anchor_mono_ns
        if elapsed_ns <= 0:
            return None

        expected_total = self.camera.framerate * elapsed_ns / 1_000_000_000
        observed_total = self.frames_recorded - self._shortfall_anchor_frames
        # Frames already explained by a sequence gap must not be counted twice.
        attributed = (self.drops_seq_gap - self._shortfall_anchor_gaps) + self.drops_count_shortfall
        deficit = expected_total - observed_total - attributed

        tolerance = self.config.detection.count_tolerance
        new_loss = int(deficit - tolerance)
        if new_loss < self.config.detection.min_shortfall_frames:
            return None

        self.drops_count_shortfall += new_loss
        return DropEvent(
            camera_id=self.camera.id,
            expected_seq=int(round(expected_total)),
            got_seq=observed_total,
            gap_size=new_loss,
            frame_idx=self.frames_recorded,
            segment=self.assembler.current_segment,
            running_drop_total=self.drops_total,
            source="count_shortfall",
            startup_settling=False,
            mono_ns=now_mono_ns,
        )

    def _trim_fps_window(self, now_mono_ns: int) -> None:
        """Drop fps samples older than 60 s."""
        cutoff = now_mono_ns - 60_000_000_000
        while self._fps_window and self._fps_window[0][0] < cutoff:
            self._fps_window.popleft()

    def fps_1s(self, now_mono_ns: int) -> float:
        """Frames per second over the trailing second."""
        cutoff = now_mono_ns - 1_000_000_000
        return float(sum(1 for ts in self._recent_frame_mono if ts >= cutoff))

    def fps_60s(self, now_mono_ns: int) -> float:
        """Frames per second averaged over the trailing minute."""
        self._trim_fps_window(now_mono_ns)
        if not self._fps_window:
            return 0.0
        span_ns = now_mono_ns - self._fps_window[0][0]
        if span_ns <= 0:
            return 0.0
        return len(self._fps_window) * 1e9 / span_ns

    def last_frame_age_ms(self, now_mono_ns: int) -> float | None:
        """Milliseconds since the last observed frame, or None if none yet."""
        if self.last_frame_mono_ns is None:
            return None
        return (now_mono_ns - self.last_frame_mono_ns) / 1e6

    def stats(self, now_mono_ns: int) -> dict[str, Any]:
        """Live per-camera statistics for ``status()`` and ``metrics.jsonl``."""
        return {
            "camera_id": self.camera.id,
            "state": self.state,
            "device": self.camera.device,
            "role": self.camera.role,
            "position": self.camera.position,
            "fps_1s": self.fps_1s(now_mono_ns),
            "fps_60s": round(self.fps_60s(now_mono_ns), 3),
            "frames_recorded": self.frames_recorded,
            "drops_total": self.drops_total,
            "drops_seq_gap": self.drops_seq_gap,
            "drops_count_shortfall": self.drops_count_shortfall,
            "drops_encoder_backlog": self.drops_encoder_backlog,
            "frames_encoded": self.frames_encoded,
            "startup_drops": self.startup_drops,
            "restarts": self.restarts,
            "last_frame_age_ms": self.last_frame_age_ms(now_mono_ns),
            "segment": self.assembler.current_segment,
            "negotiated_caps": self.negotiated_caps,
            "disabled_reason": self.disabled_reason,
        }

    def close(self) -> list[FrameRecord]:
        """Flush held frames and close the sidecar writer.

        Returns:
            Any frames released by the final flush, which the caller must still
            write before the writer is closed.
        """
        return self.assembler.flush()
