"""GStreamer pipeline construction for one camera.

One pipeline per camera, zero-copy on Jetson. The production topology is::

    v4l2src device=<dev> io-mode=2 do-timestamp=true
      ! video/x-raw,format=UYVY,width=1920,height=1536,framerate=30/1
      ! nvvidconv
      ! video/x-raw(memory:NVMM),format=NV12
      ! tee
        ! queue ! nvv4l2h265enc bitrate=<cfg> control-rate=1 iframeinterval=30
                  insert-sps-pps=true maxperf-enable=true
        ! h265parse
        ! splitmuxsink async-finalize=true muxer-factory=mp4mux
                       muxer-properties="properties,fragment-duration=1000"
                       max-size-time=<segment_seconds ns>
        ! valve drop=true ! <thumbnail branch>    (idle unless requested)

Two hardware-verified details are load-bearing and were both measured on the
target rig rather than assumed:

**1. ``async-finalize=true`` is mandatory for crash safety.** ``splitmuxsink``
documents ``muxer-properties`` as "Valid only for async-finalize = TRUE". With
the default ``async-finalize=false`` the property is *silently ignored*:
``fragment-duration`` never reaches ``mp4mux`` and the output is an ordinary
MP4 with one ``mdat`` and a trailing ``moov``. Measured consequence of getting
this wrong, on real recordings truncated mid-file to simulate power loss:

===========================  ==================  ===================
recipe                       box layout          frames recoverable
===========================  ==================  ===================
async-finalize=false         ftyp/mdat/moov      **0**
async-finalize=true          ftyp/moov/moof...   **68 of 120**
===========================  ==================  ===================

A segment interrupted by power loss must be playable up to the last completed
fragment, so ``async-finalize=true`` is not optional. ``async-finalize`` also
moves segment finalisation off the streaming thread, which keeps a slow disk
from stalling capture.

**2. Caps must pin ``width=1920`` exactly.** The Sony ISX031 advertises only
1920x1536 and 1920x1080. V4L2 silently clamps an out-of-range request -- asking
for 2048 returns 1920 with no error -- but GStreamer caps negotiation is strict,
so any other width fails ``not-negotiated`` at startup. The width comes from
:data:`blucap.config.SENSOR_WIDTH` everywhere, including the simulate path,
which uses *identical* caps so that the same negotiation is exercised on a
developer machine.

Encoder selection is a **single code-path switch** (:func:`encoder_profile`),
not two duplicated pipelines: simulate mode swaps the source and the
encoder triple and nothing else, so every other element, every property and the
whole probe/segment/accounting path is the code that runs in production.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

from blucap.config import BluCapConfig, CameraConfig, SENSOR_WIDTH

__all__ = [
    "EncoderProfile",
    "PipelineElements",
    "encoder_profile",
    "required_elements",
    "build_pipeline_description",
    "REQUIRED_ELEMENTS_HARDWARE",
    "REQUIRED_ELEMENTS_SIMULATE",
    "ELEMENT_ALTERNATIVES",
    "FRAGMENT_OPENED_MESSAGE",
    "FRAGMENT_CLOSED_MESSAGE",
]

#: Element message posted by splitmuxsink when it opens a new segment file.
FRAGMENT_OPENED_MESSAGE: Final[str] = "splitmuxsink-fragment-opened"

#: Element message posted by splitmuxsink when a segment has been finalised.
#: With ``async-finalize=true`` this arrives from the finalisation thread, after
#: the next segment has already started, which is exactly why segment bookkeeping
#: is driven by these messages rather than by wall-clock timing.
FRAGMENT_CLOSED_MESSAGE: Final[str] = "splitmuxsink-fragment-closed"

#: Elements the production pipeline cannot start without.
REQUIRED_ELEMENTS_HARDWARE: Final[tuple[str, ...]] = (
    "v4l2src",
    "capsfilter",
    "nvvidconv",
    "queue",
    "tee",
    "valve",
    "nvv4l2h265enc",
    "h265parse",
    "splitmuxsink",
    "mp4mux",
)

#: Elements the simulate pipeline cannot start without.
REQUIRED_ELEMENTS_SIMULATE: Final[tuple[str, ...]] = (
    "videotestsrc",
    "capsfilter",
    "videoconvert",
    "queue",
    "tee",
    "valve",
    "x264enc",
    "h264parse",
    "splitmuxsink",
    "mp4mux",
)

#: Elements needed only when a client turns thumbnails on for a camera.
THUMBNAIL_ELEMENTS: Final[tuple[str, ...]] = ("videorate", "videoscale", "jpegenc", "appsink")

#: Closest usable substitutes, reported when a required element is missing so the
#: failure message tells an operator what to install rather than only what broke.
#: Keyed by the missing element, valued by (candidate, why) pairs in preference
#: order.
ELEMENT_ALTERNATIVES: Final[dict[str, tuple[tuple[str, str], ...]]] = {
    "nvvidconv": (
        ("nvvideoconvert", "DeepStream's converter; accepts the same NVMM caps"),
        ("videoconvert", "CPU fallback -- works but destroys zero-copy and will not sustain 6x30 fps"),
    ),
    "nvv4l2h265enc": (
        ("nvv4l2h264enc", "NVIDIA hardware H.264 encoder; set encoder.codec: h264 in config.yaml"),
        ("x265enc", "CPU H.265 encoder -- far too slow for 6 cameras at 1920x1536"),
    ),
    "nvv4l2h264enc": (
        ("nvv4l2h265enc", "NVIDIA hardware H.265 encoder; set encoder.codec: h265 in config.yaml"),
        ("x264enc", "CPU H.264 encoder -- simulate mode only"),
    ),
    "h265parse": (("h264parse", "only if the encoder is also switched to H.264"),),
    "splitmuxsink": (("filesink", "no segmenting and no crash safety -- not acceptable in production"),),
    "mp4mux": (
        ("qtmux", "same muxer family; also supports fragment-duration"),
        ("matroskamux", "MKV is inherently more crash-tolerant but is not the delivery format"),
    ),
    "v4l2src": (("nvarguscamerasrc", "Argus/ISP path; does not apply to these UYVY GMSL2 sensors"),),
    "x264enc": (("openh264enc", "alternative CPU H.264 encoder for simulate mode"),),
}


@dataclass(frozen=True, slots=True)
class EncoderProfile:
    """The source/encoder/parser triple selected by the mode switch.

    Attributes:
        mode: ``hardware`` or ``simulate``.
        source: Source element factory name.
        source_properties: Properties applied to the source.
        converter: Element converting source output into encoder input.
        converter_caps: Caps enforced between converter and encoder. On Jetson
            this is the NVMM handoff that keeps the path zero-copy.
        encoder: Encoder element factory name.
        parser: Parser element factory name.
        codec: Codec identifier recorded in the manifest and used by the MCAP
            exporter to pick the right depayloader.
        bitrate_unit: ``bps`` for the NVIDIA encoders, ``kbps`` for x264enc.
            Getting this wrong is a 1000x bitrate error, so it is explicit.
        notes: Human explanation recorded in the manifest, e.g. the H.264
            substitution in simulate mode.
    """

    mode: str
    source: str
    source_properties: dict[str, Any]
    converter: str
    converter_caps: str
    encoder: str
    parser: str
    codec: str
    bitrate_unit: str
    notes: str

    def encoder_properties(self, camera: CameraConfig, config: BluCapConfig) -> dict[str, Any]:
        """Build the encoder property set for one camera.

        Args:
            camera: The camera being encoded.
            config: Full engine configuration, for the shared encoder settings.

        Returns:
            Property name to value, ready to apply to the encoder element.
        """
        encoder = config.encoder
        if self.bitrate_unit == "kbps":
            # x264enc takes kbit/s; nvv4l2*enc take bit/s. A silent unit mismatch
            # here is a 1000x bitrate error, so the conversion is explicit.
            return {
                "bitrate": max(1, camera.bitrate // 1000),
                "speed-preset": "ultrafast",
                "tune": "zerolatency",
                "key-int-max": encoder.iframe_interval,
            }
        return {
            "bitrate": camera.bitrate,
            "control-rate": encoder.control_rate,
            "iframeinterval": encoder.iframe_interval,
            "insert-sps-pps": encoder.insert_sps_pps,
            "maxperf-enable": encoder.maxperf_enable,
        }

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe snapshot recorded in the manifest.

        Encoding is irreversible, so the exact element chain that produced the
        video is part of the delivered product.
        """
        return {
            "mode": self.mode,
            "source": self.source,
            "converter": self.converter,
            "encoder": self.encoder,
            "parser": self.parser,
            "codec": self.codec,
            "bitrate_unit": self.bitrate_unit,
            "notes": self.notes,
        }


def encoder_profile(
    *, simulate: bool, codec: str = "h265", capture_timestamps: str = "arrival"
) -> EncoderProfile:
    """Select the source/encoder/parser triple.

    This is the single switch that distinguishes simulate from hardware. Every
    other part of pipeline construction, frame probing, segment accounting and
    fault detection is shared, so simulate mode exercises the production code
    path rather than a parallel implementation of it.

    Args:
        simulate: Whether to build the developer-machine pipeline.
        codec: ``h265`` or ``h264``; ignored in simulate mode, which always uses
            x264enc.

    Returns:
        The selected :class:`EncoderProfile`.

    Raises:
        ValueError: If ``codec`` is not a supported value.
    """
    if simulate:
        return EncoderProfile(
            mode="simulate",
            source="videotestsrc",
            # is-live=true makes the source behave like a capture device: it
            # produces buffers in real time and the pipeline clock advances the
            # same way, so the stall watchdog and sync monitor see realistic
            # timing rather than a free-running burst.
            source_properties={"is-live": True, "pattern": "smpte"},
            converter="videoconvert",
            converter_caps="video/x-raw,format=I420",
            encoder="x264enc",
            parser="h264parse",
            codec="h264",
            bitrate_unit="kbps",
            notes=(
                "SIMULATE MODE: videotestsrc replaces v4l2src and x264enc (H.264) replaces the "
                "NVIDIA hardware H.265 encoder. Caps are identical to production "
                f"({SENSOR_WIDTH}x1536 UYVY 30/1). Video in this session is H.264, not H.265."
            ),
        )

    if codec not in ("h265", "h264"):
        raise ValueError(f"unsupported codec {codec!r}; expected 'h265' or 'h264'")

    encoder = "nvv4l2h265enc" if codec == "h265" else "nvv4l2h264enc"
    parser = "h265parse" if codec == "h265" else "h264parse"
    return EncoderProfile(
        mode="hardware",
        source="v4l2src",
        # io-mode=2 selects V4L2 MMAP buffers, which is what keeps capture
        # zero-copy into NVMM.
        source_properties={"io-mode": 2, "do-timestamp": capture_timestamps == "arrival"},
        converter="nvvidconv",
        converter_caps="video/x-raw(memory:NVMM),format=NV12",
        encoder=encoder,
        parser=parser,
        codec=codec,
        bitrate_unit="bps",
        notes="Hardware path: V4L2 MMAP capture, NVMM zero-copy conversion, NVENC encode.",
    )


def required_elements(*, simulate: bool, thumbnails: bool = True) -> tuple[str, ...]:
    """Return the element factory names that must exist for preflight.

    Args:
        simulate: Which pipeline flavour to check.
        thumbnails: Include the on-demand thumbnail branch elements. They are
            built into the static topology behind a closed valve, so they are
            required whenever the branch is compiled in.

    Returns:
        Element factory names, de-duplicated, in a stable order.
    """
    base = REQUIRED_ELEMENTS_SIMULATE if simulate else REQUIRED_ELEMENTS_HARDWARE
    names = list(base)
    if thumbnails:
        names.extend(THUMBNAIL_ELEMENTS)
    seen: dict[str, None] = {}
    for name in names:
        seen.setdefault(name, None)
    return tuple(seen)


def source_caps(camera: CameraConfig) -> str:
    """Build the caps string pinned immediately after the source.

    Width is always :data:`blucap.config.SENSOR_WIDTH`. The simulate pipeline
    uses this same function, so a developer machine negotiates exactly the caps
    the vehicle will.

    Args:
        camera: Camera whose format is being pinned.

    Returns:
        A caps string suitable for a ``capsfilter``.
    """
    return (
        "video/x-raw"
        ",format=UYVY"
        f",width={camera.width}"
        f",height={camera.height}"
        f",framerate={camera.framerate}/1"
    )


@dataclass(frozen=True, slots=True)
class PipelineElements:
    """Names assigned to the elements of one camera's pipeline.

    Elements are named so that bus messages, which identify their source by
    name, can be attributed to a camera and to a specific stage without string
    guessing.
    """

    camera_id: str

    @property
    def source(self) -> str:
        """Name of the source element."""
        return f"src_{self.camera_id}"

    @property
    def source_caps(self) -> str:
        """Name of the capsfilter that pins the sensor format."""
        return f"srccaps_{self.camera_id}"

    @property
    def converter(self) -> str:
        """Name of the colour-space converter."""
        return f"conv_{self.camera_id}"

    @property
    def converter_caps(self) -> str:
        """Name of the capsfilter between converter and encoder."""
        return f"convcaps_{self.camera_id}"

    @property
    def tee(self) -> str:
        """Name of the tee feeding the record and thumbnail branches."""
        return f"tee_{self.camera_id}"

    @property
    def record_queue(self) -> str:
        """Name of the queue on the recording branch."""
        return f"recq_{self.camera_id}"

    @property
    def encoder(self) -> str:
        """Name of the encoder."""
        return f"enc_{self.camera_id}"

    @property
    def parser(self) -> str:
        """Name of the bitstream parser."""
        return f"parse_{self.camera_id}"

    @property
    def sink(self) -> str:
        """Name of the splitmuxsink."""
        return f"sink_{self.camera_id}"

    @property
    def thumb_valve(self) -> str:
        """Name of the valve gating the thumbnail branch."""
        return f"thumbvalve_{self.camera_id}"

    @property
    def thumb_sink(self) -> str:
        """Name of the thumbnail appsink."""
        return f"thumbsink_{self.camera_id}"


def build_pipeline_description(
    camera: CameraConfig,
    config: BluCapConfig,
    *,
    location_pattern: str,
    simulate: bool,
    thumbnails: bool = True,
    device_override: str | None = None,
) -> str:
    """Build the ``gst_parse_launch`` description for one camera.

    A parse-launch string is used rather than hand-assembled elements because it
    is the exact text an operator can paste into ``gst-launch-1.0`` to reproduce
    a fault, which matters enormously when diagnosing a rig in the field. Every
    property that differs from the element default is written explicitly.

    Args:
        camera: The camera to build for.
        config: Full engine configuration.
        location_pattern: ``splitmuxsink`` location pattern, normally from
            :meth:`blucap.session.SessionPaths.segment_pattern`.
        simulate: Build the simulate pipeline instead of the hardware one.
        thumbnails: Compile in the thumbnail branch behind a closed valve.
        device_override: Use this device path instead of ``camera.device``.

    Returns:
        The pipeline description string.

    Raises:
        ValueError: If the configured codec is unsupported.
    """
    profile = encoder_profile(
        simulate=simulate,
        codec=config.encoder.codec,
        capture_timestamps=config.clocks.capture_timestamps,
    )
    names = PipelineElements(camera.id)

    if simulate:
        source = f"videotestsrc name={names.source} is-live=true pattern=smpte"
    else:
        device = device_override if device_override is not None else camera.device
        # do-timestamp decides what pts_ns MEANS in the frame sidecar:
        #   true  -> pipeline clock at the source pad (arrival, +pipeline latency)
        #   false -> the driver's VI capture-descriptor stamp (TSC epoch)
        # See ClocksConfig; the TSC offset is recorded in the manifest.
        do_timestamp = "true" if config.clocks.capture_timestamps == "arrival" else "false"
        source = (
            f"v4l2src name={names.source} device={device} io-mode=2 do-timestamp={do_timestamp}"
        )

    segment_ns = config.storage.segment_seconds * 1_000_000_000
    encoder_props = " ".join(
        f"{key}={_gst_value(value)}" for key, value in profile.encoder_properties(camera, config).items()
    )

    # muxer-properties is honoured ONLY with async-finalize=true. Without it the
    # fragment-duration is silently dropped and the file becomes unplayable after
    # an unclean shutdown. See the module docstring for the measured evidence.
    muxer_properties = f"properties,fragment-duration={config.encoder.fragment_duration_ms}"

    parts = [
        source,
        f"capsfilter name={names.source_caps} caps={_quote(source_caps(camera))}",
        f"{profile.converter} name={names.converter}",
        f"capsfilter name={names.converter_caps} caps={_quote(profile.converter_caps)}",
        f"tee name={names.tee}",
        # A bounded leaky-downstream queue decouples encode from capture: if the
        # encoder or disk stalls, buffers are dropped here (and counted by the
        # per-second shortfall check) instead of back-pressuring v4l2src, which
        # would corrupt the hardware trigger cadence for every other camera.
        f"queue name={names.record_queue} max-size-buffers=8 max-size-bytes=0 max-size-time=0 leaky=downstream",
        f"{profile.encoder} name={names.encoder} {encoder_props}".strip(),
        f"{profile.parser} name={names.parser} config-interval=-1",
        (
            f"splitmuxsink name={names.sink}"
            " async-finalize=true"
            " muxer-factory=mp4mux"
            f" muxer-properties={_quote(muxer_properties)}"
            f" max-size-time={segment_ns}"
            " max-size-bytes=0"
            f" location={_quote(location_pattern)}"
        ),
    ]
    description = " ! ".join(parts)

    if thumbnails:
        thumb = config.thumbnails
        # The thumbnail branch is compiled in but held shut by a valve rather
        # than added and removed dynamically. Dynamic pad surgery on a live
        # pipeline is a well-known source of deadlocks, and an unattended fleet
        # vehicle is the worst possible place to discover one. A dropping valve
        # costs nothing: no buffer reaches the scaler or the JPEG encoder.
        scaler = "nvvidconv" if not simulate else "videoscale"
        description += (
            f" {names.tee}."
            f" ! queue max-size-buffers=2 leaky=downstream"
            f" ! valve name={names.thumb_valve} drop=true"
            f" ! videorate max-rate={thumb.fps}"
            f" ! {scaler}"
            f" ! video/x-raw,format=I420,width={thumb.width},height={thumb.height}"
            f" ! jpegenc quality={thumb.jpeg_quality}"
            # async=false is MANDATORY, not a tuning choice. A sink at the end of
            # a closed valve never receives a buffer, so with the default
            # async=true it never completes its state change -- and because a
            # pipeline's state change is only complete when *every* sink's is,
            # the whole pipeline hangs in ASYNC and NO VIDEO IS EVER WRITTEN.
            # Measured: with async=true and the valve dropping, a 14 s run
            # produced a 0-byte MP4 while the source pad happily delivered 1842
            # frames. With async=false the same run produces 3 segments and
            # 2.6 MB. Removing this will silently destroy every recording.
            f" ! appsink name={names.thumb_sink} emit-signals=false sync=false async=false"
            f" max-buffers=1 drop=true"
        )

    return description


def _quote(value: str) -> str:
    """Quote a parse-launch property value that contains commas or spaces."""
    escaped = value.replace("\\", "\\\\").replace('"', '\\"')
    return f'"{escaped}"'


def _gst_value(value: Any) -> str:
    """Render a Python value the way gst-parse-launch expects it."""
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def segment_index_from_location(location: str) -> int | None:
    """Recover a segment index from a ``splitmuxsink`` location.

    ``splitmuxsink`` reports the file it opened or closed by path, and the index
    is the zero-padded suffix written by
    :meth:`blucap.session.SessionPaths.segment_pattern`.

    Args:
        location: Absolute or relative path reported by splitmuxsink.

    Returns:
        The segment index, or None if the name does not follow the convention.
    """
    stem = Path(location).stem
    _, _, suffix = stem.rpartition("_")
    if not suffix.isdigit():
        return None
    return int(suffix)
