"""Remux a recorded session into a single MCAP file for Foxglove Studio.

Why this exists
---------------
The delivered product of a session is the encoded bitstream. Re-encoding it for
a viewer would be both slow (six 1920x1536 streams) and lossy, and it would mean
the file the annotation team looks at is *not* the file that was recorded. This
exporter therefore **copies access units verbatim**: ``qtdemux`` unwraps the
MP4, ``h26xparse`` converts to Annex B with ``config-interval=-1`` so every
keyframe carries its own parameter sets, and the resulting bytes are placed in
an MCAP message untouched. No decoder is instantiated at any point.

Why the timestamps come from the sidecar
----------------------------------------
The MP4 carries encoder presentation timestamps, which start at zero and say
nothing about when the sensor exposed. The per-frame sidecar written by the
engine (:mod:`blucap.sidecar`) records ``CLOCK_REALTIME`` sampled on the
``v4l2src`` source pad, upstream of conversion and encoding. That is the only
timestamp in the session that can be joined against other data sources, so it
is what becomes the MCAP ``log_time`` and ``publish_time``. The Nth access unit
of a segment is paired with the Nth sidecar row of that segment; the encoder is
configured with no B-frames, so demux order is capture order.

If the two counts disagree -- a truncated segment from a killed engine, or a
sidecar that lost its last buffered rows -- the pairing is still done for as
many frames as exist and the discrepancy is reported in
:attr:`ExportResult.warnings`, naming the camera, the segment and both counts.
Nothing is ever silently dropped, and no timestamp is ever invented.

Why JSON and not protobuf
-------------------------
The channel schema is the real ``foxglove.CompressedVideo`` JSON Schema and the
messages are JSON with the access unit base64-encoded, which is exactly how the
Foxglove JSON encoding carries a protobuf ``bytes`` field. Studio opens the file
with no protobuf descriptor and no blucap-specific plugin, and the exporter
needs no code generation step on the target.

Output shape
------------
One MCAP file per session, chunked and ZSTD-compressed (the mcap writer's
defaults). Compression is worth the CPU even though the payload is already an
encoded bitstream: base64 inflates every access unit by 4/3, and ZSTD recovers
most of that expansion, so the MCAP lands close to the size of the source MP4s
rather than a third larger.
"""

from __future__ import annotations

import base64
import json
import os
import re
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING, Any, Final

from blucap.clocks import mono_ns, real_ns
from blucap.manifest import MANIFEST_FILENAME
from blucap.session import SYNC_REPORT_FILENAME, utc_iso
from blucap.sidecar import FrameRecord, read_sidecar, sidecar_filename
from blucap.version import MANIFEST_SCHEMA_VERSION, __version__

if TYPE_CHECKING:  # pragma: no cover - import cycle avoidance for type checking only
    from mcap.writer import Writer

__all__ = [
    "MCAP_EXPORT_SCHEMA_VERSION",
    "SCHEMA_NAME",
    "SCHEMA_ENCODING",
    "MESSAGE_ENCODING",
    "TOPIC_TEMPLATE",
    "METADATA_RECORD_NAME",
    "RESULT_METADATA_RECORD_NAME",
    "COMPRESSED_VIDEO_JSONSCHEMA",
    "ExportError",
    "GstDemuxError",
    "ExportResult",
    "export_session",
]

#: Schema version of the MCAP artefact itself: the topic naming, the channel
#: schema and the layout of the embedded ``blucap`` metadata record. Bump it if
#: any of those change. It lives here rather than in :mod:`blucap.version`
#: because the MCAP export is an optional deliverable, produced offline, and is
#: not part of the recording path's on-disk contract.
MCAP_EXPORT_SCHEMA_VERSION: Final[int] = 1

#: Foxglove's well-known schema name. Studio keys its video panel off this.
SCHEMA_NAME: Final[str] = "foxglove.CompressedVideo"

#: Schema and message encodings understood by Studio without any plugin.
SCHEMA_ENCODING: Final[str] = "jsonschema"
MESSAGE_ENCODING: Final[str] = "json"

#: One topic per camera. The camera id is the same one used in filenames, in
#: ``events.ndjson`` and in the manifest, so a topic name is directly traceable.
TOPIC_TEMPLATE: Final[str] = "/camera/{camera_id}"

#: Topic for a GNSS receiver's navigation solutions. ``foxglove.LocationFix`` is
#: what Studio's Map panel keys off, so the name must match exactly.
GNSS_TOPIC_TEMPLATE: Final[str] = "/gnss/{sensor_id}"

#: Topic for an IMU's inertial samples.
IMU_TOPIC_TEMPLATE: Final[str] = "/imu/{sensor_id}"

#: Topic for the clock-fit time series. Without this the timing uncertainty
#: exists only in JSON nobody opens; as a topic it is plottable next to the data
#: it describes.
TIMEFIT_TOPIC_TEMPLATE: Final[str] = "/timefit/{sensor_id}"

#: Schemas for the sensor topics, embedded verbatim for the same reason
#: :data:`COMPRESSED_VIDEO_JSONSCHEMA` is: the exported file must be
#: self-describing and must not require a schema package on the exporting
#: machine or the consuming one.
#:
#: ``foxglove.LocationFix`` is a real Foxglove schema and is reproduced exactly.
#: ``sensor_msgs/msg/Imu`` is **not**: there is no official JSON Schema for the
#: ROS message, and registering ``ros2msg`` encoding would force CDR
#: serialisation and a real dependency. The schema below is hand-written to
#: carry the exact ROS field names, because that name is what Studio and every
#: ROS-adjacent tool dispatch on. It is our schema describing their layout, and
#: saying so here is the point.
SENSOR_SCHEMAS: Final[dict[str, dict[str, Any]]] = {
    "foxglove.LocationFix": {
        "type": "object",
        "title": "foxglove.LocationFix",
        "description": "A navigation satellite fix for any Global Navigation Satellite System.",
        "properties": {
            "timestamp": {
                "type": "object",
                "title": "time",
                "properties": {
                    "sec": {"type": "integer", "minimum": 0},
                    "nsec": {"type": "integer", "minimum": 0, "maximum": 999999999},
                },
            },
            "frame_id": {"type": "string"},
            "latitude": {"type": "number", "description": "Latitude in degrees"},
            "longitude": {"type": "number", "description": "Longitude in degrees"},
            "altitude": {"type": "number", "description": "Altitude in metres"},
            "position_covariance": {
                "type": "array",
                "items": {"type": "number"},
                "minItems": 9,
                "maxItems": 9,
                "description": "Row-major covariance about the east, north and up axes",
            },
            "position_covariance_type": {
                "type": "integer",
                "description": "0 unknown, 1 approximated, 2 diagonal known, 3 known",
            },
        },
    },
    "sensor_msgs/msg/Imu": {
        "type": "object",
        "title": "sensor_msgs/msg/Imu",
        "description": (
            "Inertial measurement. Hand-written JSON Schema carrying the ROS field "
            "names; not generated from the ROS interface definition."
        ),
        "properties": {
            "header": {
                "type": "object",
                "properties": {
                    "stamp": {
                        "type": "object",
                        "properties": {
                            "sec": {"type": "integer"},
                            "nanosec": {"type": "integer"},
                        },
                    },
                    "frame_id": {"type": "string"},
                },
            },
            "orientation": {
                "type": "object",
                "properties": {
                    "x": {"type": "number"}, "y": {"type": "number"},
                    "z": {"type": "number"}, "w": {"type": "number"},
                },
            },
            "orientation_covariance": {
                "type": "array", "items": {"type": "number"}, "minItems": 9, "maxItems": 9,
                "description": "First element -1 means the orientation is not reported",
            },
            "angular_velocity": {
                "type": "object",
                "properties": {
                    "x": {"type": "number"}, "y": {"type": "number"}, "z": {"type": "number"},
                },
            },
            "angular_velocity_covariance": {
                "type": "array", "items": {"type": "number"}, "minItems": 9, "maxItems": 9,
                "description": "First element -1 means the covariance is unknown",
            },
            "linear_acceleration": {
                "type": "object",
                "properties": {
                    "x": {"type": "number"}, "y": {"type": "number"}, "z": {"type": "number"},
                },
            },
            "linear_acceleration_covariance": {
                "type": "array", "items": {"type": "number"}, "minItems": 9, "maxItems": 9,
                "description": "First element -1 means the covariance is unknown",
            },
        },
    },
    "blucap.TimeFit": {
        "type": "object",
        "title": "blucap.TimeFit",
        "description": (
            "How a sensor's own counter maps onto CLOCK_MONOTONIC, with its measured "
            "uncertainty. Every estimate is null until the fit converges; null never "
            "means zero."
        ),
        "properties": {
            "timestamp": {
                "type": "object",
                "properties": {
                    "sec": {"type": "integer"}, "nsec": {"type": "integer"},
                },
            },
            "sensor_id": {"type": "string"},
            "fit_epoch": {"type": "integer"},
            "converged": {"type": "boolean"},
            "unmeasurable_reason": {"type": ["string", "null"]},
            "drift_ppm": {"type": ["number", "null"]},
            "drift_ppm_ci68_low": {"type": ["number", "null"]},
            "drift_ppm_ci68_high": {"type": ["number", "null"]},
            "offset_ns": {"type": ["number", "null"]},
            "offset_is_upper_bound": {
                "type": "boolean",
                "description": (
                    "True while no PPS anchor exists: transport latency is strictly "
                    "positive and unmeasured, so the fitted offset is later than truth."
                ),
            },
            "residual_p50_ns": {"type": ["number", "null"]},
            "residual_p95_ns": {"type": ["number", "null"]},
            "anchors": {"type": "integer"},
        },
    },
}

#: Metadata record carrying the session's provenance, written before any
#: message so that even an export interrupted by power loss identifies itself.
METADATA_RECORD_NAME: Final[str] = "blucap"

#: Metadata record carrying the outcome of the export, written last.
RESULT_METADATA_RECORD_NAME: Final[str] = "blucap_export_result"

#: The real ``foxglove.CompressedVideo`` JSON Schema, embedded verbatim so the
#: MCAP is self-describing and does not depend on the Foxglove schema packages
#: being installed on the exporting machine.
COMPRESSED_VIDEO_JSONSCHEMA: Final[dict[str, Any]] = {
    "title": "foxglove.CompressedVideo",
    "description": "A single frame of a compressed video bitstream",
    "$comment": "Generated by https://github.com/foxglove/foxglove-sdk",
    "type": "object",
    "properties": {
        "timestamp": {
            "title": "timestamp",
            "type": "object",
            "properties": {
                "sec": {"type": "integer", "minimum": 0},
                "nsec": {"type": "integer", "minimum": 0, "maximum": 999999999},
            },
            "description": "Timestamp of video frame",
        },
        "frame_id": {
            "type": "string",
            "description": (
                "Frame of reference for the video.\n\nThe origin of the frame is the optical center "
                "of the camera. +x points to the right in the video, +y points down, and +z points "
                "into the plane of the video."
            ),
        },
        "data": {
            "type": "string",
            "contentEncoding": "base64",
            "description": (
                "Compressed video frame data.\n\nFor packet-based video codecs this data must begin "
                "and end on packet boundaries (no partial packets), and must contain enough video "
                "packets to decode exactly one image (either a keyframe or delta frame). Note: "
                "Foxglove does not support video streams that include B frames because they require "
                "lookahead.\n\nSpecifically, the requirements for different `format` values are:\n\n"
                "- `h264`\n  - Use Annex B formatted data\n  - Each CompressedVideo message should "
                "contain enough NAL units to decode exactly one video frame\n  - Each message "
                "containing a key frame (IDR) must also include a SPS NAL unit\n\n- `h265` (HEVC)\n"
                "  - Use Annex B formatted data\n  - Each CompressedVideo message should contain "
                "enough NAL units to decode exactly one video frame\n  - Each message containing a "
                "keyframe (IRAP) must also include relevant VPS/SPS/PPS NAL units\n\n- `vp9`\n"
                "  - Each CompressedVideo message should contain exactly one video frame\n\n- `av1`\n"
                "  - Each CompressedVideo message should contain enough OBUs to decode exactly one "
                "video frame\n"
            ),
        },
        "format": {
            "type": "string",
            "description": (
                "Video format.\n\nSupported values: `h264`, `h265`, `vp9`, `av1`.\n\nNote: compressed "
                "video support is subject to hardware limitations and patent licensing, so not all "
                "encodings may be supported on all platforms."
            ),
        },
    },
}

#: Codecs this exporter can copy. The rig records H.265; simulate mode
#: substitutes H.264 and records that substitution in the manifest.
_SUPPORTED_CODECS: Final[tuple[str, ...]] = ("h265", "h264")

#: Parser element and caps media type per codec. ``config-interval=-1`` makes
#: the parser repeat VPS/SPS/PPS in front of every keyframe, which is what
#: Foxglove requires of each IDR/IRAP message.
_PARSER_ELEMENT: Final[dict[str, str]] = {"h265": "h265parse", "h264": "h264parse"}
_PARSER_CAPS: Final[dict[str, str]] = {"h265": "video/x-h265", "h264": "video/x-h264"}

#: Manifest keys inspected, in order, to learn which codec was actually used.
_CODEC_KEYS: Final[tuple[str, ...]] = ("codec", "effective_codec", "actual_codec", "substituted_codec")

#: Bound the appsink queue so a slow writer cannot pull a whole 60 s segment of
#: 25 Mbit/s video into RAM; the demuxer blocks instead.
_APPSINK_MAX_BUFFERS: Final[int] = 32

#: How long one ``try_pull_sample`` waits before the loop re-examines the bus.
#: A blocking ``pull_sample`` would hang forever on a stream error, because a
#: pipeline that errors out never posts EOS.
_PULL_TIMEOUT_S: Final[float] = 1.0

#: Give up on a segment that produces neither a buffer, an error nor EOS for
#: this long. Reaching it means a wedged demuxer, not a short file. The elapsed
#: time is *measured* on CLOCK_MONOTONIC rather than accumulated from
#: :data:`_PULL_TIMEOUT_S`, because ``try_pull_sample`` returns early whenever
#: the appsink is flushing and a warning that reports an assumed duration as a
#: measured one is worse than no warning at all.
_STALL_TIMEOUT_S: Final[float] = 20.0

#: MCAP's ``sequence`` field is a uint32.
_SEQUENCE_MODULUS: Final[int] = 1 << 32

#: A camera id is a single path component under the session root. This is the
#: same contract :class:`blucap.config.CameraConfig` enforces on ``id``; the
#: exporter re-checks it because a session directory can arrive from removable
#: media, and a manifest is untrusted input the moment it leaves the rig that
#: wrote it. Anything else would let ``camera_id`` steer a file read -- and a
#: topic name -- outside the session.
_CAMERA_ID_RE: Final[re.Pattern[str]] = re.compile(r"^[A-Za-z0-9_-]{1,64}$")

#: Sensor ids become path components too, and a manifest is untrusted input
#: the moment it leaves the rig that wrote it.
_SENSOR_ID_RE: Final[re.Pattern[str]] = re.compile(r"^[A-Za-z0-9_-]{1,64}$")

#: Cached GObject-Introspection modules; loading them costs typelib parsing and
#: ``Gst.init`` must happen exactly once per process.
_GST_BINDINGS: tuple[ModuleType, ModuleType, ModuleType] | None = None


class ExportError(Exception):
    """Raised when a session cannot be exported at all.

    Reserved for conditions that make the whole export meaningless -- no
    manifest, unreadable manifest, missing GStreamer or ``mcap`` support,
    unwritable output. Partial or damaged *data* never raises: it is reported
    through :attr:`ExportResult.warnings`.
    """


class GstDemuxError(ExportError):
    """A GStreamer bus ``ERROR`` while demuxing one segment.

    Carries the failing element's name because "which element failed" is the
    first question asked of a pipeline fault, and GStreamer's own message text
    ("Internal data stream error") rarely answers it.

    Attributes:
        path: The MP4 being demuxed.
        element: Name of the element that posted the error.
        reason: The ``GError`` message.
        debug: GStreamer's debug string, which carries the source location.
        units_recovered: Access units successfully pulled before the failure.
    """

    def __init__(
        self,
        *,
        path: Path,
        element: str,
        reason: str,
        debug: str | None = None,
        units_recovered: int = 0,
    ) -> None:
        """Build a demux error.

        Args:
            path: The MP4 being demuxed.
            element: Name of the element that posted the error.
            reason: The ``GError`` message.
            debug: GStreamer's debug string, if any.
            units_recovered: Access units already pulled when this was raised.
        """
        detail = f"{path}: element {element!r}: {reason}"
        if debug:
            detail = f"{detail} [{debug}]"
        super().__init__(detail)
        self.path = path
        self.element = element
        self.reason = reason
        self.debug = debug
        self.units_recovered = units_recovered


@dataclass(frozen=True, slots=True)
class ExportResult:
    """Outcome of one :func:`export_session` call.

    Attributes:
        output_path: The MCAP file that was written.
        per_camera_messages: Messages written per camera id. A camera that was
            considered but contributed nothing appears with ``0`` rather than
            being omitted, so the caller can tell "no frames" from "not asked
            for".
        total_messages: Sum of :attr:`per_camera_messages`.
        duration_s: Wall-clock duration of the export, measured on
            ``CLOCK_MONOTONIC``.
        warnings: Human-readable descriptions of every compromise made --
            missing files, count mismatches, demux failures. Empty means the
            export was complete and exact.
    """

    output_path: Path
    per_camera_messages: dict[str, int]
    #: Messages written per sensor id. Empty for a camera-only session.
    per_sensor_messages: dict[str, int]
    total_messages: int
    duration_s: float
    warnings: list[str]

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe form, as returned by the CLI and the control API."""
        return {
            "output_path": str(self.output_path),
            "per_camera_messages": dict(self.per_camera_messages),
            "per_sensor_messages": dict(self.per_sensor_messages),
            "total_messages": self.total_messages,
            "duration_s": self.duration_s,
            "warnings": list(self.warnings),
            "complete": not self.warnings,
        }


@dataclass(frozen=True, slots=True)
class _SegmentPlan:
    """One segment to remux.

    Attributes:
        camera_id: Owning camera.
        index: Zero-based segment number.
        media: Absolute path to the MP4.
        sidecar: Absolute path to the matching per-frame CSV.
        in_manifest: False when the segment was found on disk but not listed in
            the manifest, which happens when the engine died before saving.
    """

    camera_id: str
    index: int
    media: Path
    sidecar: Path
    in_manifest: bool


def _load_gst() -> tuple[ModuleType, ModuleType, ModuleType]:
    """Import and initialise the GStreamer Python bindings.

    ``python3-gi`` and the GStreamer typelibs are system packages on JetPack --
    pip cannot install the NVIDIA-patched stack -- so the import is deferred to
    call time and its failure is reported as an actionable
    :class:`ExportError` rather than an ``ImportError`` at module import. That
    also keeps :mod:`blucap.export` importable on a machine that only needs the
    result types.

    Returns:
        The ``Gst``, ``GstApp`` and ``GLib`` modules, with ``Gst`` initialised.

    Raises:
        ExportError: If the bindings or typelibs are not installed, or if
            ``Gst.init`` fails.
    """
    global _GST_BINDINGS
    if _GST_BINDINGS is not None:
        return _GST_BINDINGS
    try:
        import gi

        gi.require_version("Gst", "1.0")
        gi.require_version("GstApp", "1.0")
        from gi.repository import GLib, Gst, GstApp
    except (ImportError, ValueError) as exc:
        raise ExportError(
            "GStreamer Python bindings are unavailable: "
            f"{exc}. Install the system packages python3-gi, gir1.2-gst-plugins-base-1.0 "
            "and gstreamer1.0-plugins-good; they cannot be installed with pip."
        ) from exc
    try:
        Gst.init(None)
    except Exception as exc:  # pragma: no cover - Gst.init failing is a broken install
        raise ExportError(f"Gst.init failed: {exc}") from exc
    _GST_BINDINGS = (Gst, GstApp, GLib)
    return _GST_BINDINGS


def _load_mcap() -> tuple[type[Writer], Any]:
    """Import the ``mcap`` writer.

    ``mcap`` is an optional extra (``pip install blucap[mcap]``) because the
    recording engine has no use for it; only the offline export does. Importing
    it lazily means a rig without the extra still imports this module cleanly
    and fails with an instruction instead of a traceback.

    Returns:
        The ``Writer`` class and the ``CompressionType`` enum.

    Raises:
        ExportError: If the package is not installed.
    """
    try:
        from mcap.writer import CompressionType, Writer
    except ImportError as exc:
        raise ExportError(
            f"the 'mcap' package is required to export MCAP files: {exc}. Install it with "
            "'pip install blucap[mcap]'."
        ) from exc
    return Writer, CompressionType


def _read_text(path: Path) -> str | None:
    """Read a UTF-8 file, returning None if it is absent or unreadable.

    Used for the manifest and the sync report. An unreadable optional artefact
    must be recorded as absent, never guessed at.
    """
    try:
        return path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return None


def _relative(session_dir: Path, path: Path) -> str:
    """Render a path relative to the session root for warning messages."""
    try:
        return str(path.relative_to(session_dir))
    except ValueError:
        return str(path)


def _discard(path: Path) -> None:
    """Delete a file, ignoring every failure.

    Used only on cleanup paths. An error while removing a half-written file
    must never replace the exception that made the file half-written.
    """
    try:
        path.unlink(missing_ok=True)
    except OSError:
        pass


def _is_safe_camera_id(camera_id: object) -> bool:
    """Whether a manifest camera id may be used as a path component and a topic.

    :class:`blucap.config.CameraConfig` already constrains ``id`` to
    ``[A-Za-z0-9_-]``, but the exporter reads manifests that may have travelled
    on removable media, so it re-checks rather than trusting. An id containing
    ``/`` or ``..`` would otherwise steer both a file read and an MCAP topic
    name outside the session.

    Args:
        camera_id: The value found in the manifest, of unknown type.

    Returns:
        True when the id is a single, filesystem-safe path component.
    """
    return isinstance(camera_id, str) and _CAMERA_ID_RE.match(camera_id) is not None


def _safe_join(session_dir: Path, relative: str) -> Path | None:
    """Resolve a manifest-relative path, refusing anything outside the session.

    A session directory can arrive from removable media, so a ``path`` field of
    ``../../etc/shadow`` must not be followed even though this process only
    reads.

    Args:
        session_dir: Session root.
        relative: The manifest's session-relative path.

    Returns:
        The resolved absolute path, or None when it escapes the session root or
        cannot be resolved at all (a symlink loop, for instance).
    """
    try:
        candidate = (session_dir / relative).resolve()
        root = session_dir.resolve()
    except OSError:
        return None
    if candidate == root or root in candidate.parents:
        return candidate
    return None


def _codec_for_session(document: dict[str, Any]) -> tuple[str, list[str]]:
    """Determine which codec the session was recorded with.

    The codec is read from the manifest's encoder snapshot, never inferred from
    a filename: an ``.mp4`` says nothing about what is inside it, and simulate
    mode substitutes H.264 for the hardware H.265 encoder precisely so that the
    substitution is recorded rather than assumed.

    Args:
        document: Parsed ``manifest.json``.

    Returns:
        The codec (``h265`` or ``h264``) and any warnings raised while
        determining it.
    """
    warnings: list[str] = []
    encoder = document.get("encoder")
    if isinstance(encoder, dict):
        for key in _CODEC_KEYS:
            if key not in encoder:
                continue
            value = encoder[key]
            if isinstance(value, str) and value.strip().lower() in _SUPPORTED_CODECS:
                return value.strip().lower(), warnings
            warnings.append(
                f"manifest encoder.{key} is {value!r}, which is not one of "
                f"{list(_SUPPORTED_CODECS)}; ignoring it"
            )
    mode = str(document.get("mode") or "unknown")
    fallback = "h264" if mode == "simulate" else "h265"
    warnings.append(
        f"manifest records no usable encoder codec; assuming {fallback} because the session mode "
        f"is {mode!r}. If the export is unplayable the manifest's encoder snapshot is wrong."
    )
    return fallback, warnings


def _camera_order(session_dir: Path, document: dict[str, Any]) -> tuple[list[str], list[str]]:
    """List the session's cameras in a stable, meaningful order.

    Config order is preserved where the manifest provides it, because that is
    the order an operator sees in the GUI. Cameras that appear only in the
    segment list or only on disk are appended, so a manifest damaged by a crash
    never hides recorded video.

    Ids that are not filesystem-safe are dropped rather than followed: they
    would otherwise become both a path component under the session root and an
    MCAP topic name.

    Args:
        session_dir: Session root.
        document: Parsed ``manifest.json``.

    Returns:
        The accepted camera ids in order, and one warning per rejected id.
    """
    order: list[str] = []
    rejected: list[str] = []
    warnings: list[str] = []

    def add(name: object) -> None:
        """Append a camera id if it is safe, new, and worth publishing."""
        if not _is_safe_camera_id(name):
            if isinstance(name, str) and name not in rejected:
                rejected.append(name)
                warnings.append(
                    f"{MANIFEST_FILENAME} names a camera {name!r} that is not a valid camera id "
                    f"(expected {_CAMERA_ID_RE.pattern}); refusing to read or publish it"
                )
            return
        assert isinstance(name, str)  # narrowed by _is_safe_camera_id
        if name not in order:
            order.append(name)

    for source_key in ("cameras", "per_camera_totals"):
        source = document.get(source_key)
        if isinstance(source, dict):
            for name in source:
                add(name)
    segments = document.get("segments")
    if isinstance(segments, list):
        for record in segments:
            if isinstance(record, dict):
                add(record.get("camera_id"))
    try:
        entries = sorted(session_dir.iterdir())
    except OSError:
        entries = []
    for entry in entries:
        # Names read off the filesystem cannot traverse, but they still have to
        # pass the id contract to become a topic.
        if not _is_safe_camera_id(entry.name):
            continue
        try:
            if entry.is_dir() and any(entry.glob(f"{entry.name}_*.mp4")):
                add(entry.name)
        except OSError:
            continue
    return order, warnings


def _segment_index_from_name(camera_id: str, name: str) -> int | None:
    """Recover a segment index from ``<cam>_00007.mp4``, or None if it is not one.

    ``splitmuxsink`` writes ``%05d``, so only ASCII digits can be a real index.
    ``str.isdigit`` is deliberately not trusted on its own: it is True for
    characters such as ``U+00B2`` that ``int`` then refuses, which would turn a
    stray filename in a camera directory into an unhandled ``ValueError``.

    Args:
        camera_id: Owning camera, already validated as a safe path component.
        name: Basename found in the camera directory.

    Returns:
        The segment index, or None if the name is not a segment of this camera.
    """
    prefix = f"{camera_id}_"
    if not name.startswith(prefix) or not name.endswith(".mp4"):
        return None
    digits = name[len(prefix) : -len(".mp4")]
    if not digits.isascii() or not digits.isdigit():
        return None
    return int(digits)


def _plan_segments(
    session_dir: Path, document: dict[str, Any], cameras: Sequence[str] | None
) -> tuple[dict[str, list[_SegmentPlan]], list[str]]:
    """Work out which files to remux, for which cameras, in which order.

    The manifest is the primary source. The filesystem is then swept for
    segments the manifest does not mention: the manifest is saved on every
    rollover, so a session killed mid-segment has a final MP4 with no manifest
    entry, and that file is usually the most interesting one.

    Args:
        session_dir: Session root.
        document: Parsed ``manifest.json``.
        cameras: Restrict the export to these camera ids, or None for all.

    Returns:
        Segment plans keyed by camera id -- including cameras with an empty
        list -- and any warnings raised while planning.
    """
    known, warnings = _camera_order(session_dir, document)

    if cameras is None:
        selected = list(known)
    else:
        requested = list(dict.fromkeys(cameras))
        selected = [name for name in requested if name in known]
        for name in requested:
            if name not in known:
                warnings.append(
                    f"camera {name!r} was requested but does not appear in {MANIFEST_FILENAME} "
                    f"or on disk under {session_dir}; skipping it"
                )

    plans: dict[str, list[_SegmentPlan]] = {name: [] for name in selected}
    seen: set[tuple[str, int]] = set()

    segments = document.get("segments")
    if isinstance(segments, list):
        for record in segments:
            if not isinstance(record, dict):
                warnings.append(f"{MANIFEST_FILENAME} contains a segment entry that is not an object; ignoring it")
                continue
            camera_id = record.get("camera_id")
            index = record.get("index")
            if not isinstance(camera_id, str) or not isinstance(index, int):
                warnings.append(
                    f"{MANIFEST_FILENAME} segment entry has no usable camera_id/index "
                    f"({camera_id!r}/{index!r}); ignoring it"
                )
                continue
            if camera_id not in plans:
                continue
            if (camera_id, index) in seen:
                continue
            media, media_warning = _resolve_member(
                session_dir, camera_id, index, record.get("path"), f"{camera_id}_{index:05d}.mp4"
            )
            sidecar, sidecar_warning = _resolve_member(
                session_dir, camera_id, index, record.get("sidecar"), sidecar_filename(camera_id, index)
            )
            warnings.extend(warning for warning in (media_warning, sidecar_warning) if warning)
            seen.add((camera_id, index))
            plans[camera_id].append(
                _SegmentPlan(
                    camera_id=camera_id, index=index, media=media, sidecar=sidecar, in_manifest=True
                )
            )

    for camera_id in selected:
        camera_dir = session_dir / camera_id
        try:
            found = sorted(camera_dir.glob(f"{camera_id}_*.mp4"))
        except OSError as exc:
            warnings.append(f"cannot list {camera_dir}: {exc}")
            continue
        for path in found:
            index = _segment_index_from_name(camera_id, path.name)
            if index is None or (camera_id, index) in seen:
                continue
            seen.add((camera_id, index))
            warnings.append(
                f"{camera_id} segment {index}: {_relative(session_dir, path)} is on disk but is not "
                f"listed in {MANIFEST_FILENAME} (the engine died before it could record it); "
                f"exporting it anyway"
            )
            plans[camera_id].append(
                _SegmentPlan(
                    camera_id=camera_id,
                    index=index,
                    media=path,
                    sidecar=camera_dir / sidecar_filename(camera_id, index),
                    in_manifest=False,
                )
            )

    for camera_id in plans:
        plans[camera_id].sort(key=lambda plan: plan.index)
    return plans, warnings


def _resolve_member(
    session_dir: Path, camera_id: str, index: int, declared: object, default_name: str
) -> tuple[Path, str | None]:
    """Resolve a manifest-declared session member, falling back to convention.

    A declared path that escapes the session root is *not* followed, but it is
    also not a reason to drop the segment: the file the engine really wrote is
    at the conventional location, so the resolver falls back to it and says so.
    Refusing outright used to hand the segment to the filesystem sweep, which
    then reported it as "the engine died before it could record it" -- a wrong
    diagnosis for what is actually a damaged or hostile manifest.

    Args:
        session_dir: Session root.
        camera_id: Owning camera, already validated as a safe path component.
        index: Segment index, for the warning text.
        declared: The manifest's value, expected to be a session-relative path.
        default_name: Filename to use when the manifest does not declare one.

    Returns:
        An absolute path inside the session, and a warning when the manifest's
        own value had to be ignored to stay there.
    """
    conventional = session_dir / camera_id / default_name
    if not isinstance(declared, str) or not declared:
        return conventional, None
    resolved = _safe_join(session_dir, declared)
    if resolved is not None:
        return resolved, None
    return conventional, (
        f"{camera_id} segment {index}: {MANIFEST_FILENAME} declares {declared!r}, which resolves "
        f"outside the session directory; refusing to follow it and using "
        f"{_relative(session_dir, conventional)} instead"
    )


def _resolve_output(session_dir: Path, session_id: str, output: Path | None) -> Path:
    """Decide where the MCAP goes.

    Args:
        session_dir: Session root, the default destination.
        session_id: Session identifier, used as the default filename.
        output: Explicit destination; a directory means "in here, named after
            the session".

    Returns:
        The absolute output path.

    Raises:
        ExportError: If the parent directory cannot be created, or if the
            target already exists as something ``os.replace`` cannot overwrite.
            That check happens here, before a single frame is demuxed, because
            discovering it at the final rename would throw away an export that
            can take an hour across six cameras.
    """
    if output is None:
        target = session_dir / f"{session_id}.mcap"
    elif output.is_dir():
        target = output / f"{session_id}.mcap"
    else:
        target = output
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise ExportError(f"cannot create output directory {target.parent}: {exc}") from exc
    if target.exists() and not target.is_file():
        raise ExportError(
            f"cannot write the MCAP to {target}: it already exists and is not a regular file, so "
            f"it cannot be replaced. Remove it or pass an explicit output path."
        )
    return target


#: ``GST_CLOCK_TIME_NONE``: the muxer stored no timestamp for this buffer.
_GST_CLOCK_TIME_NONE: Final[int] = 0xFFFFFFFFFFFFFFFF


def _median_frame_period_ns(rows: list[FrameRecord], *, default_ns: int = 33_333_333) -> int:
    """Median inter-frame PTS delta across a segment's sidecar rows.

    Derived from the data rather than from config so that the pairing tolerance
    is right for whatever frame rate a session was actually recorded at, even if
    the configuration has changed since.

    Args:
        rows: Sidecar rows in capture order.
        default_ns: Value used when fewer than two rows carry a usable PTS
            (33.333 ms, the 30 fps trigger period).

    Returns:
        The median period in nanoseconds; never zero or negative.
    """
    deltas = [
        b.pts_ns - a.pts_ns
        for a, b in zip(rows, rows[1:])
        if a.pts_ns >= 0 and b.pts_ns > a.pts_ns
    ]
    if not deltas:
        return default_ns
    deltas.sort()
    median = deltas[len(deltas) // 2]
    return median if median > 0 else default_ns


def _pair_units_to_rows(
    unit_pts: list[int], rows: list[FrameRecord], *, frame_period_ns: int
) -> tuple[list[int | None], int]:
    """Match each access unit to the sidecar row it came from, using PTS.

    Index pairing -- "the Nth access unit is the Nth sidecar row" -- is wrong
    whenever a captured frame never reached the encoder. The recording branch
    uses a ``leaky=downstream`` queue precisely so that a slow encoder drops
    buffers instead of back-pressuring ``v4l2src``, so this happens by design
    under load. With index pairing a single dropped frame shifts every
    subsequent timestamp by one frame, silently, for the rest of the segment.

    Both timelines are converted to offsets from their own first entry -- the
    muxer rebases each segment's PTS to near zero, while the sidecar carries
    pipeline running time -- and each unit takes the nearest row within half a
    frame period. A gap in the encoded stream therefore leaves the corresponding
    row unmatched and every later unit still lands on the right row.

    Falls back to index pairing when the muxer stored no usable PTS, which keeps
    the exporter working on media that lacks timestamps rather than refusing.

    Args:
        unit_pts: PTS of each access unit in demux order; ``-1`` when unknown.
        rows: Sidecar rows for the same segment, in capture order.
        frame_period_ns: Nominal inter-frame period, used as the match window.

    Returns:
        A list parallel to ``unit_pts`` holding the index into ``rows`` for each
        access unit (or None when nothing matched), and the number of units that
        could not be matched.
    """
    if not rows or not unit_pts:
        return [None] * len(unit_pts), len(unit_pts)

    usable = [pts for pts in unit_pts if pts >= 0]
    row_pts = [row.pts_ns for row in rows]
    if len(usable) < 2 or any(pts < 0 for pts in row_pts):
        # No usable timestamps on one side: fall back to positional pairing.
        mapping: list[int | None] = [i if i < len(rows) else None for i in range(len(unit_pts))]
        return mapping, sum(1 for m in mapping if m is None)

    unit_base = usable[0]
    row_base = row_pts[0]
    tolerance = max(frame_period_ns // 2, 1)

    mapping = []
    unmatched = 0
    cursor = 0
    for pts in unit_pts:
        if pts < 0:
            mapping.append(None)
            unmatched += 1
            continue
        target = pts - unit_base + row_base
        # Rows are monotonic in PTS, so a forward-only cursor keeps this linear.
        while cursor + 1 < len(row_pts) and abs(row_pts[cursor + 1] - target) < abs(
            row_pts[cursor] - target
        ):
            cursor += 1
        if abs(row_pts[cursor] - target) <= tolerance:
            mapping.append(cursor)
        else:
            mapping.append(None)
            unmatched += 1
    return mapping, unmatched


class _Demuxer:
    """Pulls Annex-B access units out of one MP4, without decoding.

    The pipeline is the minimum that can produce Foxglove-ready bytes::

        filesrc ! qtdemux ! h26xparse config-interval=-1
                ! video/x-h26x,stream-format=byte-stream,alignment=au ! appsink

    ``alignment=au`` guarantees one buffer per access unit, which is what makes
    the "Nth buffer is the Nth frame" pairing with the sidecar valid.

    Samples are pulled with ``try_pull_sample`` rather than ``pull_sample``
    because a pipeline that posts an ``ERROR`` never posts ``EOS``: a blocking
    pull on a corrupt file would hang the export forever. The timeout lets the
    loop return to the bus, notice the error and raise it with the element name.
    """

    def __init__(
        self,
        path: Path,
        codec: str,
        *,
        pull_timeout_s: float = _PULL_TIMEOUT_S,
        stall_timeout_s: float = _STALL_TIMEOUT_S,
    ) -> None:
        """Prepare a demuxer for one segment.

        Args:
            path: MP4 to read.
            codec: ``h265`` or ``h264``; selects the parser and caps.
            pull_timeout_s: How long each sample pull waits before the bus is
                re-examined.
            stall_timeout_s: How long to tolerate no buffer, no error and no
                EOS before declaring the pipeline wedged.

        Raises:
            ExportError: If the codec is not supported.
        """
        if codec not in _PARSER_ELEMENT:
            raise ExportError(f"unsupported codec {codec!r}; expected one of {list(_SUPPORTED_CODECS)}")
        self._path = path
        self._codec = codec
        self._pull_timeout_s = pull_timeout_s
        self._stall_timeout_s = stall_timeout_s
        self._pipeline: Any = None
        self._sink: Any = None
        self._bus: Any = None
        self._units = 0
        self.bus_warnings: list[str] = []

    @property
    def units(self) -> int:
        """Access units yielded so far."""
        return self._units

    def __enter__(self) -> _Demuxer:
        """Build the pipeline and set it playing.

        Returns:
            This demuxer.

        Raises:
            ExportError: If the pipeline cannot be built -- normally a missing
                GStreamer plugin, which is named in the message.
            GstDemuxError: If the pipeline refuses to start.
        """
        gst, _gst_app, glib = _load_gst()
        description = (
            "filesrc name=src ! qtdemux ! "
            f"{_PARSER_ELEMENT[self._codec]} config-interval=-1 ! "
            f"{_PARSER_CAPS[self._codec]},stream-format=byte-stream,alignment=au ! "
            f"appsink name=sink emit-signals=false sync=false max-buffers={_APPSINK_MAX_BUFFERS}"
        )
        try:
            pipeline = gst.parse_launch(description)
        except glib.Error as exc:
            raise ExportError(
                f"cannot build the demux pipeline for {self._path}: {exc}. "
                f"Check that gstreamer1.0-plugins-good (qtdemux) and gstreamer1.0-plugins-bad "
                f"({_PARSER_ELEMENT[self._codec]}) are installed."
            ) from exc
        self._pipeline = pipeline
        source = pipeline.get_by_name("src")
        sink = pipeline.get_by_name("sink")
        if source is None or sink is None:  # pragma: no cover - parse_launch guarantees both
            self.close()
            raise ExportError(f"demux pipeline for {self._path} is missing its source or sink element")
        source.set_property("location", str(self._path))
        self._sink = sink
        self._bus = pipeline.get_bus()
        if pipeline.set_state(gst.State.PLAYING) == gst.StateChangeReturn.FAILURE:
            error = self._drain_bus()
            self.close()
            raise error or GstDemuxError(
                path=self._path,
                element="pipeline",
                reason="the demux pipeline refused to enter PLAYING",
            )
        return self

    def __exit__(self, *exc_info: object) -> None:
        """Tear the pipeline down unconditionally."""
        self.close()

    def close(self) -> None:
        """Return the pipeline to NULL and drop the references. Idempotent."""
        pipeline = self._pipeline
        self._pipeline = None
        self._sink = None
        self._bus = None
        if pipeline is None:
            return
        try:
            gst, _gst_app, _glib = _load_gst()
            pipeline.set_state(gst.State.NULL)
        except Exception:
            # Teardown must never mask the real failure that led here.
            pass

    def _drain_bus(self) -> GstDemuxError | None:
        """Consume pending bus messages.

        Warnings are collected for the caller to report; the first error is
        returned so the caller can decide whether to raise it (fatal for the
        segment) or fold it into the export's warnings (partial data).
        """
        if self._bus is None:
            return None
        gst, _gst_app, _glib = _load_gst()
        first_error: GstDemuxError | None = None
        while True:
            message = self._bus.pop_filtered(gst.MessageType.ERROR | gst.MessageType.WARNING)
            if message is None:
                return first_error
            source = message.src.get_name() if message.src is not None else "unknown"
            if message.type == gst.MessageType.ERROR:
                gerror, debug = message.parse_error()
                if first_error is None:
                    first_error = GstDemuxError(
                        path=self._path,
                        element=source,
                        reason=gerror.message,
                        debug=debug,
                        units_recovered=self._units,
                    )
            else:
                gerror, debug = message.parse_warning()
                self.bus_warnings.append(f"element {source!r} warned: {gerror.message}")

    def __iter__(self) -> Iterator[tuple[int, bytes]]:
        """Yield ``(pts_ns, annex_b_bytes)`` for each access unit, in demux order.

        The PTS is what makes pairing with the sidecar robust. Index pairing
        ("the Nth buffer is the Nth row") silently breaks whenever the leaky
        record queue discards a captured frame before encoding: every later
        frame then inherits the *previous* frame's timestamp. Matching on PTS
        keeps each access unit tied to the row it actually came from.

        Yields:
            The buffer PTS in nanoseconds (``-1`` when unset) and one complete
            access unit per iteration.

        Raises:
            GstDemuxError: On a bus error, or if the pipeline produces nothing
                at all for :data:`_STALL_TIMEOUT_S`. Access units already
                yielded remain valid; the caller keeps them.
        """
        gst, _gst_app, _glib = _load_gst()
        if self._sink is None:
            raise ExportError("demuxer used outside its context manager")
        timeout_ns = int(self._pull_timeout_s * gst.SECOND)
        stall_ns = int(self._stall_timeout_s * 1e9)
        idle_since_ns = mono_ns()
        while True:
            sample = self._sink.try_pull_sample(timeout_ns)
            if sample is None:
                # Nothing pending: only now is the bus authoritative, because
                # anything already queued in the appsink has been handed over.
                error = self._drain_bus()
                if error is not None:
                    error.units_recovered = self._units
                    raise error
                if self._sink.is_eos():
                    return
                # try_pull_sample returns early whenever the appsink is
                # flushing, so the wait is measured rather than assumed: a
                # fault report that states a duration must state a real one.
                idle_ns = mono_ns() - idle_since_ns
                if idle_ns >= stall_ns:
                    raise GstDemuxError(
                        path=self._path,
                        element="appsink",
                        reason=(
                            f"no access unit, no error and no EOS for {idle_ns / 1e9:.1f}s after "
                            f"{self._units} access units"
                        ),
                        units_recovered=self._units,
                    )
                continue
            idle_since_ns = mono_ns()
            buffer = sample.get_buffer()
            if buffer is None:  # pragma: no cover - a sample always carries a buffer
                continue
            size = buffer.get_size()
            if size == 0:
                continue
            data = buffer.extract_dup(0, size)
            if data is None:  # pragma: no cover - only on an unmappable buffer
                raise GstDemuxError(
                    path=self._path,
                    element="appsink",
                    reason=f"could not map a {size} byte buffer at access unit {self._units}",
                    units_recovered=self._units,
                )
            self._units += 1
            # GST_CLOCK_TIME_NONE means the muxer stored no PTS for this unit;
            # -1 signals "unknown" so the caller falls back to index pairing
            # rather than treating a sentinel as a real timestamp.
            raw_pts = buffer.pts
            pts_ns = -1 if raw_pts == _GST_CLOCK_TIME_NONE else int(raw_pts)
            yield (pts_ns, bytes(data))


class _ChannelRegistry:
    """Registers one MCAP channel per camera, on first use.

    Channels are created lazily so that a camera whose every segment failed to
    demux leaves no empty topic behind: in Studio an empty video topic looks
    like a broken panel, whereas its absence plus a warning plus the embedded
    manifest tells the true story.
    """

    def __init__(self, writer: Writer, schema_id: int) -> None:
        """Bind the registry to a writer and the video schema.

        Args:
            writer: The open MCAP writer.
            schema_id: Id of the registered ``foxglove.CompressedVideo`` schema.
        """
        self._writer = writer
        self._schema_id = schema_id
        self._channels: dict[str, int] = {}
        # Sensors need their own schemas, registered on first use so a session
        # with no IMU leaves no unused schema record behind.
        self._schema_ids: dict[str, int] = {}
        self._sensor_channels: dict[str, int] = {}

    def schema_for(self, name: str) -> int:
        """Return the schema id for ``name``, registering it on first use.

        Args:
            name: One of the keys of :data:`SENSOR_SCHEMAS`.

        Returns:
            The MCAP schema id.
        """
        existing = self._schema_ids.get(name)
        if existing is not None:
            return existing
        schema_id = self._writer.register_schema(
            name=name,
            encoding=SCHEMA_ENCODING,
            data=json.dumps(SENSOR_SCHEMAS[name], indent=2).encode("utf-8"),
        )
        self._schema_ids[name] = schema_id
        return schema_id

    def sensor_channel(self, topic: str, schema_name: str, metadata: dict[str, str]) -> int:
        """Return the channel id for a sensor topic, registering it if needed.

        Args:
            topic: Full topic name.
            schema_name: Key into :data:`SENSOR_SCHEMAS`.
            metadata: Channel metadata recorded alongside.

        Returns:
            The MCAP channel id.
        """
        existing = self._sensor_channels.get(topic)
        if existing is not None:
            return existing
        channel_id = self._writer.register_channel(
            topic=topic,
            message_encoding=MESSAGE_ENCODING,
            schema_id=self.schema_for(schema_name),
            metadata={**metadata, "blucap_version": __version__},
        )
        self._sensor_channels[topic] = channel_id
        return channel_id

    def channel_for(self, camera_id: str, *, codec: str) -> int:
        """Return the channel id for a camera, registering it if needed.

        Args:
            camera_id: Logical camera.
            codec: Codec carried on the topic, recorded as channel metadata so a
                consumer does not have to open a message to find out.

        Returns:
            The MCAP channel id.
        """
        existing = self._channels.get(camera_id)
        if existing is not None:
            return existing
        channel_id = self._writer.register_channel(
            topic=TOPIC_TEMPLATE.format(camera_id=camera_id),
            message_encoding=MESSAGE_ENCODING,
            schema_id=self._schema_id,
            metadata={"camera_id": camera_id, "codec": codec, "blucap_version": __version__},
        )
        self._channels[camera_id] = channel_id
        return channel_id


def _split_ns(value: int) -> tuple[int, int]:
    """Split nanoseconds since the epoch into whole seconds and remainder."""
    return divmod(value, 1_000_000_000)


def _export_sensor_streams(
    session_dir: Path,
    manifest: dict[str, Any],
    writer: Writer,
    registry: _ChannelRegistry,
    warnings: list[str],
) -> dict[str, int]:
    """Write every recorded sensor sample as MCAP messages.

    Far simpler than the video path: no GStreamer, no demux and no access-unit
    pairing, because a sensor sidecar row already carries its own timestamp.

    ``log_time`` is the arrival ``real_ns``, matching the camera convention, so
    every topic in the file shares one time axis. The fitted estimate and its
    uncertainty ride inside the ``/timefit`` message body rather than displacing
    the log time, which must stay a directly observed quantity.

    Args:
        session_dir: Session root.
        manifest: Parsed manifest.
        writer: Open MCAP writer.
        registry: Channel registry.
        warnings: Collected warnings, appended to in place.

    Returns:
        Message counts keyed by sensor id.
    """
    from blucap.sensors.records import (
        gnss_sidecar_filename,
        imu_sidecar_filename,
        read_gnss_sidecar,
        read_imu_sidecar,
    )

    counts: dict[str, int] = {}
    sensor_map = manifest.get("sensors") or {}
    totals = manifest.get("per_sensor_totals") or {}

    for sensor_id, descriptor in sensor_map.items():
        if not _SENSOR_ID_RE.match(sensor_id):
            warnings.append(f"sensor id {sensor_id!r} is not safe as a path component; skipped")
            continue
        kind = (descriptor or {}).get("kind", "imu")
        directory = session_dir / sensor_id
        if not directory.is_dir():
            warnings.append(f"{sensor_id}: no directory in the session; skipped")
            continue

        namer = imu_sidecar_filename if kind == "imu" else gnss_sidecar_filename
        reader = read_imu_sidecar if kind == "imu" else read_gnss_sidecar
        pattern = namer(sensor_id, 0).rsplit("_", 1)[0] + "_*.csv"
        written = 0

        for path in sorted(directory.glob(pattern)):
            try:
                rows = reader(path)
            except (OSError, ValueError) as exc:
                warnings.append(f"{sensor_id}: cannot read {path.name}: {exc}")
                continue
            for row in rows:
                try:
                    log_time = int(row["real_ns"])
                except (KeyError, ValueError):
                    continue
                if kind == "imu":
                    payload = _encode_imu(sensor_id, log_time, row)
                    if payload is None:
                        # No inertial reading in this row, so there is no IMU
                        # sample to publish. ROS's Imu message has no way to say
                        # "absent", and writing zeros would draw a spurious
                        # zero-acceleration spike at the head of every plot.
                        continue
                    topic = IMU_TOPIC_TEMPLATE.format(sensor_id=sensor_id)
                    schema = "sensor_msgs/msg/Imu"
                else:
                    payload = _encode_location_fix(sensor_id, log_time, row)
                    if payload is None:
                        # No fix: writing a LocationFix with zeroed coordinates
                        # would put the vehicle off West Africa on the Map panel.
                        continue
                    topic = GNSS_TOPIC_TEMPLATE.format(sensor_id=sensor_id)
                    schema = "foxglove.LocationFix"
                channel = registry.sensor_channel(
                    topic, schema, {"sensor_id": sensor_id, "kind": kind}
                )
                writer.add_message(
                    channel_id=channel,
                    log_time=log_time,
                    publish_time=log_time,
                    data=payload,
                    sequence=written % _SEQUENCE_MODULUS,
                )
                written += 1

        # One message carrying the final clock fit, so the uncertainty is
        # visible in the same file as the data it qualifies.
        fit = (totals.get(sensor_id) or {}).get("final_time_fit")
        if fit:
            last = int(fit.get("_log_time", 0)) or _session_end_ns(manifest)
            if last:
                channel = registry.sensor_channel(
                    TIMEFIT_TOPIC_TEMPLATE.format(sensor_id=sensor_id),
                    "blucap.TimeFit",
                    {"sensor_id": sensor_id, "kind": kind},
                )
                sec, nsec = _split_ns(last)
                body = {
                    "timestamp": {"sec": sec, "nsec": nsec},
                    "sensor_id": sensor_id,
                    **{k: v for k, v in fit.items() if not k.startswith("_")},
                }
                writer.add_message(
                    channel_id=channel, log_time=last, publish_time=last,
                    data=json.dumps(body).encode("utf-8"), sequence=0,
                )
        counts[sensor_id] = written
    return counts


def _session_end_ns(manifest: dict[str, Any]) -> int:
    """Session end on CLOCK_REALTIME, falling back to the start."""
    return int(manifest.get("ended_real_ns") or manifest.get("started_real_ns") or 0)


def _encode_imu(sensor_id: str, log_time: int, row: dict[str, str]) -> bytes | None:
    """Encode one IMU row as ``sensor_msgs/msg/Imu``.

    Returns ``None`` when the row carries neither acceleration nor angular
    rate. That happens for real: the first sample after ``GoToMeasurement``
    contains only the always-on outputs, because the rate-limited ones have not
    fired yet. ROS's Imu message cannot express an absent reading, so the
    honest encoding is to publish no message at all rather than a zero.

    Covariance leading elements are ``-1``, which *is* ROS's own encoding for
    "not reported". The MTi-3 publishes no covariance, and writing zeros there
    would assert perfect knowledge -- the same rule that makes an absent column
    empty rather than zero in the sidecar, expressed in the consumer's
    vocabulary.
    """
    if not row.get("ax_ms2") and not row.get("gx_rads"):
        return None
    sec, nsec = _split_ns(log_time)

    def triple(x: str, y: str, z: str) -> dict[str, float]:
        return {
            "x": float(row[x]) if row.get(x) else 0.0,
            "y": float(row[y]) if row.get(y) else 0.0,
            "z": float(row[z]) if row.get(z) else 0.0,
        }

    unknown = [-1.0] + [0.0] * 8
    if row.get("qw"):
        orientation = {
            "w": float(row["qw"]), "x": float(row["qx"]),
            "y": float(row["qy"]), "z": float(row["qz"]),
        }
        orientation_cov = unknown
    else:
        orientation = {"x": 0.0, "y": 0.0, "z": 0.0, "w": 1.0}
        orientation_cov = unknown

    body = {
        "header": {"stamp": {"sec": sec, "nanosec": nsec}, "frame_id": sensor_id},
        "orientation": orientation,
        "orientation_covariance": orientation_cov,
        "angular_velocity": triple("gx_rads", "gy_rads", "gz_rads"),
        "angular_velocity_covariance": unknown,
        "linear_acceleration": triple("ax_ms2", "ay_ms2", "az_ms2"),
        "linear_acceleration_covariance": unknown,
    }
    return json.dumps(body).encode("utf-8")


def _encode_location_fix(sensor_id: str, log_time: int, row: dict[str, str]) -> bytes | None:
    """Encode one GNSS row as ``foxglove.LocationFix``.

    Returns ``None`` when the receiver had no position. An unfixed epoch has no
    coordinates at all, and emitting zeros would place the vehicle in the Gulf
    of Guinea on Studio's Map panel -- a fabricated measurement, and a
    conspicuous one.
    """
    if not row.get("lat_deg") or not row.get("lon_deg"):
        return None
    sec, nsec = _split_ns(log_time)
    h_acc = float(row["h_acc_m"]) if row.get("h_acc_m") else 0.0
    v_acc = float(row["v_acc_m"]) if row.get("v_acc_m") else 0.0
    # The receiver reports 1-sigma accuracy estimates, not a covariance matrix,
    # so this is a diagonal built from them: covariance_type 2 = DIAGONAL_KNOWN.
    covariance = [
        h_acc**2, 0.0, 0.0,
        0.0, h_acc**2, 0.0,
        0.0, 0.0, v_acc**2,
    ]
    body = {
        "timestamp": {"sec": sec, "nsec": nsec},
        "frame_id": sensor_id,
        "latitude": float(row["lat_deg"]),
        "longitude": float(row["lon_deg"]),
        "altitude": float(row["height_m"]) if row.get("height_m") else 0.0,
        "position_covariance": covariance,
        "position_covariance_type": 2 if (h_acc and v_acc) else 0,
    }
    return json.dumps(body).encode("utf-8")


def _encode_message(camera_id: str, real_ns_value: int, access_unit: bytes, codec: str) -> bytes:
    """Build one ``foxglove.CompressedVideo`` JSON message.

    The access unit is base64-encoded because that is how the Foxglove JSON
    encoding represents a protobuf ``bytes`` field; Studio decodes it natively.

    Args:
        camera_id: Becomes ``frame_id``, matching the topic and the manifest.
        real_ns_value: CLOCK_REALTIME nanoseconds from the sidecar.
        access_unit: Annex-B bytes, copied verbatim from the recording.
        codec: ``h265`` or ``h264``.

    Returns:
        Compact UTF-8 JSON.
    """
    seconds, nanoseconds = divmod(real_ns_value, 1_000_000_000)
    payload = {
        "timestamp": {"sec": seconds, "nsec": nanoseconds},
        "frame_id": camera_id,
        "data": base64.b64encode(access_unit).decode("ascii"),
        "format": codec,
    }
    return json.dumps(payload, separators=(",", ":")).encode("utf-8")


def _load_rows(plan: _SegmentPlan, session_dir: Path) -> tuple[list[FrameRecord] | None, list[str]]:
    """Read the sidecar rows that timestamp one segment.

    Args:
        plan: The segment being exported.
        session_dir: Session root, for readable warning messages.

    Returns:
        The rows, or None if they are unusable, plus any warnings. None means
        the segment cannot be exported: without capture timestamps the only
        alternative would be to invent them, and an invented timestamp in a
        dataset is worse than a missing camera.
    """
    warnings: list[str] = []
    if not plan.sidecar.exists():
        warnings.append(
            f"{plan.camera_id} segment {plan.index}: sidecar "
            f"{_relative(session_dir, plan.sidecar)} is missing, so no frame can be timestamped; "
            f"skipping {_relative(session_dir, plan.media)}"
        )
        return None, warnings
    try:
        rows = read_sidecar(plan.sidecar)
    except (OSError, ValueError) as exc:
        warnings.append(
            f"{plan.camera_id} segment {plan.index}: sidecar "
            f"{_relative(session_dir, plan.sidecar)} is unreadable ({exc}); skipping "
            f"{_relative(session_dir, plan.media)}"
        )
        return None, warnings
    if not rows:
        warnings.append(
            f"{plan.camera_id} segment {plan.index}: sidecar "
            f"{_relative(session_dir, plan.sidecar)} has no rows; skipping "
            f"{_relative(session_dir, plan.media)}"
        )
        return None, warnings
    return rows, warnings


def _export_segment(
    writer: Writer,
    registry: _ChannelRegistry,
    plan: _SegmentPlan,
    codec: str,
    session_dir: Path,
) -> tuple[int, list[str]]:
    """Remux one segment into the open MCAP.

    Damaged *data* never raises: a missing file, an unusable sidecar, a corrupt
    container or a wedged demuxer all produce a warning and as many messages as
    could be read. Only a broken *environment* propagates -- a missing
    GStreamer plugin, or an output stream that has stopped accepting writes --
    because neither gets better by trying the next segment.

    Args:
        writer: The open MCAP writer.
        registry: Lazily registers the camera's channel on the first message.
        plan: The segment to export.
        codec: Codec of the recorded stream.
        session_dir: Session root, for readable warning messages.

    Returns:
        The number of messages written and any warnings.

    Raises:
        ExportError: If GStreamer itself is unusable.
        OSError: If the MCAP output stream fails, e.g. the disk filled up.
            :func:`export_session` converts this into an :class:`ExportError`.
    """
    warnings: list[str] = []
    if not plan.media.exists():
        warnings.append(
            f"{plan.camera_id} segment {plan.index}: "
            f"{_relative(session_dir, plan.media)} is listed but missing from disk; skipping it"
        )
        return 0, warnings

    rows, row_warnings = _load_rows(plan, session_dir)
    warnings.extend(row_warnings)
    if rows is None:
        return 0, warnings

    written = 0
    units = 0
    unusable_timestamps = 0
    demux_error: GstDemuxError | None = None
    demuxer = _Demuxer(plan.media, codec)
    collected: list[tuple[int, bytes]] = []
    try:
        with demuxer:
            for pts_ns, access_unit in demuxer:
                units += 1
                collected.append((pts_ns, access_unit))
    except GstDemuxError as exc:
        demux_error = exc
    except ExportError:
        raise
    except OSError:
        # The only Python file I/O in this block is the MCAP writer's own
        # stream, so an OSError here means the *output* is failing (ENOSPC,
        # EIO). Continuing would append hundreds of identical warnings to a
        # file that can no longer be finished; let export_session convert it.
        raise
    except Exception as exc:  # pragma: no cover - defensive: the export must survive anything
        warnings.append(
            f"{plan.camera_id} segment {plan.index}: unexpected failure while remuxing "
            f"{_relative(session_dir, plan.media)}: {exc!r}; exported {written} messages"
        )
        return written, warnings

    # Pair on PTS, not position: a frame the leaky record queue discarded before
    # encoding would otherwise shift every subsequent timestamp by one frame.
    # The match window comes from the recording's own median inter-frame period
    # rather than from config, so it stays correct for any frame rate and for a
    # session recorded under a since-changed configuration.
    mapping, unmatched = _pair_units_to_rows(
        [pts for pts, _ in collected], rows, frame_period_ns=_median_frame_period_ns(rows)
    )
    for index, (_pts, access_unit) in enumerate(collected):
        row_index = mapping[index]
        if row_index is None:
            continue
        row = rows[row_index]
        if row.real_ns < 0:
            unusable_timestamps += 1
            continue
        channel_id = registry.channel_for(plan.camera_id, codec=codec)
        writer.add_message(
            channel_id=channel_id,
            log_time=row.real_ns,
            publish_time=row.real_ns,
            data=_encode_message(plan.camera_id, row.real_ns, access_unit, codec),
            sequence=row.frame_idx % _SEQUENCE_MODULUS if row.frame_idx >= 0 else 0,
        )
        written += 1

    if unmatched:
        warnings.append(
            f"{plan.camera_id} segment {plan.index}: {unmatched} access unit(s) had no sidecar row "
            f"within half a frame period and were skipped rather than written with a borrowed "
            f"timestamp"
        )

    warnings.extend(
        f"{plan.camera_id} segment {plan.index}: {text}" for text in demuxer.bus_warnings
    )
    if demux_error is not None:
        warnings.append(
            f"{plan.camera_id} segment {plan.index}: demux of "
            f"{_relative(session_dir, plan.media)} failed after {units} access units in element "
            f"{demux_error.element!r}: {demux_error.reason}; exported {written} messages"
        )
    if unusable_timestamps:
        warnings.append(
            f"{plan.camera_id} segment {plan.index}: {unusable_timestamps} sidecar rows carry a "
            f"negative real_ns and were dropped rather than written with a fabricated timestamp"
        )
    if units != len(rows):
        warnings.append(
            f"{plan.camera_id} segment {plan.index}: {units} access units in "
            f"{_relative(session_dir, plan.media)} but {len(rows)} rows in "
            f"{_relative(session_dir, plan.sidecar)}; paired the first {min(units, len(rows))} and "
            f"exported {written} messages "
            + (
                "(the segment is truncated, most likely a killed engine)"
                if units < len(rows)
                else "(the sidecar is short, most likely rows lost to an unclean shutdown)"
            )
        )
    return written, warnings


def _make_reporter(
    progress: Callable[[str, float], None] | None, warnings: list[str]
) -> Callable[[str, float], None]:
    """Wrap a caller-supplied progress callback so it can never break the export.

    A GUI progress bar that raises must not cost an operator their session
    export, so the first failure is recorded as a warning and the callback is
    then left alone.

    Args:
        progress: The caller's callback, or None.
        warnings: List that a callback failure is appended to.

    Returns:
        A callable that is always safe to invoke.
    """
    if progress is None:
        return lambda stage, fraction: None
    state = {"failed": False}

    def report(stage: str, fraction: float) -> None:
        """Forward one progress report, clamping the fraction and swallowing faults."""
        if state["failed"]:
            return
        try:
            progress(stage, max(0.0, min(1.0, fraction)))
        except Exception as exc:
            state["failed"] = True
            warnings.append(f"progress callback raised {exc!r}; further progress reports suppressed")

    return report


def _provenance_metadata(
    *,
    session_dir: Path,
    session_id: str,
    document: dict[str, Any],
    manifest_text: str,
    sync_report_text: str | None,
    codec: str,
    exported_real_ns: int,
) -> dict[str, str]:
    """Build the ``blucap`` metadata record.

    The whole point is that the MCAP is self-contained: the manifest travels
    with the video, so an annotation team that receives only the MCAP still has
    the camera map, the clock trust level, the tainted ranges and the verdict.
    MCAP metadata values are strings, so the JSON documents are embedded as
    their exact on-disk text rather than re-serialised.

    Args:
        session_dir: Session root.
        session_id: Session identifier.
        document: Parsed manifest, for the summary fields.
        manifest_text: Verbatim ``manifest.json``.
        sync_report_text: Verbatim ``sync_report.json``, or None if absent.
        codec: Codec of the exported streams.
        exported_real_ns: CLOCK_REALTIME at export time.

    Returns:
        A string-to-string mapping suitable for ``Writer.add_metadata``.
    """
    metadata = {
        "blucap_version": __version__,
        "mcap_export_schema_version": str(MCAP_EXPORT_SCHEMA_VERSION),
        "manifest_schema_version": str(MANIFEST_SCHEMA_VERSION),
        "session_id": session_id,
        "session_dir": str(session_dir),
        "mode": str(document.get("mode", "unknown")),
        "verdict": str(document.get("verdict", "unknown")),
        "codec": codec,
        "exported_at_real_ns": str(exported_real_ns),
        "exported_at_utc": utc_iso(exported_real_ns) or "",
        "timestamp_source": (
            "sidecar real_ns (CLOCK_REALTIME sampled on the v4l2src source pad); "
            "see the manifest's clock section for how far to trust it"
        ),
        MANIFEST_FILENAME: manifest_text,
        "sync_report_present": "true" if sync_report_text is not None else "false",
    }
    if sync_report_text is not None:
        metadata[SYNC_REPORT_FILENAME] = sync_report_text
    return metadata


def export_session(
    session_dir: Path,
    output: Path | None = None,
    *,
    cameras: Sequence[str] | None = None,
    progress: Callable[[str, float], None] | None = None,
) -> ExportResult:
    """Remux a recorded session into one MCAP file that Foxglove Studio opens.

    Access units are copied out of the session's MP4s without re-encoding and
    timestamped from the per-frame sidecars, one channel per camera on
    ``/camera/<cam_id>``. The manifest -- and the sync report when it exists --
    are embedded as metadata so the exported file stands alone.

    Damaged data never stops the export: a truncated final segment, a missing
    sidecar, a camera with no segments and a manifest that omits a file all
    produce a warning and as much exported video as is readable.

    Args:
        session_dir: The session directory to export.
        output: Destination file, or a destination directory, or None for
            ``<session_dir>/<session_id>.mcap``.
        cameras: Restrict the export to these camera ids; None exports all.
        progress: Called as ``progress(stage, fraction)`` with ``fraction`` in
            ``[0, 1]``. Exceptions it raises are recorded and suppressed.

    Returns:
        An :class:`ExportResult` describing what was written and what was
        compromised.

    Raises:
        ExportError: If the session has no readable manifest, if GStreamer or
            the ``mcap`` package is unavailable, or if the output cannot be
            written. These are the only conditions under which no useful MCAP
            can exist.
    """
    started_mono_ns = mono_ns()
    session_dir = Path(session_dir)
    warnings: list[str] = []
    report = _make_reporter(progress, warnings)
    report("reading manifest", 0.0)

    if not session_dir.is_dir():
        raise ExportError(f"no such session directory: {session_dir}")

    manifest_text = _read_text(session_dir / MANIFEST_FILENAME)
    if manifest_text is None:
        raise ExportError(
            f"{session_dir / MANIFEST_FILENAME} is missing or unreadable; without it the codec, "
            f"the camera map and the segment list are unknown and nothing can be exported"
        )
    try:
        document = json.loads(manifest_text)
    except json.JSONDecodeError as exc:
        raise ExportError(f"{session_dir / MANIFEST_FILENAME} is not valid JSON: {exc}") from exc
    if not isinstance(document, dict):
        raise ExportError(
            f"{session_dir / MANIFEST_FILENAME} must contain a JSON object, got "
            f"{type(document).__name__}"
        )

    session_id = str(document.get("session_id") or session_dir.name)
    codec, codec_warnings = _codec_for_session(document)
    warnings.extend(codec_warnings)
    plans, plan_warnings = _plan_segments(session_dir, document, cameras)
    warnings.extend(plan_warnings)
    sync_report_text = _read_text(session_dir / SYNC_REPORT_FILENAME)

    writer_class, compression_type = _load_mcap()
    target = _resolve_output(session_dir, session_id, output)
    temporary = target.with_name(f".{target.name}.partial")

    total_segments = sum(len(segments) for segments in plans.values())
    per_camera: dict[str, int] = {camera_id: 0 for camera_id in plans}
    processed = 0

    try:
        handle = temporary.open("wb")
    except OSError as exc:
        raise ExportError(f"cannot write {temporary}: {exc}") from exc

    try:
        with handle:
            # Chunked + ZSTD: the writer defaults. base64 inflates each access
            # unit by 4/3 and ZSTD gives most of that back, so the MCAP stays
            # close to the size of the MP4s it was built from.
            writer = writer_class(handle, compression=compression_type.ZSTD, use_chunking=True)
            writer.start(profile="", library=f"blucap/{__version__}")
            writer.add_metadata(
                METADATA_RECORD_NAME,
                _provenance_metadata(
                    session_dir=session_dir,
                    session_id=session_id,
                    document=document,
                    manifest_text=manifest_text,
                    sync_report_text=sync_report_text,
                    codec=codec,
                    exported_real_ns=real_ns(),
                ),
            )
            schema_id = writer.register_schema(
                name=SCHEMA_NAME,
                encoding=SCHEMA_ENCODING,
                data=json.dumps(COMPRESSED_VIDEO_JSONSCHEMA, indent=2).encode("utf-8"),
            )
            registry = _ChannelRegistry(writer, schema_id)

            for camera_id, segments in plans.items():
                if not segments:
                    warnings.append(
                        f"camera {camera_id!r} has no segments in {session_dir}; nothing to export "
                        f"for it"
                    )
                    continue
                for plan in segments:
                    report(
                        f"{camera_id} segment {plan.index:05d}",
                        processed / total_segments if total_segments else 1.0,
                    )
                    written, segment_warnings = _export_segment(
                        writer, registry, plan, codec, session_dir
                    )
                    per_camera[camera_id] += written
                    warnings.extend(segment_warnings)
                    processed += 1

            # Sensor streams need no GStreamer and no access-unit pairing, so
            # they are written straight from their sidecars after the video.
            per_sensor = _export_sensor_streams(
                session_dir, document, writer, registry, warnings
            )

            total_messages = sum(per_camera.values()) + sum(per_sensor.values())
            report("finalising", 1.0)
            writer.add_metadata(
                RESULT_METADATA_RECORD_NAME,
                {
                    "total_messages": str(total_messages),
                    "per_camera_messages": json.dumps(per_camera, sort_keys=True),
                    "segments_processed": str(processed),
                    "warning_count": str(len(warnings)),
                    "warnings": json.dumps(warnings),
                },
            )
            writer.finish()
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, target)
    except OSError as exc:
        # ENOSPC part-way through a six-camera export is the realistic case.
        # The caller is promised ExportError, and an operator needs to be told
        # which filesystem ran out rather than handed a raw traceback.
        _discard(temporary)
        raise ExportError(
            f"cannot write the MCAP to {target}: {exc}. The partially written file was removed; "
            f"check free space and permissions on {target.parent}."
        ) from exc
    except BaseException:
        # A half-written MCAP has a valid header and would look openable, so it
        # must never be left under the real name.
        _discard(temporary)
        raise

    _fsync_directory(target.parent)
    report("finished", 1.0)
    return ExportResult(
        output_path=target,
        per_camera_messages=per_camera,
        per_sensor_messages=per_sensor,
        total_messages=sum(per_camera.values()) + sum(per_sensor.values()),
        duration_s=(mono_ns() - started_mono_ns) / 1e9,
        warnings=warnings,
    )


def _fsync_directory(path: Path) -> None:
    """Flush a directory entry so the renamed MCAP survives a power cut.

    Failure is ignored: the file has already been renamed into place, and a
    durability optimisation must not turn a successful export into an error.
    """
    try:
        fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)
