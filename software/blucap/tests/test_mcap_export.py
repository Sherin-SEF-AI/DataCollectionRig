"""End-to-end tests for :mod:`blucap.export.mcap_export`.

There is no recorded session lying around on a build machine, so every test
here *builds* one with GStreamer first: a real H.264 MP4 encoded from
``videotestsrc`` at exactly the production caps (1920x1536 at 30/1 -- the
ISX031 advertises no other width), a hand-written per-frame sidecar and a
manifest produced by the real :class:`blucap.manifest.Manifest`. The exporter
then runs against that session and the resulting MCAP is re-opened with the
``mcap`` reader, so the assertions are about the artefact a Foxglove user would
actually receive rather than about the exporter's internals.

Simulate mode is used throughout because the substituted encoder is H.264,
which ``x264enc`` can produce on any machine; the exporter reads the codec out
of the manifest's encoder snapshot exactly as it would for hardware H.265.
"""

from __future__ import annotations

import base64
import csv
import json
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import pytest

# The repository is not pip-installed in the development venv, and PyGObject is
# a system package that a venv without --system-site-packages cannot see. Both
# are made importable here rather than in a shared conftest so this module is
# self-contained and can be run on its own.
_SRC: Final[Path] = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

_SYSTEM_DIST_PACKAGES: Final[str] = "/usr/lib/python3/dist-packages"
try:  # pragma: no cover - environment probing
    import gi  # noqa: F401
except ImportError:  # pragma: no cover - environment probing
    if os.path.isdir(_SYSTEM_DIST_PACKAGES) and _SYSTEM_DIST_PACKAGES not in sys.path:
        sys.path.append(_SYSTEM_DIST_PACKAGES)

from mcap.reader import make_reader  # noqa: E402

from blucap.clocks import ClockSyncState, ClockTrust  # noqa: E402
from blucap.config import SENSOR_HEIGHTS, SENSOR_WIDTH, BluCapConfig  # noqa: E402
from blucap.export import (  # noqa: E402
    MESSAGE_ENCODING,
    METADATA_RECORD_NAME,
    RESULT_METADATA_RECORD_NAME,
    SCHEMA_ENCODING,
    SCHEMA_NAME,
    ExportError,
    ExportResult,
    export_session,
)
from blucap.manifest import MANIFEST_FILENAME, Manifest, SegmentRecord  # noqa: E402
from blucap.session import SYNC_REPORT_FILENAME, new_session_id  # noqa: E402
from blucap.sidecar import SIDECAR_COLUMNS, sidecar_filename  # noqa: E402
from blucap.version import __version__  # noqa: E402


def _require_gstreamer() -> Any:
    """Import GStreamer or skip the whole module.

    Returns:
        The initialised ``Gst`` module.
    """
    try:
        import gi as _gi

        _gi.require_version("Gst", "1.0")
        from gi.repository import Gst
    except (ImportError, ValueError) as exc:  # pragma: no cover - only on a machine without gi
        pytest.skip(f"GStreamer Python bindings are unavailable: {exc}", allow_module_level=True)
    Gst.init(None)
    for element in ("videotestsrc", "x264enc", "h264parse", "mp4mux", "qtdemux", "appsink"):
        if Gst.ElementFactory.find(element) is None:  # pragma: no cover - incomplete GStreamer
            pytest.skip(f"GStreamer element {element!r} is unavailable", allow_module_level=True)
    return Gst


GST: Final[Any] = _require_gstreamer()

#: Production caps. The ISX031 is a 1920-wide part and the rig is triggered at
#: 30 fps; the test recording must not differ, or it would not exercise the
#: sizes the exporter meets in the field.
FRAME_WIDTH: Final[int] = SENSOR_WIDTH
FRAME_HEIGHT: Final[int] = SENSOR_HEIGHTS[0]
FRAMERATE: Final[int] = 30
FRAME_PERIOD_NS: Final[int] = 33_333_333

CAMERA_ID: Final[str] = "front_wide"
SECOND_CAMERA_ID: Final[str] = "rear_wide"
FRAME_COUNT: Final[int] = 15

#: A plausible 2026 wall clock, so the encoded ``sec`` field is realistic.
BASE_REAL_NS: Final[int] = 1_785_500_000_123_456_789
BASE_MONO_NS: Final[int] = 4_200_000_000_000


@dataclass(frozen=True, slots=True)
class _BuiltSession:
    """A synthetic session on disk, plus the facts a test needs to assert on.

    Attributes:
        root: The session directory.
        session_id: Its identifier, and the default MCAP basename.
        real_ns: The ``real_ns`` value of every sidecar row of the last recorded
            camera, in segment then file order.
        media_bytes: Size of one segment MP4 as written.
        per_camera_real_ns: The same, keyed by camera id, for the multi-camera
            cases where the cameras must not be conflated.
    """

    root: Path
    session_id: str
    real_ns: list[int]
    media_bytes: int
    per_camera_real_ns: dict[str, list[int]]


#: Encoder element and parser per codec for the test recordings. H.265 is what
#: the rig actually records; H.264 is the simulate-mode substitution. Both are
#: built here because the exporter's parser/caps selection differs between them
#: and a codec that is only ever exercised in production is not exercised.
_ENCODERS: Final[dict[str, tuple[str, str]]] = {
    "h264": (
        f"x264enc speed-preset=ultrafast tune=zerolatency bframes=0 key-int-max={FRAMERATE}",
        "h264parse",
    ),
    "h265": (
        f"x265enc speed-preset=ultrafast tune=zerolatency key-int-max={FRAMERATE}",
        "h265parse",
    ),
}


def _encode_mp4(path: Path, frames: int, *, fragment_ms: int = 0, codec: str = "h264") -> None:
    """Encode a short MP4 at production caps.

    ``tune=zerolatency`` and (for H.264) ``bframes=0`` guarantee one access unit
    per input frame in capture order, which is the invariant the exporter relies
    on when it pairs the Nth access unit with the Nth sidecar row.

    Args:
        path: Destination file.
        frames: Number of frames to encode.
        fragment_ms: Non-zero produces a fragmented MP4, matching the crash-safe
            fMP4 output the engine writes; such a file stays partly demuxable
            after truncation.
        codec: ``h264`` or ``h265``.

    Raises:
        AssertionError: If the encoding pipeline errors or does not finish.
    """
    encoder, parser = _ENCODERS[codec]
    mux = "mp4mux" if fragment_ms <= 0 else f"mp4mux fragment-duration={fragment_ms}"
    description = (
        f"videotestsrc num-buffers={frames} pattern=ball ! "
        f"video/x-raw,width={FRAME_WIDTH},height={FRAME_HEIGHT},framerate={FRAMERATE}/1,format=I420 ! "
        f"videoconvert ! {encoder} ! {parser} ! {mux} ! filesink name=fs"
    )
    pipeline = GST.parse_launch(description)
    pipeline.get_by_name("fs").set_property("location", str(path))
    try:
        assert pipeline.set_state(GST.State.PLAYING) != GST.StateChangeReturn.FAILURE
        message = pipeline.get_bus().timed_pop_filtered(
            60 * GST.SECOND, GST.MessageType.EOS | GST.MessageType.ERROR
        )
        assert message is not None, "encoding the test recording timed out"
        if message.type == GST.MessageType.ERROR:
            error, debug = message.parse_error()
            raise AssertionError(f"encoding the test recording failed: {error.message} [{debug}]")
    finally:
        pipeline.set_state(GST.State.NULL)
    assert path.stat().st_size > 0


def _write_sidecar(
    path: Path,
    rows: int,
    *,
    first_frame_idx: int = 0,
    base_real_ns: int = BASE_REAL_NS,
    negative_rows: frozenset[int] = frozenset(),
) -> list[int]:
    """Write a sidecar CSV with ``rows`` rows and return their ``real_ns``.

    Args:
        path: Destination CSV.
        rows: Number of frame rows to write.
        first_frame_idx: ``frame_idx`` of the first row. The engine counts
            frames per session, not per segment, so a second segment continues
            where the first stopped.
        base_real_ns: ``real_ns`` of the first row.
        negative_rows: Row offsets to give a negative ``real_ns``, standing in
            for a clock read that failed. The exporter must drop these rather
            than invent a timestamp.

    Returns:
        The ``real_ns`` value of each row, in file order.
    """
    real_values = [
        -1 if index in negative_rows else base_real_ns + index * FRAME_PERIOD_NS
        for index in range(rows)
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(SIDECAR_COLUMNS)
        for index, real_ns in enumerate(real_values):
            writer.writerow(
                [
                    first_frame_idx + index,
                    1000 + index,
                    index * FRAME_PERIOD_NS,
                    BASE_MONO_NS + index * FRAME_PERIOD_NS,
                    real_ns,
                ]
            )
    return real_values


def _camera_map(camera_ids: tuple[str, ...]) -> dict[str, dict[str, Any]]:
    """Build a manifest camera map for the given cameras."""
    return {
        camera_id: {
            "device": f"/dev/cam_{camera_id}",
            "role": "wide",
            "position": "front" if index == 0 else "rear",
            "width": FRAME_WIDTH,
            "height": FRAME_HEIGHT,
            "framerate": FRAMERATE,
            "bitrate": 25_000_000,
        }
        for index, camera_id in enumerate(camera_ids)
    }


def _config_snapshot(camera_ids: tuple[str, ...], codec: str = "h264") -> dict[str, Any]:
    """Snapshot a real validated config, so the manifest is genuinely shaped."""
    config = BluCapConfig.model_validate(
        {
            "cameras": [
                {
                    "id": camera_id,
                    "device": f"/dev/cam_{camera_id}",
                    "role": "wide",
                    "position": "front" if index == 0 else "rear",
                    "width": FRAME_WIDTH,
                    "height": FRAME_HEIGHT,
                    "framerate": FRAMERATE,
                }
                for index, camera_id in enumerate(camera_ids)
            ],
            "encoder": {"codec": codec},
        }
    )
    return config.snapshot()


def _build_session(
    root: Path,
    media: bytes,
    *,
    sidecar_rows: int = FRAME_COUNT,
    camera_ids: tuple[str, ...] = (CAMERA_ID,),
    recorded_camera_ids: tuple[str, ...] = (CAMERA_ID,),
    truncate_fraction: float | None = None,
    finalized: bool = True,
    write_sync_report: bool = True,
    segments: int = 1,
    codec: str = "h264",
    negative_rows: frozenset[int] = frozenset(),
) -> _BuiltSession:
    """Materialise a complete session directory on disk.

    Args:
        root: Directory that will hold the session directory.
        media: Encoded MP4 bytes to use for every recorded segment.
        sidecar_rows: Rows to write into each sidecar. Setting this away from
            the encoded frame count exercises the mismatch path.
        camera_ids: Cameras present in the manifest's camera map.
        recorded_camera_ids: Cameras that actually have a segment on disk.
        truncate_fraction: Keep only this fraction of the MP4, simulating an
            engine killed mid-segment.
        finalized: False leaves the segment without a close timestamp, as an
            unclean shutdown does.
        write_sync_report: Whether ``sync_report.json`` exists.
        segments: Segments to write per recorded camera. Production sessions
            roll over every minute, so more than one is the normal case.
        codec: Codec recorded in the manifest's encoder snapshot; must match
            what ``media`` actually contains.
        negative_rows: Row offsets given a negative ``real_ns`` in every
            sidecar.

    Returns:
        The built session.
    """
    session_id = new_session_id()
    session_dir = root / session_id
    session_dir.mkdir(parents=True)

    payload = media if truncate_fraction is None else media[: int(len(media) * truncate_fraction)]
    #: Segments are spaced far enough apart that concatenating a camera's
    #: sidecars yields a strictly increasing timeline, which is what makes the
    #: log-time ordering assertions meaningful.
    segment_span_ns = sidecar_rows * FRAME_PERIOD_NS * 2
    per_camera_real_ns: dict[str, list[int]] = {}
    real_values: list[int] = []
    for camera_id in camera_ids:
        (session_dir / camera_id).mkdir()
    for camera_id in recorded_camera_ids:
        real_values = []
        for index in range(segments):
            (session_dir / camera_id / f"{camera_id}_{index:05d}.mp4").write_bytes(payload)
            real_values.extend(
                _write_sidecar(
                    session_dir / camera_id / sidecar_filename(camera_id, index),
                    sidecar_rows,
                    first_frame_idx=index * sidecar_rows,
                    base_real_ns=BASE_REAL_NS + index * segment_span_ns,
                    negative_rows=negative_rows,
                )
            )
        per_camera_real_ns[camera_id] = real_values

    clock = ClockSyncState(
        synchronized=True,
        trust=ClockTrust.SYNCHRONIZED,
        offset_s=None,
        offset_available=False,
        source="systemd-timesyncd:162.159.200.123",
        provider="timedatectl",
        detail={"ntp_service": "active"},
        sampled_real_ns=BASE_REAL_NS,
        sampled_mono_ns=BASE_MONO_NS,
    )
    manifest = Manifest(
        session_id=session_id,
        session_dir=session_dir,
        mode="simulate" if codec == "h264" else "hardware",
        note="synthetic session built by test_mcap_export",
        config_snapshot=_config_snapshot(camera_ids, codec),
        platform_snapshot={"l4t_release": "39.2.0", "gstreamer_version": "1.24.2"},
        camera_map=_camera_map(camera_ids),
        started_real_ns=BASE_REAL_NS - 1_000_000_000,
        started_mono_ns=BASE_MONO_NS - 1_000_000_000,
        clock_at_start=clock,
        encoder_snapshot={
            "codec": codec,
            "requested_codec": "h265",
            "substituted": codec != "h265",
            "reason": "simulate mode has no nvv4l2h265enc",
            "iframe_interval": FRAMERATE,
            "fragment_duration_ms": 1000,
        },
    )
    last_real_ns = max((value for value in real_values if value >= 0), default=BASE_REAL_NS)
    for camera_id in recorded_camera_ids:
        for index in range(segments):
            opened = BASE_REAL_NS + index * segment_span_ns
            manifest.add_segment(
                SegmentRecord(
                    camera_id=camera_id,
                    index=index,
                    path=f"{camera_id}/{camera_id}_{index:05d}.mp4",
                    sidecar=f"{camera_id}/{sidecar_filename(camera_id, index)}",
                    opened_real_ns=opened,
                    opened_mono_ns=BASE_MONO_NS + index * segment_span_ns,
                    closed_real_ns=(opened + segment_span_ns) if finalized else None,
                    closed_mono_ns=(BASE_MONO_NS + (index + 1) * segment_span_ns) if finalized else None,
                    first_frame_idx=index * sidecar_rows,
                    frames=sidecar_rows,
                    drops=0,
                    bytes=len(payload),
                )
            )
        totals = manifest.totals[camera_id]
        totals.frames_recorded = sidecar_rows * segments
        totals.first_frame_mono_ns = BASE_MONO_NS
        totals.last_frame_mono_ns = BASE_MONO_NS + segments * segment_span_ns
    manifest.ended_real_ns = last_real_ns
    manifest.ended_mono_ns = BASE_MONO_NS + segments * segment_span_ns
    manifest.stop_reason = "operator_stop"
    manifest.save()

    if write_sync_report:
        (session_dir / SYNC_REPORT_FILENAME).write_text(
            json.dumps({"schema_version": 1, "session_id": session_id, "max_spread_us": 412.0}, indent=2),
            encoding="utf-8",
        )

    return _BuiltSession(
        root=session_dir,
        session_id=session_id,
        real_ns=real_values,
        media_bytes=len(payload),
        per_camera_real_ns=per_camera_real_ns,
    )


@pytest.fixture(scope="module")
def encoded_media(tmp_path_factory: pytest.TempPathFactory) -> dict[str, bytes]:
    """Encode the test recordings once for the whole module.

    Encoding 1920x1536 twice per test would dominate the runtime for no gain;
    the bytes are identical every time, so they are produced once and copied.
    """
    directory = tmp_path_factory.mktemp("recordings")
    plain = directory / "plain.mp4"
    fragmented = directory / "fragmented.mp4"
    hevc = directory / "hevc.mp4"
    _encode_mp4(plain, FRAME_COUNT)
    _encode_mp4(fragmented, FRAME_COUNT, fragment_ms=100)
    _encode_mp4(hevc, FRAME_COUNT, codec="h265")
    return {
        "plain": plain.read_bytes(),
        "fragmented": fragmented.read_bytes(),
        "h265": hevc.read_bytes(),
    }


def _read_messages(path: Path, topic: str) -> list[tuple[Any, Any, Any]]:
    """Read back every message on one topic, in log-time order.

    ``topics`` is passed as a list rather than a bare string: the reader tests
    membership, so a string would match by substring and quietly let a topic
    filter pass messages it should not.
    """
    with path.open("rb") as handle:
        return list(make_reader(handle).iter_messages(topics=[topic], log_time_order=True))


def _read_metadata(path: Path) -> dict[str, dict[str, str]]:
    """Read back every metadata record, keyed by record name."""
    with path.open("rb") as handle:
        return {record.name: dict(record.metadata) for record in make_reader(handle).iter_metadata()}


def test_export_produces_a_foxglove_ready_mcap(tmp_path: Path, encoded_media: dict[str, bytes]) -> None:
    """A clean session exports every frame with sidecar timestamps and no warnings."""
    session = _build_session(tmp_path, encoded_media["plain"])

    result = export_session(session.root)

    assert isinstance(result, ExportResult)
    assert result.warnings == []
    assert result.output_path == session.root / f"{session.session_id}.mcap"
    assert result.output_path.is_file()
    assert result.per_camera_messages == {CAMERA_ID: FRAME_COUNT}
    assert result.total_messages == FRAME_COUNT
    assert result.duration_s > 0.0
    assert result.to_dict()["output_path"] == str(result.output_path)
    assert result.to_dict()["complete"] is True
    # No stray temporary file is left behind by the atomic rename.
    assert [p.name for p in session.root.glob(".*partial")] == []

    messages = _read_messages(result.output_path, f"/camera/{CAMERA_ID}")
    assert len(messages) == FRAME_COUNT == len(session.real_ns)

    total_payload = 0
    for index, (schema, channel, message) in enumerate(messages):
        assert schema is not None
        assert schema.name == SCHEMA_NAME
        assert schema.encoding == SCHEMA_ENCODING
        assert channel.topic == f"/camera/{CAMERA_ID}"
        assert channel.message_encoding == MESSAGE_ENCODING

        # The timestamp contract: message N carries sidecar row N's real_ns.
        assert message.log_time == session.real_ns[index]
        assert message.publish_time == session.real_ns[index]
        assert message.sequence == index

        payload = json.loads(message.data)
        assert payload["frame_id"] == CAMERA_ID
        assert payload["format"] == "h264"
        assert payload["timestamp"]["sec"] == session.real_ns[index] // 1_000_000_000
        assert payload["timestamp"]["nsec"] == session.real_ns[index] % 1_000_000_000

        access_unit = base64.b64decode(payload["data"])
        assert access_unit.startswith(b"\x00\x00\x00\x01"), "access units must be Annex B"
        total_payload += len(access_unit)

    # The schema really is the Foxglove one, embedded as JSON Schema text.
    embedded_schema = json.loads(messages[0][0].data)
    assert embedded_schema["title"] == SCHEMA_NAME
    assert set(embedded_schema["properties"]) == {"timestamp", "frame_id", "data", "format"}
    assert embedded_schema["properties"]["data"]["contentEncoding"] == "base64"

    # Nothing was re-encoded: the copied elementary stream accounts for the bulk
    # of the source MP4, differing only by container overhead and the parameter
    # sets that config-interval=-1 repeats in front of the keyframe.
    assert 0.5 * session.media_bytes < total_payload < 1.5 * session.media_bytes

    # The first access unit must carry SPS (NAL type 7) so Studio can start
    # decoding from it without the container.
    first_unit = base64.b64decode(json.loads(messages[0][2].data)["data"])
    nal_types = {byte & 0x1F for byte in _annex_b_nal_headers(first_unit)}
    assert 7 in nal_types and 5 in nal_types


def _annex_b_nal_headers(access_unit: bytes) -> list[int]:
    """Return the NAL header byte of every NAL unit in an Annex-B access unit."""
    headers: list[int] = []
    position = 0
    while True:
        start = access_unit.find(b"\x00\x00\x01", position)
        if start < 0:
            return headers
        position = start + 3
        if position < len(access_unit):
            headers.append(access_unit[position])


def test_metadata_record_carries_the_manifest_and_sync_report(
    tmp_path: Path, encoded_media: dict[str, bytes]
) -> None:
    """The MCAP stands alone: the manifest travels inside it."""
    session = _build_session(tmp_path, encoded_media["plain"])

    result = export_session(session.root)
    metadata = _read_metadata(result.output_path)

    assert METADATA_RECORD_NAME in metadata
    record = metadata[METADATA_RECORD_NAME]
    assert all(isinstance(value, str) for value in record.values())
    assert record["blucap_version"] == __version__
    assert record["session_id"] == session.session_id
    assert record["codec"] == "h264"
    assert record["mode"] == "simulate"
    assert record["exported_at_utc"].endswith("Z")
    assert int(record["exported_at_real_ns"]) > 0

    embedded_manifest = json.loads(record[MANIFEST_FILENAME])
    on_disk_manifest = json.loads((session.root / MANIFEST_FILENAME).read_text(encoding="utf-8"))
    assert embedded_manifest == on_disk_manifest
    assert embedded_manifest["session_id"] == session.session_id
    assert embedded_manifest["cameras"][CAMERA_ID]["width"] == SENSOR_WIDTH

    assert record["sync_report_present"] == "true"
    assert json.loads(record[SYNC_REPORT_FILENAME])["session_id"] == session.session_id

    outcome = metadata[RESULT_METADATA_RECORD_NAME]
    assert int(outcome["total_messages"]) == FRAME_COUNT
    assert json.loads(outcome["per_camera_messages"]) == {CAMERA_ID: FRAME_COUNT}
    assert json.loads(outcome["warnings"]) == []


def test_absent_sync_report_is_recorded_not_invented(
    tmp_path: Path, encoded_media: dict[str, bytes]
) -> None:
    """A missing optional artefact is reported as absent, never fabricated."""
    session = _build_session(tmp_path, encoded_media["plain"], write_sync_report=False)

    result = export_session(session.root)
    record = _read_metadata(result.output_path)[METADATA_RECORD_NAME]

    assert record["sync_report_present"] == "false"
    assert SYNC_REPORT_FILENAME not in record
    assert result.total_messages == FRAME_COUNT


def test_fewer_sidecar_rows_than_access_units_warns_and_pairs_what_exists(
    tmp_path: Path, encoded_media: dict[str, bytes]
) -> None:
    """A short sidecar pairs as far as it can and says so, naming both counts."""
    rows = FRAME_COUNT - 4
    session = _build_session(tmp_path, encoded_media["plain"], sidecar_rows=rows)

    result = export_session(session.root)

    assert result.per_camera_messages == {CAMERA_ID: rows}
    assert result.total_messages == rows

    # Two distinct facts are reported, and both matter to whoever reads the
    # export: the count mismatch itself, and that the surplus access units were
    # skipped rather than written with a borrowed timestamp. Asserting on the
    # number of warnings rather than their content would make this test fail on
    # any improvement to the diagnostics.
    joined = " | ".join(result.warnings)
    assert CAMERA_ID in joined
    assert "segment 0" in joined
    assert f"{FRAME_COUNT} access units" in joined
    assert f"{rows} rows" in joined
    unmatched = FRAME_COUNT - rows
    assert f"{unmatched} access unit(s) had no sidecar row" in joined
    assert result.to_dict()["complete"] is False

    messages = _read_messages(result.output_path, f"/camera/{CAMERA_ID}")
    assert [message.log_time for _schema, _channel, message in messages] == session.real_ns


def test_truncated_final_segment_still_exports_what_is_readable(
    tmp_path: Path, encoded_media: dict[str, bytes]
) -> None:
    """A session killed mid-segment exports every readable frame and warns."""
    session = _build_session(
        tmp_path, encoded_media["fragmented"], truncate_fraction=0.55, finalized=False
    )

    result = export_session(session.root)

    assert 0 < result.total_messages < FRAME_COUNT
    assert result.warnings, "a truncated segment must not export silently"
    assert any("access units" in warning and CAMERA_ID in warning for warning in result.warnings)

    messages = _read_messages(result.output_path, f"/camera/{CAMERA_ID}")
    assert len(messages) == result.total_messages
    # What did survive is still correctly timestamped, in order.
    assert [message.log_time for _schema, _channel, message in messages] == (
        session.real_ns[: result.total_messages]
    )


def test_unreadable_media_is_reported_rather_than_raised(
    tmp_path: Path, encoded_media: dict[str, bytes]
) -> None:
    """A segment qtdemux cannot open costs a warning, not the export."""
    session = _build_session(tmp_path, encoded_media["plain"], truncate_fraction=0.55)

    result = export_session(session.root)

    assert result.total_messages == 0
    assert result.output_path.is_file()
    assert any(CAMERA_ID in warning for warning in result.warnings)
    assert any("qtdemux" in warning or "access units" in warning for warning in result.warnings)


def test_camera_without_segments_is_skipped_with_a_warning(
    tmp_path: Path, encoded_media: dict[str, bytes]
) -> None:
    """A dead camera is visible in the result, not silently absent."""
    session = _build_session(
        tmp_path,
        encoded_media["plain"],
        camera_ids=(CAMERA_ID, SECOND_CAMERA_ID),
        recorded_camera_ids=(CAMERA_ID,),
    )

    result = export_session(session.root)

    assert result.per_camera_messages == {CAMERA_ID: FRAME_COUNT, SECOND_CAMERA_ID: 0}
    assert result.total_messages == FRAME_COUNT
    assert any(SECOND_CAMERA_ID in warning and "no segments" in warning for warning in result.warnings)
    # No empty topic is registered for the camera that recorded nothing.
    with result.output_path.open("rb") as handle:
        topics = {channel.topic for channel in make_reader(handle).get_summary().channels.values()}
    assert topics == {f"/camera/{CAMERA_ID}"}


def test_camera_filter_and_unknown_camera_warning(
    tmp_path: Path, encoded_media: dict[str, bytes]
) -> None:
    """``cameras=`` restricts the export and names anything it cannot find."""
    session = _build_session(
        tmp_path,
        encoded_media["plain"],
        camera_ids=(CAMERA_ID, SECOND_CAMERA_ID),
        recorded_camera_ids=(CAMERA_ID,),
    )

    result = export_session(session.root, cameras=[CAMERA_ID, "no_such_camera"])

    assert result.per_camera_messages == {CAMERA_ID: FRAME_COUNT}
    assert any("no_such_camera" in warning for warning in result.warnings)


def test_explicit_output_path_and_directory(tmp_path: Path, encoded_media: dict[str, bytes]) -> None:
    """An explicit file is honoured; an existing directory is filled in."""
    session = _build_session(tmp_path, encoded_media["plain"])

    explicit = tmp_path / "exports" / "drive.mcap"
    assert export_session(session.root, explicit).output_path == explicit
    assert explicit.is_file()

    directory = tmp_path / "bundle"
    directory.mkdir()
    assert export_session(session.root, directory).output_path == directory / f"{session.session_id}.mcap"


def test_progress_callback_is_called_and_its_failures_are_contained(
    tmp_path: Path, encoded_media: dict[str, bytes]
) -> None:
    """Progress reporting is observability, so it can never break the export."""
    session = _build_session(tmp_path, encoded_media["plain"])
    seen: list[tuple[str, float]] = []

    result = export_session(session.root, progress=lambda stage, fraction: seen.append((stage, fraction)))

    assert result.total_messages == FRAME_COUNT
    assert seen[0][0] == "reading manifest"
    assert seen[-1] == ("finished", 1.0)
    assert all(0.0 <= fraction <= 1.0 for _stage, fraction in seen)
    assert any(CAMERA_ID in stage for stage, _fraction in seen)

    def explode(stage: str, fraction: float) -> None:
        """A progress callback that fails on every call."""
        raise RuntimeError("progress bar died")

    exploded = _build_session(tmp_path / "second", encoded_media["plain"])
    result = export_session(exploded.root, progress=explode)

    assert result.total_messages == FRAME_COUNT
    assert any("progress callback raised" in warning for warning in result.warnings)


def test_missing_or_corrupt_manifest_raises(tmp_path: Path) -> None:
    """Without a manifest there is no codec and no camera map: refuse to guess."""
    empty = tmp_path / "empty_session"
    empty.mkdir()
    with pytest.raises(ExportError, match=MANIFEST_FILENAME):
        export_session(empty)

    corrupt = tmp_path / "corrupt_session"
    corrupt.mkdir()
    (corrupt / MANIFEST_FILENAME).write_text("{not json", encoding="utf-8")
    with pytest.raises(ExportError, match="not valid JSON"):
        export_session(corrupt)

    with pytest.raises(ExportError, match="no such session directory"):
        export_session(tmp_path / "does_not_exist")


def test_segment_present_on_disk_but_absent_from_the_manifest_is_still_exported(
    tmp_path: Path, encoded_media: dict[str, bytes]
) -> None:
    """The engine dies before recording its last segment; the video is still there."""
    session = _build_session(tmp_path, encoded_media["plain"])
    document = json.loads((session.root / MANIFEST_FILENAME).read_text(encoding="utf-8"))
    document["segments"] = []
    (session.root / MANIFEST_FILENAME).write_text(json.dumps(document, indent=2), encoding="utf-8")

    result = export_session(session.root)

    assert result.per_camera_messages == {CAMERA_ID: FRAME_COUNT}
    assert any("not listed in" in warning for warning in result.warnings)


def test_h265_the_production_codec_is_copied_verbatim(
    tmp_path: Path, encoded_media: dict[str, bytes]
) -> None:
    """The rig records H.265, so the H.265 parser and caps must be exercised.

    The exporter picks ``h265parse`` and ``video/x-h265`` off the manifest's
    encoder snapshot. If that selection were wrong the pipeline would fail to
    negotiate and every hardware session would export empty -- a fault no
    amount of simulate-mode testing would catch.
    """
    session = _build_session(tmp_path, encoded_media["h265"], codec="h265")

    result = export_session(session.root)

    assert result.warnings == []
    assert result.per_camera_messages == {CAMERA_ID: FRAME_COUNT}

    metadata = _read_metadata(result.output_path)[METADATA_RECORD_NAME]
    assert metadata["codec"] == "h265"
    assert metadata["mode"] == "hardware"

    messages = _read_messages(result.output_path, f"/camera/{CAMERA_ID}")
    assert [message.log_time for _s, _c, message in messages] == session.real_ns

    payload = json.loads(messages[0][2].data)
    assert payload["format"] == "h265"
    first_unit = base64.b64decode(payload["data"])
    assert first_unit.startswith(b"\x00\x00\x00\x01")
    # HEVC NAL type lives in bits 1-6 of the first header byte; a keyframe access
    # unit must carry VPS(32)/SPS(33)/PPS(34) so Studio can start on it.
    nal_types = {(byte >> 1) & 0x3F for byte in _annex_b_nal_headers(first_unit)}
    assert {32, 33, 34} <= nal_types


def test_many_segments_and_many_cameras_stay_separate_and_ordered(
    tmp_path: Path, encoded_media: dict[str, bytes]
) -> None:
    """The production shape: several cameras, each rolled over several times.

    Every earlier test used a single segment, which is the one case that cannot
    expose a cross-segment or cross-camera mix-up.
    """
    segments = 3
    session = _build_session(
        tmp_path,
        encoded_media["plain"],
        camera_ids=(CAMERA_ID, SECOND_CAMERA_ID),
        recorded_camera_ids=(CAMERA_ID, SECOND_CAMERA_ID),
        segments=segments,
    )

    result = export_session(session.root)

    assert result.warnings == []
    expected_per_camera = FRAME_COUNT * segments
    assert result.per_camera_messages == {
        CAMERA_ID: expected_per_camera,
        SECOND_CAMERA_ID: expected_per_camera,
    }
    assert result.total_messages == 2 * expected_per_camera

    for camera_id in (CAMERA_ID, SECOND_CAMERA_ID):
        messages = _read_messages(result.output_path, f"/camera/{camera_id}")
        log_times = [message.log_time for _s, _c, message in messages]
        assert log_times == session.per_camera_real_ns[camera_id]
        assert log_times == sorted(log_times), "a camera's frames must not go backwards"
        # frame_idx keeps counting across a rollover, and so must the sequence.
        assert [message.sequence for _s, _c, message in messages] == list(
            range(expected_per_camera)
        )
        assert {json.loads(message.data)["frame_id"] for _s, _c, message in messages} == {camera_id}

    with result.output_path.open("rb") as handle:
        summary = make_reader(handle).get_summary()
    assert {channel.topic for channel in summary.channels.values()} == {
        f"/camera/{CAMERA_ID}",
        f"/camera/{SECOND_CAMERA_ID}",
    }
    assert summary.statistics.message_count == 2 * expected_per_camera


def test_rows_with_an_unusable_clock_are_dropped_not_invented(
    tmp_path: Path, encoded_media: dict[str, bytes]
) -> None:
    """A frame whose capture time is unusable is omitted, and the fact recorded."""
    session = _build_session(
        tmp_path, encoded_media["plain"], negative_rows=frozenset({0, 1, 7})
    )

    result = export_session(session.root)

    assert result.per_camera_messages == {CAMERA_ID: FRAME_COUNT - 3}
    assert any(
        "negative real_ns" in warning and "3 sidecar rows" in warning for warning in result.warnings
    )
    messages = _read_messages(result.output_path, f"/camera/{CAMERA_ID}")
    assert [message.log_time for _s, _c, message in messages] == [
        value for value in session.real_ns if value >= 0
    ]
    assert all(message.log_time > 0 for _s, _c, message in messages)


@pytest.mark.parametrize(
    ("damage", "expected"),
    [
        ("missing", "is missing"),
        ("empty", "has no rows"),
        ("corrupt", "is unreadable"),
    ],
)
def test_a_segment_whose_sidecar_is_unusable_is_skipped_with_a_reason(
    tmp_path: Path, encoded_media: dict[str, bytes], damage: str, expected: str
) -> None:
    """No sidecar means no capture time, and a fabricated one is worse than none."""
    session = _build_session(tmp_path / damage, encoded_media["plain"])
    sidecar = session.root / CAMERA_ID / sidecar_filename(CAMERA_ID, 0)
    if damage == "missing":
        sidecar.unlink()
    elif damage == "empty":
        sidecar.write_text("", encoding="utf-8")
    else:
        sidecar.write_text("not,a,sidecar\n1,2,3\n", encoding="utf-8")

    result = export_session(session.root)

    assert result.total_messages == 0
    assert result.output_path.is_file()
    assert any(expected in warning for warning in result.warnings)
    # The MCAP is still valid and still carries the manifest.
    assert _read_metadata(result.output_path)[METADATA_RECORD_NAME]["session_id"] == session.session_id


def test_a_camera_id_that_is_not_a_safe_path_component_is_refused(
    tmp_path: Path, encoded_media: dict[str, bytes]
) -> None:
    """A manifest is untrusted input; a camera id must not steer a file read.

    A session directory can arrive on removable media, so ``camera_id`` is
    re-checked against the same contract :class:`blucap.config.CameraConfig`
    enforces. Following it would read outside the session and publish a
    nonsense Studio topic.
    """
    session = _build_session(tmp_path, encoded_media["plain"])
    document = json.loads((session.root / MANIFEST_FILENAME).read_text(encoding="utf-8"))
    document["cameras"]["../../../../etc"] = {"width": SENSOR_WIDTH}
    document["segments"].append({"camera_id": "../../../../etc", "index": 0})
    (session.root / MANIFEST_FILENAME).write_text(json.dumps(document, indent=2), encoding="utf-8")

    result = export_session(session.root)

    assert list(result.per_camera_messages) == [CAMERA_ID]
    assert any("not a valid camera id" in warning for warning in result.warnings)
    with result.output_path.open("rb") as handle:
        topics = {channel.topic for channel in make_reader(handle).get_summary().channels.values()}
    assert topics == {f"/camera/{CAMERA_ID}"}


def test_a_declared_path_outside_the_session_falls_back_to_the_real_file(
    tmp_path: Path, encoded_media: dict[str, bytes]
) -> None:
    """Refusing to follow a bad path must not also lose the video, or mis-diagnose it."""
    session = _build_session(tmp_path, encoded_media["plain"])
    document = json.loads((session.root / MANIFEST_FILENAME).read_text(encoding="utf-8"))
    document["segments"][0]["path"] = "../../../etc/passwd"
    (session.root / MANIFEST_FILENAME).write_text(json.dumps(document, indent=2), encoding="utf-8")

    result = export_session(session.root)

    assert result.per_camera_messages == {CAMERA_ID: FRAME_COUNT}
    assert len(result.warnings) == 1
    warning = result.warnings[0]
    assert "resolves outside the session directory" in warning
    assert "etc/passwd" in warning
    # The segment is in the manifest, so it must not also be reported as a file
    # the engine never got round to recording.
    assert "not listed in" not in warning


def test_an_output_path_that_cannot_be_replaced_fails_before_any_work(
    tmp_path: Path, encoded_media: dict[str, bytes]
) -> None:
    """A doomed destination is caught up front, as ExportError, leaving no debris.

    Discovering this at the final rename would throw away an export that takes
    an hour across six cameras, and would surface as a raw ``IsADirectoryError``
    rather than the documented :class:`ExportError`.
    """
    session = _build_session(tmp_path, encoded_media["plain"])
    (session.root / f"{session.session_id}.mcap").mkdir()

    with pytest.raises(ExportError, match="not a regular file"):
        export_session(session.root)

    assert [path.name for path in session.root.glob(".*partial")] == []


#: Runs an export under a file-size rlimit, in a child process so the limit can
#: never leak into the pytest process. ``SIGXFSZ`` is ignored so that exceeding
#: the limit surfaces as ``EFBIG`` from ``write`` -- the same shape as the
#: ``ENOSPC`` a full drive produces part-way through a six-camera export.
_OUT_OF_SPACE_CHILD: Final[str] = """
import json, resource, signal, sys
from pathlib import Path

signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
_soft, hard = resource.getrlimit(resource.RLIMIT_FSIZE)
resource.setrlimit(resource.RLIMIT_FSIZE, (8192, hard))

from blucap.export import ExportError, export_session

session_dir = Path(sys.argv[1])
try:
    export_session(session_dir)
    outcome = {"exception": None, "message": ""}
except ExportError as exc:
    outcome = {"exception": "ExportError", "message": str(exc)}
except BaseException as exc:
    outcome = {"exception": type(exc).__name__, "message": str(exc)}
resource.setrlimit(resource.RLIMIT_FSIZE, (_soft, hard))
outcome["leftovers"] = sorted(p.name for p in session_dir.glob(".*partial"))
outcome["mcaps"] = sorted(p.name for p in session_dir.glob("*.mcap"))
sys.stdout.write(json.dumps(outcome))
"""


def test_running_out_of_space_mid_export_is_reported_as_an_export_error(
    tmp_path: Path, encoded_media: dict[str, bytes]
) -> None:
    """A full drive must produce an actionable error, not a traceback and debris.

    The engine writes until the disk is nearly full, so an export that runs out
    of room part-way is the realistic failure, not an exotic one. The contract
    is: :class:`ExportError`, no ``.partial`` left behind, and no MCAP under the
    real name that a later operator would mistake for a complete export.
    """
    session = _build_session(tmp_path, encoded_media["plain"])

    environment = dict(os.environ)
    environment["PYTHONPATH"] = os.pathsep.join(
        path for path in sys.path if path and os.path.isdir(path)
    )
    completed = subprocess.run(
        [sys.executable, "-c", _OUT_OF_SPACE_CHILD, str(session.root)],
        capture_output=True,
        text=True,
        env=environment,
        timeout=180,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    outcome = json.loads(completed.stdout)

    assert outcome["exception"] == "ExportError", outcome
    assert "cannot write the MCAP" in outcome["message"]
    assert outcome["leftovers"] == []
    assert outcome["mcaps"] == []


def test_a_stray_filename_in_a_camera_directory_cannot_crash_the_export(
    tmp_path: Path, encoded_media: dict[str, bytes]
) -> None:
    """``str.isdigit`` accepts characters ``int`` rejects; the sweep must not trip.

    ``U+00B2`` is a digit to ``str.isdigit`` and a ``ValueError`` to ``int``, so
    a file dropped into a camera directory used to be able to abort a whole
    session export.
    """
    session = _build_session(tmp_path, encoded_media["plain"])
    (session.root / CAMERA_ID / f"{CAMERA_ID}_².mp4").write_bytes(b"not a segment")
    (session.root / CAMERA_ID / f"{CAMERA_ID}_notanindex.mp4").write_bytes(b"not a segment")

    result = export_session(session.root)

    assert result.per_camera_messages == {CAMERA_ID: FRAME_COUNT}
    assert result.warnings == []


def test_codec_falls_back_to_the_session_mode_when_the_encoder_snapshot_is_useless(
    tmp_path: Path, encoded_media: dict[str, bytes]
) -> None:
    """A damaged encoder snapshot degrades to the recorded mode, and says so."""
    session = _build_session(tmp_path, encoded_media["plain"])
    document = json.loads((session.root / MANIFEST_FILENAME).read_text(encoding="utf-8"))
    document["encoder"] = {"codec": "vp9"}
    (session.root / MANIFEST_FILENAME).write_text(json.dumps(document, indent=2), encoding="utf-8")

    result = export_session(session.root)

    assert any("vp9" in warning for warning in result.warnings)
    assert any("simulate" in warning for warning in result.warnings)
    # simulate mode means H.264, which is what the file actually contains.
    assert result.total_messages == FRAME_COUNT
    messages = _read_messages(result.output_path, f"/camera/{CAMERA_ID}")
    assert json.loads(messages[0][2].data)["format"] == "h264"
