"""Pipeline construction tests, including two verified silent-failure regressions.

Both regressions below produced *no error at all* -- the engine reported healthy
cameras, the source pad delivered frames, and the recording was empty or
unrecoverable. They are pinned here because nothing else would catch them.
"""

from __future__ import annotations

import struct
import subprocess
from collections import Counter
from pathlib import Path

import pytest

from blucap.config import SENSOR_HEIGHTS, SENSOR_WIDTH, BluCapConfig
from blucap.engine.pipeline import (
    ELEMENT_ALTERNATIVES,
    build_pipeline_description,
    encoder_profile,
    required_elements,
    segment_index_from_location,
    source_caps,
)


def _config(**overrides: object) -> BluCapConfig:
    """Build a minimal valid configuration for pipeline tests."""
    payload: dict[str, object] = {
        "cameras": [
            {"id": "front_wide", "device": "/dev/cam_front_wide", "role": "wide", "position": "front"}
        ]
    }
    payload.update(overrides)
    return BluCapConfig.model_validate(payload)


def _top_level_boxes(path: Path) -> Counter[str]:
    """Return a count of the top-level ISO-BMFF boxes in an MP4 file."""
    data = path.read_bytes()
    offset = 0
    boxes: Counter[str] = Counter()
    while offset < len(data) - 8:
        size = struct.unpack(">I", data[offset : offset + 4])[0]
        kind = data[offset + 4 : offset + 8].decode("latin1", "replace")
        if size == 1:
            size = struct.unpack(">Q", data[offset + 8 : offset + 16])[0]
        if size < 8:
            break
        boxes[kind] += 1
        offset += size
    return boxes


# ------------------------------------------------------------------ caps


def test_source_caps_pin_sensor_width_exactly() -> None:
    """Caps must pin width=1920: the ISX031 advertises no other width.

    V4L2 silently clamps an oversized request, so a wrong width here would not
    fail at the driver -- it would fail at GStreamer caps negotiation with a
    bare ``not-negotiated`` at startup.
    """
    caps = source_caps(_config().cameras[0])
    assert f"width={SENSOR_WIDTH}" in caps
    assert f"height={SENSOR_HEIGHTS[0]}" in caps
    assert "format=UYVY" in caps
    assert "framerate=30/1" in caps


def test_simulate_uses_identical_caps_to_hardware() -> None:
    """Simulate must negotiate exactly the production caps.

    The point of simulate mode is to exercise the real code path. If its caps
    differed, a negotiation failure that would occur in the vehicle could never
    be reproduced on a developer machine.
    """
    config = _config()
    camera = config.cameras[0]
    hardware = build_pipeline_description(
        camera, config, location_pattern="/tmp/x_%05d.mp4", simulate=False
    )
    simulated = build_pipeline_description(
        camera, config, location_pattern="/tmp/x_%05d.mp4", simulate=True
    )
    caps = source_caps(camera)
    assert caps in hardware
    assert caps in simulated


# --------------------------------------------------- REGRESSION: crash safety


def test_splitmuxsink_sets_async_finalize_true() -> None:
    """``muxer-properties`` is ignored unless ``async-finalize=true``.

    Verified on hardware: with the default ``async-finalize=false`` the
    fragment-duration never reaches mp4mux, the output is a plain MP4 with a
    trailing moov, and a file truncated by power loss yields **0** recoverable
    frames. With async-finalize=true the same truncation yields 68 of 120.
    """
    config = _config()
    description = build_pipeline_description(
        config.cameras[0], config, location_pattern="/tmp/x_%05d.mp4", simulate=True
    )
    assert "async-finalize=true" in description
    assert "fragment-duration=1000" in description
    assert description.index("async-finalize=true") < description.index("muxer-properties")


# ------------------------------ REGRESSION: valve-gated sink stalls everything


def test_gated_thumbnail_sink_is_async_false() -> None:
    """The valve-gated preview sink must set ``async=false``.

    A sink behind a closed valve never receives a buffer, so with the default
    ``async=true`` it never completes its state change. A pipeline's state
    change completes only when every sink's does, so the whole pipeline stays
    ASYNC and **no video is written at all** -- while the source pad happily
    reports thousands of frames and every health check stays green.

    Measured with async=true and the valve dropping: 0-byte MP4 after 14 s with
    1842 frames observed at the source pad.
    """
    config = _config()
    description = build_pipeline_description(
        config.cameras[0], config, location_pattern="/tmp/x_%05d.mp4", simulate=True, thumbnails=True
    )
    assert "appsink" in description
    appsink_fragment = description[description.index("appsink") :]
    assert "async=false" in appsink_fragment, (
        "the valve-gated appsink must set async=false or the pipeline never reaches PLAYING"
    )


@pytest.mark.skipif(
    subprocess.run(["which", "gst-launch-1.0"], capture_output=True, check=False).returncode != 0,
    reason="GStreamer CLI is unavailable",
)
def test_closed_valve_does_not_stall_recording(tmp_path: Path) -> None:
    """End-to-end proof that a closed preview valve still lets video through.

    This is the regression that matters: it runs the *real* generated pipeline
    with the thumbnail valve shut, exactly as a production session does with
    thumbnails off, and asserts that video actually lands on disk.
    """
    config = _config(
        encoder={"fragment_duration_ms": 1000},
        storage={"root": str(tmp_path), "segment_seconds": 5},
    )
    location = str(tmp_path / "seg_%05d.mp4")
    description = build_pipeline_description(
        config.cameras[0], config, location_pattern=location, simulate=True, thumbnails=True
    )

    completed = subprocess.run(  # noqa: S603
        ["timeout", "16", "gst-launch-1.0", "-q", *description.split()],
        capture_output=True,
        text=True,
        check=False,
    )
    segments = sorted(tmp_path.glob("seg_*.mp4"))
    assert segments, f"no segments written; gst said: {completed.stderr[:600]}"
    total = sum(p.stat().st_size for p in segments)
    assert total > 0, (
        "the pipeline produced only empty files: the valve-gated sink is stalling the "
        f"whole pipeline. gst stderr: {completed.stderr[:600]}"
    )

    boxes = _top_level_boxes(segments[0])
    assert boxes.get("moof", 0) > 0, (
        f"segment is not a fragmented MP4 (boxes: {dict(boxes)}); a power cut would make it "
        "unplayable"
    )


# --------------------------------------------------------------- misc


def test_encoder_profile_is_a_single_switch() -> None:
    """Simulate swaps only the source and encoder triple, nothing else."""
    hardware = encoder_profile(simulate=False, codec="h265")
    simulated = encoder_profile(simulate=True)
    assert hardware.source == "v4l2src"
    assert hardware.encoder == "nvv4l2h265enc"
    assert hardware.bitrate_unit == "bps"
    assert simulated.source == "videotestsrc"
    assert simulated.encoder == "x264enc"
    # x264enc takes kbit/s while nvv4l2*enc take bit/s. Conflating them is a
    # 1000x bitrate error, so the unit is explicit and asserted here.
    assert simulated.bitrate_unit == "kbps"
    assert simulated.codec == "h264"
    assert "H.264" in simulated.notes


def test_bitrate_unit_conversion_for_simulate() -> None:
    """x264enc receives kbit/s, the NVIDIA encoders receive bit/s."""
    config = _config()
    camera = config.cameras[0]
    assert camera.bitrate == 25_000_000
    assert encoder_profile(simulate=True).encoder_properties(camera, config)["bitrate"] == 25_000
    assert (
        encoder_profile(simulate=False, codec="h265").encoder_properties(camera, config)["bitrate"]
        == 25_000_000
    )


def test_required_elements_cover_both_modes() -> None:
    """Preflight must know every element each mode needs."""
    hardware = required_elements(simulate=False)
    simulated = required_elements(simulate=True)
    assert "nvv4l2h265enc" in hardware and "v4l2src" in hardware
    assert "x264enc" in simulated and "videotestsrc" in simulated
    for names in (hardware, simulated):
        assert "splitmuxsink" in names and "mp4mux" in names
        assert len(names) == len(set(names)), "element list must not contain duplicates"


def test_missing_elements_have_documented_alternatives() -> None:
    """Preflight failures must name a concrete alternative, not just the gap."""
    for element in ("nvvidconv", "nvv4l2h265enc", "mp4mux"):
        assert ELEMENT_ALTERNATIVES.get(element), f"{element} has no documented alternative"
        for candidate, why in ELEMENT_ALTERNATIVES[element]:
            assert candidate and why


@pytest.mark.parametrize(
    ("location", "expected"),
    [
        ("/data/sessions/x/front_wide/front_wide_00000.mp4", 0),
        ("/data/sessions/x/front_wide/front_wide_00042.mp4", 42),
        ("front_wide_00007.mp4", 7),
        ("not-a-segment.mp4", None),
        ("front_wide_.mp4", None),
    ],
)
def test_segment_index_from_location(location: str, expected: int | None) -> None:
    """Segment indices are recovered from splitmuxsink's reported path."""
    assert segment_index_from_location(location) == expected


def test_pipeline_never_contains_a_wrong_width() -> None:
    """No stray resolution may appear anywhere in a generated pipeline."""
    config = _config()
    for simulate in (True, False):
        description = build_pipeline_description(
            config.cameras[0], config, location_pattern="/tmp/x_%05d.mp4", simulate=simulate
        )
        assert "2048" not in description
        assert "1280" not in description
        assert f"width={SENSOR_WIDTH}" in description
