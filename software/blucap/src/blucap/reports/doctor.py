"""``blucap doctor`` -- pre-shift rig diagnostics.

Answers one question: *is this rig fit to record right now?*

Quick mode is cheap and safe to run at any time. It checks devices, formats, the
negotiated-width clamp, driver and L4T versions against the known-good baseline,
power mode, disk, clock synchronisation, tegrastats and an encoder smoke test.

``--full`` additionally runs a **10 s live headless capture on all six cameras**
and reports the measured frame period and inter-camera spread. That is what
catches a trigger regression -- a deserializer that has come up in the wrong
mode, or a camera that has silently gone free-running -- *before* a shift rather
than after eight hours of unusable data. It writes nothing to the session store
and encodes to ``fakesink``.

The clamp check deserves special mention. ``v4l2-ctl`` returning success is not
evidence that the resolution is correct: V4L2 silently substitutes a supported
size for an out-of-range request. Doctor therefore builds a real pipeline and
asserts on the *negotiated* caps, which is the only trustworthy source.
"""

from __future__ import annotations

import shutil
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final

from blucap.clocks import probe_clock_sync
from blucap.config import SENSOR_WIDTH, BluCapConfig
from blucap.engine.preflight import (
    CheckResult,
    assert_no_clamp,
    check_device,
    check_serial_devices,
    check_elements,
    check_frame_sync,
    compare_baseline,
    load_sync_baseline,
)
from blucap.platform_info import collect_platform_info
from blucap.version import __version__

__all__ = ["run_doctor", "DoctorReport", "EXIT_PASS", "EXIT_FAIL", "LIVE_CAPTURE_SECONDS"]

EXIT_PASS: Final[int] = 0
EXIT_FAIL: Final[int] = 1

#: Duration of the ``--full`` live capture. Long enough for the GMSL link to
#: settle past its startup transient and still measure ~300 frames per camera.
LIVE_CAPTURE_SECONDS: Final[float] = 10.0

_SMOKE_TEST_TIMEOUT_S: Final[float] = 30.0


@dataclass(slots=True)
class DoctorReport:
    """Aggregated doctor results."""

    checks: list[CheckResult] = field(default_factory=list)
    live: dict[str, Any] | None = None
    platform: dict[str, Any] = field(default_factory=dict)
    mode: str = "quick"

    def add(self, result: CheckResult) -> CheckResult:
        """Append a result and return it."""
        self.checks.append(result)
        return result

    @property
    def passed(self) -> bool:
        """Whether every fatal check passed."""
        return all(c.passed or not c.fatal for c in self.checks)

    @property
    def exit_code(self) -> int:
        """Process exit code: 0 on PASS, 1 on FAIL."""
        return EXIT_PASS if self.passed else EXIT_FAIL

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe report."""
        return {
            "blucap_version": __version__,
            "mode": self.mode,
            "passed": self.passed,
            "checks": [c.to_dict() for c in self.checks],
            "live_capture": self.live,
            "platform": self.platform,
            "failures": [c.name for c in self.checks if not c.passed and c.fatal],
            "warnings": [c.name for c in self.checks if not c.passed and not c.fatal],
        }


def _check_power_mode(platform_power_mode: str | None) -> CheckResult:
    """Verify the Jetson is in a sustained-performance power mode.

    Six simultaneous 1920x1536 encodes need the clocks up. A unit that has come
    back from service in a low-power mode will drop frames under load, and the
    symptom looks like a camera fault rather than a configuration mistake.
    """
    if platform_power_mode is None:
        return CheckResult(
            name="power_mode",
            passed=True,
            summary="nvpmodel not available (not a Jetson, or the tool is missing)",
            detail={"power_mode": None},
            fatal=False,
        )
    good = platform_power_mode.upper() in {"MAXN", "MAXN_SUPER", "MAXN-SUPER"}
    return CheckResult(
        name="power_mode",
        passed=good,
        summary=(
            f"power mode is {platform_power_mode}"
            if good
            else (
                f"power mode is {platform_power_mode}; six 1920x1536 encodes need a sustained "
                "performance mode. Set it with: sudo nvpmodel -m 0 && sudo jetson_clocks"
            )
        ),
        detail={"power_mode": platform_power_mode},
        fatal=False,
    )


def _check_clock() -> CheckResult:
    """Report system clock synchronisation and its trust level."""
    state = probe_clock_sync()
    return CheckResult(
        name="clock_sync",
        passed=state.synchronized,
        summary=(
            state.summary
            if state.synchronized
            else (
                f"system clock is NOT synchronised ({state.provider}). CLOCK_MONOTONIC is still "
                "authoritative for inter-camera sync, but absolute (CLOCK_REALTIME) timestamps in "
                "this session will be untrustworthy for joining against other data sources."
            )
        ),
        detail=state.to_dict(),
        # Not fatal: a rig with no network must still be able to record, and the
        # manifest records the reduced trust level explicitly.
        fatal=False,
    )


def _check_tegrastats() -> CheckResult:
    """Verify tegrastats is present and its output is parseable."""
    from blucap.metrics import parse_tegrastats_line

    binary = shutil.which("tegrastats")
    if binary is None:
        return CheckResult(
            name="tegrastats",
            passed=False,
            summary="tegrastats not found; metrics will degrade to sysfs/procfs",
            detail={"path": None},
            fatal=False,
        )
    try:
        process = subprocess.Popen(  # noqa: S603 -- fixed argv, no shell
            [binary, "--interval", "500"],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
        )
    except OSError as exc:
        return CheckResult(
            name="tegrastats", passed=False, summary=f"cannot run tegrastats: {exc}", detail={}, fatal=False
        )
    line = ""
    try:
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            if process.stdout is None:
                break
            candidate = process.stdout.readline()
            if candidate.strip():
                line = candidate.strip()
                break
    finally:
        process.terminate()
        try:
            process.wait(timeout=3.0)
        except subprocess.TimeoutExpired:
            process.kill()

    if not line:
        return CheckResult(
            name="tegrastats",
            passed=False,
            summary="tegrastats produced no output within 5 s",
            detail={"path": binary},
            fatal=False,
        )
    snapshot = parse_tegrastats_line(line)
    if snapshot is None:
        return CheckResult(
            name="tegrastats",
            passed=False,
            summary="tegrastats output could not be parsed; metrics will degrade to sysfs/procfs",
            detail={"path": binary, "sample": line[:400]},
            fatal=False,
        )
    return CheckResult(
        name="tegrastats",
        passed=True,
        summary=(
            f"parsed: cpu {snapshot.cpu_util_pct}%, gpu {snapshot.gpu_util_pct}%, "
            f"{len(snapshot.thermal_c)} thermal zones"
        ),
        detail={
            "path": binary,
            "cpu_util_pct": snapshot.cpu_util_pct,
            "gpu_util_pct": snapshot.gpu_util_pct,
            "encoder_util_pct": snapshot.encoder_util_pct,
            "emc_util_pct": snapshot.emc_util_pct,
            "thermal_zones": sorted(snapshot.thermal_c),
            "note": (
                "encoder_util_pct/emc_util_pct are null on L4T R39: this JetPack's tegrastats "
                "emits no NVENC or EMC_FREQ field, verified under active hardware encode."
            ),
        },
        fatal=False,
    )


def _check_disk(config: BluCapConfig) -> CheckResult:
    """Verify there is enough free space to start a session."""
    root = config.storage.root
    probe = root
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    try:
        usage = shutil.disk_usage(probe)
    except OSError as exc:
        return CheckResult(name="disk", passed=False, summary=f"cannot stat {probe}: {exc}", detail={})
    free_gb = usage.free / (1024.0**3)
    rate = config.estimated_bytes_per_second()
    minutes = ((free_gb - config.storage.autostop_free_gb) * (1024.0**3) / rate / 60.0) if rate else None
    passed = free_gb >= config.storage.min_free_gb
    return CheckResult(
        name="disk",
        passed=passed,
        summary=(
            f"{free_gb:.1f} GB free at {root} "
            f"(min to start {config.storage.min_free_gb:.0f} GB"
            + (f", ~{minutes:.0f} min of recording" if minutes and minutes > 0 else "")
            + ")"
        ),
        detail={
            "root": str(root),
            "exists": root.exists(),
            "free_gb": round(free_gb, 2),
            "total_gb": round(usage.total / (1024.0**3), 2),
            "min_free_gb": config.storage.min_free_gb,
            "estimated_MBps": round(rate / (1024 * 1024), 2),
            "est_minutes_left": round(minutes, 1) if minutes else None,
        },
    )


def _encoder_smoke_test(config: BluCapConfig, *, simulate: bool) -> CheckResult:
    """Encode a few synthetic frames end to end without touching a camera.

    Proves the encoder, parser and muxer can actually be instantiated and pushed
    data at the production resolution. It uses ``videotestsrc`` regardless of
    mode so it never disturbs a camera, and pins ``width=1920`` because that is
    the negotiation that matters.
    """
    from blucap.engine.glib_bridge import GstUnavailableError, ensure_gst

    try:
        gst, _glib, _app = ensure_gst()
    except GstUnavailableError as exc:
        return CheckResult(name="encoder_smoke_test", passed=False, summary=str(exc), detail={})

    if simulate or gst.ElementFactory.find("nvv4l2h265enc") is None:
        encoder = "videoconvert ! x264enc speed-preset=ultrafast tune=zerolatency"
        parser = "h264parse"
        label = "x264enc (software)"
    else:
        encoder = (
            "nvvidconv ! video/x-raw(memory:NVMM),format=NV12 ! "
            f"nvv4l2h265enc bitrate={config.cameras[0].bitrate} control-rate=1 iframeinterval=30"
        )
        parser = "h265parse"
        label = "nvv4l2h265enc (hardware)"

    height = config.cameras[0].height if config.cameras else 1536
    description = (
        f"videotestsrc num-buffers=15 is-live=false ! "
        f"video/x-raw,format=UYVY,width={SENSOR_WIDTH},height={height},framerate=30/1 ! "
        f"{encoder} ! {parser} ! fakesink sync=false"
    )

    try:
        pipeline = gst.parse_launch(description)
    except Exception as exc:  # noqa: BLE001
        return CheckResult(
            name="encoder_smoke_test",
            passed=False,
            summary=f"pipeline failed to build: {exc}",
            detail={"pipeline": description},
        )

    began = time.monotonic()
    try:
        pipeline.set_state(gst.State.PLAYING)
        bus = pipeline.get_bus()
        message = bus.timed_pop_filtered(
            int(_SMOKE_TEST_TIMEOUT_S * gst.SECOND), gst.MessageType.EOS | gst.MessageType.ERROR
        )
    finally:
        pipeline.set_state(gst.State.NULL)
    elapsed = time.monotonic() - began

    if message is None:
        return CheckResult(
            name="encoder_smoke_test",
            passed=False,
            summary=f"{label}: timed out after {_SMOKE_TEST_TIMEOUT_S:.0f} s with no EOS",
            detail={"pipeline": description},
        )
    if message.type == gst.MessageType.ERROR:
        error, debug = message.parse_error()
        return CheckResult(
            name="encoder_smoke_test",
            passed=False,
            summary=f"{label}: {error.message}",
            detail={"pipeline": description, "debug": debug},
        )
    return CheckResult(
        name="encoder_smoke_test",
        passed=True,
        summary=f"{label} encoded 15 frames at {SENSOR_WIDTH}x{height} in {elapsed:.2f} s",
        detail={"pipeline": description, "elapsed_s": round(elapsed, 3), "encoder": label},
    )


def _fit_period_us(samples: list[tuple[int, int]]) -> float | None:
    """Least-squares frame period from ``(timestamp_ns, v4l2_sequence)`` samples.

    Regresses arrival timestamp against v4l2 sequence number, so the slope is
    nanoseconds per frame *interval* and dropped frames are handled exactly
    (a gap in the sequence widens the abscissa by the right amount rather than
    biasing the fit).

    Using all samples instead of the endpoints is what makes the measurement
    trustworthy: per-frame arrival jitter of ~0.5 ms limits a two-point estimate
    to about +/-100 ppm over a 10 s capture, which is the same magnitude as the
    tolerance being tested, whereas the fit averages that jitter down by roughly
    the square root of the sample count.

    Args:
        samples: ``(timestamp_ns, sequence)`` pairs in capture order. Entries
            whose sequence is negative (driver did not populate it) are ignored.

    Returns:
        The fitted period in microseconds, or None when there are too few
        usable samples or the sequence numbers do not vary.
    """
    usable = [(float(seq), float(ts)) for ts, seq in samples if seq >= 0]
    if len(usable) < 3:
        return None
    count = float(len(usable))
    mean_x = sum(x for x, _ in usable) / count
    mean_y = sum(y for _, y in usable) / count
    covariance = sum((x - mean_x) * (y - mean_y) for x, y in usable)
    variance = sum((x - mean_x) ** 2 for x, _ in usable)
    if variance <= 0:
        return None
    slope_ns_per_frame = covariance / variance
    if slope_ns_per_frame <= 0:
        return None
    return slope_ns_per_frame / 1000.0


def _live_capture(config: BluCapConfig, *, seconds: float) -> dict[str, Any]:
    """Run a headless capture on every enabled camera and measure timing.

    Builds one pipeline per camera terminating in ``fakesink``, probes each
    v4l2src source pad, and reports per-camera frame period plus the
    inter-camera spread computed exactly as the running engine computes it.

    Args:
        config: Engine configuration.
        seconds: Capture duration.

    Returns:
        A result document with per-camera timing and spread statistics.
    """
    from blucap.engine.glib_bridge import GstUnavailableError, ensure_gst
    from blucap.engine.sync_monitor import SyncMonitor

    try:
        gst, glib, _app = ensure_gst()
    except GstUnavailableError as exc:
        return {"ran": False, "error": str(exc)}

    cameras = config.enabled_cameras
    monitor = SyncMonitor(config=config.sync, camera_ids=[c.id for c in cameras])
    stamps: dict[str, list[int]] = {c.id: [] for c in cameras}
    sequences: dict[str, list[int]] = {c.id: [] for c in cameras}
    pipelines: list[tuple[str, Any]] = []
    errors: list[str] = []

    for camera in cameras:
        description = (
            f"v4l2src device={camera.device} io-mode=2 do-timestamp=true name=src_{camera.id} ! "
            f"video/x-raw,format=UYVY,width={camera.width},height={camera.height},"
            f"framerate={camera.framerate}/1 ! fakesink sync=false"
        )
        try:
            pipeline = gst.parse_launch(description)
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{camera.id}: cannot build capture pipeline: {exc}")
            continue

        source = pipeline.get_by_name(f"src_{camera.id}")
        pad = source.get_static_pad("src") if source else None
        if pad is None:
            errors.append(f"{camera.id}: no source pad")
            continue

        def _probe(_pad: Any, info: Any, camera_id: str = camera.id) -> Any:
            buffer = info.get_buffer()
            if buffer is not None:
                stamps[camera_id].append(time.clock_gettime_ns(time.CLOCK_MONOTONIC))
                if buffer.offset != 0xFFFFFFFFFFFFFFFF:
                    sequences[camera_id].append(int(buffer.offset))
            return gst.PadProbeReturn.OK

        pad.add_probe(gst.PadProbeType.BUFFER, _probe)
        pipelines.append((camera.id, pipeline))

    if not pipelines:
        return {"ran": False, "error": "no camera pipelines could be built", "errors": errors}

    negotiated: dict[str, str | None] = {}
    try:
        # Start every camera before waiting on any of them. Starting them one at
        # a time would stagger the capture windows by the preroll time of each
        # pipeline, and that stagger would then be reported as inter-camera
        # spread -- a measurement artefact indistinguishable from a real trigger
        # fault, which is precisely what this check exists to detect.
        for camera_id, pipeline in pipelines:
            result = pipeline.set_state(gst.State.PLAYING)
            if result == gst.StateChangeReturn.FAILURE:
                errors.append(f"{camera_id}: pipeline failed to start")
        time.sleep(seconds)
        for camera_id, pipeline in pipelines:
            source = pipeline.get_by_name(f"src_{camera_id}")
            pad = source.get_static_pad("src") if source else None
            caps = pad.get_current_caps() if pad is not None else None
            negotiated[camera_id] = caps.to_string() if caps is not None else None
    finally:
        for _camera_id, pipeline in pipelines:
            pipeline.set_state(gst.State.NULL)

    # Replay the captured timestamps through the real sync monitor so that the
    # spread doctor reports is computed by exactly the code the engine uses.
    merged: list[tuple[int, str]] = [
        (ts, camera_id) for camera_id, values in stamps.items() for ts in values
    ]
    merged.sort()
    # A per-camera counter, not a constant: ``add_frame`` uses consecutive
    # indices to decide which inter-frame deltas are a single period, so passing
    # the same index for every frame would make every delta look like it spanned
    # a gap and would leave the monitor's period figures permanently empty.
    replay_index: dict[str, int] = {camera.id: 0 for camera in cameras}
    for ts, camera_id in merged:
        monitor.add_frame(camera_id, ts, replay_index.get(camera_id, 0))
        replay_index[camera_id] = replay_index.get(camera_id, 0) + 1
    ticks = []
    if merged:
        start, end = merged[0][0], merged[-1][0]
        cursor = start + 1_000_000_000
        while cursor <= end:
            ticks.append(monitor.evaluate(cursor))
            cursor += 1_000_000_000

    spreads = [t.max_spread_us for t in ticks if t.max_spread_us is not None]
    expected = config.sync.trigger_period_us
    per_camera: dict[str, Any] = {}
    for camera in cameras:
        values = stamps[camera.id]
        seq = sequences[camera.id]
        gaps = sum(max(0, b - a - 1) for a, b in zip(seq, seq[1:])) if len(seq) > 1 else 0

        # Discard the GMSL link-lock transient. Measured on this rig, the first
        # frames after stream start arrive with a ~109 ms gap followed by a
        # catch-up burst at ~14 ms spacing; including them would corrupt both
        # the rate and the period estimate.
        settle_ns = config.detection.startup_settle_ms * 1_000_000
        settled = (
            [(ts, s) for ts, s in zip(values, seq) if ts - values[0] >= settle_ns]
            if values and len(seq) == len(values)
            else [(ts, -1) for ts in values]
        )

        measured_fps: float | None = None
        period_us: float | None = None
        span_s: float | None = None
        if len(settled) > 1:
            first_ts, first_seq = settled[0]
            last_ts, last_seq = settled[-1]
            span_ns = last_ts - first_ts
            span_s = span_ns / 1e9
            if span_ns > 0:
                # Rate over the *observed* window, not the nominal request. The
                # pipelines keep delivering while the others are being shut down,
                # so dividing by the requested duration reported 36 fps for a
                # 30 fps camera.
                measured_fps = (len(settled) - 1) * 1e9 / span_ns

                # Fit the period by least squares over EVERY sample rather than
                # from the two endpoints. Endpoint estimation looked reasonable
                # and was badly wrong: each endpoint timestamp carries ~0.5 ms of
                # arrival jitter, so over a 10 s window the period is only
                # determined to ~+/-100 ppm -- the same size as the tolerance
                # being tested. The symptom was a different camera being flagged
                # as the outlier on every run (cam5 -114, then cam4 +118, then
                # cam1 -104 ppm), which is noise masquerading as a fault.
                #
                # Regressing timestamp against v4l2 sequence uses all ~300
                # samples, improving precision by roughly sqrt(N) to a few ppm,
                # and using the sequence number as the abscissa makes it exact in
                # the presence of dropped frames.
                period_us = _fit_period_us(settled)
                if period_us is None:
                    intervals = (
                        last_seq - first_seq
                        if first_seq >= 0 and last_seq > first_seq
                        else len(settled) - 1
                    )
                    if intervals > 0:
                        period_us = span_ns / intervals / 1000.0

        per_camera[camera.id] = {
            "frames": len(values),
            "frames_after_settle": len(settled),
            # Filled in below, once every camera has been measured: this camera's
            # median arrival offset from the six-camera slot median. It is the
            # value compared against the rig's recorded timing baseline.
            "offset_from_median_us": None,
            "expected_frames": int(camera.framerate * seconds),
            "observed_span_s": round(span_s, 3) if span_s else None,
            "median_period_us": round(period_us, 2) if period_us else None,
            "expected_period_us": expected,
            "deviation_ppm": (
                round((period_us - expected) / expected * 1e6, 1) if period_us else None
            ),
            "measured_fps": round(measured_fps, 3) if measured_fps else None,
            "seq_gaps": gaps,
            "negotiated_caps": negotiated.get(camera.id),
        }

    # Per-camera arrival offset from the slot median, averaged over the whole
    # capture. The sync monitor already computes this per tick; averaging its
    # ticks gives a stable per-rig figure to compare against the baseline.
    offset_samples: dict[str, list[float]] = {camera.id: [] for camera in cameras}
    for tick in ticks:
        for camera_id, offset in (tick.per_camera_median_offset_us or {}).items():
            if camera_id in offset_samples and offset is not None:
                offset_samples[camera_id].append(float(offset))
    for camera_id, samples in offset_samples.items():
        if samples and camera_id in per_camera:
            ordered = sorted(samples)
            per_camera[camera_id]["offset_from_median_us"] = round(
                ordered[len(ordered) // 2], 1
            )

    return {
        "ran": True,
        "seconds": seconds,
        "per_camera": per_camera,
        "spread": {
            "ticks": len(ticks),
            "max_us": max(spreads) if spreads else None,
            "mean_us": (sum(spreads) / len(spreads)) if spreads else None,
            "warn_threshold_us": config.sync.warn_spread_us,
            "fail_threshold_us": config.sync.fail_spread_us,
        },
        "errors": errors,
    }


def sync_baseline_from_live(live: dict[str, Any]) -> dict[str, Any]:
    """Extract the recordable timing baseline from a live-capture result.

    Args:
        live: The document returned by the ``--full`` live capture.

    Returns:
        A ``sync`` block suitable for :func:`blucap.engine.preflight.save_baseline`.
    """
    return {
        "captured_seconds": live.get("seconds"),
        "per_camera_offset_us": {
            camera_id: stats.get("offset_from_median_us")
            for camera_id, stats in (live.get("per_camera") or {}).items()
            if stats.get("offset_from_median_us") is not None
        },
        "per_camera_period_us": {
            camera_id: stats.get("median_period_us")
            for camera_id, stats in (live.get("per_camera") or {}).items()
            if stats.get("median_period_us") is not None
        },
        "spread_us": {
            "max": (live.get("spread") or {}).get("max_us"),
            "mean": (live.get("spread") or {}).get("mean_us"),
        },
        "note": (
            "Inter-camera arrival offsets measured at the v4l2 source pad. This is delivery skew "
            "through VI/CSI, not exposure skew: on a correctly triggered rig it is large but "
            "CONSTANT. Departure from these offsets indicates a trigger regression; the absolute "
            "value does not."
        ),
    }


def _compare_period_baseline(
    live: dict[str, Any], baseline_sync: dict[str, Any], config: BluCapConfig
) -> CheckResult:
    """Compare each camera's frame period against the recorded rig baseline.

    Period is the timing property that *is* reproducible across restarts, so it
    is the one worth baselining. Arrival phase is not -- see
    :func:`_check_trigger_lock`.

    Args:
        live: The live-capture result.
        baseline_sync: The recorded ``sync`` block.
        config: Engine configuration, for the tolerance.

    Returns:
        The comparison result.
    """
    recorded = baseline_sync.get("per_camera_period_us") or {}
    tolerance_ppm = config.sync.trigger_ppm_tolerance
    shifts: dict[str, float] = {}
    for camera_id, stats in (live.get("per_camera") or {}).items():
        measured = stats.get("median_period_us")
        expected = recorded.get(camera_id)
        if measured is None or not expected:
            continue
        shifts[camera_id] = (measured - expected) / expected * 1e6

    moved = {cam: v for cam, v in shifts.items() if abs(v) > tolerance_ppm}
    detail = {
        "tolerance_ppm": tolerance_ppm,
        "shift_from_baseline_ppm": {cam: round(v, 1) for cam, v in shifts.items()},
        "baseline_period_us": recorded,
    }
    if moved:
        rendered = ", ".join(f"{cam} {v:+.0f} ppm" for cam, v in sorted(moved.items()))
        return CheckResult(
            name="period_vs_baseline",
            passed=False,
            summary=(
                f"frame period has shifted from the recorded baseline: {rendered}. "
                "Check the deserializer configuration and the GMSL links."
            ),
            detail=detail,
        )
    return CheckResult(
        name="period_vs_baseline",
        passed=True,
        summary=f"all {len(shifts)} cameras hold their baseline frame period within +/-{tolerance_ppm:.0f} ppm",
        detail=detail,
    )


def _check_trigger_lock(live: dict[str, Any], config: BluCapConfig) -> CheckResult:
    """Verify the cameras are locked to one trigger, using rate rather than phase.

    This check exists because the obvious test -- "are all six cameras arriving
    at the same instant?" -- does not work on this rig, and measuring why was
    necessary to get the check right.

    Measured on the reference AGX Orin with six hardware-triggered ISX031s:

    * Every camera runs at 30.000 fps within +/-40 ppm of the 33333 us trigger.
    * Within one session the inter-camera arrival offsets are **constant**
      (jitter ~1.5 ms, no drift over 80 s), which is only possible if every
      sensor is locked to the same trigger.
    * Across restarts those offsets **change**: successive runs measured a max
      spread of 27.0, 31.5 and 25.9 ms with a different per-camera arrangement
      each time, always inside one 33.3 ms frame period.

    The conclusion is that each V4L2 stream begins at an arbitrary phase within
    the trigger cycle and then holds it. Absolute arrival spread is therefore
    *not* a usable health signal -- it is a fresh random draw below one frame
    period on every start -- and neither is comparing offsets against a recorded
    baseline, which is why that approach was tried and abandoned.

    What *is* diagnostic, and what this checks:

    1. Each camera's period matches the trigger period within tolerance.
    2. The cameras agree with **each other** on period. One camera that has
       silently dropped to free-running would diverge from the pack even if it
       happened to sit inside the absolute tolerance.
    3. The arrival spread stays below one frame period. Above that, cameras are
       more than one trigger apart and something is genuinely wrong.

    Args:
        live: The live-capture result.
        config: Engine configuration, for tolerances.

    Returns:
        The trigger-lock check result.
    """
    per_camera = live.get("per_camera") or {}
    ppm = {
        camera_id: stats["deviation_ppm"]
        for camera_id, stats in per_camera.items()
        if stats.get("deviation_ppm") is not None
    }
    expected_period_us = float(config.sync.trigger_period_us)
    frame_period_us = expected_period_us
    max_spread = (live.get("spread") or {}).get("max_us")
    tolerance = config.sync.trigger_ppm_tolerance

    problems: list[str] = []
    if not ppm:
        problems.append("no camera produced a usable frame period")

    outliers = {cam: value for cam, value in ppm.items() if abs(value) > tolerance}
    if outliers:
        rendered = ", ".join(f"{cam} {value:+.0f} ppm" for cam, value in sorted(outliers.items()))
        problems.append(f"period deviates from the trigger beyond +/-{tolerance:.0f} ppm: {rendered}")

    # Cameras must agree with each other, not merely with the nominal value.
    if len(ppm) > 1:
        disagreement = max(ppm.values()) - min(ppm.values())
        if disagreement > tolerance * 2:
            problems.append(
                f"cameras disagree on frame period by {disagreement:.0f} ppm "
                f"(min {min(ppm.values()):+.0f}, max {max(ppm.values()):+.0f}); a camera that has "
                "gone free-running diverges from the others"
            )
    else:
        disagreement = 0.0

    if max_spread is not None and max_spread > frame_period_us:
        problems.append(
            f"inter-camera arrival spread {max_spread:.0f} us exceeds one frame period "
            f"({frame_period_us:.0f} us), so cameras are more than one trigger apart"
        )

    detail = {
        "per_camera_deviation_ppm": ppm,
        "ppm_tolerance": tolerance,
        "inter_camera_ppm_disagreement": round(disagreement, 1),
        "max_spread_us": max_spread,
        "frame_period_us": frame_period_us,
        "note": (
            "Absolute arrival spread is NOT checked against sync.warn_spread_us here. On this rig "
            "each V4L2 stream starts at an arbitrary phase within the trigger cycle and holds it, "
            "so spread is a fresh random draw below one frame period on every start. Rate lock, "
            "inter-camera rate agreement, and a spread bounded by one frame period are the signals "
            "that actually indicate a healthy trigger."
        ),
    }

    if problems:
        return CheckResult(
            name="trigger_lock", passed=False, summary="; ".join(problems), detail=detail
        )
    return CheckResult(
        name="trigger_lock",
        passed=True,
        summary=(
            f"{len(ppm)} cameras locked to the {expected_period_us:.0f} us trigger "
            f"(all within {max(abs(v) for v in ppm.values()):.0f} ppm, mutual disagreement "
            f"{disagreement:.0f} ppm, spread {max_spread:.0f} us < one {frame_period_us:.0f} us frame)"
            if ppm and max_spread is not None
            else "trigger lock verified"
        ),
        detail=detail,
    )


def run_doctor(config: BluCapConfig, *, full: bool = False, simulate: bool = False) -> dict[str, Any]:
    """Run the diagnostic suite.

    Args:
        config: Engine configuration.
        full: Additionally run a 10 s live capture on every camera.
        simulate: Skip hardware-only checks.

    Returns:
        The report document. ``report["passed"]`` and the ``exit_code`` helper
        drive the process exit status.
    """
    report = DoctorReport(mode="full" if full else "quick")
    platform = collect_platform_info()
    report.platform = platform.to_dict()

    report.add(
        CheckResult(
            name="platform",
            passed=True,
            summary=(
                f"L4T {platform.l4t_release or 'n/a'}, kernel {platform.kernel_release}, "
                f"GStreamer {platform.gstreamer_version or 'n/a'}, "
                f"driver {platform.camera_driver or 'n/a'}"
            ),
            detail=platform.to_dict(),
            fatal=False,
        )
    )

    for result in check_elements(simulate=simulate, thumbnails=True):
        report.add(result)

    if simulate:
        report.add(
            CheckResult(
                name="devices",
                passed=True,
                summary="skipped in simulate mode",
                detail={"simulate": True},
                fatal=False,
            )
        )
    else:
        for camera in config.enabled_cameras:
            report.add(check_device(camera))
        for result in check_frame_sync(config):
            report.add(result)
        for result in check_serial_devices(config):
            report.add(result)

    baseline_check, _block = compare_baseline(platform, config.baseline, force=False)
    report.add(baseline_check)
    report.add(_check_power_mode(platform.power_mode))
    report.add(_check_disk(config))
    report.add(_check_clock())
    report.add(_check_tegrastats())
    report.add(_encoder_smoke_test(config, simulate=simulate))

    if full and not simulate:
        live = _live_capture(config, seconds=LIVE_CAPTURE_SECONDS)
        report.live = live
        if not live.get("ran"):
            report.add(
                CheckResult(
                    name="live_capture",
                    passed=False,
                    summary=f"live capture did not run: {live.get('error')}",
                    detail=live,
                )
            )
        else:
            # Clamp verification on the caps the live capture actually negotiated.
            for camera in config.enabled_cameras:
                caps = (live["per_camera"].get(camera.id) or {}).get("negotiated_caps")
                report.add(assert_no_clamp(camera, caps))

            problems: list[str] = []
            for camera_id, stats in live["per_camera"].items():
                if stats["frames"] == 0:
                    problems.append(f"{camera_id} produced no frames")
                    continue
                # Compare the measured rate against the configured trigger rate.
                # Comparing raw counts against a nominal duration is unreliable
                # because the observation window is not exactly `seconds` long.
                measured = stats.get("measured_fps")
                camera_cfg = config.camera(camera_id)
                if measured is not None and abs(measured - camera_cfg.framerate) > camera_cfg.framerate * 0.02:
                    problems.append(
                        f"{camera_id} delivered {measured:.2f} fps against a configured "
                        f"{camera_cfg.framerate} fps trigger"
                    )
            # Frame period is judged by _check_trigger_lock, which compares the
            # cameras against each other as well as against the nominal value.
            # Duplicating an absolute per-camera threshold here would report the
            # same fault twice with less context.
            max_spread = (live.get("spread") or {}).get("max_us")
            report.add(_check_trigger_lock(live, config))
            baseline_sync = load_sync_baseline(config.baseline.path)
            if baseline_sync and baseline_sync.get("per_camera_period_us"):
                report.add(_compare_period_baseline(live, baseline_sync, config))
            report.add(
                CheckResult(
                    name="live_capture",
                    passed=not problems,
                    summary=(
                        "; ".join(problems)
                        if problems
                        else (
                            f"{len(live['per_camera'])} cameras captured for "
                            f"{LIVE_CAPTURE_SECONDS:.0f} s at 30 fps"
                            + (f"; arrival spread {max_spread:.0f} us" if max_spread else "")
                        )
                    ),
                    detail=live,
                )
            )
    elif full and simulate:
        report.add(
            CheckResult(
                name="live_capture",
                passed=True,
                summary="skipped: --full live capture requires real cameras",
                detail={"simulate": True},
                fatal=False,
            )
        )

    return report.to_dict()
