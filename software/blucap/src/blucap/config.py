"""Configuration model and loader for ``/etc/blucap/config.yaml``.

The configuration is validated with pydantic v2 in strict ``extra="forbid"``
mode: an unknown key is an error, reported with its exact dotted path
(``cameras.2.bitrat``) so that a typo in a fleet-deployed config fails at
service start with an actionable message instead of being silently ignored.

The config is read exactly once, at engine start. Changing it requires
``systemctl restart blucap-engine``; this is deliberate, because the encoder
settings and camera map are snapshotted into every session manifest and a
mid-session change would invalidate that record.

Sensor constraint
-----------------
The Sony ISX031 used by the e-con STURDeCAM31 is a 1920x1536 part. It
advertises exactly two frame sizes and nothing else::

    1920x1536 @ 30/60 fps
    1920x1080 @ 30/60 fps

V4L2 *silently clamps* an out-of-range request -- asking for 2048 wide returns
1920 with no error -- but GStreamer caps negotiation is strict, so the caps
must pin ``width=1920`` exactly or the pipeline fails ``not-negotiated`` at
startup. :data:`SENSOR_WIDTH` and :data:`SENSOR_HEIGHTS` are the single source
of truth for that constraint and are enforced here, in the pipeline caps, in
the preflight clamp check and in the storage math.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Annotated, Any, Final, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

__all__ = [
    "SENSOR_WIDTH",
    "SENSOR_HEIGHTS",
    "SENSOR_FRAMERATES",
    "DEFAULT_CONFIG_PATH",
    "BluCapConfig",
    "CameraConfig",
    "ImuConfig",
    "GnssConfig",
    "BaselineConfig",
    "StorageConfig",
    "SyncConfig",
    "ThermalConfig",
    "WatchdogConfig",
    "DetectionConfig",
    "MetricsConfig",
    "ThumbnailConfig",
    "EncoderConfig",
    "RuntimeConfig",
    "ConfigError",
    "load_config",
    "format_validation_error",
]

#: The ISX031 is a 1920-wide part. This value appears in pipeline caps, config
#: defaults, simulate caps, preflight clamp assertions and storage math.
SENSOR_WIDTH: Final[int] = 1920

#: The only two heights the ISX031 advertises.
SENSOR_HEIGHTS: Final[tuple[int, ...]] = (1536, 1080)

#: The only two frame rates the ISX031 advertises.
SENSOR_FRAMERATES: Final[tuple[int, ...]] = (30, 60)

DEFAULT_CONFIG_PATH: Final[Path] = Path("/etc/blucap/config.yaml")

#: Environment variable that overrides the config path (used by tests and by
#: ``blucap-engine --config``).
CONFIG_PATH_ENV: Final[str] = "BLUCAP_CONFIG"


class ConfigError(Exception):
    """Raised when the configuration file is missing, unreadable or invalid.

    The message is intended to be printed verbatim to an operator's terminal or
    to the journal; it names the offending key by dotted path.
    """


class _Strict(BaseModel):
    """Base model: unknown keys are errors, values are validated on assignment."""

    model_config = ConfigDict(extra="forbid", validate_assignment=True, frozen=False)


class CameraConfig(_Strict):
    """One physical GMSL2 camera.

    Attributes:
        id: Stable logical identifier used in filenames, event records and the
            manifest. Must be filesystem-safe.
        device: Path to the V4L2 node. In production this is a udev symlink
            such as ``/dev/cam_front_wide`` so that a deserializer channel maps
            to the same logical camera across reboots.
        role: Optical role of the lens. Purely descriptive; carried into the
            manifest for the annotation team.
        position: Mounting position on the vehicle.
        bitrate: Encoder target bitrate in bits/second.
        width: Frame width. Must be :data:`SENSOR_WIDTH`.
        height: Frame height. Must be one of :data:`SENSOR_HEIGHTS`.
        framerate: Capture rate in fps. The rig is hardware-triggered at 30 fps
            by the deserializer FPGA, so 30 is the normal value.
        enabled: Set false to keep a camera in the config but out of sessions.
    """

    id: Annotated[str, Field(min_length=1, max_length=64, pattern=r"^[A-Za-z0-9_-]+$")]
    device: str
    role: Literal["wide", "narrow"]
    position: Literal["front", "front_left", "front_right", "left", "right", "rear", "rear_left", "rear_right"]
    bitrate: Annotated[int, Field(ge=1_000_000, le=200_000_000)] = 25_000_000
    width: Annotated[int, Field()] = SENSOR_WIDTH
    height: Annotated[int, Field()] = SENSOR_HEIGHTS[0]
    framerate: Annotated[int, Field()] = 30
    enabled: bool = True

    @field_validator("device")
    @classmethod
    def _device_is_absolute(cls, v: str) -> str:
        if not v.startswith("/"):
            raise ValueError(f"device must be an absolute path, got {v!r}")
        return v

    @field_validator("width")
    @classmethod
    def _width_matches_sensor(cls, v: int) -> int:
        if v != SENSOR_WIDTH:
            raise ValueError(
                f"width must be {SENSOR_WIDTH}: the ISX031 advertises only "
                f"{SENSOR_WIDTH}x{SENSOR_HEIGHTS[0]} and {SENSOR_WIDTH}x{SENSOR_HEIGHTS[1]}. "
                f"V4L2 silently clamps a larger request but GStreamer caps negotiation "
                f"is strict, so width={v} would fail not-negotiated at startup."
            )
        return v

    @field_validator("height")
    @classmethod
    def _height_matches_sensor(cls, v: int) -> int:
        if v not in SENSOR_HEIGHTS:
            raise ValueError(
                f"height must be one of {list(SENSOR_HEIGHTS)} (ISX031 advertises no other size), got {v}"
            )
        return v

    @field_validator("framerate")
    @classmethod
    def _framerate_matches_sensor(cls, v: int) -> int:
        if v not in SENSOR_FRAMERATES:
            raise ValueError(
                f"framerate must be one of {list(SENSOR_FRAMERATES)} (ISX031 advertises no other rate), got {v}"
            )
        return v

    @property
    def megapixels(self) -> float:
        """Frame size in megapixels, used for storage and bandwidth reporting."""
        return (self.width * self.height) / 1_000_000.0


class EncoderConfig(_Strict):
    """Encoder settings snapshotted into every manifest.

    Encoding is irreversible, so these settings are part of the delivered
    product and are recorded alongside the video rather than merely applied.

    Attributes:
        codec: ``h265`` on Jetson. Simulate mode forces H.264 and records that
            substitution in the manifest.
        control_rate: ``1`` selects constant bitrate on ``nvv4l2h265enc``.
        iframe_interval: GOP length in frames. 30 at 30 fps is a 1 s GOP, which
            bounds seek granularity for the annotation tooling.
        insert_sps_pps: Repeat SPS/PPS at every IDR so a stream that is cut at
            an arbitrary point still decodes from the next keyframe.
        maxperf_enable: Pin the encoder clocks high. Deprecated by NVIDIA but
            still honoured on this L4T; harmless if ignored.
        fragment_duration_ms: fMP4 fragment length. 1000 ms is mandatory for
            crash safety -- see :mod:`blucap.engine.pipeline`.
    """

    codec: Literal["h265", "h264"] = "h265"
    control_rate: Literal[0, 1] = 1
    iframe_interval: Annotated[int, Field(ge=1, le=600)] = 30
    insert_sps_pps: bool = True
    maxperf_enable: bool = True
    fragment_duration_ms: Annotated[int, Field(ge=100, le=10_000)] = 1000


class StorageConfig(_Strict):
    """Where sessions are written and when to refuse or stop recording.

    Attributes:
        root: Session root directory. One subdirectory per session.
        segment_seconds: ``splitmuxsink`` segment length.
        min_free_gb: Refuse to *start* a session below this much free space.
        warn_free_gb: Emit ``disk.warn`` below this.
        autostop_free_gb: Cleanly stop the session below this. Must be lower
            than ``min_free_gb`` or a session could stop the moment it starts.
        keep_free_gb_margin: Reserved headroom excluded from "time remaining"
            estimates shown to the operator.
    """

    root: Path = Path("/data/sessions")
    segment_seconds: Annotated[int, Field(ge=5, le=3600)] = 60
    min_free_gb: Annotated[float, Field(ge=0)] = 50.0
    warn_free_gb: Annotated[float, Field(ge=0)] = 100.0
    autostop_free_gb: Annotated[float, Field(ge=0)] = 20.0
    keep_free_gb_margin: Annotated[float, Field(ge=0)] = 5.0

    @model_validator(mode="after")
    def _thresholds_ordered(self) -> StorageConfig:
        if not (self.autostop_free_gb < self.min_free_gb <= self.warn_free_gb):
            raise ValueError(
                "disk thresholds must satisfy autostop_free_gb < min_free_gb <= warn_free_gb, got "
                f"autostop_free_gb={self.autostop_free_gb}, min_free_gb={self.min_free_gb}, "
                f"warn_free_gb={self.warn_free_gb}"
            )
        return self


class FrameSyncConfig(_Strict):
    """Deserializer-driven frame sync -- the e-con internal trigger.

    The ISX031 driver exposes a ``frame_sync_mode`` V4L2 control. With it at
    ``0`` the six sensors free-run against a common GMSL clock: frequency-locked
    but staggered by up to half a frame period. With it at ``1`` each sensor
    slaves its readout to the FSIN edge produced by the deserializer's ``mcu_pwm``
    generator (I2C ``8-0042``), and the measured inter-camera spread collapses
    from ~23 ms to ~40 us.

    The control has ``default=0`` and lives in the driver instance, so a reboot
    or a driver reload silently returns the rig to free-running. Nothing about
    that failure is visible downstream: fps stays nominal, no frames drop, the
    verdict is CLEAN, and only the frame tuples are wrong. This block exists so
    the engine sets the control itself, reads it back, and records what it
    actually got -- a session must never *assume* it was triggered.

    Attributes:
        enabled: Request hardware frame sync for the session. The engine writes
            the control on every enabled camera during preflight.
        control: Name of the V4L2 control. Configurable because it is a vendor
            driver extension, not a UAPI-standard control.
        require: Treat a camera that will not accept or read back the requested
            value as a preflight *failure*. False downgrades it to a warning,
            which is appropriate only on a bench where a channel is known dead.
        verify_readback: Read the control back after writing and compare. There
            is no reason to turn this off except to debug the driver itself.
    """

    enabled: bool = False
    control: Annotated[str, Field(min_length=1, max_length=64, pattern=r"^[A-Za-z0-9_]+$")] = (
        "frame_sync_mode"
    )
    require: bool = True
    verify_readback: bool = True


class ClocksConfig(_Strict):
    """Which clock the per-frame timestamps are taken from.

    ``v4l2src`` can stamp a buffer two ways, and the choice decides what
    ``pts_ns`` in the frame sidecar actually means.

    ``arrival``
        ``do-timestamp=true``. GStreamer stamps the buffer with the pipeline
        clock when it arrives at the source pad. This includes V4L2 dequeue,
        scheduling and pipeline latency. Measured on this rig it carries about
        209 us of jitter with occasional 3.6 ms excursions.

    ``hardware``
        ``do-timestamp=false``. The buffer keeps the timestamp the driver
        latched in the VI capture descriptor -- the actual capture instant, not
        when userspace got to it. This is the same Tegra TSC counter that
        ``mttcan`` uses to stamp CAN frames, which is what lets CAN and video be
        correlated with no software mapping between them.

    The catch is that the TSC epoch is SoC power-on, not kernel boot, so these
    timestamps do not share an origin with ``CLOCK_MONOTONIC``. Measured on this
    host the gap was 1850.06 s. The engine therefore probes the offset at
    session start and again at stop and records both in the manifest, rather
    than assuming it is a constant: ``CLOCK_MONOTONIC`` is NTP-slewed and the
    TSC is not, so the two diverge slowly over a long session.

    Attributes:
        capture_timestamps: ``arrival`` or ``hardware``, as above. Defaults to
            ``arrival`` because that is what every session recorded before this
            option existed; changing the default would silently change the
            meaning of ``pts_ns`` for already-collected data.
        probe_tsc_offset: Measure the TSC-to-CLOCK_MONOTONIC offset at session
            start and stop. Independent of ``capture_timestamps`` -- the offset
            is worth recording even on an ``arrival`` session, since it is what
            a later CAN integration needs.
        tsc_probe_frames: Buffers to sample per offset probe. The offset is
            taken as the *minimum* of ``mono - pts`` across the sample, not the
            mean: arrival delay is strictly positive and one-sided, so the
            minimum is the least-contaminated estimator of the true offset.
    """

    capture_timestamps: Literal["arrival", "hardware"] = "arrival"
    probe_tsc_offset: bool = True
    tsc_probe_frames: Annotated[int, Field(ge=10, le=2000)] = 120


class SyncConfig(_Strict):
    """Inter-camera synchronisation thresholds.

    The rig is hardware-triggered, so all six sensors should expose within the
    same trigger slot. Spread is the max-minus-min of the per-camera
    CLOCK_MONOTONIC arrival stamps within one slot.

    Attributes:
        slot_us: Trigger slot width. 33333 us at 30 fps.
        warn_spread_us: Above this, log ``sync.spread_warn``.
        fail_spread_us: Above this, log ``sync.spread_fail`` and open a tainted
            range in the manifest.
        recover_seconds: Consecutive seconds below ``warn_spread_us`` required
            to close a tainted range.
        trigger_period_us: Expected inter-frame period. 33333 us at 30 fps.
        trigger_ppm_tolerance: Deviation of the median period from
            ``trigger_period_us``, in parts per million, that counts as
            anomalous. Catches deserializer drift or a camera that has silently
            dropped to free-running.
        trigger_anomaly_seconds: How long the deviation must persist before
            ``sync.trigger_anomaly`` is emitted.
        min_cameras_for_spread: Spread is undefined below this many cameras
            reporting in a slot.
    """

    slot_us: Annotated[int, Field(ge=1000, le=1_000_000)] = 33333
    warn_spread_us: Annotated[int, Field(ge=1)] = 2000
    fail_spread_us: Annotated[int, Field(ge=1)] = 10000
    recover_seconds: Annotated[int, Field(ge=1, le=600)] = 10
    trigger_period_us: Annotated[int, Field(ge=1000, le=1_000_000)] = 33333
    trigger_ppm_tolerance: Annotated[float, Field(ge=1.0)] = 100.0
    trigger_anomaly_seconds: Annotated[int, Field(ge=1, le=600)] = 10
    min_cameras_for_spread: Annotated[int, Field(ge=2)] = 2

    @model_validator(mode="after")
    def _spread_ordered(self) -> SyncConfig:
        if self.warn_spread_us >= self.fail_spread_us:
            raise ValueError(
                "warn_spread_us must be < fail_spread_us, got "
                f"warn_spread_us={self.warn_spread_us}, fail_spread_us={self.fail_spread_us}"
            )
        return self


class ThermalConfig(_Strict):
    """Thermal thresholds in degrees Celsius.

    Attributes:
        warn_c: Emit ``thermal.warn``.
        critical_c: Emit ``thermal.critical`` and cleanly stop the session,
            recording the reason in the manifest.
        zones: Thermal zone names to watch. Empty means auto-discover every
            readable zone under ``/sys/class/thermal``. On this L4T the
            ``cv[0-2]-thermal`` zones exist but return an empty ``temp``; they
            are skipped automatically.
    """

    warn_c: Annotated[float, Field(ge=0, le=150)] = 85.0
    critical_c: Annotated[float, Field(ge=0, le=150)] = 95.0
    zones: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _thermal_ordered(self) -> ThermalConfig:
        if self.warn_c >= self.critical_c:
            raise ValueError(
                f"warn_c must be < critical_c, got warn_c={self.warn_c}, critical_c={self.critical_c}"
            )
        return self


class DetectionConfig(_Strict):
    """Frame-loss detection policy.

    Attributes:
        startup_settle_ms: Grace period after a camera's *first* frame during
            which sequence gaps are recorded at INFO with
            ``startup_settling: true`` and excluded from the session verdict,
            health degradation and tainted ranges.

            This is not leniency for its own sake. Measured on the target rig,
            the GMSL2 link lock produces a real gap at stream start every time:
            v4l2 sequence jumps 0 -> 3 with a 109 ms inter-arrival gap, followed
            by a catch-up burst at ~14 ms spacing before settling to 33.3 ms.
            Those frames genuinely were lost by the driver, so they are still
            detected and still written to ``events.ndjson`` -- nothing is hidden
            -- but counting a deterministic link-negotiation artefact as a data
            quality fault would mark every single session tainted and destroy
            the signal value of the verdict.

            Set to 0 to account for startup drops exactly like any other.
        count_tolerance: Allowed deviation in the per-second frame count before
            a shortfall without a sequence gap is reported. The rig is
            hardware-triggered at 30 fps, so the expected count is the camera's
            framerate; +/- 1 absorbs the boundary effect of a frame landing
            either side of the one-second sampling edge.
        min_shortfall_frames: Shortfalls smaller than this are ignored entirely,
            preventing a permanent 1-frame sampling artefact from generating an
            event every second for two hours.
    """

    startup_settle_ms: Annotated[int, Field(ge=0, le=30_000)] = 1500
    count_tolerance: Annotated[int, Field(ge=0, le=10)] = 1
    min_shortfall_frames: Annotated[int, Field(ge=1, le=30)] = 2


class WatchdogConfig(_Strict):
    """Per-camera stall detection and recovery policy.

    Attributes:
        stall_ms: No buffer on the source pad for this long is a stall.
        restart_window_s: A second stall within this window escalates from
            restart to disable.
        max_restarts_in_window: Restarts tolerated inside ``restart_window_s``
            before the camera is disabled and the session continues DEGRADED.
        restart_timeout_ms: Give up on a pipeline restart after this long.
        systemd_watchdog_interval_s: How often the asyncio loop sends
            ``WATCHDOG=1``. Must be well under the unit's ``WatchdogSec``.
    """

    stall_ms: Annotated[int, Field(ge=50, le=60_000)] = 500
    restart_window_s: Annotated[int, Field(ge=1, le=3600)] = 60
    max_restarts_in_window: Annotated[int, Field(ge=0, le=10)] = 1
    restart_timeout_ms: Annotated[int, Field(ge=100, le=60_000)] = 10_000
    systemd_watchdog_interval_s: Annotated[float, Field(ge=0.5, le=60.0)] = 5.0


class MetricsConfig(_Strict):
    """Metrics sampling and the in-memory ring buffer served to clients.

    Attributes:
        interval_seconds: Sample period for ``metrics.jsonl``.
        ring_minutes: How much history to keep in memory for GUI charts.
        tegrastats_interval_ms: ``tegrastats --interval``.
        tegrastats_enabled: Set false to skip tegrastats entirely and use the
            sysfs/procfs path from the start.
    """

    interval_seconds: Annotated[float, Field(ge=0.2, le=60.0)] = 2.0
    ring_minutes: Annotated[int, Field(ge=1, le=120)] = 10
    tegrastats_interval_ms: Annotated[int, Field(ge=100, le=10_000)] = 1000
    tegrastats_enabled: bool = True


class ThumbnailConfig(_Strict):
    """On-demand preview stream. Off by default; never decodes full streams.

    When a client requests thumbnails for a camera the engine adds a tee with a
    downscaled JPEG appsink branch *for that camera only*, and frames are
    pushed over the event socket as base64.
    """

    enabled: bool = False
    width: Annotated[int, Field(ge=64, le=1920)] = 320
    height: Annotated[int, Field(ge=64, le=1536)] = 240
    fps: Annotated[int, Field(ge=1, le=10)] = 1
    jpeg_quality: Annotated[int, Field(ge=10, le=100)] = 70


class RuntimeConfig(_Strict):
    """Sockets, logging and the engine-wide event log.

    Attributes:
        control_socket: JSON-RPC 2.0 control socket. Mode 0660, group blucap.
        event_socket: Newline-delimited JSON event stream socket.
        runtime_dir: Directory holding both sockets; created by tmpfiles.d.
        log_level: Root log level for the engine.
        log_json: Emit logs as JSON objects instead of human text.
        engine_event_log: Size-rotated engine-wide event file that spans
            sessions, complementing the append-only per-session log.
        engine_event_log_max_bytes: Rotation threshold.
        engine_event_log_backups: Rotated files to retain.
        journald_mirror: Mirror events to the journal at matching severity by
            writing syslog-prefixed lines to stderr.
    """

    control_socket: Path = Path("/run/blucap/control.sock")
    event_socket: Path = Path("/run/blucap/events.sock")
    runtime_dir: Path = Path("/run/blucap")
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    log_json: bool = False
    engine_event_log: Path = Path("/var/log/blucap/engine-events.ndjson")
    engine_event_log_max_bytes: Annotated[int, Field(ge=64_000)] = 64 * 1024 * 1024
    engine_event_log_backups: Annotated[int, Field(ge=0, le=100)] = 5
    journald_mirror: bool = True


class BaselineConfig(_Strict):
    """Known-good software baseline the engine refuses to deviate from.

    Captured on a rig that has passed hardware acceptance, via
    ``blucap doctor --capture-baseline``. At session start the engine compares
    the live versions against these values and refuses to start on mismatch
    unless ``--force`` is given, in which case the forced mismatch is logged as
    a WARN incident and recorded in the manifest.

    An unset (``None``) field is not compared, so a partial baseline is valid.

    Attributes:
        path: File holding the captured baseline. Values in this model act as
            inline overrides and take precedence over the file.
        enforce: Master switch. False disables baseline comparison entirely.
    """

    path: Path = Path("/etc/blucap/baseline.json")
    enforce: bool = True
    l4t_release: str | None = None
    kernel_release: str | None = None
    gstreamer_version: str | None = None
    camera_driver: str | None = None


class _SerialSensorConfig(_Strict):
    """Fields shared by every serial sensor.

    Both sensors are optional and default to ``enabled: false`` so that a rig
    with no IMU or GNSS validates an unchanged ``config.yaml``.

    Attributes:
        enabled: Master switch. False keeps the sensor in the config but out of
            every session, exactly like ``CameraConfig.enabled``.
        id: Stable logical identifier used in the session subdirectory name, in
            filenames, in event details and in the manifest. Constrained to the
            same character set as a camera id because the same downstream
            tooling globs both.
        device: Absolute path to the tty. In production this is a udev symlink
            (``/dev/blucap_imu``) because ``/dev/ttyUSB0`` and ``/dev/ttyACM0``
            are assigned in probe order and are not stable across reboots or a
            USB re-enumeration.
        baudrate: Line rate. Ignored by USB CDC-ACM devices such as the NEO-F9P,
            which negotiate at USB speed regardless, but still required by the
            serial layer and honoured by real UART bridges like the Xsens FTDI.
        required: When true a missing or unopenable device fails preflight and
            blocks session start, exactly like a missing camera. When false --
            the default -- it degrades to a WARN and the cameras still record.
            A loose USB plug should not cost a drive.
        stall_ms: Silence beyond this is treated as a stall and triggers the
            reopen/disable escalation. Must be several sample periods so that
            normal scheduling jitter cannot trip it.
        log_raw: Write the untouched device byte stream alongside the parsed
            CSV. Costs little and means a parser bug is recoverable: the data
            can be re-derived offline. Note this preserves only what the device
            was *configured to emit* -- enabling an extra output later is not
            retroactive.
        timebase_window: Number of ``(device counter, arrival)`` pairs held for
            the clock fit. Larger is steadier but slower to follow a real drift
            change.
        timebase_min_samples: Pairs required before the fit is reported as
            valid. Below this the model fields are ``None``, never zero: "we
            could not measure" and "we measured zero" must not look alike.
    """

    enabled: bool = False
    id: Annotated[str, Field(min_length=1, max_length=64, pattern=r"^[A-Za-z0-9_-]+$")] = "sensor"
    device: str = "/dev/null"
    baudrate: Annotated[int, Field(ge=9600, le=4_000_000)] = 115_200
    required: bool = False
    stall_ms: Annotated[int, Field(ge=50, le=60_000)] = 1_000
    log_raw: bool = True
    timebase_window: Annotated[int, Field(ge=16, le=8192)] = 256
    timebase_min_samples: Annotated[int, Field(ge=8, le=4096)] = 64

    @field_validator("device")
    @classmethod
    def _device_is_absolute(cls, v: str) -> str:
        if not v.startswith("/"):
            raise ValueError(f"device must be an absolute path, got {v!r}")
        return v

    @model_validator(mode="after")
    def _window_covers_minimum(self) -> _SerialSensorConfig:
        if self.timebase_min_samples > self.timebase_window:
            raise ValueError(
                f"timebase_min_samples ({self.timebase_min_samples}) must not exceed "
                f"timebase_window ({self.timebase_window}); the fit would never become valid"
            )
        return self


class ImuConfig(_SerialSensorConfig):
    """Xsens MTi-series IMU on a serial port.

    Timing note, and the reason ``SampleTimeFine`` is not optional
    ---------------------------------------------------------------
    The MTi-1 development board presents through an FTDI bridge whose
    ``latency_timer`` defaults to **16 ms**: the chip holds received bytes until
    its buffer fills or that timer expires, so samples arrive in bursts sharing
    almost the same arrival timestamp. Measured on this rig,
    ``/sys/bus/usb-serial/devices/ttyUSB0/latency_timer`` read ``16``.

    At 100 Hz that is more than one full sample period of quantisation, so an
    arrival timestamp is *not* a usable sample time. Two independent defences
    are applied: the shipped udev rule sets ``latency_timer`` to 1, and the
    engine derives sample time from the device's own 10 kHz ``SampleTimeFine``
    counter fitted against ``CLOCK_MONOTONIC``. The counter is therefore always
    requested in the output configuration regardless of the flags below.

    Attributes:
        rate_hz: Output data rate requested from the device. Must fit in the
            configured ``baudrate``: at roughly 40 bytes per sample, 400 Hz
            needs about 160 kbit/s of payload before framing, so raise
            ``baudrate`` before raising this.
        include_magnetometer: Request calibrated magnetic field. Off by default;
            it is unhelpful near a vehicle's own electrical noise unless you
            intend to calibrate for it.
        include_quaternion: Request the device's on-board orientation estimate.
            Off by default -- it is a filtered product, not a measurement, and
            recording it invites it being mistaken for one.
    """

    id: Annotated[str, Field(min_length=1, max_length=64, pattern=r"^[A-Za-z0-9_-]+$")] = "imu0"
    device: str = "/dev/blucap_imu"
    baudrate: Annotated[int, Field(ge=9600, le=4_000_000)] = 115_200
    stall_ms: Annotated[int, Field(ge=50, le=60_000)] = 500
    rate_hz: Annotated[int, Field(ge=1, le=400)] = 100
    include_magnetometer: bool = False
    include_quaternion: bool = False


class GnssConfig(_SerialSensorConfig):
    """u-blox NEO-F9P GNSS receiver on a serial port.

    Absolute time without PPS
    -------------------------
    No PPS line is wired on this rig. ``UBX-NAV-PVT`` carries UTC, but it
    reaches the host over USB with an unmodelled latency of tens of
    milliseconds, so GNSS time is recorded and *modelled* -- never used to step
    or slew ``CLOCK_REALTIME``. The engine reports the measured offset, its
    drift and its residual scatter so a consumer can see how far to trust it.
    Wiring PPS later improves the numbers without changing the data model.

    Attributes:
        nav_rate_hz: Navigation solution rate. The F9P sustains 25 Hz on a
            single constellation but far less with all four enabled; 5 Hz is a
            safe default for full multi-GNSS.
        include_nav_sat: Request per-satellite detail (CN0, elevation, azimuth,
            use flags) each epoch. Off by default. Turn it on to diagnose *why*
            a fix degraded -- urban canyon, antenna placement -- rather than
            only seeing that it did.
        include_raw_observables: Request ``RXM-RAWX`` and ``RXM-SFRBX``, the
            carrier-phase and ephemeris messages needed to post-process the
            track to centimetre accuracy against a base station or CORS
            network. Off by default; without it the F9P gives standalone
            metre-level only, and this cannot be recovered after the fact.
        dynamic_model: Receiver dynamic model. ``automotive`` constrains the
            solution with vehicle motion assumptions and is correct for a road
            vehicle; ``portable`` is the receiver default and is looser.
    """

    id: Annotated[str, Field(min_length=1, max_length=64, pattern=r"^[A-Za-z0-9_-]+$")] = "gnss0"
    device: str = "/dev/blucap_gnss"
    stall_ms: Annotated[int, Field(ge=50, le=60_000)] = 3_000
    nav_rate_hz: Annotated[int, Field(ge=1, le=25)] = 5
    include_nav_sat: bool = False
    include_raw_observables: bool = False
    dynamic_model: Literal["portable", "stationary", "pedestrian", "automotive", "sea", "airborne1g"] = "automotive"


class BluCapConfig(_Strict):
    """Root configuration object.

    Read once at engine start. See :func:`load_config`.
    """

    cameras: Annotated[list[CameraConfig], Field(min_length=1)]
    imu: ImuConfig = Field(default_factory=ImuConfig)
    gnss: GnssConfig = Field(default_factory=GnssConfig)
    encoder: EncoderConfig = Field(default_factory=EncoderConfig)
    storage: StorageConfig = Field(default_factory=StorageConfig)
    detection: DetectionConfig = Field(default_factory=DetectionConfig)
    sync: SyncConfig = Field(default_factory=SyncConfig)
    frame_sync: FrameSyncConfig = Field(default_factory=FrameSyncConfig)
    clocks: ClocksConfig = Field(default_factory=ClocksConfig)
    thermal: ThermalConfig = Field(default_factory=ThermalConfig)
    watchdog: WatchdogConfig = Field(default_factory=WatchdogConfig)
    metrics: MetricsConfig = Field(default_factory=MetricsConfig)
    thumbnails: ThumbnailConfig = Field(default_factory=ThumbnailConfig)
    runtime: RuntimeConfig = Field(default_factory=RuntimeConfig)
    baseline: BaselineConfig = Field(default_factory=BaselineConfig)

    @model_validator(mode="after")
    def _unique_camera_ids_and_devices(self) -> BluCapConfig:
        seen_ids: dict[str, int] = {}
        seen_devices: dict[str, int] = {}
        for index, cam in enumerate(self.cameras):
            if cam.id in seen_ids:
                raise ValueError(
                    f"duplicate camera id {cam.id!r} at cameras.{index} "
                    f"(already used at cameras.{seen_ids[cam.id]})"
                )
            seen_ids[cam.id] = index
            if cam.device in seen_devices:
                raise ValueError(
                    f"duplicate camera device {cam.device!r} at cameras.{index} "
                    f"(already used at cameras.{seen_devices[cam.device]})"
                )
            seen_devices[cam.device] = index

        # Sensors share the device namespace with cameras. Pointing a sensor at
        # a camera node would open a V4L2 device as a tty and produce a stream
        # of decode errors rather than an obvious failure, so it is rejected
        # here where the message can name both offenders.
        for sensor, section in ((self.imu, "imu"), (self.gnss, "gnss")):
            if sensor.enabled and sensor.device in seen_devices:
                raise ValueError(
                    f"{section}.device {sensor.device!r} is already used by "
                    f"cameras.{seen_devices[sensor.device]}"
                )

        if self.imu.enabled and self.gnss.enabled:
            if self.imu.device == self.gnss.device:
                raise ValueError(f"imu.device and gnss.device are both {self.imu.device!r}")
            if self.imu.id == self.gnss.id:
                raise ValueError(f"imu.id and gnss.id are both {self.imu.id!r}")
        for cam in self.cameras:
            for sensor, section in ((self.imu, "imu"), (self.gnss, "gnss")):
                if sensor.enabled and cam.id == sensor.id:
                    raise ValueError(
                        f"{section}.id {sensor.id!r} collides with a camera id; ids share "
                        f"one namespace because both name a session subdirectory"
                    )
        return self

    @property
    def enabled_sensors(self) -> list[_SerialSensorConfig]:
        """Serial sensors that participate in a session, in config order."""
        return [s for s in (self.imu, self.gnss) if s.enabled]

    @property
    def enabled_cameras(self) -> list[CameraConfig]:
        """Cameras that participate in a session, in config order."""
        return [c for c in self.cameras if c.enabled]

    def camera(self, camera_id: str) -> CameraConfig:
        """Look up a camera by id.

        Args:
            camera_id: Logical camera identifier.

        Returns:
            The matching :class:`CameraConfig`.

        Raises:
            KeyError: If no camera has that id.
        """
        for cam in self.cameras:
            if cam.id == camera_id:
                return cam
        raise KeyError(f"no camera with id {camera_id!r}; known ids: {[c.id for c in self.cameras]}")

    def estimated_bytes_per_second(self) -> float:
        """Total write bandwidth of every enabled stream, in bytes/second.

        Used for the "minutes of recording left" estimate. Video bitrate
        dominates by three orders of magnitude; the per-frame CSV sidecars add
        roughly 80 bytes per frame per camera, and the serial sensors a further
        ~120 bytes per parsed sample plus the raw byte stream when
        ``log_raw`` is set. The sensor terms are negligible next to 25 Mbit/s
        of H.265, but this function is the documented source of truth for the
        operator's remaining-time figure, so it accounts for them honestly
        rather than pretending the sensors write nothing.
        """
        video = sum(c.bitrate for c in self.enabled_cameras) / 8.0
        sidecar = sum(80.0 * c.framerate for c in self.enabled_cameras)

        sensors = 0.0
        if self.imu.enabled:
            # ~120 B/row parsed; the XBus frame carrying SampleTimeFine plus
            # accel and gyro is ~40 B on the wire.
            sensors += self.imu.rate_hz * 120.0
            if self.imu.log_raw:
                sensors += self.imu.rate_hz * 40.0
        if self.gnss.enabled:
            sensors += self.gnss.nav_rate_hz * 200.0
            if self.gnss.log_raw:
                # NAV-PVT is 100 B framed; RAWX dominates when enabled, at
                # roughly 32 B per tracked signal with ~30 signals in view.
                raw = 100.0
                if self.gnss.include_nav_sat:
                    raw += 500.0
                if self.gnss.include_raw_observables:
                    raw += 1200.0
                sensors += self.gnss.nav_rate_hz * raw

        return video + sidecar + sensors

    def snapshot(self) -> dict[str, Any]:
        """JSON-safe deep copy for embedding in ``manifest.json``."""
        return self.model_dump(mode="json")


def format_validation_error(exc: ValidationError, source: str) -> str:
    """Render a pydantic error as operator-readable text with exact key paths.

    pydantic reports locations as tuples; this joins them into the dotted form
    an operator can grep for in the YAML (``cameras.2.bitrat``).

    Args:
        exc: The validation error raised by pydantic.
        source: Path or description of the config source, for the header.

    Returns:
        A multi-line message listing every problem found.
    """
    lines = [f"invalid configuration in {source}:"]
    for err in exc.errors():
        loc = ".".join(str(part) for part in err["loc"]) or "<root>"
        kind = err.get("type", "")
        if kind == "extra_forbidden":
            lines.append(f"  {loc}: unknown key (remove it or fix the spelling)")
        else:
            lines.append(f"  {loc}: {err['msg']}")
    return "\n".join(lines)


def load_config(path: str | os.PathLike[str] | None = None) -> BluCapConfig:
    """Load and validate the YAML configuration.

    Resolution order for the path: the explicit ``path`` argument, then
    ``$BLUCAP_CONFIG``, then :data:`DEFAULT_CONFIG_PATH`.

    Args:
        path: Explicit config file path, or None to auto-resolve.

    Returns:
        The validated configuration.

    Raises:
        ConfigError: If the file is missing, is not readable, is not a YAML
            mapping, or fails validation. The message names the exact offending
            keys.
    """
    resolved = Path(path) if path is not None else Path(os.environ.get(CONFIG_PATH_ENV, DEFAULT_CONFIG_PATH))
    try:
        raw_text = resolved.read_text(encoding="utf-8")
    except FileNotFoundError as exc:
        raise ConfigError(
            f"configuration file not found: {resolved}\n"
            f"  create it, or point $BLUCAP_CONFIG / --config at an existing file"
        ) from exc
    except OSError as exc:
        raise ConfigError(f"cannot read configuration file {resolved}: {exc}") from exc

    try:
        raw = yaml.safe_load(raw_text)
    except yaml.YAMLError as exc:
        raise ConfigError(f"configuration file {resolved} is not valid YAML: {exc}") from exc

    if raw is None:
        raise ConfigError(f"configuration file {resolved} is empty")
    if not isinstance(raw, dict):
        raise ConfigError(
            f"configuration file {resolved} must contain a YAML mapping at the top level, "
            f"got {type(raw).__name__}"
        )

    try:
        return BluCapConfig.model_validate(raw)
    except ValidationError as exc:
        raise ConfigError(format_validation_error(exc, str(resolved))) from exc
