"""Startup preflight: elements, devices, formats, clamp detection and baseline.

Preflight exists because the two most expensive failures in this system are
silent ones:

* A **missing or renamed GStreamer element**. If the JetPack 7.2 stack names an
  element differently, the pipeline fails ``not-negotiated`` or "no such
  element" deep inside a parse string. Preflight names the missing element and
  the closest available alternative instead.
* A **silently clamped resolution**. V4L2 accepts an out-of-range
  ``VIDIOC_S_FMT`` and returns what it will actually give you. Asking the ISX031
  for 2048 wide returns 1920 *with a success code*, so ``v4l2-ctl`` reporting
  "success" proves nothing. The only trustworthy statement about the format is
  what the pad actually negotiated, which is why
  :func:`assert_no_clamp` compares the negotiated caps against the configured
  values and fails loudly on any difference.

Preflight also captures the software baseline. Encoding is irreversible and a
driver change can alter timing behaviour, so the engine refuses to start when
the live stack differs from a recorded known-good baseline unless ``--force``
is given, in which case the mismatch is recorded as a WARN incident.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import stat
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final

from blucap.config import SENSOR_HEIGHTS, SENSOR_WIDTH, BaselineConfig, BluCapConfig, CameraConfig
from blucap.engine.pipeline import ELEMENT_ALTERNATIVES, required_elements
from blucap.platform_info import PlatformInfo, collect_platform_info

__all__ = [
    "CheckResult",
    "PreflightReport",
    "PreflightError",
    "check_elements",
    "check_device",
    "check_devices",
    "check_serial_device",
    "check_serial_devices",
    "check_serial_bandwidth",
    "assert_no_clamp",
    "parse_caps_string",
    "compare_baseline",
    "load_baseline",
    "save_baseline",
    "run_preflight",
]

_V4L2_TIMEOUT_S: Final[float] = 10.0


class PreflightError(Exception):
    """Raised when preflight fails and the engine must not start."""


@dataclass(frozen=True, slots=True)
class CheckResult:
    """Outcome of one preflight check.

    Attributes:
        name: Short identifier, e.g. ``element:nvvidconv`` or ``device:front_wide``.
        passed: Whether the check succeeded.
        summary: One-line human result.
        detail: Structured data for the manifest and the doctor JSON output.
        fatal: Whether a failure of this check blocks startup. Non-fatal
            failures become warnings.
    """

    name: str
    passed: bool
    summary: str
    detail: dict[str, Any] = field(default_factory=dict)
    fatal: bool = True

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe form."""
        return {
            "name": self.name,
            "passed": self.passed,
            "summary": self.summary,
            "detail": self.detail,
            "fatal": self.fatal,
        }


@dataclass(slots=True)
class PreflightReport:
    """Aggregated preflight results."""

    checks: list[CheckResult] = field(default_factory=list)
    platform: PlatformInfo | None = None

    def add(self, result: CheckResult) -> CheckResult:
        """Append a result and return it."""
        self.checks.append(result)
        return result

    @property
    def failures(self) -> list[CheckResult]:
        """Fatal checks that failed."""
        return [c for c in self.checks if not c.passed and c.fatal]

    @property
    def warnings(self) -> list[CheckResult]:
        """Non-fatal checks that failed."""
        return [c for c in self.checks if not c.passed and not c.fatal]

    @property
    def passed(self) -> bool:
        """Whether every fatal check passed."""
        return not self.failures

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe form embedded in the manifest."""
        return {
            "passed": self.passed,
            "checks": [c.to_dict() for c in self.checks],
            "failure_count": len(self.failures),
            "warning_count": len(self.warnings),
            "platform": self.platform.to_dict() if self.platform else None,
        }

    def failure_message(self) -> str:
        """Operator-facing summary of everything that blocked startup."""
        lines = ["preflight failed:"]
        for check in self.failures:
            lines.append(f"  [FAIL] {check.name}: {check.summary}")
        for check in self.warnings:
            lines.append(f"  [WARN] {check.name}: {check.summary}")
        return "\n".join(lines)


# ------------------------------------------------------------------ elements


def check_elements(*, simulate: bool, thumbnails: bool = True) -> list[CheckResult]:
    """Verify every required GStreamer element factory exists.

    Args:
        simulate: Check the simulate element set instead of the hardware one.
        thumbnails: Include the thumbnail branch elements.

    Returns:
        One :class:`CheckResult` per required element.

    Raises:
        PreflightError: If the GStreamer bindings themselves are unavailable.
    """
    from blucap.engine.glib_bridge import GstUnavailableError, ensure_gst

    try:
        gst, _glib, _app = ensure_gst()
    except GstUnavailableError as exc:
        raise PreflightError(str(exc)) from exc

    results: list[CheckResult] = []
    for name in required_elements(simulate=simulate, thumbnails=thumbnails):
        factory = gst.ElementFactory.find(name)
        if factory is not None:
            results.append(
                CheckResult(
                    name=f"element:{name}",
                    passed=True,
                    summary="present",
                    detail={
                        "element": name,
                        "plugin": factory.get_plugin_name(),
                        "version": _factory_version(factory),
                    },
                )
            )
            continue

        alternatives = _available_alternatives(gst, name)
        if alternatives:
            hint = "; ".join(f"{alt} ({why})" for alt, why in alternatives)
            summary = f"MISSING. Closest available alternative: {hint}"
        else:
            summary = (
                "MISSING and no alternative is installed. "
                f"Install the plugin providing {name!r} "
                "(gstreamer1.0-plugins-good/bad/ugly, or nvidia-l4t-gstreamer on JetPack)."
            )
        results.append(
            CheckResult(
                name=f"element:{name}",
                passed=False,
                summary=summary,
                detail={"element": name, "alternatives": [a for a, _ in alternatives]},
            )
        )
    return results


def _factory_version(factory: Any) -> str | None:
    """Return the plugin version behind an element factory, when discoverable."""
    try:
        plugin = factory.get_plugin_name()
        if plugin is None:
            return None
        from blucap.engine.glib_bridge import ensure_gst

        gst, _glib, _app = ensure_gst()
        registry = gst.Registry.get()
        found = registry.find_plugin(plugin)
        return found.get_version() if found is not None else None
    except Exception:  # noqa: BLE001 -- version discovery is best effort
        return None


def _available_alternatives(gst: Any, name: str) -> list[tuple[str, str]]:
    """Return alternatives for a missing element that are actually installed."""
    return [
        (candidate, why)
        for candidate, why in ELEMENT_ALTERNATIVES.get(name, ())
        if gst.ElementFactory.find(candidate) is not None
    ]


# ------------------------------------------------------------------- devices

_FORMAT_RE: Final[re.Pattern[str]] = re.compile(r"\[\d+\]:\s*'(\w+)'")
_SIZE_RE: Final[re.Pattern[str]] = re.compile(r"Size:\s*Discrete\s+(\d+)x(\d+)")
_INTERVAL_RE: Final[re.Pattern[str]] = re.compile(r"Interval:\s*Discrete\s+[\d.]+s\s+\(([\d.]+)\s*fps\)")
_CARD_RE: Final[re.Pattern[str]] = re.compile(r"Card type\s*:\s*(.+)")
_DRIVER_RE: Final[re.Pattern[str]] = re.compile(r"Driver name\s*:\s*(.+)")
_DRIVER_VERSION_RE: Final[re.Pattern[str]] = re.compile(r"Driver version\s*:\s*(.+)")


def _run_v4l2(args: list[str]) -> str | None:
    """Run a ``v4l2-ctl`` invocation, returning stdout or None on failure."""
    if shutil.which("v4l2-ctl") is None:
        return None
    try:
        completed = subprocess.run(  # noqa: S603 -- fixed argv, no shell
            ["v4l2-ctl", *args], capture_output=True, text=True, timeout=_V4L2_TIMEOUT_S, check=False
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if completed.returncode != 0:
        return None
    return completed.stdout


def check_device(camera: CameraConfig) -> CheckResult:
    """Query one camera's V4L2 node and verify it can deliver the configured format.

    Checks, in order: the node exists and is a character device; it is readable
    and writable by this process; the driver advertises the configured pixel
    format; it advertises the configured frame size; it advertises the
    configured frame rate.

    Note that this only proves the driver *advertises* the format. It does not
    prove the driver will not clamp -- that requires
    :func:`assert_no_clamp` against the negotiated caps.

    Args:
        camera: The camera to check.

    Returns:
        The check result, with the discovered capabilities in ``detail``.
    """
    name = f"device:{camera.id}"
    path = Path(camera.device)
    detail: dict[str, Any] = {"camera_id": camera.id, "device": camera.device}

    try:
        resolved = path.resolve(strict=True)
    except OSError:
        return CheckResult(
            name=name,
            passed=False,
            summary=(
                f"{camera.device} does not exist. If this is a udev symlink, the rules may not be "
                "installed or the deserializer channel is down. See docs/device-mapping.md."
            ),
            detail=detail,
        )
    detail["resolved"] = str(resolved)

    try:
        mode = resolved.stat().st_mode
    except OSError as exc:
        return CheckResult(name=name, passed=False, summary=f"cannot stat {resolved}: {exc}", detail=detail)
    if not stat.S_ISCHR(mode):
        return CheckResult(
            name=name, passed=False, summary=f"{resolved} is not a character device", detail=detail
        )
    if not os.access(resolved, os.R_OK | os.W_OK):
        return CheckResult(
            name=name,
            passed=False,
            summary=(
                f"{resolved} is not readable/writable by uid {os.getuid()}. "
                "The blucap user must be in the 'video' group."
            ),
            detail=detail,
        )

    info = _run_v4l2(["-d", str(resolved), "-D"])
    if info:
        if (match := _CARD_RE.search(info)) is not None:
            detail["card"] = match.group(1).strip()
        if (match := _DRIVER_RE.search(info)) is not None:
            detail["driver"] = match.group(1).strip()
        if (match := _DRIVER_VERSION_RE.search(info)) is not None:
            detail["driver_version"] = match.group(1).strip()

    formats = _run_v4l2(["-d", str(resolved), "--list-formats-ext"])
    if formats is None:
        return CheckResult(
            name=name,
            passed=False,
            summary=(
                "v4l2-ctl could not enumerate formats "
                "(install v4l-utils, or the device is busy/held by another process)"
            ),
            detail=detail,
            fatal=False,
        )

    pixel_formats = set(_FORMAT_RE.findall(formats))
    sizes = {(int(w), int(h)) for w, h in _SIZE_RE.findall(formats)}
    rates = {float(r) for r in _INTERVAL_RE.findall(formats)}
    detail["formats"] = sorted(pixel_formats)
    detail["sizes"] = sorted(f"{w}x{h}" for w, h in sizes)
    detail["framerates"] = sorted(rates)

    problems: list[str] = []
    if "UYVY" not in pixel_formats:
        problems.append(f"UYVY not advertised (device offers {sorted(pixel_formats)})")
    if (camera.width, camera.height) not in sizes:
        problems.append(
            f"{camera.width}x{camera.height} not advertised (device offers {sorted(detail['sizes'])})"
        )
    if float(camera.framerate) not in rates:
        problems.append(f"{camera.framerate} fps not advertised (device offers {sorted(rates)})")

    if problems:
        return CheckResult(name=name, passed=False, summary="; ".join(problems), detail=detail)
    return CheckResult(
        name=name,
        passed=True,
        summary=f"UYVY {camera.width}x{camera.height}@{camera.framerate} advertised",
        detail=detail,
    )


def check_devices(config: BluCapConfig) -> list[CheckResult]:
    """Run :func:`check_device` for every enabled camera."""
    return [check_device(camera) for camera in config.enabled_cameras]


def _read_ctrl(device: str, control: str) -> int | None:
    """Read one integer V4L2 control, or None if it is absent or unreadable.

    ``v4l2-ctl -C`` prints ``<name>: <value>``; anything else means the driver
    does not expose the control on this node.
    """
    out = _run_v4l2(["-d", device, "-C", control])
    if not out:
        return None
    _, _, raw = out.partition(":")
    try:
        return int(raw.strip())
    except ValueError:
        return None


def check_frame_sync(config: BluCapConfig) -> list[CheckResult]:
    """Apply and verify the deserializer frame-sync control on every camera.

    The control defaults to ``0`` and does not survive a reboot, so this runs on
    every session start rather than once at install time. Each camera is written,
    then read back, and the observed value is recorded in ``detail`` whether or
    not it matches -- a session that ran free-running must say so in its manifest
    rather than leaving the question open.

    Returns one result per enabled camera plus a rig-wide summary. With
    ``frame_sync.enabled`` false the cameras are still *read*, so a rig left
    triggered by an out-of-band script is still recorded accurately.
    """
    fs = config.frame_sync
    want = 1 if fs.enabled else 0
    results: list[CheckResult] = []
    observed: dict[str, int | None] = {}

    for camera in config.enabled_cameras:
        if fs.enabled:
            _run_v4l2(["-d", camera.device, "-c", f"{fs.control}={want}"])
        got = _read_ctrl(camera.device, fs.control) if fs.verify_readback else want
        observed[camera.id] = got

        if got is None:
            passed, summary = False, f"{fs.control} not exposed on {camera.device}"
        elif got != want:
            passed, summary = (
                False,
                f"{fs.control} reads {got}, wanted {want} -- camera is not on the shared trigger",
            )
        else:
            state = "hardware-triggered" if want else "free-running"
            passed, summary = True, f"{fs.control}={got} ({state})"

        results.append(
            CheckResult(
                name=f"frame_sync:{camera.id}",
                passed=passed,
                summary=summary,
                detail={
                    "device": camera.device,
                    "control": fs.control,
                    "requested": want,
                    "observed": got,
                },
                # Only a *requested* sync that did not take is fatal. If sync was
                # not requested, a stray 1 is worth recording but must not block
                # a session that is otherwise valid.
                fatal=fs.require and fs.enabled,
            )
        )

    locked = sum(1 for v in observed.values() if v == want)
    results.append(
        CheckResult(
            name="frame_sync",
            passed=locked == len(observed),
            summary=(
                f"{locked}/{len(observed)} cameras at {fs.control}={want} "
                f"({'internal deserializer trigger' if want else 'free-running'})"
            ),
            detail={
                "enabled": fs.enabled,
                "control": fs.control,
                "requested": want,
                "observed": observed,
                "expected_period_us": config.sync.trigger_period_us,
                "ppm_tolerance": config.sync.trigger_ppm_tolerance,
            },
            fatal=fs.require and fs.enabled,
        )
    )
    return results


#: Bytes on the wire for one IMU sample with the always-on outputs enabled:
#: 5 framing + 5 PacketCounter + 7 SampleTimeFine + 15 Acceleration
#: + 15 RateOfTurn + 7 StatusWord. Measured at 54.1 B/sample on this rig over
#: 3470 real samples, so this is the honest figure rather than an estimate.
_IMU_BYTES_PER_SAMPLE: Final[int] = 54

#: Start bit + 8 data + stop bit. UART framing costs 25 % over the raw byte
#: count and omitting it is how a "comfortably within baud" calculation turns
#: into silent sample loss.
_BITS_PER_BYTE: Final[int] = 10


def check_serial_device(sensor: Any, section: str) -> CheckResult:
    """Check that a serial sensor's port exists and is usable.

    Mirrors :func:`check_device`: resolve the path, confirm it is a character
    device, confirm the engine can read and write it. The group named in the
    failure message is ``dialout`` rather than ``video``, because that is the
    single most likely first-deploy failure -- the ``blucap`` service user is
    not in ``dialout`` by default.

    Args:
        sensor: The :class:`~blucap.config.ImuConfig` or
            :class:`~blucap.config.GnssConfig`.
        section: Config section name, for the check id.

    Returns:
        A :class:`CheckResult` whose ``fatal`` follows ``sensor.required``, so
        an optional sensor degrades to a warning and the cameras still record.
    """
    name = f"sensor:{sensor.id}"
    detail: dict[str, Any] = {
        "section": section,
        "sensor_id": sensor.id,
        "device": sensor.device,
        "required": sensor.required,
    }
    path = Path(sensor.device)

    try:
        resolved = path.resolve(strict=True)
    except OSError:
        return CheckResult(
            name=name,
            passed=False,
            summary=(
                f"{sensor.device} does not exist. If this is a udev symlink, install "
                f"packaging/99-blucap-sensors.rules and reload, or check the USB connection."
            ),
            detail=detail,
            fatal=sensor.required,
        )
    detail["resolved"] = str(resolved)

    try:
        mode = resolved.stat().st_mode
    except OSError as exc:
        return CheckResult(
            name=name, passed=False, summary=f"cannot stat {resolved}: {exc}",
            detail=detail, fatal=sensor.required,
        )
    if not stat.S_ISCHR(mode):
        return CheckResult(
            name=name, passed=False,
            summary=f"{resolved} is not a character device",
            detail=detail, fatal=sensor.required,
        )
    if not os.access(resolved, os.R_OK | os.W_OK):
        return CheckResult(
            name=name, passed=False,
            summary=(
                f"{resolved} is not readable and writable. The blucap user must be in "
                f"the 'dialout' group; add SupplementaryGroups=dialout to the unit."
            ),
            detail=detail, fatal=sensor.required,
        )
    return CheckResult(
        name=name, passed=True,
        summary=f"{sensor.device} -> {resolved.name}",
        detail=detail, fatal=sensor.required,
    )


def check_serial_bandwidth(imu: Any) -> CheckResult:
    """Check that the requested IMU rate fits in the configured baud rate.

    The device does not report that it is over-running its link: it simply
    stops delivering some samples, which reaches the host as a
    ``PacketCounter`` gap and nothing else. Doing the arithmetic here turns a
    silent data loss into a start-up failure that names both numbers.

    At the measured 54 bytes per sample and 10 bits per byte, 400 Hz needs
    216 kbit/s -- 188 % of a 115200 link. 100 Hz needs 47 %.

    Args:
        imu: The :class:`~blucap.config.ImuConfig`.

    Returns:
        A :class:`CheckResult`; fatal only when the sensor is required.
    """
    needed = imu.rate_hz * _IMU_BYTES_PER_SAMPLE * _BITS_PER_BYTE
    utilisation = needed / imu.baudrate
    detail = {
        "sensor_id": imu.id,
        "rate_hz": imu.rate_hz,
        "baudrate": imu.baudrate,
        "required_bits_per_second": needed,
        "utilisation": round(utilisation, 3),
    }
    # Leave headroom: a link at 90 % is one retry away from dropping samples.
    if utilisation > 0.9:
        return CheckResult(
            name=f"sensor:{imu.id}:bandwidth",
            passed=False,
            summary=(
                f"{imu.rate_hz} Hz needs {needed} bit/s at {_IMU_BYTES_PER_SAMPLE} B/sample, "
                f"which is {utilisation * 100:.0f}% of {imu.baudrate} baud. Raise "
                f"imu.baudrate or lower imu.rate_hz."
            ),
            detail=detail,
            fatal=imu.required,
        )
    return CheckResult(
        name=f"sensor:{imu.id}:bandwidth",
        passed=True,
        summary=f"{imu.rate_hz} Hz uses {utilisation * 100:.0f}% of {imu.baudrate} baud",
        detail=detail,
        fatal=False,
    )


def check_serial_devices(config: BluCapConfig) -> list[CheckResult]:
    """Run the serial checks for every enabled sensor."""
    results: list[CheckResult] = []
    if config.imu.enabled:
        results.append(check_serial_device(config.imu, "imu"))
        results.append(check_serial_bandwidth(config.imu))
    if config.gnss.enabled:
        results.append(check_serial_device(config.gnss, "gnss"))
    return results


# ------------------------------------------------------------ clamp detection

_CAPS_FIELD_RE: Final[re.Pattern[str]] = re.compile(r"(\w[\w-]*)=\(([^)]*)\)([^,]*)")


def parse_caps_string(caps: str) -> dict[str, str]:
    """Parse a GStreamer caps string into a field mapping.

    Args:
        caps: A caps string such as
            ``video/x-raw, format=(string)UYVY, width=(int)1920, ...``.

    Returns:
        Field name to raw value, with the type annotation stripped.
    """
    fields: dict[str, str] = {}
    for match in _CAPS_FIELD_RE.finditer(caps):
        fields[match.group(1)] = match.group(3).strip()
    return fields


def assert_no_clamp(camera: CameraConfig, negotiated_caps: str | None) -> CheckResult:
    """Verify the driver did not silently clamp the requested format.

    This is the check that makes the sensor constraint enforceable. V4L2 returns
    success for an out-of-range ``VIDIOC_S_FMT`` and quietly substitutes a size
    it supports, so a successful ``v4l2-ctl`` call is not evidence. The
    negotiated caps on the source pad are.

    Args:
        camera: The camera whose configuration is being verified.
        negotiated_caps: Caps string captured from the source pad once the
            pipeline reached PLAYING, or None if it was never captured.

    Returns:
        A failing result on any mismatch, naming both the configured and the
        negotiated value.
    """
    name = f"clamp:{camera.id}"
    if not negotiated_caps:
        return CheckResult(
            name=name,
            passed=False,
            summary="no caps were negotiated on the source pad; cannot verify the driver did not clamp",
            detail={"camera_id": camera.id},
        )

    fields = parse_caps_string(negotiated_caps)
    detail: dict[str, Any] = {
        "camera_id": camera.id,
        "negotiated_caps": negotiated_caps,
        "configured": {
            "width": camera.width,
            "height": camera.height,
            "framerate": camera.framerate,
            "format": "UYVY",
        },
        "negotiated": {
            "width": fields.get("width"),
            "height": fields.get("height"),
            "framerate": fields.get("framerate"),
            "format": fields.get("format"),
        },
    }

    problems: list[str] = []
    try:
        negotiated_width = int(fields.get("width", ""))
    except ValueError:
        problems.append(f"negotiated caps carry no usable width: {negotiated_caps}")
    else:
        if negotiated_width != camera.width:
            problems.append(
                f"DRIVER CLAMPED WIDTH: configured {camera.width}, negotiated {negotiated_width}. "
                f"The ISX031 supports width {SENSOR_WIDTH} only."
            )

    try:
        negotiated_height = int(fields.get("height", ""))
    except ValueError:
        problems.append(f"negotiated caps carry no usable height: {negotiated_caps}")
    else:
        if negotiated_height != camera.height:
            problems.append(
                f"DRIVER CLAMPED HEIGHT: configured {camera.height}, negotiated {negotiated_height}. "
                f"The ISX031 supports heights {list(SENSOR_HEIGHTS)} only."
            )

    negotiated_format = fields.get("format")
    if negotiated_format and negotiated_format != "UYVY":
        problems.append(f"format mismatch: configured UYVY, negotiated {negotiated_format}")

    framerate = fields.get("framerate")
    if framerate:
        numerator, _, denominator = framerate.partition("/")
        try:
            if denominator and int(denominator) != 0:
                actual = int(numerator) / int(denominator)
                if abs(actual - camera.framerate) > 0.01:
                    problems.append(
                        f"framerate mismatch: configured {camera.framerate}, negotiated {actual:g}"
                    )
        except ValueError:
            problems.append(f"negotiated caps carry an unparseable framerate: {framerate!r}")

    if problems:
        return CheckResult(name=name, passed=False, summary="; ".join(problems), detail=detail)
    return CheckResult(
        name=name,
        passed=True,
        summary=f"negotiated {camera.width}x{camera.height} UYVY @{camera.framerate} as configured",
        detail=detail,
    )


# ------------------------------------------------------------------ baseline


def load_baseline(config: BaselineConfig) -> dict[str, Any] | None:
    """Load the recorded known-good baseline.

    Inline values in ``config.yaml`` take precedence over the file, so a fleet
    can pin one field centrally without maintaining a whole baseline file.

    Args:
        config: The baseline section of the engine configuration.

    Returns:
        The merged baseline mapping, or None if there is nothing to compare.
    """
    baseline: dict[str, Any] = {}
    try:
        if config.path.exists():
            document = json.loads(config.path.read_text(encoding="utf-8"))
            if isinstance(document, dict):
                baseline.update(document.get("baseline_fields") or document)
    except (OSError, json.JSONDecodeError):
        baseline = {}

    for key in ("l4t_release", "kernel_release", "gstreamer_version", "camera_driver"):
        value = getattr(config, key, None)
        if value is not None:
            baseline[key] = value

    return baseline or None


def save_baseline(
    path: Path,
    platform: PlatformInfo,
    *,
    note: str | None = None,
    sync: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Write the current stack, and optionally the rig's timing, as known-good.

    Args:
        path: Destination file, normally ``/etc/blucap/baseline.json``.
        platform: The stack to record.
        note: Optional operator note, e.g. "captured after 2 h acceptance run".
        sync: Measured timing baseline from a ``doctor --full`` live capture:
            per-camera arrival offsets and the observed spread.

            This exists because absolute spread thresholds are not portable
            between rigs. Measured on the reference AGX Orin, all six
            hardware-triggered ISX031 cameras hold a *constant* inter-camera
            arrival spread of ~27 ms at the v4l2 source pad -- constant, not
            drifting, which is what proves the trigger is locked. That figure is
            delivery skew through VI/CSI, not exposure skew, and it sits far
            above the 2 ms/10 ms defaults which describe exposure alignment.

            Recording the rig's own offsets lets doctor flag what actually
            matters -- a camera that has *moved* from where it has always sat --
            instead of failing every run on a fixed characteristic of the
            hardware.

    Returns:
        The document written.

    Raises:
        OSError: If the file cannot be written.
    """
    import time as _time

    document: dict[str, Any] = {
        "captured_real_ns": _time.clock_gettime_ns(_time.CLOCK_REALTIME),
        "note": note,
        "baseline_fields": platform.baseline_fields(),
        "full_platform": platform.to_dict(),
    }
    if sync is not None:
        document["sync"] = sync
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
    return document


def load_sync_baseline(path: Path) -> dict[str, Any] | None:
    """Read the recorded timing baseline, if one was captured.

    Args:
        path: Baseline file path.

    Returns:
        The ``sync`` block, or None when absent or unreadable.
    """
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    sync = document.get("sync")
    return sync if isinstance(sync, dict) else None


def compare_baseline(
    platform: PlatformInfo, config: BaselineConfig, *, force: bool
) -> tuple[CheckResult, dict[str, Any]]:
    """Compare the live software stack against the known-good baseline.

    Args:
        platform: The live stack.
        config: Baseline configuration.
        force: Whether ``--force`` was given, downgrading a mismatch from fatal
            to a recorded warning.

    Returns:
        The check result and the ``baseline`` block for the manifest.
    """
    summary_block: dict[str, Any] = {
        "enforced": config.enforce,
        "matched": True,
        "mismatches": [],
        "forced": False,
        "baseline_path": str(config.path),
    }

    if not config.enforce:
        return (
            CheckResult(
                name="baseline",
                passed=True,
                summary="baseline enforcement disabled in config",
                detail=summary_block,
                fatal=False,
            ),
            summary_block,
        )

    baseline = load_baseline(config)
    if baseline is None:
        summary_block["matched"] = True
        summary_block["note"] = "no baseline recorded"
        return (
            CheckResult(
                name="baseline",
                passed=True,
                summary=(
                    f"no known-good baseline at {config.path}; "
                    "capture one with 'blucap doctor --capture-baseline'"
                ),
                detail=summary_block,
                fatal=False,
            ),
            summary_block,
        )

    live = platform.baseline_fields()
    mismatches = [
        {"field": key, "expected": expected, "actual": live.get(key)}
        for key, expected in baseline.items()
        if key in live and expected is not None and live.get(key) != expected
    ]
    summary_block["mismatches"] = mismatches
    summary_block["matched"] = not mismatches
    summary_block["forced"] = bool(mismatches) and force
    summary_block["baseline_fields"] = baseline
    summary_block["live_fields"] = live

    if not mismatches:
        return (
            CheckResult(
                name="baseline",
                passed=True,
                summary="software stack matches the recorded known-good baseline",
                detail=summary_block,
            ),
            summary_block,
        )

    rendered = "; ".join(f"{m['field']}: expected {m['expected']!r}, found {m['actual']!r}" for m in mismatches)
    if force:
        return (
            CheckResult(
                name="baseline",
                passed=True,
                summary=f"BASELINE MISMATCH ACCEPTED VIA --force: {rendered}",
                detail=summary_block,
                fatal=False,
            ),
            summary_block,
        )
    return (
        CheckResult(
            name="baseline",
            passed=False,
            summary=(
                f"software stack differs from the recorded known-good baseline: {rendered}. "
                "Re-run with --force to record anyway (logged as a WARN incident), "
                "or re-capture the baseline with 'blucap doctor --capture-baseline'."
            ),
            detail=summary_block,
        ),
        summary_block,
    )


# ---------------------------------------------------------------- entry point


def run_preflight(
    config: BluCapConfig, *, simulate: bool, force: bool = False
) -> tuple[PreflightReport, dict[str, Any]]:
    """Run every startup check.

    Args:
        config: The validated engine configuration.
        simulate: Whether the engine is running in simulate mode. Device checks
            are skipped, since there are no capture devices to check, but the
            element and baseline checks still run.
        force: Accept a baseline mismatch, recording it as a warning.

    Returns:
        The report and the ``baseline`` block for the manifest.

    Raises:
        PreflightError: If GStreamer itself is unavailable.
    """
    report = PreflightReport()
    platform = collect_platform_info()
    report.platform = platform

    for result in check_elements(simulate=simulate, thumbnails=True):
        report.add(result)

    if simulate:
        report.add(
            CheckResult(
                name="devices",
                passed=True,
                summary="skipped in simulate mode (videotestsrc replaces v4l2src)",
                detail={"simulate": True},
                fatal=False,
            )
        )
    else:
        for result in check_devices(config):
            report.add(result)
        for result in check_frame_sync(config):
            report.add(result)
        for result in check_serial_devices(config):
            report.add(result)

    baseline_check, baseline_block = compare_baseline(platform, config.baseline, force=force)
    report.add(baseline_check)

    free_gb = _free_gb(config.storage.root)
    report.add(
        CheckResult(
            name="disk",
            passed=free_gb >= config.storage.min_free_gb,
            summary=(
                f"{free_gb:.1f} GB free, minimum to start is {config.storage.min_free_gb:.1f} GB"
            ),
            detail={
                "free_gb": round(free_gb, 2),
                "min_free_gb": config.storage.min_free_gb,
                "root": str(config.storage.root),
            },
        )
    )
    return report, baseline_block


def _free_gb(root: Path) -> float:
    """Free space in GB on the filesystem holding ``root``.

    Walks up to the nearest existing parent so the check works before the
    storage root has been created.
    """
    probe = root
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    try:
        return shutil.disk_usage(probe).free / (1024.0**3)
    except OSError:
        return 0.0
