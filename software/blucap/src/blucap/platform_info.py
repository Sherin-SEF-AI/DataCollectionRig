"""Platform and software version discovery.

Every session manifest records the exact software stack that produced the
video, and ``blucap doctor`` compares the live stack against a captured
known-good baseline. Encoding is irreversible and a driver regression can
silently change timing behaviour, so "which driver recorded this?" must be
answerable from the data alone, months later.

Values discovered on the target rig (JetPack 7.2 / L4T R39.2.0)::

    l4t_release          R39.2.0
    kernel_release       6.8.12-1021-tegra
    gstreamer_version    1.24.2
    camera_driver        isx031_camera (e-con STURDeCAM31 / Sony ISX031)
    nvidia_l4t_camera    39.2.0-20260601141651
    nvvidconv_version    1.2.3

Every probe degrades to ``None`` rather than raising: a missing optional tool
must not stop a recording from starting.
"""

from __future__ import annotations

import platform
import re
import shutil
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Final

__all__ = ["PlatformInfo", "collect_platform_info", "CAMERA_DRIVER_MODULE"]

#: Kernel module implementing the e-con STURDeCAM31 (Sony ISX031) sensor path.
#: Note it is ``isx031_camera``, not ``isx031``: ``modinfo isx031`` fails.
CAMERA_DRIVER_MODULE: Final[str] = "isx031_camera"

_NV_TEGRA_RELEASE: Final[Path] = Path("/etc/nv_tegra_release")
_PROBE_TIMEOUT_S: Final[float] = 5.0


def _run(command: list[str]) -> str | None:
    """Run a version probe, returning stdout or None on any failure."""
    if shutil.which(command[0]) is None:
        return None
    try:
        completed = subprocess.run(  # noqa: S603 -- fixed argv, no shell
            command, capture_output=True, text=True, timeout=_PROBE_TIMEOUT_S, check=False
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if completed.returncode != 0:
        return None
    return completed.stdout


@dataclass(frozen=True, slots=True)
class PlatformInfo:
    """Immutable snapshot of the software stack.

    Attributes:
        l4t_release: Normalised L4T version, e.g. ``R39.2.0``.
        l4t_raw: First line of ``/etc/nv_tegra_release`` verbatim.
        kernel_release: ``uname -r``.
        machine: CPU architecture.
        gstreamer_version: GStreamer core version.
        nvvidconv_version: Version of NVIDIA's ``nvvidconv`` plugin binary.
        camera_driver: Sensor driver module name when loaded.
        camera_driver_srcversion: ``modinfo`` srcversion hash of that module --
            the most precise identifier of a vendor driver build.
        camera_driver_vermagic: ``modinfo`` vermagic of that module.
        nvidia_l4t_camera: Version of the ``nvidia-l4t-camera`` package.
        python_version: Interpreter version running the engine.
        power_mode: ``nvpmodel`` mode name, e.g. ``MAXN``.
        hostname: Node name, for fleet attribution.
    """

    l4t_release: str | None
    l4t_raw: str | None
    kernel_release: str
    machine: str
    gstreamer_version: str | None
    nvvidconv_version: str | None
    camera_driver: str | None
    camera_driver_srcversion: str | None
    camera_driver_vermagic: str | None
    nvidia_l4t_camera: str | None
    python_version: str
    power_mode: str | None
    hostname: str

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe form embedded in the manifest."""
        return asdict(self)

    def baseline_fields(self) -> dict[str, str | None]:
        """The subset compared against the known-good baseline by doctor.

        Deliberately narrow: these four values are the ones whose change can
        alter capture timing or encoder behaviour. Hostname and power mode vary
        legitimately across a fleet and are recorded but not enforced.
        """
        return {
            "l4t_release": self.l4t_release,
            "kernel_release": self.kernel_release,
            "gstreamer_version": self.gstreamer_version,
            "camera_driver": self.camera_driver_srcversion or self.camera_driver,
        }


_L4T_RE: Final[re.Pattern[str]] = re.compile(r"#\s*R(\d+)\s*\(release\),\s*REVISION:\s*([0-9.]+)")


def _l4t_release() -> tuple[str | None, str | None]:
    """Read and normalise ``/etc/nv_tegra_release``.

    The file's first line looks like::

        # R39 (release), REVISION: 2.0, GCID: 45755727, BOARD: generic, ...

    Returns:
        ``(normalised, raw_first_line)``; both None when the file is absent
        (i.e. not a Jetson), which is the normal case in simulate mode.
    """
    try:
        raw = _NV_TEGRA_RELEASE.read_text(encoding="utf-8", errors="replace").splitlines()[0].strip()
    except (OSError, IndexError):
        return None, None
    match = _L4T_RE.search(raw)
    if match is None:
        return None, raw
    return f"R{match.group(1)}.{match.group(2)}", raw


def _gstreamer_version() -> str | None:
    """Query the GStreamer core version.

    Prefers the in-process binding, since that is the stack the engine will
    actually use, and falls back to the CLI when PyGObject is unavailable.
    """
    try:
        import gi

        gi.require_version("Gst", "1.0")
        from gi.repository import Gst  # noqa: PLC0415 -- optional import by design

        if not Gst.is_initialized():
            Gst.init(None)
        major, minor, micro, _nano = Gst.version()
        return f"{major}.{minor}.{micro}"
    except Exception:  # noqa: BLE001 -- absent/broken bindings must not raise here
        pass

    output = _run(["gst-launch-1.0", "--version"])
    if output:
        match = re.search(r"GStreamer\s+([0-9]+\.[0-9]+\.[0-9]+)", output)
        if match is not None:
            return match.group(1)
    return None


def _nvvidconv_version() -> str | None:
    """Read the NVIDIA plugin version reported by ``gst-inspect-1.0 nvvidconv``."""
    output = _run(["gst-inspect-1.0", "nvvidconv"])
    if not output:
        return None
    match = re.search(r"^\s*Version\s+([0-9][0-9A-Za-z.\-+]*)", output, re.MULTILINE)
    return match.group(1) if match else None


def _module_info(module: str) -> tuple[str | None, str | None, str | None]:
    """Return ``(name, srcversion, vermagic)`` for a kernel module.

    Falls back to ``/proc/modules`` when ``modinfo`` cannot find the module
    (built-in, or an out-of-tree module without a modules.dep entry), so a
    loaded driver is still reported even without its version hashes.
    """
    output = _run(["modinfo", module])
    if output:
        srcversion = None
        vermagic = None
        for line in output.splitlines():
            key, _, value = line.partition(":")
            key = key.strip()
            value = value.strip()
            if key == "srcversion":
                srcversion = value
            elif key == "vermagic":
                vermagic = value
        return module, srcversion, vermagic

    try:
        modules = Path("/proc/modules").read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None, None, None
    for line in modules.splitlines():
        if line.split(" ", 1)[0] == module:
            return module, None, None
    return None, None, None


def _power_mode() -> str | None:
    """Read the current ``nvpmodel`` power mode name.

    ``nvpmodel -q`` prints::

        NV Power Mode: MAXN
        0
    """
    output = _run(["nvpmodel", "-q"])
    if not output:
        return None
    match = re.search(r"NV Power Mode:\s*(\S+)", output)
    return match.group(1) if match else None


def _dpkg_version(package: str) -> str | None:
    """Return an installed Debian package version, or None if not installed."""
    output = _run(["dpkg-query", "-W", "-f=${Version}", package])
    return output.strip() if output and output.strip() else None


def collect_platform_info() -> PlatformInfo:
    """Gather every version fact recorded in the manifest.

    Runs several short-lived subprocesses; call once at engine start and once
    per doctor invocation, not on a hot path.

    Returns:
        The populated :class:`PlatformInfo`. Never raises.
    """
    l4t_release, l4t_raw = _l4t_release()
    driver, srcversion, vermagic = _module_info(CAMERA_DRIVER_MODULE)
    return PlatformInfo(
        l4t_release=l4t_release,
        l4t_raw=l4t_raw,
        kernel_release=platform.release(),
        machine=platform.machine(),
        gstreamer_version=_gstreamer_version(),
        nvvidconv_version=_nvvidconv_version(),
        camera_driver=driver,
        camera_driver_srcversion=srcversion,
        camera_driver_vermagic=vermagic,
        nvidia_l4t_camera=_dpkg_version("nvidia-l4t-camera"),
        python_version=".".join(str(part) for part in sys.version_info[:3]),
        power_mode=_power_mode(),
        hostname=platform.node(),
    )
