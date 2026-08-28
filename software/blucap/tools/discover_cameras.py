#!/usr/bin/env python3
"""Generate a blucap config from the cameras actually enumerated right now.

``/dev/videoN`` numbering is **not stable**. Observed on the reference rig across
a reboot: six cameras enumerated as video0..video5, then after a reboot in which
the four sensors on I2C bus 9 failed to come up, the two survivors -- previously
video4 and video5 -- were renumbered video0 and video1. A config that hardcodes
device paths therefore silently points at the wrong sensors, or at nothing.

The stable identifier is the I2C bus-address in the driver's card name
(``vi-output, isx031 10-0044``), which is what the udev rules key on. This tool
reads that for every present node and writes a config whose camera ids encode it,
so the mapping is auditable and survives renumbering.

It describes what is present, and nothing else: a camera that did not enumerate
is reported as missing rather than being written into the config as if it were
there.
"""

from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Final

import yaml

#: Card name looks like "vi-output, isx031 10-0044"; capture the I2C address.
_CARD_RE: Final[re.Pattern[str]] = re.compile(r"(\w+)\s+(\d+-[0-9a-f]{4})\s*$", re.IGNORECASE)

#: Positions assigned in enumeration order. These are PLACEHOLDERS: which
#: physical camera sits at which I2C address cannot be read from V4L2, and the
#: wide/narrow variants of the STURDeCAM31 present an identical sensor. An
#: installer must confirm them -- see docs/device-mapping.md.
_POSITIONS: Final[tuple[str, ...]] = ("front", "left", "right", "rear", "front", "rear")
_ROLES: Final[tuple[str, ...]] = ("wide", "wide", "wide", "wide", "narrow", "narrow")


def _card_name(device: Path) -> str | None:
    """Return the V4L2 card name for a device node, or None if unreadable."""
    if shutil.which("v4l2-ctl") is None:
        return None
    try:
        out = subprocess.run(  # noqa: S603 -- fixed argv, no shell
            ["v4l2-ctl", "-d", str(device), "-D"],
            capture_output=True, text=True, timeout=5, check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if out.returncode != 0:
        return None
    for line in out.stdout.splitlines():
        if "Card type" in line:
            return line.split(":", 1)[1].strip()
    return None


def discover() -> list[tuple[Path, str, str]]:
    """Enumerate capture nodes that expose a recognisable sensor.

    Returns:
        ``(device, sensor, i2c_address)`` per camera, in device-number order.
        Nodes that are not sensor capture devices (metadata/output nodes) are
        skipped.
    """
    found: list[tuple[Path, str, str]] = []
    for device in sorted(Path("/dev").glob("video*"), key=lambda p: int(p.name[5:] or 0)):
        card = _card_name(device)
        if not card:
            continue
        match = _CARD_RE.search(card)
        if match is None:
            continue
        found.append((device, match.group(1), match.group(2)))
    return found


def build_config(cameras: list[tuple[Path, str, str]], template: Path) -> dict:
    """Build a config document from a template plus the discovered cameras.

    Args:
        cameras: Output of :func:`discover`.
        template: Existing config to inherit thresholds and paths from.

    Returns:
        The config document.

    Raises:
        SystemExit: If no cameras were discovered.
    """
    if not cameras:
        raise SystemExit(
            "discover: no ISX031 cameras enumerated.\n"
            "  Check the GMSL links and the deserializer, then:\n"
            "    v4l2-ctl --list-devices\n"
            "    dmesg | grep -i isx031"
        )
    document = yaml.safe_load(template.read_text())
    document["cameras"] = [
        {
            # The id encodes the I2C address, so a renumbered /dev/videoN can
            # never silently re-point a camera id at a different sensor.
            "id": f"cam_{address.replace('-', '_')}",
            "device": str(device),
            "role": _ROLES[index % len(_ROLES)],
            "position": _POSITIONS[index % len(_POSITIONS)],
            "bitrate": 25_000_000,
            "width": 1920,
            "height": 1536,
            "framerate": 30,
        }
        for index, (device, _sensor, address) in enumerate(cameras)
    ]
    return document


def main(argv: list[str] | None = None) -> int:
    """Write a config describing the currently enumerated cameras."""
    root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--template", type=Path, default=root / "examples/hardware-bench.yaml")
    parser.add_argument("--output", type=Path, default=root / "examples/hardware-live.yaml")
    parser.add_argument("--expect", type=int, default=6, help="cameras this rig should have")
    args = parser.parse_args(argv)

    cameras = discover()
    print(f"discovered {len(cameras)} camera(s):")
    for device, sensor, address in cameras:
        print(f"  {device}  ->  {sensor} {address}")

    if len(cameras) < args.expect:
        print(
            f"\nWARNING: {args.expect - len(cameras)} of {args.expect} cameras did not enumerate.\n"
            "  This is a hardware or driver condition, not a blucap one. Check the GMSL\n"
            "  links and deserializer power, then 'dmesg | grep -i isx031'.\n"
            "  The generated config covers ONLY the cameras that are present.",
            file=sys.stderr,
        )

    document = build_config(cameras, args.template)
    header = (
        "# GENERATED by tools/discover_cameras.py -- describes the cameras that were\n"
        "# enumerated when it ran. Re-run it after any cabling or deserializer change.\n"
        "#\n"
        "# Camera ids encode the I2C bus-address, which is stable; /dev/videoN is NOT\n"
        "# (a reboot that dropped four sensors renumbered the survivors from video4/5\n"
        "# to video0/1). role and position are PLACEHOLDERS -- confirm them against\n"
        "# docs/device-mapping.md before this is used for annotation.\n\n"
    )
    args.output.write_text(header + yaml.safe_dump(document, sort_keys=False))
    print(f"\nwrote {args.output}")

    sys.path.insert(0, str(root / "src"))
    from blucap.config import load_config  # noqa: PLC0415 -- needs the path set first

    config = load_config(args.output)
    print(f"validated: {len(config.cameras)} cameras, storage {config.storage.root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
