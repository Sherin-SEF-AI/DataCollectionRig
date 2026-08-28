#!/bin/bash
# Restore the ISX031 camera device-tree overlay after an L4T package update.
#
# The Aug-7 nvidia package update overwrote /boot/tegra234-p3737-0000+p3701-0005-nv.dtb
# (into which jetson-io had merged the e-con camera overlay) with the stock DTB,
# and nv-update-extlinux reset DEFAULT to the FDT-less "primary" entry. Result:
# no isx031 device-tree nodes -> no camera platform devices -> tegra-camera.ko
# never loads -> isx031_camera.ko fails on unresolved symbols -> no /dev/video*.
#
# Fix: merge the overlay into a SEPARATELY NAMED dtb (so future package updates
# cannot silently clobber it) and boot that.
set -euo pipefail
BASE=/boot/tegra234-p3737-0000+p3701-0005-nv.dtb
OVL=/boot/tegra234-p3737-camera-overlay_ecam_isx031.dtbo
OUT=/boot/tegra234-p3737-0000+p3701-0005-nv-isx031.dtb
CONF=/boot/extlinux/extlinux.conf

[ -f "$BASE" ] || { echo "missing base DTB $BASE"; exit 1; }
[ -f "$OVL" ]  || { echo "missing overlay $OVL"; exit 1; }

echo "1/3 merging overlay -> $OUT"
fdtoverlay -i "$BASE" -o "$OUT" "$OVL"
n=$(strings "$OUT" | grep -c isx031 || true)
[ "$n" -gt 0 ] || { echo "merge produced no isx031 nodes; aborting"; exit 1; }
echo "    ok ($n isx031 references)"

echo "2/3 backing up + updating $CONF"
cp -a "$CONF" "$CONF.bak.$(date +%Y%m%d-%H%M%S)"
python3 - "$CONF" "$OUT" <<'PY'
import sys, re
conf, dtb = sys.argv[1], sys.argv[2]
lines = open(conf).read().splitlines()
out, in_jio, fdt_done = [], False, False
for ln in lines:
    s = ln.strip()
    if s.upper().startswith("DEFAULT "):
        out.append("DEFAULT JetsonIO"); continue
    if s.upper().startswith("LABEL "):
        in_jio = (s.split(None, 1)[1].strip() == "JetsonIO")
    if in_jio and s.upper().startswith("FDT "):
        out.append("\tFDT " + dtb); fdt_done = True; continue
    out.append(ln)
if not fdt_done:                      # JetsonIO entry had no FDT line
    res, in_jio = [], False
    for ln in out:
        res.append(ln)
        s = ln.strip()
        if s.upper().startswith("LABEL "):
            in_jio = (s.split(None, 1)[1].strip() == "JetsonIO")
        elif in_jio and s.upper().startswith("LINUX "):
            res.append("\tFDT " + dtb); in_jio = False
    out = res
open(conf, "w").write("\n".join(out) + "\n")
print("    DEFAULT=JetsonIO, FDT=" + dtb)
PY

echo "3/3 verifying"
grep -E "^\s*(DEFAULT|LABEL|FDT)" "$CONF"
echo
echo "DONE — reboot to load the camera device tree."
