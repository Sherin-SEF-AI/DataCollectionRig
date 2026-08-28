#!/bin/bash
# Restore e-con's PATCHED nvidia camera kernel modules after an L4T update.
#
# The Aug-7 L4T package update replaced e-con's patched tegra-camera.ko /
# capture-ivc.ko with stock NVIDIA builds. Those stock modules do not export
# econ_dev_name / econ_err_hand_q / econ_frame_err_track / econ_stream_monitor /
# vi5_err_cam_num, so isx031_camera.ko fails to load with "Unknown symbol"
# and no /dev/video* appears.
#
# This reproduces exactly what the vendor installer's update_modules() does.
set -euo pipefail
K=6.8.12-1021-tegra
SRC=/home/blurabbit/econ-setup/STURDeCAM31_CUOAGX_CXLC_AT/JP7.2_L4T39.2.0/STURDeCAM31_CUOAGX_CXLC_AT_JETSON-AGX-ORIN_L4T39.2.0_29-Jun-2026_R03/STURDeCAM31_CUOAGX_CXLC_AT_L4T39.2.0_JP7.2.0_JETSON-AGX-ORIN_R03/AGX_ORIN/Kernel
U=/lib/modules/$K/updates
BK=/root/econ-modules-backup-$(date +%Y%m%d-%H%M%S)

[ -d "$SRC" ] || { echo "e-con package not found at $SRC"; exit 1; }
[ "$(uname -r)" = "$K" ] || { echo "running kernel $(uname -r) != $K; aborting"; exit 1; }

echo "1/4 backing up current modules -> $BK"
mkdir -p "$BK"
cp -a "$U/isx031_camera.ko" "$U/mcu_pwm.ko" \
      "$U/drivers/media/platform/tegra/camera/tegra-camera.ko" \
      "$U/drivers/platform/tegra/rtcpu/capture-ivc.ko" "$BK/" 2>/dev/null || true

echo "2/4 installing e-con patched modules"
install -m 0644 "$SRC/mcu_pwm.ko"        "$U/mcu_pwm.ko"
install -m 0644 "$SRC/isx031_camera.ko"  "$U/isx031_camera.ko"
install -m 0644 "$SRC/tegra-camera.ko"   "$U/drivers/media/platform/tegra/camera/tegra-camera.ko"
install -m 0644 "$SRC/capture-ivc.ko"    "$U/drivers/platform/tegra/rtcpu/capture-ivc.ko"

echo "3/4 depmod"
depmod -a "$K"

echo "4/4 verifying exported symbols in installed tegra-camera.ko"
miss=0
for s in econ_dev_name econ_err_hand_q econ_frame_err_track econ_stream_monitor vi5_err_cam_num; do
  # NOTE: use grep -c (reads all input), never grep -q here. With `set -o
  # pipefail`, grep -q exits on first match and SIGPIPEs strings, so a
  # SUCCESSFUL match would be reported as a failure.
  if [ "$(strings "$U/drivers/media/platform/tegra/camera/tegra-camera.ko" | grep -cx "$s")" -gt 0 ]; then
    echo "    ok  $s"
  else
    echo "    MISSING $s"; miss=1
  fi
done
[ "$miss" -eq 0 ] || { echo "verification FAILED"; exit 1; }
echo
echo "DONE — backup in $BK. Reboot to load the cameras."
