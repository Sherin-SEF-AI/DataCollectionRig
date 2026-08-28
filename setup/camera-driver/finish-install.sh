#!/bin/bash
# Complete the two steps e-con's install_binaries.sh skipped when it aborted.
#
# The script died at `source $HOME/.bashrc` because it runs under `set -u`
# and root's .bashrc dereferences $PS1. Everything before that point (DTB
# overlay, kernel modules, depmod, firmware, guvcview) completed. Two steps
# after it did not:
#
#   1. Application/Binaries/e-multicam/e-multicam.elf -> /usr/local/bin/
#   2. misc/modules -> /etc/modules            (misc_installation)
#
# Idempotent: safe to run more than once.

set -euo pipefail

PKG=~blurabbit/econ-setup/STURDeCAM31_CUOAGX_CXLC_AT/JP7.2_L4T39.2.0/STURDeCAM31_CUOAGX_CXLC_AT_JETSON-AGX-ORIN_L4T39.2.0_29-Jun-2026_R03
SRC="$PKG/STURDeCAM31_CUOAGX_CXLC_AT_L4T39.2.0_JP7.2.0_JETSON-AGX-ORIN_R03/AGX_ORIN"
USER_HOME=/home/blurabbit

if [[ $EUID -ne 0 ]]; then
    echo "must run as root: sudo bash $0" >&2
    exit 1
fi

# --- 1. e-multicam ---------------------------------------------------------
install -m 0755 "$SRC/Application/Binaries/e-multicam/e-multicam.elf" /usr/local/bin/e-multicam.elf
echo "[+] installed /usr/local/bin/e-multicam.elf"

# --- 2. /etc/modules -------------------------------------------------------
# Vendor file, minus two modules that do not exist on AGX Orin. Left in as
# comments so this file still diffs cleanly against e-con's original.
#   bluedroid_pm - Tegra bluetooth PM module, not built for Orin
#   nvhost_vi    - Xavier-era VI module; Orin uses nvhost_vi5, autoloaded
# Listing either one makes systemd-modules-load.service enter a failed state.
[[ -e /etc/modules.pre-econ-backup ]] || cp -a /etc/modules /etc/modules.pre-econ-backup

cat > /etc/modules <<'EOF'
# /etc/modules: kernel modules to load at boot time.
#
# This file contains the names of kernel modules that should be loaded
# at boot time, one per line. Lines beginning with "#" are ignored.

# bluedroid_pm, supporting module for bluetooth
# (not present on AGX Orin - would fail systemd-modules-load.service)
#bluedroid_pm
# modules for camera HAL
mcu_pwm
isx031_camera
# nvhost_vi is Xavier-only; Orin uses nvhost_vi5, which autoloads
#nvhost_vi
# nvgpu module
nvgpu
EOF
echo "[+] wrote /etc/modules (backup: /etc/modules.pre-econ-backup)"

# every uncommented module must resolve, or the boot unit fails
while read -r m; do
    [[ -z "$m" || "$m" == \#* ]] && continue
    modinfo "$m" >/dev/null 2>&1 && echo "    resolves: $m" || { echo "    ERROR: $m not found" >&2; exit 1; }
done < /etc/modules

# --- 3. PATH for the login user (script only edited root's .bashrc) --------
LINE='export PATH=$PATH:/usr/local/ecam_tk1/bin'
if ! grep -qxF "$LINE" "$USER_HOME/.bashrc"; then
    printf '\n%s\n' "$LINE" >> "$USER_HOME/.bashrc"
    chown blurabbit:blurabbit "$USER_HOME/.bashrc"
    echo "[+] added ecam_tk1 to PATH in $USER_HOME/.bashrc"
else
    echo "[=] PATH already set in $USER_HOME/.bashrc"
fi

depmod -a
echo "[+] depmod -a"
echo
echo "Install complete. Reboot to load the STURDeCAM31 overlay."
