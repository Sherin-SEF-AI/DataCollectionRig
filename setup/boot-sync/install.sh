#!/bin/bash
# Install the ISX031 frame-sync BOOT-ORDERING FIX. Does NOT enable the service.
#
#   sudo bash ~/econ-setup/boot-sync/install.sh
#
# WHY THIS DOES NOT ENABLE ANYTHING
# blucap-framesync.service is disabled deliberately. Setting frame_sync_mode=1
# from a COLD BOOT left four of six cameras at zero frames on 2026-08-16
# (docs/full-rig-verification.md section 6). That blocker has NOT been cleared:
# the 2026-08-28 re-measurement showing 0 drops and 58 us spread was taken on a
# WARM rig and does not speak to the cold path.
#
# What this script does install is the ordering fix, which is a prerequisite for
# ever running that cold-path experiment honestly:
#   /etc/udev/rules.d/99-isx031-systemd.rules       -> real dev-videoN.device units
#   /usr/local/sbin/blucap-framesync-wait           -> readiness probe
#   /etc/systemd/system/blucap-framesync.service.d/ -> ExecStartPre drop-in
# It also refreshes the installed unit from packaging/, because the copy in
# /etc/systemd/system is an OLDER revision that is missing the
# "DO NOT ENABLE THIS UNIT" banner entirely.
set -euo pipefail
[ "$(id -u)" -eq 0 ] || { echo "run with sudo"; exit 1; }
SRC="$(cd "$(dirname "$0")" && pwd)"
PKG=/home/blurabbit/Desktop/BlurabbitDC-NEW/packaging/blucap-framesync.service
U=/etc/systemd/system/blucap-framesync.service

echo "1/5 udev rule"
install -m 0644 "$SRC/99-isx031-systemd.rules" /etc/udev/rules.d/99-isx031-systemd.rules

echo "2/5 readiness probe"
install -m 0755 "$SRC/blucap-framesync-wait" /usr/local/sbin/blucap-framesync-wait

echo "3/5 systemd drop-in"
install -d -m 0755 "$U.d"
install -m 0644 "$SRC/dropin/10-wait-for-nodes.conf" "$U.d/10-wait-for-nodes.conf"

echo "4/5 refresh unit from packaging (installed copy lacks the DO-NOT-ENABLE banner)"
if [ -f "$PKG" ]; then
    cp -a "$U" "$U.bak.$(date +%Y%m%d-%H%M%S)" 2>/dev/null || true
    install -m 0644 "$PKG" "$U"
else
    echo "    packaging copy not found, leaving $U alone"
fi

echo "5/5 reload udev + systemd"
udevadm control --reload-rules
udevadm trigger --subsystem-match=video4linux --action=change
udevadm settle
systemctl daemon-reload

echo
echo "--- dev-video device units (expect 6 active) ---"
systemctl list-units --type=device 2>/dev/null | grep video || echo "NONE - udev tag did not take"
echo
echo "--- service state (expect: disabled, inactive) ---"
systemctl is-enabled blucap-framesync.service || true
systemctl is-active  blucap-framesync.service || true
echo
cat <<'MSG'
Ordering fix installed. The service is still DISABLED, deliberately.

To run the cold-path experiment that would clear section 6:
  1. sudo systemctl enable blucap-framesync.service && sudo reboot
  2. WITHOUT streaming anything first, start the six-pipeline engine as the
     FIRST consumer of the nodes and record a session.
  3. PASS = verdict CLEAN, all six delivering frames, no "Signal lost", no
     restart storm. A single-camera v4l2-ctl smoke test does NOT gate this.
  4. On failure: sudo systemctl disable blucap-framesync.service && sudo reboot

Until then, per-boot manual sync remains correct:
  ~/econ-setup/enable_sync.sh
MSG
