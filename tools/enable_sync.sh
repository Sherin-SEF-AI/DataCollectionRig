#!/bin/bash
# Enable hardware frame-sync (internal trigger) on all isx031 cameras.
#
# VERIFIED 2026-08-18 on deserializer 1 (4 wide cameras):
#   trigger OFF -> spread 23,155 us, period 33.3333 ms (sensor free-run)
#   trigger ON  -> spread     32 us, period 33.3719 ms (PWM generator)
# The period CHANGE proves the sensors are clocked by the trigger, not their
# own crystal. Works with AUTO exposure (41 us) — manual exposure not required.
#
# frame_sync_mode is a V4L2 control: it survives pipeline restarts but is lost
# on reboot / driver reload, so run this once per boot before recording.
set -u
n=0
for p in /dev/video*; do
    [ -e "$p" ] || continue
    v4l2-ctl -d "$p" --info 2>/dev/null | grep -q isx031 || continue
    addr=$(v4l2-ctl -d "$p" --info 2>/dev/null | grep "Card type" | sed 's/.*isx031 //')
    if v4l2-ctl -d "$p" -c frame_sync_mode=1 2>/dev/null; then
        v=$(v4l2-ctl -d "$p" -C frame_sync_mode 2>/dev/null | awk '{print $2}')
        echo "  $p ($addr): frame_sync_mode=$v"
        n=$((n+1))
    else
        echo "  $p ($addr): FAILED to set frame_sync_mode"
    fi
done
echo "enabled on $n camera(s)"
[ "$n" -gt 0 ] || exit 1
echo "verify with: python3 ~/econ-setup/measure_sync.py 10"
