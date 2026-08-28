#!/bin/bash
# Open every STURDeCAM31 camera in ONE window, tiled, with a label per tile.
#
# Usage:  view-all-cams.sh [num-buffers]
#   no arg -> stream until Ctrl-C
#   N      -> stop after N frames per camera (test mode)
#
# Stop cleanly:  Ctrl-C   or   pkill -INT -x gst-launch-1.0
# NEVER kill -9: that skips VIDIOC_STREAMOFF and wedges the ISX031 MCU.
# Recovery:  sudo modprobe -r isx031_camera && sudo modprobe isx031_camera
#
# Auto-detects the video nodes and reads each one's sensor address from the V4L2
# card name. Node numbers shift when a camera fails to probe, so never hardcode
# them. Address -> lens: bus 9 = deserializer #1 (wide 128.7 deg),
# bus 10 = deserializer #2 (narrow 54 deg).
#
# Sinks: software `compositor` into a single xvimagesink.
#   - nvcompositor segfaults with 4+ NVMM inputs.
#   - nv3dsink dies if anything touches its window (screenshot, wmctrl, GNOME
#     overview thumbnails). xvimagesink tolerates all of that.
# Scaling + UYVY->I420 still run on the VIC via nvvidconv; the CPU only blends
# the small tiles and blits once.

set -u
export DISPLAY="${DISPLAY:-:1}"

NUMBUF="${1:-}"
[ -n "$NUMBUF" ] && NB="num-buffers=$NUMBUF" || NB=""

W=1920 H=1536      # sensor native
TW=620 TH=496      # tile size
COLS=3
FPS=30

# --- discover cameras -------------------------------------------------------
nodes=(); addrs=()
for d in /dev/video*; do
    info=$(v4l2-ctl -d "$d" --info 2>/dev/null) || continue
    grep -q 'isx031' <<<"$info" || continue
    v4l2-ctl -d "$d" --list-formats 2>/dev/null | grep -q UYVY || continue
    nodes+=("$d")
    addrs+=("$(sed -n 's/.*isx031 \([0-9-]*\).*/\1/p' <<<"$info" | head -1)")
done

n=${#nodes[@]}
[ "$n" -eq 0 ] && { echo "no isx031 cameras found"; exit 1; }

rows=$(( (n + COLS - 1) / COLS ))
OUTW=$(( COLS * TW ))
OUTH=$(( rows * TH ))

echo "Found $n camera(s):"
PIPE="compositor name=c background=1"
for i in $(seq 0 $((n-1))); do
    x=$(( (i % COLS) * TW )); y=$(( (i / COLS) * TH ))
    PIPE="$PIPE sink_$i::xpos=$x sink_$i::ypos=$y sink_$i::width=$TW sink_$i::height=$TH"
done
PIPE="$PIPE ! video/x-raw,width=$OUTW,height=$OUTH ! videoconvert ! xvimagesink sync=false"

for i in $(seq 0 $((n-1))); do
    a="${addrs[$i]}"
    case "$a" in
        9-*)  lens="WIDE 128.7deg" ;;
        10-*) lens="NARROW 54deg"  ;;
        *)    lens="?"             ;;
    esac
    echo "  ${nodes[$i]}  isx031 $a  $lens"
    PIPE="$PIPE ${nodes[$i]//\/dev\/video/v4l2src device=\/dev\/video} io-mode=2 $NB !"
    PIPE="$PIPE video/x-raw,format=UYVY,width=$W,height=$H,framerate=$FPS/1 !"
    PIPE="$PIPE nvvidconv ! video/x-raw,width=$TW,height=$TH,format=I420 !"
    PIPE="$PIPE textoverlay text=\"$a  $lens\" valignment=top halignment=left"
    PIPE="$PIPE font-desc=\"Sans Bold 16\" shaded-background=true !"
    PIPE="$PIPE c.sink_$i"
done

echo "Output window: ${OUTW}x${OUTH}   Ctrl-C to stop cleanly."
eval exec gst-launch-1.0 -e $PIPE
