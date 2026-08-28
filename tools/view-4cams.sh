#!/bin/bash
# Live preview of all four STURDeCAM31 cameras, with an FPS counter on each.
#
#   video0 = port A    video1 = port B
#   video2 = port C    video3 = port D
#
# Usage:  view-4cams.sh [num-buffers]
#   no arg  -> stream until Ctrl-C
#   N       -> stop after N frames per camera (for testing)
#
# Stop with Ctrl-C, or:  pkill -INT -x gst-launch-1.0
#
# NEVER kill -9 this. `gst-launch -e` turns SIGINT into a clean EOS so the
# driver gets VIDIOC_STREAMOFF. A SIGKILL mid-stream leaves the ISX031 MCU
# mid-I2C-transaction and wedges every camera ("Error in ISP, Need to reset").
# Recovery is:  sudo modprobe -r isx031_camera && sudo modprobe isx031_camera
#
# Sink choice: xvimagesink, NOT nv3dsink.
#   - nvcompositor segfaults with four NVMM inputs.
#   - nv3dsink renders fine, but any X operation on its window (a screenshot,
#     a wmctrl move, or GNOME's overview taking window thumbnails) breaks its
#     X connection and crashes the pipeline. xvimagesink tolerates all three.
# Scaling and UYVY->I420 still happen on the VIC via nvvidconv, so the CPU
# only does the final XShm blit. (Xv wants I420; it rejects NV12.)

set -u
export DISPLAY="${DISPLAY:-:1}"

NUMBUF="${1:-}"
[ -n "$NUMBUF" ] && NB="num-buffers=$NUMBUF" || NB=""

W=1920 H=1536          # sensor native capture
TW=940 TH=470          # displayed tile size
FPS=30

PIPE=""
for i in 0 1 2 3; do
    PIPE="$PIPE v4l2src device=/dev/video$i io-mode=2 $NB !"
    PIPE="$PIPE video/x-raw,format=UYVY,width=$W,height=$H,framerate=$FPS/1 !"
    PIPE="$PIPE nvvidconv ! video/x-raw,width=$TW,height=$TH,format=I420 !"
    PIPE="$PIPE fpsdisplaysink text-overlay=true sync=false"
    PIPE="$PIPE video-sink=\"xvimagesink sync=false\""
done

echo "4-camera preview on $DISPLAY ${NUMBUF:+(${NUMBUF} frames each)}"
echo "Ctrl-C to stop cleanly. Never kill -9."
eval exec gst-launch-1.0 -e $PIPE
