#!/bin/bash
# Sustained 6-camera recording soak test.
#
#   record_soak.sh <seconds> <outdir>
#
# Records all 6 STURDeCAM31 cameras to disk with the HW H.265 encoder, full
# sensor res (1920x1536, UYVY->NV12 on the VIC), while independently detecting
# dropped frames and watching thermals.
#
# Per camera: v4l2src -> tee -> [ encode -> .mkv ]  (real recording, backpressures)
#                            \-> [ fpsdisplaysink ]  (counts frames that cleared
#                                                     capture; a drop anywhere -
#                                                     CSI/VI, encoder, or disk -
#                                                     shows up as fewer rendered)
#
# Clean shutdown via SIGINT (gst-launch -e) so matroska files finalize. NEVER -9.

set -u
DUR="${1:-90}"
OUT="${2:-/tmp/soak}"
BR="${BITRATE:-12000000}"     # H.265 bitrate per camera
mkdir -p "$OUT"
LOG="$OUT/gst.log"; TEG="$OUT/tegrastats.log"

echo "=== soak: 6 cams, ${DUR}s, HW H.265 @ $((BR/1000000))Mbps -> $OUT ==="

# node -> sensor label
declare -A LB
for d in 0 1 2 3 4 5; do LB[$d]=$(v4l2-ctl -d /dev/video$d --info 2>/dev/null | awk -F'isx031 ' '/Card type/{print $2}'); done

# build 6-branch pipeline
P=""
for d in 0 1 2 3 4 5; do
  P="$P v4l2src device=/dev/video$d io-mode=2 do-timestamp=true !"
  P="$P video/x-raw,format=UYVY,width=1920,height=1536,framerate=30/1 !"
  P="$P tee name=t$d"
  P="$P t$d. ! queue max-size-buffers=12 leaky=no !"
  P="$P   nvvidconv ! video/x-raw(memory:NVMM),format=NV12 !"
  P="$P   nvv4l2h265enc bitrate=$BR maxperf-enable=1 ! h265parse ! matroskamux !"
  P="$P   filesink location=$OUT/cam${d}_${LB[$d]}.mkv"
  P="$P t$d. ! queue max-size-buffers=4 leaky=downstream !"
  P="$P   fpsdisplaysink name=fps$d text-overlay=false sync=false signal-fps-measurements=true video-sink=fakesink"
done

# start monitors
tegrastats --interval 2000 > "$TEG" 2>/dev/null &
TEGPID=$!
MARK=$(date '+%Y-%m-%d %H:%M:%S')

# run recording for DUR seconds, clean SIGINT to finalize files
echo "recording..."
timeout -s INT "$DUR" gst-launch-1.0 -v -e $P > "$LOG" 2>&1
sleep 3   # let EOS finalize mkv
kill $TEGPID 2>/dev/null

echo; echo "=== per-camera frames (expected ~$(python3 -c "print(int($DUR*30.0))") @ 30fps) ==="
FAIL=0
for d in 0 1 2 3 4 5; do
  line=$(grep -oE "fps$d.*rendered: [0-9]+, dropped: [0-9]+" "$LOG" | tail -1)
  rend=$(echo "$line" | grep -oE 'rendered: [0-9]+' | grep -oE '[0-9]+')
  drop=$(echo "$line" | grep -oE 'dropped: [0-9]+' | grep -oE '[0-9]+')
  sz=$(du -h "$OUT/cam${d}_${LB[$d]}.mkv" 2>/dev/null | cut -f1)
  exp=$(python3 -c "print(int($DUR*30.0))")
  pct=$(python3 -c "print(f'{100.0*${rend:-0}/max($exp,1):.1f}')" 2>/dev/null)
  status=OK
  [ "${drop:-1}" != "0" ] && status=DROPS && FAIL=1
  [ -z "$rend" ] && status=NODATA && FAIL=1
  printf "  video%s %-9s rendered=%-6s dropped=%-4s %5s%% file=%-5s %s\n" \
    "$d" "${LB[$d]}" "${rend:-?}" "${drop:-?}" "$pct" "${sz:-0}" "$status"
done

echo; echo "=== kernel VI/CSI errors during run ==="
ERRS=$(journalctl -k --since "$MARK" 2>/dev/null | grep -icE 'uncorr_err|err_rec|Need to reset|timed out')
echo "  count: $ERRS"; [ "$ERRS" != "0" ] && FAIL=1

echo; echo "=== thermals / throttle ==="
python3 - "$TEG" <<'PY'
import sys,re
temps={}; throttle=0; n=0
for ln in open(sys.argv[1]):
    n+=1
    for m in re.finditer(r'(\w+)@([\d.]+)C', ln):
        temps.setdefault(m.group(1),[]).append(float(m.group(2)))
    if 'thermal' in ln.lower() and 'throttl' in ln.lower(): throttle+=1
if temps:
    hot=sorted(((max(v),k) for k,v in temps.items()),reverse=True)[:4]
    print("  peak temps:", ", ".join(f"{k}={t:.1f}C" for t,k in hot))
    print(f"  samples: {n}   throttle events: {throttle}")
else:
    print("  (no tegrastats temp data)")
PY

echo; echo "=== recorded file durations (gst-discoverer) ==="
for d in 0 1 2 3 4 5; do
  f="$OUT/cam${d}_${LB[$d]}.mkv"
  dur=$(gst-discoverer-1.0 "$f" 2>/dev/null | grep -m1 -oE 'Duration: [0-9:.]+' | cut -d' ' -f2)
  printf "  cam%s: %s\n" "$d" "${dur:-<unreadable>}"
done

echo; [ "$FAIL" = "0" ] && echo "VERDICT: CLEAN — no drops, no VI errors" || echo "VERDICT: ISSUES DETECTED (see above)"