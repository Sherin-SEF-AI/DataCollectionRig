#!/bin/bash
# Hardware frame-sync test WITH manual exposure (e-con's documented requirement).
# Generator (mcu_pwm) must be running + trigger switch on INT_TRIG.
# Sets all 6 cams to Manual exposure (<=33ms) BEFORE streaming, then enables
# frame_sync_mode mid-stream (vendor order), measures cross-cam timestamp spread.
# Self-reverting: frame_sync_mode=0 and auto_exposure=0 (Auto) at the end.
set -u
S="${1:-/tmp/fsync_me}"; mkdir -p "$S"; rm -f "$S"/*.log "$S"/toggle.txt
EXP="${2:-20000}"          # microseconds, must be < 33333 (one 30Hz period)
CAMS="0 1 2 3 4 5"
setc(){ for d in $CAMS; do v4l2-ctl -d /dev/video$d -c "$1" >/dev/null 2>&1; done; }

echo "=== set MANUAL exposure ${EXP}us on all 6, frame_sync OFF ==="
setc frame_sync_mode=0
setc auto_exposure=1               # 1 = Manual Mode
setc exposure_time_absolute=$EXP
for d in $CAMS; do
  echo "  video$d: $(v4l2-ctl -d /dev/video$d -C auto_exposure,exposure_time_absolute 2>/dev/null | paste -sd' ')"
done

echo "=== stream all 6; enable frame_sync_mode=1 mid-stream after 5s settle ==="
for d in $CAMS; do
  ( timeout 35 v4l2-ctl -d /dev/video$d --stream-mmap --stream-count=750 --stream-to=/dev/null --verbose \
      2>&1 | grep -oE 'ts: [0-9.]+' | grep -oE '[0-9.]+' > "$S/on_$d.log" ) &
done
sleep 5
echo "  enabling frame_sync_mode=1 on all 6"
python3 -c "import time; open('$S/toggle.txt','w').write(str(time.monotonic()))"
setc frame_sync_mode=1
wait
echo "  reverting (frame_sync_mode=0, auto_exposure=0)"
setc frame_sync_mode=0
setc auto_exposure=0

echo "=== ANALYSIS (post-settle window) ==="
python3 - "$S" <<'PY'
import sys, numpy as np
S=sys.argv[1]; T=1000.0/30.0
on={}
for c in range(6):
    on[c]=np.array([float(x) for x in open(f"{S}/on_{c}.log") if x.strip()])
tog=float(open(f"{S}/toggle.txt").read()); lo=tog+1.5
base=on[0][on[0]>=lo]
if len(base)<5: print("  insufficient frames -> possible stall"); sys.exit()
offs={}
for c in range(6):
    t=on[c][on[c]>=lo]
    if len(t)<3: print(f"  video{c}: STALLED ({len(t)} frames)"); continue
    o=[]
    for x in t[:200]:
        j=np.argmin(np.abs(base-x)); v=(x-base[j])*1000; o.append((v+T/2)%T - T/2)
    offs[c]=float(np.median(o)); fps=(len(t)-1)/(t[-1]-t[0])
    print(f"  video{c}: {len(t):3d} frames, {fps:.1f} fps, offset {offs[c]:+6.2f} ms")
if len(offs)==6:
    sp=max(offs.values())-min(offs.values())
    print(f"\n  cross-cam offset spread = {sp:.2f} ms")
    print("  VERDICT:", "*** HW SYNC WORKS (sub-2ms) ***" if sp<2.0 else
          (f"tighter but not locked ({sp:.1f}ms)" if sp<8 else f"NO lock ({sp:.1f}ms) - trigger not reaching sensors"))
PY
echo "=== health check ==="
ok=0; for d in $CAMS; do timeout 12 v4l2-ctl -d /dev/video$d --stream-mmap --stream-count=15 --stream-to=/dev/null >/dev/null 2>&1 && { printf "v%s OK " $d; ok=$((ok+1)); } || printf "v%s FAIL " $d; done
echo; echo "  $ok/6 healthy; frame_sync_mode=$(v4l2-ctl -d /dev/video0 -C frame_sync_mode 2>/dev/null | awk '{print $2}') auto_exposure=$(v4l2-ctl -d /dev/video0 -C auto_exposure 2>/dev/null | awk '{print $2}')"
