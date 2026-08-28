#!/bin/bash
# Test hardware frame-sync using the VENDOR'S sequence (from e-multicam source):
#   stream ALL cameras first, THEN enable V4L2 frame_sync on all mid-stream,
#   then skip settle frames. Measures whether cross-camera frame timestamps
#   collapse from the free-running ~13ms offset toward sub-ms alignment.
# Self-reverting: frame_sync_mode set back to 0 at the end.
set -u
S="${1:-/tmp/fsync}"; mkdir -p "$S"; rm -f "$S"/*.log "$S"/toggle.txt

CAMS="0 1 2 3 4 5"
sync_all() { for d in $CAMS; do v4l2-ctl -d /dev/video$d -c frame_sync_mode=$1 >/dev/null 2>&1; done; }

echo "=== ensure baseline: frame_sync_mode=0 ==="
sync_all 0

echo "=== PHASE 1: baseline (sync OFF), 300 frames all 6 ==="
for d in $CAMS; do
  ( timeout 25 v4l2-ctl -d /dev/video$d --stream-mmap --stream-count=300 --stream-to=/dev/null --verbose \
      2>&1 | grep -oE 'ts: [0-9.]+' | grep -oE '[0-9.]+' > "$S/off_$d.log" ) &
done
wait
for d in $CAMS; do echo "  off video$d: $(wc -l < $S/off_$d.log) frames"; done

echo; echo "=== PHASE 2: sync ON, vendor order (stream -> enable -> settle) ==="
for d in $CAMS; do
  ( timeout 35 v4l2-ctl -d /dev/video$d --stream-mmap --stream-count=750 --stream-to=/dev/null --verbose \
      2>&1 | grep -oE 'ts: [0-9.]+' | grep -oE '[0-9.]+' > "$S/on_$d.log" ) &
done
sleep 5                                   # all 6 streaming, sync still OFF
echo "  enabling frame_sync_mode=1 on all 6 (mid-stream)"
python3 -c "import time; open('$S/toggle.txt','w').write(str(time.monotonic()))"
sync_all 1
wait
echo "  reverting frame_sync_mode=0"
sync_all 0
for d in $CAMS; do echo "  on  video$d: $(wc -l < $S/on_$d.log) frames"; done

echo; echo "=== ANALYSIS ==="
python3 - "$S" <<'PY'
import sys, numpy as np, glob
S=sys.argv[1]; T=1000.0/30.0   # frame period ms
def load(tag):
    d={}
    for c in range(6):
        a=[float(x) for x in open(f"{S}/{tag}_{c}.log") if x.strip()]
        d[c]=np.array(a)
    return d
def spread(d, lo=None, hi=None):
    # per-cam wrapped offset vs cam0, over [lo,hi] monotonic window
    base=d[0]
    if lo is not None:
        base=base[(base>=lo)&(base<=hi)]
    offs={}
    for c in range(6):
        t=d[c]
        if lo is not None: t=t[(t>=lo)&(t<=hi)]
        if len(t)<3 or len(base)<3: return None,None,None
        o=[]
        for x in t[:200]:
            j=np.argmin(np.abs(base-x)); v=(x-base[j])*1000
            o.append((v+T/2)%T - T/2)
        offs[c]=np.median(o)
    vals=list(offs.values())
    return offs, max(vals)-min(vals), {c:round(v,2) for c,v in offs.items()}

off=load("off"); on=load("on")
tog=float(open(f"{S}/toggle.txt").read())

_,s_off,o_off = spread(off)
print(f"  SYNC OFF (baseline):   cross-cam offset spread = {s_off:.2f} ms")
print(f"     per-cam offset vs video0 (ms): {o_off}")

# post-settle window: from 1.5s after toggle to end
lo=tog+1.5; hi=1e12
_,s_on,o_on = spread(on, lo, hi)
# frame rate after toggle (stall detection)
print(f"\n  SYNC ON  (post-settle):")
for c in range(6):
    t=on[c]; ta=t[t>=lo]
    fps = (len(ta)-1)/(ta[-1]-ta[0]) if len(ta)>2 else 0
    print(f"     video{c}: {len(ta)} frames after toggle, {fps:.1f} fps")
if s_on is None:
    print("     >>> not enough post-toggle frames -> STALLED")
else:
    print(f"     cross-cam offset spread = {s_on:.2f} ms")
    print(f"     per-cam offset vs video0 (ms): {o_on}")
    print()
    if s_on < 2.0:
        print(f"  VERDICT: HARDWARE SYNC WORKS — spread {s_off:.1f}ms -> {s_on:.2f}ms (aligned)")
    elif all((on[c][on[c]>=lo].size>50) for c in range(6)):
        print(f"  VERDICT: streams fine but NOT aligned ({s_on:.1f}ms) — sync had no timing effect")
    else:
        print(f"  VERDICT: enabling sync degraded streaming — likely no trigger reaching sensors")
PY

echo; echo "=== HEALTH CHECK: all 6 stream cleanly after revert? ==="
ok=0
for d in $CAMS; do
  timeout 15 v4l2-ctl -d /dev/video$d --stream-mmap --stream-count=20 --stream-to=/dev/null >/dev/null 2>&1 \
    && { printf "  video%s OK  " $d; ok=$((ok+1)); } || printf "  video%s FAIL  " $d
done
echo; echo "  $ok/6 healthy; frame_sync_mode now: $(v4l2-ctl -d /dev/video0 -C frame_sync_mode 2>/dev/null | awk '{print $2}')"