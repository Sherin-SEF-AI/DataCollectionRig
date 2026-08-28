#!/usr/bin/env python3
"""Measure cross-camera SOF spread using kernel V4L2 timestamps.

One pipeline (shared base_time) -> 6x v4l2src -> fakesink, PTS read in a pad
probe. do-timestamp=false so PTS is the DRIVER capture time, not arrival time.
Usage: measure_sync.py [seconds]
"""
import gi, sys, time, statistics
gi.require_version('Gst', '1.0')
from gi.repository import Gst, GLib
Gst.init(None)

DUR = float(sys.argv[1]) if len(sys.argv) > 1 else 12.0
import glob, subprocess
CAMS = []
for _p in sorted(glob.glob("/dev/video*"), key=lambda x: int(x[10:])):
    _i = subprocess.run(["v4l2-ctl","-d",_p,"--info"], capture_output=True, text=True).stdout
    if "isx031" in _i:
        CAMS.append(int(_p[10:]))
print("cameras:", CAMS)
PERIOD_NS = 1e9 / 30

parts = [f"v4l2src name=src{d} device=/dev/video{d} io-mode=2 do-timestamp=false ! "
         f"video/x-raw,format=UYVY,width=1920,height=1536,framerate=30/1 ! "
         f"fakesink name=fs{d} sync=false" for d in CAMS]
p = Gst.parse_launch(" ".join(parts))
ts = {d: [] for d in CAMS}
def mk(d):
    def probe(pad, info):
        b = info.get_buffer()
        if b is not None and b.pts != Gst.CLOCK_TIME_NONE:
            ts[d].append(b.pts)
        return Gst.PadProbeReturn.OK
    return probe
for d in CAMS:
    p.get_by_name(f"src{d}").get_static_pad("src").add_probe(Gst.PadProbeType.BUFFER, mk(d))

p.set_state(Gst.State.PLAYING)
if p.get_state(20 * Gst.SECOND)[0] == Gst.StateChangeReturn.FAILURE:
    p.set_state(Gst.State.NULL); print("pipeline failed"); sys.exit(1)
time.sleep(DUR)
p.set_state(Gst.State.NULL)

import numpy as np
print(f"{'cam':6} {'frames':>7} {'period_ms':>10} {'jitter_us':>10}")
arr = {}
for d in CAMS:
    a = np.array(ts[d], dtype=np.int64)
    if len(a) < 30: print(f"  cam{d}: only {len(a)} frames"); continue
    a = a[15:]                     # drop startup
    arr[d] = a
    dt = np.diff(a) / 1e6
    print(f"cam{d:<3} {len(a):7d} {dt.mean():10.4f} {dt.std()*1000:10.0f}")
if len(arr) < 2:
    sys.exit("not enough cameras")
ref = min(arr, key=lambda d: arr[d][0])
lo = max(a[0] for a in arr.values()); hi = min(a[-1] for a in arr.values())
base = arr[ref][(arr[ref] >= lo) & (arr[ref] <= hi)]
spreads, offs = [], {d: [] for d in arr}
for t in base:
    got = []
    for d, a in arr.items():
        j = int(np.searchsorted(a, t))
        k = min([x for x in (j-1, j) if 0 <= x < len(a)], key=lambda x: abs(int(a[x])-int(t)))
        dv = (int(a[k]) - int(t)) / 1e6
        got.append(dv); offs[d].append(dv)
    spreads.append(max(got) - min(got))
sp = np.array(spreads)
print("\nper-camera offset vs reference (ms):")
for d in arr:
    print(f"  cam{d}: {statistics.median(offs[d]):+8.3f}")
print(f"\nSPREAD  median {np.median(sp)*1000:8.0f} us | p95 {np.percentile(sp,95)*1000:8.0f} us | max {sp.max()*1000:8.0f} us")
print(f"VERDICT: {'*** HW SYNC LOCKED (<2ms) ***' if np.median(sp) < 2 else ('partial (' + f'{np.median(sp):.1f}ms)' if np.median(sp) < 8 else f'FREE-RUN ({np.median(sp):.1f} ms)')}")
