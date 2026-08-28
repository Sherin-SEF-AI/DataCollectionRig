#!/usr/bin/env python3
"""Count dropped frames across all 6 isx031 cameras via PTS gap detection."""
import gi, sys, time, glob, subprocess
gi.require_version('Gst','1.0')
from gi.repository import Gst
Gst.init(None)
DUR = float(sys.argv[1]) if len(sys.argv)>1 else 120.0
CAMS=[]
for p in sorted(glob.glob("/dev/video*"), key=lambda x:int(x[10:])):
    i=subprocess.run(["v4l2-ctl","-d",p,"--info"],capture_output=True,text=True).stdout
    if "isx031" in i: CAMS.append(int(p[10:]))
parts=[f"v4l2src name=src{d} device=/dev/video{d} io-mode=2 do-timestamp=false ! "
       f"video/x-raw,format=UYVY,width=1920,height=1536,framerate=30/1 ! "
       f"fakesink name=fs{d} sync=false" for d in CAMS]
p=Gst.parse_launch(" ".join(parts))
ts={d:[] for d in CAMS}
def mk(d):
    def pr(pad,info):
        b=info.get_buffer()
        if b is not None and b.pts!=Gst.CLOCK_TIME_NONE: ts[d].append(b.pts)
        return Gst.PadProbeReturn.OK
    return pr
for d in CAMS:
    p.get_by_name(f"src{d}").get_static_pad("src").add_probe(Gst.PadProbeType.BUFFER, mk(d))
p.set_state(Gst.State.PLAYING)
if p.get_state(25*Gst.SECOND)[0]==Gst.StateChangeReturn.FAILURE:
    p.set_state(Gst.State.NULL); sys.exit("pipeline failed")
time.sleep(DUR)
p.set_state(Gst.State.NULL)

import numpy as np
PER=33_360_000  # ns, measured triggered period
print(f"window {DUR:.0f}s  ({DUR/60:.2f} min)\n")
print(f"{'cam':6}{'frames':>8}{'span_s':>9}{'fps':>8}{'gaps':>7}{'dropped':>9}{'max_gap':>10}")
tot_drop=0; tot_gap=0; details=[]
for d in CAMS:
    a=np.array(ts[d],dtype=np.int64)
    if len(a)<30: print(f"cam{d}: only {len(a)}"); continue
    a=a[15:]
    dt=np.diff(a)
    span=(a[-1]-a[0])/1e9
    miss=np.round(dt/PER).astype(int)-1
    miss[miss<0]=0
    gaps=int((miss>0).sum()); drop=int(miss.sum())
    tot_drop+=drop; tot_gap+=gaps
    details.append((d,a,miss))
    print(f"cam{d:<3}{len(a):>8}{span:>9.1f}{len(a)/span:>8.3f}{gaps:>7}{drop:>9}{dt.max()/1e6:>9.1f}ms")
mins=DUR/60
print(f"\nTOTAL dropped = {tot_drop} frames in {mins:.2f} min  ->  {tot_drop/mins:.2f} frames/min rig-wide")
print(f"gap events    = {tot_gap}")
print(f"unit's recorded baseline: ~8 dropped frames/min rig-wide (18 drops in 2m08s)")
# cluster check: do drops coincide across cameras in same deser domain?
if tot_gap:
    print("\ndrop instants (s from start of each cam's stream):")
    for d,a,miss in details:
        idx=np.nonzero(miss)[0]
        if len(idx): print(f"  cam{d}: "+", ".join(f"{(a[i]-a[0])/1e9:.2f}" for i in idx[:12]))
print(f"\nVERDICT: {'CLEAN - no drops' if tot_drop==0 else ('acceptable (<1/min)' if tot_drop/mins<1 else 'DROPPING - matches documented FSIN problem')}")
