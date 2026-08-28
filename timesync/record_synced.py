#!/usr/bin/env python3
"""
Timestamped 6-camera recorder for the STURDeCAM31 rig.

Records all 6 cameras in ONE GStreamer pipeline (so every frame is stamped on a
single shared CLOCK_MONOTONIC timeline) and logs each frame's capture time via a
pad probe on the sensor source -- independent of the H.265 encoding.

The cameras are GMSL frequency-locked (no drift), so these per-frame timestamps
let you align frames across cameras (and with GPS/LiDAR later) in post, which is
the correct fix while hardware SOF-sync is pending an e-con driver change.

Outputs to <outdir>:
  camN_<label>.mkv        HW H.265 video, one per camera
  camN_<label>.ts.csv     frame_index, pts_ns, abs_monotonic_ns  (1 row per frame)
  session.json            clock anchors (monotonic<->UTC), labels, frame counts

Usage:  record_synced.py <seconds> <outdir>     (env BITRATE, default 12 Mbps)
"""
import gi, sys, os, time, json, glob, subprocess
gi.require_version('Gst', '1.0')
from gi.repository import Gst, GLib

DUR = int(sys.argv[1]) if len(sys.argv) > 1 else 60
OUT = sys.argv[2] if len(sys.argv) > 2 else "/tmp/synced"
BR  = int(os.environ.get("BITRATE", "12000000"))
os.makedirs(OUT, exist_ok=True)
Gst.init(None)

def label(d):
    """Return the isx031 bus-addr label (e.g. '9-0043'), or None if not an isx031."""
    info = subprocess.run(["v4l2-ctl", "-d", f"/dev/video{d}", "--info"],
                          capture_output=True, text=True).stdout
    for ln in info.splitlines():
        if "Card type" in ln and "isx031" in ln:
            return ln.split("isx031 ", 1)[1].strip()
    return None

# Discover the isx031 nodes rather than assuming video0-5: plugging in any other
# V4L2 device (e.g. a USB webcam) renumbers them, and a fixed range would then
# record the wrong cameras -- or fail outright.
nodes = sorted(int(p[len("/dev/video"):]) for p in glob.glob("/dev/video*")
               if p[len("/dev/video"):].isdigit())
labels = {d: l for d in nodes if (l := label(d))}
CAMS = sorted(labels)
if not CAMS:
    sys.exit("no isx031 cameras found — check the GMSL cables / driver")
print(f"found {len(CAMS)} isx031 cameras: " +
      ", ".join(f"video{d}={labels[d]}" for d in CAMS))

branch = ("v4l2src name=src{d} device=/dev/video{d} io-mode=2 do-timestamp=false ! "
          "video/x-raw,format=UYVY,width=1920,height=1536,framerate=30/1 ! "
          "queue max-size-buffers=12 leaky=no ! "
          "nvvidconv ! video/x-raw(memory:NVMM),format=NV12 ! "
          "nvv4l2h265enc bitrate={br} maxperf-enable=1 ! h265parse ! matroskamux ! "
          "filesink location={out}/cam{d}_{lab}.mkv ")
pipeline = Gst.parse_launch(" ".join(
    branch.format(d=d, br=BR, out=OUT, lab=labels[d]) for d in CAMS))

stamps = {d: [] for d in CAMS}
def make_probe(d):
    lst = stamps[d]
    def probe(pad, info):
        buf = info.get_buffer()
        if buf is not None:
            lst.append(buf.pts)          # running-time ns (do-timestamp), abs = base+pts
        return Gst.PadProbeReturn.OK
    return probe
for d in CAMS:
    pipeline.get_by_name(f"src{d}").get_static_pad("src").add_probe(
        Gst.PadProbeType.BUFFER, make_probe(d))

loop = GLib.MainLoop()
bus = pipeline.get_bus(); bus.add_signal_watch()
def on_msg(_bus, msg):
    if msg.type == Gst.MessageType.EOS:
        loop.quit()
    elif msg.type == Gst.MessageType.ERROR:
        err, dbg = msg.parse_error(); print("ERROR:", err, dbg); loop.quit()
bus.connect("message", on_msg)

print(f"recording {DUR}s, 6 cams @ {BR//1000000} Mbps -> {OUT}")
pipeline.set_state(Gst.State.PLAYING)
pipeline.get_state(Gst.CLOCK_TIME_NONE)
base = pipeline.get_base_time()
mono0 = time.clock_gettime_ns(time.CLOCK_MONOTONIC)
real0 = time.clock_gettime_ns(time.CLOCK_REALTIME)
GLib.timeout_add_seconds(DUR, lambda: (pipeline.send_event(Gst.Event.new_eos()), False)[1])
loop.run()
pipeline.set_state(Gst.State.NULL)

NONE = Gst.CLOCK_TIME_NONE
for d in CAMS:
    with open(f"{OUT}/cam{d}_{labels[d]}.ts.csv", "w") as f:
        f.write("frame_index,pts_ns,abs_monotonic_ns\n")
        for i, pts in enumerate(stamps[d]):
            absn = (base + pts) if (pts is not None and pts != NONE) else -1
            f.write(f"{i},{pts},{absn}\n")
json.dump({
    "base_time_ns": base,
    "monotonic_at_start_ns": mono0,
    "realtime_at_start_ns": real0,     # UTC anchor: utc_ns = real0 + (abs_monotonic - mono0)
    "cameras": {str(d): labels[d] for d in CAMS},
    "duration_s": DUR,
    "frames": {str(d): len(stamps[d]) for d in CAMS},
}, open(f"{OUT}/session.json", "w"), indent=2)

n = {labels[d]: len(stamps[d]) for d in CAMS}
print("frames/cam:", n)
# Frame COUNTS are not a drop signal: the total overruns DUR*30 because in-flight
# frames flush during EOS, and each camera starts/stops on its own SOF so counts
# legitimately differ by a few. A real drop is a GAP -- an inter-frame interval of
# roughly 2x the period -- so detect it from the timestamps instead.
drops = {}
for d in CAMS:
    t = [p for p in stamps[d] if p not in (None, NONE)]
    if len(t) < 3:
        drops[labels[d]] = "no timestamps"; continue
    iv = sorted(b - a for a, b in zip(t, t[1:]))
    period = iv[len(iv) // 2]
    missed = sum(round(g / period) - 1 for g in iv if g > 1.5 * period)
    if missed:
        drops[labels[d]] = missed
print(f"captured {DUR}s @30fps (>= {DUR*30} expected; overrun is EOS flush) — " +
      ("OK, no dropped frames (no gaps in any camera's timestamps)" if not drops
       else f"DROPPED FRAMES: {drops}"))
