#!/usr/bin/env python3
"""
Standalone 6-camera recorder process, spawned by the data-collection app.

BUFFERING (this is what prevents dropped frames)
------------------------------------------------
A frame is lost at the VI the moment v4l2src cannot dequeue, i.e. as soon as
everything downstream is full. The elastic buffer therefore lives in the NVMM
domain, never in the raw domain:

  v4l2src ─ rawq(3) ─ nvvidconv ─┬─ encq(32 NVMM) ─ H265enc ─ diskq ─ mux ─ file
                                 └─ pvq(1,leaky) ─ videorate ─ conv ─ appsink

  * rawq stays SMALL (3 frames, ~100 ms): raw buffers come from the VI pool and
    holding many starves the VI, which kills the channel outright.
  * The real cushion is encq (32 NVMM frames ~1.1 s) which required raising
    nvvidconv output-buffers — its default of 4 silently capped ANY downstream
    queue at 4 frames.
  * diskq absorbs NVMe write stalls (compressed data, so cheap: ~6 s).
  * Every queue sets max-size-bytes=0 max-size-time=0. The DEFAULT 10 MB byte
    cap is smaller than 2 raw frames (5.9 MB each), so max-size-buffers alone
    does nothing on the raw path.

Total stall tolerance ~7 s, versus ~190 ms before.

Preview is rate-limited BEFORE the scaler, so VIC does 10 scale ops/s per
camera instead of 30.

Protocol (stdout, line-based):
  READY {json anchors}                 pipeline PLAYING, clock anchors
  STATUS {json}                        once per second (counts, drops, queues,
                                       disk, stalled)
  DONE {json frame counts}             after finalization
  FAILED <reason>                      startup failure (exit code 3)

SIGINT/SIGTERM -> EOS -> finalize MKVs -> write ts.csv + session.json -> exit.
Never SIGKILL this process while recording: it stops the cameras mid-stream
and can wedge the ISX031 MCUs.

Usage: recorder.py <session_dir> <bitrate> <socket_name> <cams_json>
"""
import os, sys, json, time, signal, socket, struct, threading

import numpy as np
import gi
gi.require_version('Gst', '1.0')
from gi.repository import Gst

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rig import SENSOR_W, SENSOR_H, FPS, PERIOD_NS, PREVIEW_FPS, write_session_files

Gst.init(None)

SDIR = sys.argv[1]
BITRATE = int(sys.argv[2])
SOCK_PATH = sys.argv[3]
CAMS = json.loads(sys.argv[4])
PW, PH = 480, 384

# Buffering. DELIBERATELY the values proven by 15-min soaks + repeated clean
# 3-min runs. Do not "optimise" these without a many-runs experiment:
# growing the raw queue (dropping its byte cap) or nvvidconv's NVMM pool adds
# VI/allocation pressure and COSTS frames. Measured run-to-run variance with a
# FIXED config spans 0 drops .. all-6-channels-stalled, so single-run A/B
# comparisons of these knobs are meaningless — that is how the earlier
# "bigger queue is better" conclusion turned out to be noise.
RAW_QUEUE = int(os.environ.get("RAW_QUEUE", "12"))
ENC_QUEUE = int(os.environ.get("ENC_QUEUE", "4"))
NVCONV_OUT = int(os.environ.get("NVCONV_OUT", "0"))   # 0 = stock pool (4)
DISK_QUEUE = int(os.environ.get("DISK_QUEUE", "300")) # compressed: cheap, safe
RAW_BYTES = int(os.environ.get("RAW_BYTES", str(10 * 1024 * 1024)))
IDR_SEC = int(os.environ.get("IDR_SEC", "1"))     # 0 = encoder defaults
PVGATE = os.environ.get("PVGATE", "1") == "1"     # rate-limit preview via probe
MIN_FREE_GB = float(os.environ.get("MIN_FREE_GB", "5"))

stop = threading.Event()
stop_reason = ["signal"]


def _on_signal(sig, _frame):
    """First signal = finalize gracefully. A second one = hard exit.
    Handlers are installed only AFTER the pipeline is PLAYING: if they were
    active during startup a failed/hung start would swallow SIGINT/SIGTERM and
    leave the process holding the cameras forever (it did — 16 h once)."""
    if stop.is_set():
        os._exit(4)
    stop_reason[0] = f"signal {sig}"
    stop.set()

Q = "max-size-bytes=0 max-size-time=0"     # byte/time caps off; count is king
RAWQ = f"max-size-bytes={RAW_BYTES} max-size-time=0 max-size-buffers={RAW_QUEUE}"
CONV_PROP = f" output-buffers={NVCONV_OUT}" if NVCONV_OUT else ""
ENC_PROP = (f" iframeinterval={FPS * IDR_SEC} idrinterval={FPS * IDR_SEC} "
            f"insert-sps-pps=1") if IDR_SEC else ""
PARSE_PROP = " config-interval=1" if IDR_SEC else ""

parts = []
for c in CAMS:
    d = c["dev"]
    out = os.path.join(SDIR, f"cam{d}_{c['addr']}.mkv")
    parts.append(
        f"v4l2src name=src{d} device=/dev/video{d} io-mode=2 do-timestamp=false ! "
        f"video/x-raw,format=UYVY,width={SENSOR_W},height={SENSOR_H},framerate={FPS}/1 ! "
        f"queue name=rawq{d} {RAWQ} leaky=no ! "
        f"nvvidconv name=conv{d}{CONV_PROP} ! "
        f"video/x-raw(memory:NVMM),format=NV12 ! "
        f"tee name=tee{d} ! "
        f"queue name=encq{d} {Q} max-size-buffers={ENC_QUEUE} leaky=no ! "
        f"nvv4l2h265enc name=enc{d} bitrate={BITRATE} maxperf-enable=1{ENC_PROP} ! "
        f"h265parse name=parse{d}{PARSE_PROP} ! "
        f"queue name=diskq{d} {Q} max-size-buffers={DISK_QUEUE} leaky=no ! "
        f"matroskamux ! filesink name=fsink{d} location={out} "
        # preview: gated to PREVIEW_FPS by a pad probe (see pv_gate) so VIC
        # scales 10x/s instead of 30x/s. videorate cannot be used here — it
        # rejects memory:NVMM caps and breaks negotiation.
        f"tee{d}. ! queue name=pvq{d} {Q} max-size-buffers=1 leaky=downstream ! "
        f"nvvidconv ! video/x-raw,format=BGRx,width={PW},height={PH} ! "
        f"appsink name=sink{d} drop=true max-buffers=1 sync=false enable-last-sample=false")

pipeline = Gst.parse_launch(" ".join(parts))
sinks = {c["dev"]: pipeline.get_by_name(f"sink{c['dev']}") for c in CAMS}
stamps = {c["dev"]: [] for c in CAMS}
encoded = {c["dev"]: 0 for c in CAMS}
gapstate = {c["dev"]: {"last": None, "drops": 0} for c in CAMS}
drop_events = []                      # (elapsed_s, dev, missed) for the log
file_eos = {c["dev"]: threading.Event() for c in CAMS}
t_start = time.monotonic()


def rec_probe(pad, info, d):
    """Capture-side: one call per frame delivered by the driver."""
    buf = info.get_buffer()
    if buf is None:
        return Gst.PadProbeReturn.OK
    stamps[d].append(buf.pts)
    st = gapstate[d]
    if buf.pts != Gst.CLOCK_TIME_NONE:
        if st["last"] is not None and buf.pts - st["last"] > 1.5 * PERIOD_NS:
            missed = round((buf.pts - st["last"]) / PERIOD_NS) - 1
            st["drops"] += missed
            drop_events.append([round(time.monotonic() - t_start, 2), d, missed])
        st["last"] = buf.pts
    return Gst.PadProbeReturn.OK


def enc_probe(pad, info, d):
    """Write-side: frames that actually reach the muxer/file."""
    if info.get_buffer() is not None:
        encoded[d] += 1
    return Gst.PadProbeReturn.OK


pv_last = {c["dev"]: 0.0 for c in CAMS}
PV_DT = 1.0 / PREVIEW_FPS


def pv_gate(pad, info, d):
    """Drop preview frames above PREVIEW_FPS before they reach the scaler.
    Returning DROP unrefs the buffer immediately — nothing is held."""
    now = time.monotonic()
    if now - pv_last[d] < PV_DT:
        return Gst.PadProbeReturn.DROP
    pv_last[d] = now
    return Gst.PadProbeReturn.OK


def eos_probe(pad, info, ev):
    e = info.get_event()
    if e is not None and e.type == Gst.EventType.EOS:
        ev.set()
    return Gst.PadProbeReturn.OK


for c in CAMS:
    d = c["dev"]
    pipeline.get_by_name(f"rawq{d}").get_static_pad("sink").add_probe(
        Gst.PadProbeType.BUFFER, rec_probe, d)
    pipeline.get_by_name(f"parse{d}").get_static_pad("src").add_probe(
        Gst.PadProbeType.BUFFER, enc_probe, d)
    pipeline.get_by_name(f"fsink{d}").get_static_pad("sink").add_probe(
        Gst.PadProbeType.EVENT_DOWNSTREAM, eos_probe, file_eos[d])
    if PVGATE:
        pipeline.get_by_name(f"pvq{d}").get_static_pad("sink").add_probe(
            Gst.PadProbeType.BUFFER, pv_gate, d)

pipeline.set_state(Gst.State.PLAYING)
if pipeline.get_state(30 * Gst.SECOND)[0] == Gst.StateChangeReturn.FAILURE:
    reason = ""
    bus = pipeline.get_bus()
    while True:
        m = bus.pop_filtered(Gst.MessageType.ERROR)
        if m is None:
            break
        reason = m.parse_error()[0].message
    pipeline.set_state(Gst.State.NULL)
    print(f"FAILED {reason}", flush=True)
    sys.stdout.flush()
    os._exit(3)      # hard: a half-started pipeline can hang normal interpreter exit

# Anchors are taken the moment the pipeline is PLAYING, i.e. BEFORE the
# health gate below, so the frames captured during the gate are still covered
# by session duration and the monotonic<->UTC mapping stays exact.
_mono0 = time.clock_gettime_ns(time.CLOCK_MONOTONIC)
_real0 = time.clock_gettime_ns(time.CLOCK_REALTIME)

# ---- start-health gate -------------------------------------------------
# Starting 6 GMSL channels at once is not reliably atomic: some starts come up
# with one or more channels delivering nothing (observed: all 6 stuck at 7
# frames). Recording a session with a silently dead camera is the worst
# outcome for a dataset, so verify real frame flow BEFORE declaring READY and
# let the parent retry a clean start instead.
HEALTH_S = float(os.environ.get("HEALTH_S", "4"))
MIN_FPS = float(os.environ.get("HEALTH_MIN_FPS", "20"))
_h0 = {d: len(stamps[d]) for d in stamps}
time.sleep(HEALTH_S)
sick = {}
for c in CAMS:
    d = c["dev"]
    fps = (len(stamps[d]) - _h0[d]) / HEALTH_S
    if fps < MIN_FPS:
        sick[c["addr"]] = round(fps, 1)
if sick:
    pipeline.set_state(Gst.State.NULL)
    for c in CAMS:                        # don't leave a stub session behind
        try:
            os.unlink(os.path.join(SDIR, f"cam{c['dev']}_{c['addr']}.mkv"))
        except OSError:
            pass
    print(f"FAILED start-health: not streaming {json.dumps(sick)}", flush=True)
    sys.stdout.flush()
    os._exit(5)

anchors = {
    "base_time_ns": pipeline.get_base_time(),
    "monotonic_at_start_ns": _mono0,
    "realtime_at_start_ns": _real0,
    "record_start_monotonic_ns": _mono0,
    "record_start_utc_ns": _real0,
    "health_gate_s": HEALTH_S,
}
t_start = time.monotonic() - HEALTH_S      # drop_events stay relative to start
signal.signal(signal.SIGINT, _on_signal)     # graceful stop only from here on
signal.signal(signal.SIGTERM, _on_signal)
print("READY " + json.dumps(anchors), flush=True)

sock = None
try:
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    sock.settimeout(5)
    # "@name" = Linux abstract-namespace socket
    sock.connect("\0" + SOCK_PATH[1:] if SOCK_PATH.startswith("@") else SOCK_PATH)
    sock.settimeout(2)
except OSError:
    sock = None

HDR = struct.Struct("<IHHI")


def preview_loop():
    """Drain the appsinks (frees NVMM buffers) and ship RGB to the GUI."""
    global sock
    while not stop.is_set():
        for c in CAMS:
            d = c["dev"]
            sample = sinks[d].emit("try-pull-sample", 0)
            if sample is None or sock is None:
                continue
            buf = sample.get_buffer()
            ok, mi = buf.map(Gst.MapFlags.READ)
            if not ok:
                continue
            try:
                a = np.frombuffer(mi.data, np.uint8)
                if a.size < PW * PH * 4:
                    continue
                rgb = a[:PW * PH * 4].reshape(PH, PW, 4)[:, :, 2::-1].copy()
            finally:
                buf.unmap(mi)
            try:
                sock.sendall(HDR.pack(d, PH, PW, rgb.nbytes) + rgb.tobytes())
            except OSError:
                try:
                    sock.close()
                except OSError:
                    pass
                sock = None      # GUI went away; keep recording
        time.sleep(0.03)


threading.Thread(target=preview_loop, daemon=True).start()

encq = {c["dev"]: pipeline.get_by_name(f"encq{c['dev']}") for c in CAMS}
diskq = {c["dev"]: pipeline.get_by_name(f"diskq{c['dev']}") for c in CAMS}
qpeak = {"enc": 0, "disk": 0}
last_status = 0.0
prev_counts = {d: 0 for d in stamps}
stall_since = {d: None for d in stamps}

while not stop.is_set():
    time.sleep(0.15)
    now = time.monotonic()
    if now - last_status < 1.0:
        continue
    last_status = now

    stalled = []
    for d in stamps:
        n = len(stamps[d])
        if n == prev_counts[d]:
            if stall_since[d] is None:
                stall_since[d] = now
            elif now - stall_since[d] >= 2.0:
                stalled.append(d)
        else:
            stall_since[d] = None
        prev_counts[d] = n

    # queue pressure: sustained high levels are the early warning before a drop
    e_lvl = max(q.get_property("current-level-buffers") for q in encq.values())
    d_lvl = max(q.get_property("current-level-buffers") for q in diskq.values())
    qpeak["enc"] = max(qpeak["enc"], e_lvl)
    qpeak["disk"] = max(qpeak["disk"], d_lvl)

    try:
        st = os.statvfs(SDIR)
        free_gb = st.f_bavail * st.f_frsize / 1e9
    except OSError:
        free_gb = -1.0
    if 0 <= free_gb < MIN_FREE_GB:
        stop_reason[0] = f"disk below {MIN_FREE_GB} GB"
        stop.set()

    print("STATUS " + json.dumps({
        "counts": {str(d): len(stamps[d]) for d in stamps},
        "drops": {str(d): gapstate[d]["drops"] for d in gapstate},
        "encoded": {str(d): encoded[d] for d in encoded},
        "stalled": stalled,
        "encq": e_lvl, "encq_max": ENC_QUEUE, "diskq": d_lvl,
        "free_gb": round(free_gb, 1),
    }), flush=True)

# ---- finalize: blank preview taps so EOS aggregates, then EOS everything ----
dur_ns = time.clock_gettime_ns(time.CLOCK_MONOTONIC) - anchors["record_start_monotonic_ns"]
for c in CAMS:
    q = pipeline.get_by_name(f"pvq{c['dev']}")
    if q is not None:
        q.get_static_pad("sink").add_probe(
            Gst.PadProbeType.BUFFER, lambda p, i: Gst.PadProbeReturn.DROP)
pipeline.send_event(Gst.Event.new_eos())
bus = pipeline.get_bus()
eos_ok = False
t0 = time.monotonic()
while time.monotonic() - t0 < 40:
    for s in sinks.values():
        s.emit("try-pull-sample", 0)
    msg = bus.timed_pop_filtered(100 * Gst.MSECOND,
                                 Gst.MessageType.EOS | Gst.MessageType.ERROR)
    if msg is not None and msg.type == Gst.MessageType.EOS:
        eos_ok = True
        break
files_ok = all(ev.is_set() for ev in file_eos.values())
pipeline.set_state(Gst.State.NULL)

counts = write_session_files(
    SDIR, CAMS, stamps, BITRATE, anchors, dur_ns, eos_ok and files_ok,
    extra={
        "encoded_frames": {c["addr"]: encoded[c["dev"]] for c in CAMS},
        "captured_vs_encoded_match": all(
            encoded[c["dev"]] == len(stamps[c["dev"]]) for c in CAMS),
        "drop_events": drop_events,
        "queue_peak": qpeak,
        "queue_capacity": {"enc": ENC_QUEUE, "raw": RAW_QUEUE, "disk": DISK_QUEUE},
        "stop_reason": stop_reason[0],
    })
print("DONE " + json.dumps(counts), flush=True)
sys.stdout.flush()
os._exit(0)      # metadata is written; don't risk hanging on GStreamer threads
