"""
Camera rig manager for the STURDeCAM31 data-collection app.

Architecture (deliberate — each earlier design failed on this platform):
  * Dynamically attaching 6 NVENC branches to a live pipeline deadlocks
    nondeterministically (VIC/NVENC contention wedges v4l2src).
  * Swapping preview/record pipelines inside ONE process leaks kernel-side
    V4L2 buffer references after the NVMM/encoder teardown: the devices stay
    "busy" for minutes even after a clean bus EOS — but are freed INSTANTLY
    on process exit.

So: the GUI process only ever runs a lightweight preview pipeline
(v4l2src -> videorate -> appsink, no NV hardware elements — its teardown is
clean). Recording runs in a SEPARATE recorder.py process using exactly the
pipeline proven in 15-minute soaks; it streams preview frames back over a
Unix socket, prints STATUS lines on stdout, finalizes on SIGINT, and its exit
releases the devices immediately. Bonus: a GUI crash cannot corrupt a
recording, and a recorder crash cannot take down the GUI.

Session output (same format as ~/econ-setup/timesync, pair_frames.py-ready):
  cam<dev>_<addr>.mkv, cam<dev>_<addr>.ts.csv, session.json (+ app metrics.csv)
"""
import os, gc, sys, glob, json, time, socket, struct, signal, threading, subprocess

import numpy as np
import gi
gi.require_version('Gst', '1.0')
from gi.repository import Gst

Gst.init(None)

APPDIR = os.path.dirname(os.path.abspath(__file__))
SENSOR_W, SENSOR_H, FPS = 1920, 1536, 30
PREVIEW_FPS = 10
PERIOD_NS = int(1e9 / FPS)
# Minimum quiet time between a stream-off and the next stream-on. Rapid
# start/stop cycling is what makes channels come up dead.
SETTLE_S = float(os.environ.get("SETTLE_S", "8"))


def discover():
    """Find isx031 cameras by card type (node numbers are NOT stable) and
    their lens identity from this boot's kernel log."""
    lens = {}
    try:
        out = subprocess.run(["journalctl", "-k", "-b", "0", "--no-pager",
                              "-g", "Lens identifier"],
                             capture_output=True, text=True).stdout
        for ln in out.splitlines():
            if "isx031" in ln:
                try:
                    lens[ln.split("isx031 ")[1].split(":")[0]] = ln.rstrip().split()[-1]
                except (IndexError, ValueError):
                    pass
    except OSError:
        pass
    # The kernel ring buffer rotates, so a camera's "Lens identifier" line can
    # be gone by the time we look (seen for 9-0043) and its lens would be
    # recorded as "?" in every session. Remember what we have seen.
    cache_path = os.path.join(APPDIR, "lens_cache.json")
    try:
        cache = json.load(open(cache_path))
    except (OSError, ValueError):
        cache = {}
    cams, learned = [], False
    for p in sorted(glob.glob("/dev/video*"), key=lambda p: int(p[10:])):
        info = subprocess.run(["v4l2-ctl", "-d", p, "--info"],
                              capture_output=True, text=True).stdout
        for ln in info.splitlines():
            if "Card type" in ln and "isx031" in ln:
                addr = ln.split("isx031 ", 1)[1].strip()
                lid = lens.get(addr)
                if lid:
                    if cache.get(addr) != lid:
                        cache[addr] = lid
                        learned = True
                else:
                    lid = cache.get(addr, "?")
                cams.append({
                    "dev": int(p[10:]), "addr": addr, "lens": lid,
                    "kind": {"FQ": "wide", "FS": "narrow"}.get(lid, "?"),
                    "lens_source": "kernel" if addr in lens else
                                   ("cache" if lid != "?" else "unknown"),
                })
    if learned:
        try:
            json.dump(cache, open(cache_path, "w"), indent=2)
        except OSError:
            pass
    return cams


def host_info():
    h = {}
    try:
        h["model"] = open("/proc/device-tree/model").read().strip("\x00")
    except OSError:
        h["model"] = "unknown"
    try:
        h["l4t"] = open("/etc/nv_tegra_release").readline().strip()
    except OSError:
        h["l4t"] = "unknown"
    h["kernel"] = os.uname().release
    return h


# UYVY preview path, split in two so the cheap copy can run inside a pad probe
# (fast, releases the V4L2 buffer immediately) and the color math elsewhere.
def uyvy_downsample(data, w=SENSOR_W, h=SENSOR_H):
    """4x4 macropixel downsample: returns an OWNED (h/4, w/4, 4) uint8 copy."""
    m = np.frombuffer(data, np.uint8)
    if m.size < w * h * 2:
        return None
    return m[:w * h * 2].reshape(h, w // 2, 4)[::4, ::2].copy()


def macropix_to_rgb(m):
    """BT.601 UYVY macropixels (U Y0 V Y1) -> RGB (h, w, 3).
    int32 math: 298*Y overflows int16 and wraps -> psychedelic colors."""
    y = m[:, :, 1].astype(np.int32) - 16
    u = m[:, :, 0].astype(np.int32) - 128
    v = m[:, :, 2].astype(np.int32) - 128
    rgb = np.empty((*y.shape, 3), np.uint8)
    rgb[:, :, 0] = np.clip((298 * y + 409 * v) >> 8, 0, 255)
    rgb[:, :, 1] = np.clip((298 * y - 100 * u - 208 * v) >> 8, 0, 255)
    rgb[:, :, 2] = np.clip((298 * y + 516 * u) >> 8, 0, 255)
    return rgb  # (384, 480, 3) contiguous


def uyvy_preview_rgb(data, w=SENSOR_W, h=SENSOR_H):
    m = uyvy_downsample(data, w, h)
    return None if m is None else macropix_to_rgb(m)


def write_session_files(session_dir, cams, stamps, bitrate, anchors,
                        dur_ns, eos_ok, extra=None):
    """Write cam*.ts.csv + session.json. `stamps` = {dev: [pts,...]}.
    Shared by recorder.py (normal path). Returns {addr: frame_count}."""
    counts, drops = {}, {}
    NONE = Gst.CLOCK_TIME_NONE
    for c in cams:
        d = c["dev"]
        st = stamps.get(d, [])
        with open(os.path.join(session_dir, f"cam{d}_{c['addr']}.ts.csv"), "w") as f:
            f.write("frame_index,pts_ns,abs_monotonic_ns,utc_ns\n")
            for i, pts in enumerate(st):
                if pts is None or pts == NONE:
                    f.write(f"{i},-1,-1,-1\n")
                    continue
                absn = anchors["base_time_ns"] + pts
                utc = anchors["realtime_at_start_ns"] + (absn - anchors["monotonic_at_start_ns"])
                f.write(f"{i},{pts},{absn},{utc}\n")
        counts[c["addr"]] = len(st)
        t = [p for p in st if p not in (None, NONE)]
        drops[c["addr"]] = sum(round((b - a) / PERIOD_NS) - 1
                               for a, b in zip(t, t[1:])
                               if (b - a) > 1.5 * PERIOD_NS)
    meta = {
        "format": "sturdecam31-datacollect-v1",
        "host": host_info(),
        "cameras": {str(c["dev"]): c["addr"] for c in cams},
        "camera_details": cams,
        "bitrate": bitrate,
        "resolution": f"{SENSOR_W}x{SENSOR_H}@{FPS}",
        **anchors,
        "duration_s": round(dur_ns / 1e9, 3),
        "frames": counts,
        "dropped_frames": drops,
        "clean_eos": eos_ok,
        "timestamp_note": "abs_monotonic_ns is kernel V4L2 capture time on CLOCK_MONOTONIC; "
                          "cameras free-run (no HW SOF sync) — align with pair_frames.py",
    }
    meta.update(extra or {})
    with open(os.path.join(session_dir, "session.json"), "w") as f:
        json.dump(meta, f, indent=2)
    return counts


class Rig:
    def __init__(self, cams, bitrate=12_000_000):
        self.cams = cams
        self.bitrate = bitrate
        self.mode = "off"                # off | preview | recording
        self.transitioning = False
        self.session_dir = None
        self.pipeline = None
        self.sinks = {}
        self.live = {}
        self.last_eos_ok = None
        self.stalled = []
        self.health = {}
        self._child = None
        self._sock_latest = {}
        self._last_stop_t = 0.0
        self._build_preview_and_start()

    # ---------- preview pipeline (GUI process; no NV hw elements) ----------
    def _reset_live(self):
        self.live = {c["dev"]: {"count": 0, "last_pts": None, "drops": 0}
                     for c in self.cams}

    def _build_preview_and_start(self, attempts=3):
        parts = []
        for c in self.cams:
            d = c["dev"]
            parts.append(
                f"v4l2src name=src{d} device=/dev/video{d} io-mode=2 do-timestamp=false ! "
                f"video/x-raw,format=UYVY,width={SENSOR_W},height={SENSOR_H},framerate={FPS}/1 ! "
                f"videorate drop-only=true max-rate={PREVIEW_FPS} ! "
                f"appsink name=sink{d} drop=true max-buffers=1 sync=false "
                f"enable-last-sample=false")
        desc = " ".join(parts)
        last = ""
        for i in range(attempts):
            self._wait_devices_released()
            self.pipeline = Gst.parse_launch(desc)
            self.sinks = {c["dev"]: self.pipeline.get_by_name(f"sink{c['dev']}")
                          for c in self.cams}
            self._reset_live()
            for c in self.cams:
                src = self.pipeline.get_by_name(f"src{c['dev']}")
                src.get_static_pad("src").add_probe(Gst.PadProbeType.BUFFER,
                                                    self._live_probe, c["dev"])
            self.pipeline.set_state(Gst.State.PLAYING)
            if self.pipeline.get_state(20 * Gst.SECOND)[0] != Gst.StateChangeReturn.FAILURE:
                self.mode = "preview"
                return
            bus = self.pipeline.get_bus()
            while True:
                msg = bus.pop_filtered(Gst.MessageType.ERROR)
                if msg is None:
                    break
                e, dbg = msg.parse_error()
                last = f"{msg.src.get_name()}: {e.message}"
            self._stop_pipeline()
            time.sleep(3.0)
        self.mode = "off"
        raise RuntimeError(f"preview failed to start after {attempts} tries: {last}")

    def _stop_pipeline(self):
        if self.pipeline is not None:
            self.pipeline.set_state(Gst.State.NULL)
            self.pipeline = None
            self.sinks = {}
        gc.collect()   # PyGObject frees Gst objects (and their v4l2 fds) lazily

    def _wait_devices_released(self, timeout=15):
        """Wait until our own /dev/video fds are closed and a harmless S_FMT
        succeeds on every camera."""
        devs = [f"/dev/video{c['dev']}" for c in self.cams]
        t0 = time.monotonic()
        while time.monotonic() - t0 < timeout:
            gc.collect()
            held = False
            for fd in os.listdir("/proc/self/fd"):
                try:
                    if os.readlink(f"/proc/self/fd/{fd}") in devs:
                        held = True
                        break
                except OSError:
                    continue
            if not held and all(subprocess.run(
                    ["v4l2-ctl", "-d", d, "--set-fmt-video",
                     f"width={SENSOR_W},height={SENSOR_H},pixelformat=UYVY"],
                    capture_output=True).returncode == 0 for d in devs):
                return True
            time.sleep(0.4)
        return False

    def _live_probe(self, pad, info, dev):
        buf = info.get_buffer()
        if buf is not None and buf.pts != Gst.CLOCK_TIME_NONE:
            st = self.live[dev]
            if st["last_pts"] is not None:
                gap = buf.pts - st["last_pts"]
                if gap > 1.5 * PERIOD_NS:
                    st["drops"] += round(gap / PERIOD_NS) - 1
            st["last_pts"] = buf.pts
            st["count"] += 1
        return Gst.PadProbeReturn.OK

    def shutdown(self):
        if self.mode == "recording":
            self.stop_recording()
        self._stop_pipeline()
        self.mode = "off"

    def poll_bus(self):
        errs = []
        if self.pipeline is None or self.transitioning:
            return errs
        bus = self.pipeline.get_bus()
        while True:
            msg = bus.pop_filtered(Gst.MessageType.ERROR)
            if msg is None:
                break
            e, _ = msg.parse_error()
            errs.append(f"{msg.src.get_name()}: {e.message}")
        return errs

    def pull_preview(self, dev):
        """Latest preview frame as an RGB numpy array (h, w, 3), or None."""
        if self.transitioning:
            return None
        if self.mode == "recording":
            return self._sock_latest.pop(dev, None)
        sink = self.sinks.get(dev)
        if sink is None:
            return None
        sample = sink.emit("try-pull-sample", 0)
        if sample is None:
            return None
        buf = sample.get_buffer()
        ok, mi = buf.map(Gst.MapFlags.READ)
        if not ok:
            return None
        try:
            return uyvy_preview_rgb(mi.data)
        finally:
            buf.unmap(mi)

    # ---------- recording via recorder.py subprocess ----------
    def start_recording(self, session_dir, attempts=3):
        """Blocking (call from a worker thread). Retries a failed start: the
        6-channel bring-up is not reliably atomic and a bad start leaves
        cameras dead, which recorder.py now detects and refuses. Raises with
        the preview restored if every attempt fails."""
        last = ""
        for i in range(attempts):
            # cameras need a moment to settle between stream-off and stream-on;
            # back-to-back cycling is what makes bad starts likely
            gap = SETTLE_S - (time.monotonic() - self._last_stop_t)
            if gap > 0:
                time.sleep(gap)
            try:
                self._start_recording_once(session_dir)
                return
            except RuntimeError as e:
                last = str(e)
                self._last_stop_t = time.monotonic()
                if i < attempts - 1:
                    print(f"[rig] start attempt {i+1} failed ({last}); retrying")
        raise RuntimeError(f"recording failed to start after {attempts} attempts: {last}")

    def _start_recording_once(self, session_dir):
        if self.mode != "preview":
            return
        self.transitioning = True
        srv = None
        try:
            os.makedirs(session_dir, exist_ok=True)
            # Abstract-namespace socket: no filesystem path (AF_UNIX paths are
            # limited to ~108 chars and session dirs can exceed that).
            sock_name = f"@sturdecam-dc-{os.getpid()}"
            srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            srv.bind("\0" + sock_name[1:])
            srv.listen(1)
            srv.settimeout(20)

            self._stop_pipeline()
            self.mode = "off"
            self._wait_devices_released()

            self._child = subprocess.Popen(
                [sys.executable, os.path.join(APPDIR, "recorder.py"),
                 session_dir, str(self.bitrate), sock_name,
                 json.dumps(self.cams)],
                stdout=subprocess.PIPE, text=True, bufsize=1,
                stderr=open(os.path.join(session_dir, "recorder.stderr.log"), "w"))

            line, ready = "", False
            t0 = time.monotonic()
            while time.monotonic() - t0 < 60:
                line = self._child.stdout.readline()
                if not line:
                    break
                if line.startswith("READY "):
                    ready = True
                    break
                if line.startswith("FAILED"):
                    break
            if not ready:
                self._reap_child(graceful=True)
                self._build_preview_and_start()
                raise RuntimeError(f"recorder failed to start: {line.strip() or 'no output'}")

            anchors = json.loads(line[6:])
            self.rec_start_mono = anchors["record_start_monotonic_ns"]
            self.base_time = anchors["base_time_ns"]
            self.mono0 = anchors["monotonic_at_start_ns"]
            self.real0 = anchors["realtime_at_start_ns"]
            self.session_dir = session_dir
            self._reset_live()
            self._sock_latest = {}
            threading.Thread(target=self._sock_reader, args=(srv,), daemon=True).start()
            srv = None                       # reader thread owns it now
            threading.Thread(target=self._status_reader, daemon=True).start()
            self.mode = "recording"
        finally:
            if srv is not None:
                srv.close()
            self.transitioning = False

    def _sock_reader(self, srv):
        try:
            conn, _ = srv.accept()
        except (socket.timeout, OSError):
            srv.close()
            return
        srv.close()
        hdr = struct.Struct("<IHHI")
        try:
            with conn:
                while True:
                    h = self._recv_exact(conn, hdr.size)
                    if h is None:
                        return
                    dev, ht, wd, n = hdr.unpack(h)
                    body = self._recv_exact(conn, n)
                    if body is None or n != ht * wd * 3:
                        return
                    self._sock_latest[dev] = np.frombuffer(body, np.uint8).reshape(ht, wd, 3)
        except OSError:
            pass

    @staticmethod
    def _recv_exact(conn, n):
        buf = b""
        while len(buf) < n:
            chunk = conn.recv(n - len(buf))
            if not chunk:
                return None
            buf += chunk
        return buf

    def _status_reader(self):
        child = self._child
        try:
            for line in child.stdout:
                if line.startswith("STATUS "):
                    st = json.loads(line[7:])
                    for dev_s, v in st.get("counts", {}).items():
                        d = int(dev_s)
                        if d in self.live:
                            self.live[d]["count"] = v
                    for dev_s, v in st.get("drops", {}).items():
                        d = int(dev_s)
                        if d in self.live:
                            self.live[d]["drops"] = v
                    self.stalled = st.get("stalled", [])
                    self.health = {
                        "encq": st.get("encq", 0),
                        "encq_max": st.get("encq_max", 1),
                        "diskq": st.get("diskq", 0),
                        "free_gb": st.get("free_gb", -1),
                        "encoded": st.get("encoded", {}),
                    }
        except (OSError, ValueError):
            pass

    def _reap_child(self, graceful=True, timeout=45):
        if self._child is None:
            return None
        try:
            if self._child.poll() is None and graceful:
                self._child.send_signal(signal.SIGINT)
            try:
                self._child.wait(timeout)
            except subprocess.TimeoutExpired:
                # SIGTERM triggers the same finalize path in recorder.py
                self._child.terminate()
                try:
                    self._child.wait(15)
                except subprocess.TimeoutExpired:
                    self._child.kill()      # last resort; cameras may need reboot
                    self._child.wait(5)
        except OSError:
            pass
        rc = self._child.returncode
        self._child = None
        return rc

    def recorder_alive(self):
        return self._child is not None and self._child.poll() is None

    def stop_recording(self):
        """Blocking (worker thread): SIGINT the recorder, wait for it to
        finalize + exit, then restart preview. Returns {addr: frames}."""
        if self.mode != "recording":
            return {}
        self.transitioning = True
        try:
            sdir = self.session_dir
            rc = self._reap_child(graceful=True)
            counts, self.last_eos_ok = {}, None
            try:
                meta = json.load(open(os.path.join(sdir, "session.json")))
                counts = meta.get("frames", {})
                self.last_eos_ok = meta.get("clean_eos")
            except (OSError, ValueError):
                pass
            self.session_dir = None
            self._sock_latest = {}
            self.mode = "off"
            self._last_stop_t = time.monotonic()      # enforces SETTLE_S
            self._build_preview_and_start()
            return counts
        finally:
            self.transitioning = False
