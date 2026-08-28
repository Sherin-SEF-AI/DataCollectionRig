#!/usr/bin/env python3
"""
ChArUco calibration GUI for the 6-camera STURDeCAM31 rig.

    python3 ~/econ-setup/calib/calib_app.py

Walk the board around the vehicle; every camera fills its own set of views
independently and tells you what it still needs. Then calibrate, inspect the
reprojection errors, and export intrinsics.

    --selftest          headless: synthetic frames through the whole app
    --from-dir DIR      recalibrate offline from saved images
    --print-board OUT   printable PNG of the configured board
    --cams 0,2          restrict to some /dev/video nodes
    --no-images         don't keep the full-res PNGs (detections only)

Camera handling follows the rules the recorder learned the hard way: nodes are
discovered by card type (numbers are not stable), the pipeline is the soft
preview chain with no NV elements, and per-camera detection backs off to a
trickle when that camera cannot see the board — CPU load in this process is
what makes the VI drop frames.
"""
import os
import sys
import gc
import json
import time
import glob
import math
import argparse
import subprocess
import threading
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

APPDIR = os.path.dirname(os.path.abspath(__file__))
DATACOLLECT = os.path.join(os.path.dirname(APPDIR), "datacollect")
sys.path.insert(0, APPDIR)
if os.path.isdir(DATACOLLECT):
    sys.path.insert(0, DATACOLLECT)

import charuco as ch                                            # noqa: E402

SENSOR_W, SENSOR_H = 1920, 1536
SCAN_FPS = 4.0             # detection rate for a camera that can see the board
IDLE_FPS = 1.2             # ...and for one that cannot (keeps CPU off the VI)
PREVIEW_FPS = 6
DEFAULT_ROOT = os.path.expanduser("~/econ-setup/data/calib")
LENS_HFOV = {"wide": 128.7, "narrow": 54.04}
LENS_MODEL = {"wide": "fisheye", "narrow": "pinhole"}


# --------------------------------------------------------------------------
# camera plumbing
# --------------------------------------------------------------------------
def discover_cameras(only=None):
    """isx031 nodes by card type + lens from this boot's kernel log; falls back
    to datacollect's discover() (which also has the lens cache)."""
    cams = []
    try:
        import rig
        cams = rig.discover()
    except Exception:
        for p in sorted(glob.glob("/dev/video*"), key=lambda p: int(p[10:])):
            try:
                info = subprocess.run(["v4l2-ctl", "-d", p, "--info"],
                                      capture_output=True, text=True).stdout
            except OSError:
                continue
            for ln in info.splitlines():
                if "Card type" in ln and "isx031" in ln:
                    cams.append({"dev": int(p[10:]),
                                 "addr": ln.split("isx031 ", 1)[1].strip(),
                                 "lens": "?", "kind": "?"})
    if only:
        cams = [c for c in cams if c["dev"] in only]
    return cams


class Grabber:
    """Soft preview pipeline (no NV elements) with a full-resolution appsink
    per camera. Full res matters: calibration corners must come from the real
    sensor grid, not a downscale."""

    def __init__(self, cams, fps=PREVIEW_FPS):
        import gi
        gi.require_version("Gst", "1.0")
        from gi.repository import Gst
        self.Gst = Gst
        Gst.init(None)
        self.cams = cams
        self.fps = fps
        self.pipeline = None
        self.sinks = {}
        self._start()

    def _wait_released(self, timeout=12):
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
            if not held:
                return True
            time.sleep(0.3)
        return False

    def _start(self, attempts=3):
        Gst = self.Gst
        parts = []
        for c in self.cams:
            d = c["dev"]
            parts.append(
                f"v4l2src name=src{d} device=/dev/video{d} io-mode=2 do-timestamp=false ! "
                f"video/x-raw,format=UYVY,width={SENSOR_W},height={SENSOR_H},framerate=30/1 ! "
                f"videorate drop-only=true max-rate={int(self.fps)} ! "
                f"appsink name=sink{d} drop=true max-buffers=1 sync=false "
                f"enable-last-sample=false")
        desc = " ".join(parts)
        last = ""
        for i in range(attempts):
            self._wait_released()
            self.pipeline = Gst.parse_launch(desc)
            self.sinks = {c["dev"]: self.pipeline.get_by_name(f"sink{c['dev']}")
                          for c in self.cams}
            self.pipeline.set_state(Gst.State.PLAYING)
            if self.pipeline.get_state(20 * Gst.SECOND)[0] != Gst.StateChangeReturn.FAILURE:
                return
            bus = self.pipeline.get_bus()
            while True:
                msg = bus.pop_filtered(Gst.MessageType.ERROR)
                if msg is None:
                    break
                e, _ = msg.parse_error()
                last = f"{msg.src.get_name()}: {e.message}"
            self.stop()
            time.sleep(3.0)
        raise RuntimeError(f"preview failed to start: {last or 'unknown error'}")

    def pull_gray(self, dev):
        """Latest full-res luma plane as an owned uint8 (H, W) array, or None.

        UYVY packs [U Y0 V Y1], so byte 1 of every 2-byte pair is the luma of
        that pixel — a stride-2 slice, no colour conversion needed.
        """
        sink = self.sinks.get(dev)
        if sink is None:
            return None
        sample = sink.emit("try-pull-sample", 0)
        if sample is None:
            return None
        buf = sample.get_buffer()
        ok, mi = buf.map(self.Gst.MapFlags.READ)
        if not ok:
            return None
        try:
            n = SENSOR_W * SENSOR_H * 2
            if mi.size < n:
                return None
            a = np.frombuffer(mi.data, np.uint8, count=n)
            return a.reshape(SENSOR_H, SENSOR_W, 2)[:, :, 1].copy()
        finally:
            buf.unmap(mi)

    def stop(self):
        if self.pipeline is not None:
            self.pipeline.set_state(self.Gst.State.NULL)
            self.pipeline = None
            self.sinks = {}
        gc.collect()


class FakeGrabber:
    """Renders synthetic board views so the whole app can run without cameras
    (--selftest). Uses the same renderer the calibration selftest validates."""

    def __init__(self, cams, spec):
        import selftest as st
        self.st = st
        self.cams = cams
        self.spec = spec
        px = 10.0
        self.tex = ch.draw_board(spec, px_per_mm=px, margin_mm=6.0)[int(6 * px):,
                                                                   int(6 * px):]
        self.px_per_m = px * 1000.0
        self.cam = st.scaled(st.WIDE)
        self.cam["size"] = (SENSOR_W, SENSOR_H)
        self.cam["f"] = 428.0 * SENSOR_W / 960.0
        self.poses = st.poses(200, spec, self.cam["dist"], self.cam["theta_max"] * 0.5, 32.0)
        self.hold = 3          # frames per pose: an operator holds the board still,
        self.i = {c["dev"]: k * 7 * self.hold for k, c in enumerate(cams)}
        self._cache = {}       # and the auto-capture gate needs a still frame

    def pull_gray(self, dev):
        k = self.i[dev] = (self.i[dev] + 1) % (len(self.poses) * self.hold)
        j = k // self.hold
        if j not in self._cache:
            if len(self._cache) > 4:
                self._cache.clear()
            rv, tv = self.poses[j]
            self._cache[j] = self.st.render(self.spec, self.cam, rv, tv,
                                            self.tex, self.px_per_m)
        return self._cache[j]

    def stop(self):
        pass


# --------------------------------------------------------------------------
# per-camera calibration state
# --------------------------------------------------------------------------
class CamState:
    def __init__(self, cam, root, keep_images=True):
        self.cam = cam
        self.dev = cam["dev"]
        self.addr = cam["addr"]
        self.kind = cam.get("kind", "?")
        self.name = f"cam{self.dev} {self.addr}"
        self.model = LENS_MODEL.get(self.kind, "pinhole")
        self.hfov = LENS_HFOV.get(self.kind, 90.0)
        self.dir = os.path.join(root, self.addr)
        self.keep_images = keep_images
        self.views = []
        self.result = None
        self.size = (SENSOR_W, SENSOR_H)
        # live state, written by the detect worker, read by the UI
        self.gray = None
        self.disp = None
        self.last_det = None          # (corners, ids) at full-res scale
        self.n_markers = 0
        self.last_seen = 0.0
        self.last_scan = 0.0
        self.last_capture = 0.0
        self.busy = False
        self.flash = 0.0
        self.reject = ""
        self.fps = 0.0
        self._fps_t = time.monotonic()
        self._fps_n = 0
        self.undistort = False
        self._maps = None

    # -- persistence ------------------------------------------------------
    def guess_K(self):
        return ch.guess_camera_matrix(self.size, self.hfov, self.model)

    def load(self, det):
        npz = os.path.join(self.dir, "views.npz")
        if os.path.exists(npz):
            try:
                self.views = ch.load_views(npz)
                if self.views:
                    self.size = self.views[0].size
            except Exception:
                self.views = []
        ij = os.path.join(self.dir, "intrinsics.json")
        if os.path.exists(ij):
            try:
                self.result = ch.load_result(ij)
                self.model = self.result.model
            except Exception:
                pass

    def save_views(self):
        if self.views:
            ch.save_views(os.path.join(self.dir, "views.npz"), self.views)

    def save_result(self):
        if self.result is None:
            return None
        p, _ = ch.save_result(os.path.join(self.dir, "intrinsics.json"), self.result,
                              extra={"camera": self.cam, "model_reason":
                                     f"{self.kind} lens ({self.hfov} deg nominal)"})
        return p

    def add_view(self, view, gray=None):
        if gray is not None and self.keep_images:
            d = os.path.join(self.dir, "images")
            os.makedirs(d, exist_ok=True)
            path = os.path.join(d, f"view_{len(self.views):04d}_{int(time.time())}.png")
            cv2.imwrite(path, gray, [cv2.IMWRITE_PNG_COMPRESSION, 1])
            view.path = path
        self.views.append(view)
        self.flash = time.monotonic()

    def maps(self):
        if self.result is None:
            return None
        if self._maps is None:
            try:
                self._maps = ch.undistort_maps(self.result)
            except cv2.error:
                self._maps = False
        return self._maps or None


# --------------------------------------------------------------------------
# GUI
# --------------------------------------------------------------------------
def build_gui():
    from PyQt6 import QtCore, QtGui, QtWidgets
    try:
        import theme
        QSS, ACCENT, REC = theme.QSS, theme.ACCENT, theme.REC
    except Exception:
        QSS, ACCENT, REC = "", "#4772b3", "#d43f3f"

    OK, BAD, WARN = "#4a9e5c", "#c05050", "#c79a35"

    class Heatmap(QtWidgets.QWidget):
        """Where in the frame corners have landed, plus the live board."""

        def __init__(self):
            super().__init__()
            self.grid = np.zeros((ch.GRID_Y, ch.GRID_X), np.int32)
            self.live = None
            self.setMinimumHeight(86)

        def set(self, grid, live=None):
            self.grid, self.live = grid, live
            self.update()

        def paintEvent(self, _):
            p = QtGui.QPainter(self)
            w, h = self.width(), self.height()
            gy, gx = self.grid.shape
            cw, chh = w / gx, h / gy
            mx = max(1, int(self.grid.max()))
            for y in range(gy):
                for x in range(gx):
                    n = int(self.grid[y, x])
                    t = min(1.0, (n / mx) ** 0.5)
                    col = (QtGui.QColor("#242424") if n == 0 else
                           QtGui.QColor(int(30 + 40 * t), int(50 + 110 * t),
                                        int(60 + 100 * t)))
                    p.fillRect(QtCore.QRectF(x * cw, y * chh, cw - 1, chh - 1), col)
            if self.live is not None:
                p.setPen(QtGui.QPen(QtGui.QColor("#e8a33d"), 2))
                lx, ly, lw, lh = self.live
                p.drawRect(QtCore.QRectF(lx * w, ly * h, lw * w, lh * h))
            p.end()

    class Tile(QtWidgets.QFrame):
        clicked = QtCore.pyqtSignal(int)

        def __init__(self, st):
            super().__init__()
            self.setObjectName("tile")
            self.st = st
            self.img = None
            self.setMinimumSize(300, 250)
            self.setSizePolicy(QtWidgets.QSizePolicy.Policy.Expanding,
                               QtWidgets.QSizePolicy.Policy.Expanding)

        def mousePressEvent(self, e):
            self.clicked.emit(self.st.dev)

        def paintEvent(self, _):
            p = QtGui.QPainter(self)
            r = self.rect()
            p.fillRect(r, QtGui.QColor("#151515"))
            st = self.st
            hdr = 17
            body = QtCore.QRect(r.x(), r.y() + hdr, r.width(), r.height() - hdr)
            if st.disp is not None:
                im = st.disp
                qi = QtGui.QImage(im.data, im.shape[1], im.shape[0], im.shape[1],
                                  QtGui.QImage.Format.Format_Grayscale8)
                sc = min(body.width() / im.shape[1], body.height() / im.shape[0])
                tw, th = int(im.shape[1] * sc), int(im.shape[0] * sc)
                ox = body.x() + (body.width() - tw) // 2
                oy = body.y() + (body.height() - th) // 2
                p.drawImage(QtCore.QRect(ox, oy, tw, th), qi)
                det = st.last_det
                if det is not None and not st.undistort:
                    cc = det[0].reshape(-1, 2)
                    k = tw / st.size[0]
                    p.setPen(QtGui.QPen(QtGui.QColor("#41d67a"), 1))
                    for x, y in cc:
                        p.drawEllipse(QtCore.QPointF(ox + x * k, oy + y * k), 1.6, 1.6)
                    if len(cc) >= 4:
                        hull = cv2.convexHull(cc.astype(np.float32)).reshape(-1, 2)
                        poly = QtGui.QPolygonF([QtCore.QPointF(ox + x * k, oy + y * k)
                                                for x, y in hull])
                        p.setPen(QtGui.QPen(QtGui.QColor("#41d67a"), 1,
                                            QtCore.Qt.PenStyle.DashLine))
                        p.drawPolygon(poly)
            else:
                p.setPen(QtGui.QColor("#5a5a5a"))
                p.drawText(body, QtCore.Qt.AlignmentFlag.AlignCenter, "no signal")

            if st.flash and time.monotonic() - st.flash < 0.35:
                p.fillRect(body, QtGui.QColor(65, 214, 122, 40))

            p.fillRect(QtCore.QRect(r.x(), r.y(), r.width(), hdr),
                       QtGui.QColor("#2b2b2b"))
            n = len(st.views)
            col = OK if n >= ch.MIN_VIEWS else (WARN if n else "#8a8a8a")
            p.setPen(QtGui.QColor("#c8c8c8"))
            f = p.font(); f.setPointSizeF(7.5); p.setFont(f)
            p.drawText(QtCore.QRect(r.x() + 5, r.y(), r.width() - 10, hdr),
                       QtCore.Qt.AlignmentFlag.AlignVCenter,
                       f"{st.name}  {st.kind}")
            rms = f"  RMS {st.result.rms:.2f}" if st.result else ""
            p.setPen(QtGui.QColor(col))
            p.drawText(QtCore.QRect(r.x(), r.y(), r.width() - 6, hdr),
                       QtCore.Qt.AlignmentFlag.AlignVCenter |
                       QtCore.Qt.AlignmentFlag.AlignRight,
                       f"{n} views{rms}")
            if self.st.selected:
                p.setPen(QtGui.QPen(QtGui.QColor(ACCENT), 2))
                p.drawRect(r.adjusted(1, 1, -1, -1))
            p.end()

    class Main(QtWidgets.QMainWindow):
        def __init__(self, args):
            super().__init__()
            self.args = args
            self.setWindowTitle("STURDeCAM31 — ChArUco calibration")
            self.resize(1600, 980)
            self.root = args.root
            self.spec = self.load_spec()
            self.det = ch.Detector(self.spec)
            self.pool = ThreadPoolExecutor(max_workers=3)
            self.lock = threading.Lock()
            self.auto = True
            self.paused = False
            self.stats = {"scans": 0, "t0": time.monotonic()}

            cams = discover_cameras(args.cams)
            if not cams and not args.selftest:
                QtWidgets.QMessageBox.critical(
                    self, "No cameras",
                    "No isx031 cameras found.\n\n"
                    "GMSL has no hot-plug — a re-connected camera only appears "
                    "after a reboot.")
                raise SystemExit(2)
            if args.selftest and not cams:
                cams = [{"dev": i, "addr": f"sim-{i}", "lens": "FQ", "kind": "wide"}
                        for i in range(2)]
            self.states = {c["dev"]: CamState(c, self.root, not args.no_images)
                           for c in cams}
            for st in self.states.values():
                st.selected = False
                st.load(self.det)
            self.sel = cams[0]["dev"]
            self.states[self.sel].selected = True

            self._build_ui()
            self.source = (FakeGrabber(cams, self.spec) if args.selftest
                         else Grabber(cams))
            self.timer = QtCore.QTimer(self)
            self.timer.timeout.connect(self.tick)
            self.timer.start(60)

        # -- board spec ---------------------------------------------------
        def spec_path(self):
            return os.path.join(self.root, "board.json")

        def load_spec(self):
            try:
                d = json.load(open(self.spec_path()))
                return ch.BoardSpec(**{k: v for k, v in d.items()
                                       if k in ch.BoardSpec.__dataclass_fields__})
            except Exception:
                return ch.BoardSpec()

        def save_spec(self):
            os.makedirs(self.root, exist_ok=True)
            from dataclasses import asdict
            json.dump(asdict(self.spec), open(self.spec_path(), "w"), indent=2)

        # -- UI -----------------------------------------------------------
        def _panel(self, title):
            f = QtWidgets.QFrame(); f.setObjectName("panel")
            v = QtWidgets.QVBoxLayout(f); v.setContentsMargins(8, 6, 8, 8); v.setSpacing(5)
            if title:
                l = QtWidgets.QLabel(title); l.setObjectName("h1"); v.addWidget(l)
            return f, v

        def _build_ui(self):
            central = QtWidgets.QWidget(); self.setCentralWidget(central)
            H = QtWidgets.QHBoxLayout(central)
            H.setContentsMargins(8, 8, 8, 8); H.setSpacing(8)

            # camera grid
            gw = QtWidgets.QWidget()
            g = QtWidgets.QGridLayout(gw); g.setSpacing(6)
            g.setContentsMargins(0, 0, 0, 0)
            self.tiles = {}
            cols = 3 if len(self.states) > 4 else 2
            for i, st in enumerate(self.states.values()):
                t = Tile(st)
                t.clicked.connect(self.select)
                self.tiles[st.dev] = t
                g.addWidget(t, i // cols, i % cols)
            H.addWidget(gw, 1)

            side = QtWidgets.QWidget()
            side.setFixedWidth(360)
            S = QtWidgets.QVBoxLayout(side)
            S.setContentsMargins(0, 0, 0, 0); S.setSpacing(8)

            # --- board
            f, v = self._panel("BOARD")
            grid = QtWidgets.QGridLayout(); grid.setSpacing(4)
            self.sx = QtWidgets.QSpinBox(); self.sx.setRange(3, 40)
            self.sy = QtWidgets.QSpinBox(); self.sy.setRange(3, 40)
            self.sq = QtWidgets.QDoubleSpinBox(); self.sq.setRange(1, 500); self.sq.setDecimals(2); self.sq.setSuffix(" mm")
            self.mk = QtWidgets.QDoubleSpinBox(); self.mk.setRange(1, 500); self.mk.setDecimals(2); self.mk.setSuffix(" mm")
            self.dic = QtWidgets.QComboBox(); self.dic.addItems(ch.DICTS)
            self.sx.setValue(self.spec.squares_x); self.sy.setValue(self.spec.squares_y)
            self.sq.setValue(self.spec.square_mm); self.mk.setValue(self.spec.marker_mm)
            self.dic.setCurrentText(self.spec.dict_name)
            for r, (lab, wdg) in enumerate([("squares X", self.sx), ("squares Y", self.sy),
                                            ("square", self.sq), ("marker", self.mk)]):
                grid.addWidget(QtWidgets.QLabel(lab), r // 2, (r % 2) * 2)
                grid.addWidget(wdg, r // 2, (r % 2) * 2 + 1)
            grid.addWidget(QtWidgets.QLabel("dict"), 2, 0)
            grid.addWidget(self.dic, 2, 1, 1, 3)
            v.addLayout(grid)
            self.board_note = QtWidgets.QLabel()
            self.board_note.setObjectName("dim"); self.board_note.setWordWrap(True)
            v.addWidget(self.board_note)
            row = QtWidgets.QHBoxLayout()
            b = QtWidgets.QPushButton("Apply"); b.clicked.connect(self.apply_board)
            row.addWidget(b)
            b = QtWidgets.QPushButton("Print PNG"); b.clicked.connect(self.print_board)
            row.addWidget(b)
            v.addLayout(row)
            S.addWidget(f)

            # --- capture
            f, v = self._panel("CAPTURE")
            row = QtWidgets.QHBoxLayout()
            self.auto_cb = QtWidgets.QCheckBox("Auto-capture"); self.auto_cb.setChecked(True)
            self.auto_cb.toggled.connect(lambda b: setattr(self, "auto", b))
            row.addWidget(self.auto_cb)
            self.pause_cb = QtWidgets.QCheckBox("Pause")
            self.pause_cb.toggled.connect(lambda b: setattr(self, "paused", b))
            row.addWidget(self.pause_cb)
            v.addLayout(row)
            row = QtWidgets.QHBoxLayout()
            row.addWidget(QtWidgets.QLabel("min corners"))
            self.min_c = QtWidgets.QSpinBox(); self.min_c.setRange(6, 200)
            self.min_c.setValue(max(12, self.spec.n_corners // 3))
            row.addWidget(self.min_c)
            row.addWidget(QtWidgets.QLabel("novelty"))
            self.novel = QtWidgets.QDoubleSpinBox(); self.novel.setRange(0, 2)
            self.novel.setSingleStep(0.05); self.novel.setValue(0.30)
            row.addWidget(self.novel)
            v.addLayout(row)
            b = QtWidgets.QPushButton("Capture now  (Space)")
            b.clicked.connect(self.manual_capture)
            v.addWidget(b)
            self.hint = QtWidgets.QLabel(); self.hint.setWordWrap(True)
            self.hint.setObjectName("dim")
            v.addWidget(self.hint)
            S.addWidget(f)

            # --- selected camera
            f, v = self._panel("SELECTED CAMERA")
            self.sel_lbl = QtWidgets.QLabel(); self.sel_lbl.setObjectName("val")
            v.addWidget(self.sel_lbl)
            row = QtWidgets.QHBoxLayout()
            row.addWidget(QtWidgets.QLabel("model"))
            self.model_cb = QtWidgets.QComboBox(); self.model_cb.addItems(ch.MODELS)
            self.model_cb.currentTextChanged.connect(self.set_model)
            row.addWidget(self.model_cb, 1)
            self.undist_cb = QtWidgets.QCheckBox("undistort")
            self.undist_cb.toggled.connect(self.set_undistort)
            row.addWidget(self.undist_cb)
            v.addLayout(row)
            self.heat = Heatmap(); v.addWidget(self.heat)
            self.check = QtWidgets.QLabel(); self.check.setTextFormat(
                QtCore.Qt.TextFormat.RichText)
            v.addWidget(self.check)
            S.addWidget(f)

            # --- calibrate
            f, v = self._panel("CALIBRATE")
            row = QtWidgets.QHBoxLayout()
            b = QtWidgets.QPushButton("Selected  (C)"); b.clicked.connect(
                lambda: self.calibrate([self.sel]))
            row.addWidget(b)
            b = QtWidgets.QPushButton("All cameras"); b.clicked.connect(
                lambda: self.calibrate(list(self.states)))
            row.addWidget(b)
            v.addLayout(row)
            self.prune_cb = QtWidgets.QCheckBox("drop outlier views and refit")
            self.prune_cb.setChecked(True)
            v.addWidget(self.prune_cb)
            self.res_lbl = QtWidgets.QLabel(); self.res_lbl.setWordWrap(True)
            self.res_lbl.setTextFormat(QtCore.Qt.TextFormat.RichText)
            v.addWidget(self.res_lbl)
            row = QtWidgets.QHBoxLayout()
            b = QtWidgets.QPushButton("Save"); b.clicked.connect(self.save_all)
            row.addWidget(b)
            b = QtWidgets.QPushButton("Clear views"); b.clicked.connect(self.clear_views)
            row.addWidget(b)
            b = QtWidgets.QPushButton("Open dir"); b.clicked.connect(
                lambda: subprocess.Popen(["xdg-open", self.root]))
            row.addWidget(b)
            v.addLayout(row)
            S.addWidget(f)
            S.addStretch(1)
            H.addWidget(side)

            self.status = self.statusBar()
            self.sb = QtWidgets.QLabel(); self.status.addWidget(self.sb)
            self.setStyleSheet(QSS)
            self.select(self.sel)      # sync model/undistort widgets to camera 0
            for key, fn in [("Space", self.manual_capture),
                            ("C", lambda: self.calibrate([self.sel])),
                            ("A", lambda: self.auto_cb.toggle()),
                            ("S", self.save_all)]:
                QtGui.QShortcut(QtGui.QKeySequence(key), self, fn)
            self.refresh_board_note()

        # -- actions ------------------------------------------------------
        def select(self, dev):
            for st in self.states.values():
                st.selected = (st.dev == dev)
            self.sel = dev
            self.model_cb.blockSignals(True)
            self.model_cb.setCurrentText(self.states[dev].model)
            self.model_cb.blockSignals(False)
            self.undist_cb.blockSignals(True)
            self.undist_cb.setChecked(self.states[dev].undistort)
            self.undist_cb.blockSignals(False)

        def set_model(self, m):
            self.states[self.sel].model = m

        def set_undistort(self, on):
            self.states[self.sel].undistort = on

        def refresh_board_note(self):
            s = self.spec
            probs = s.validate()
            w = s.squares_x * s.square_mm / 10.0
            h = s.squares_y * s.square_mm / 10.0
            if probs:
                self.board_note.setText(
                    f"<span style='color:{BAD}'>" + "; ".join(probs) + "</span>")
            else:
                self.board_note.setText(
                    f"{s.n_corners} corners, {s.n_markers} markers, "
                    f"{w:.1f} x {h:.1f} cm printed. "
                    "Square size only scales the pose units, but measure it anyway.")

        def apply_board(self):
            spec = ch.BoardSpec(self.sx.value(), self.sy.value(), self.sq.value(),
                                self.mk.value(), self.dic.currentText())
            probs = spec.validate()
            if probs:
                # show the problem but keep the working spec — a half-applied
                # board would silently mismatch the detector
                self.board_note.setText(
                    f"<span style='color:{BAD}'>" + "; ".join(probs) + "</span>")
                return
            changed = spec.key() != self.spec.key()
            if changed and any(s.views for s in self.states.values()):
                r = QtWidgets.QMessageBox.question(
                    self, "Board changed",
                    "Views already captured were detected with the old board and "
                    "cannot be mixed with the new one.\n\nDiscard them?")
                if r != QtWidgets.QMessageBox.StandardButton.Yes:
                    return
                for st in self.states.values():
                    st.views, st.result = [], None
            self.spec = spec
            self.det = ch.Detector(spec)
            self.min_c.setValue(max(12, spec.n_corners // 3))
            self.save_spec()
            self.refresh_board_note()

        def print_board(self):
            from PyQt6 import QtWidgets as W
            p, _ = W.QFileDialog.getSaveFileName(
                self, "Save printable board", os.path.join(self.root, "board.png"),
                "PNG (*.png)")
            if p:
                cv2.imwrite(p, ch.draw_board(self.spec, px_per_mm=8))
                self.status.showMessage(f"wrote {p} — print at 100% scale, no fit-to-page", 8000)

        def manual_capture(self):
            n = 0
            for st in self.states.values():
                if st.last_det is not None and len(st.last_det[1]) >= self.min_c.value():
                    if self.capture(st, force=True):
                        n += 1
            self.status.showMessage(f"captured {n} view(s)", 2500)

        def capture(self, st, force=False):
            """Re-detect at full resolution and keep the view."""
            gray = st.gray
            if gray is None:
                return False
            cc, ci, _, _ = self.det.detect(gray)
            if cc is None or len(ci) < self.min_c.value():
                return False
            v = ch.measure_view(self.det, cc, ci, (gray.shape[1], gray.shape[0]),
                                st.result.K if st.result else st.guess_K(),
                                ch.sharpness_of(gray, cc))
            if v.area_frac < ch.MIN_AREA_FRAC and not force:
                return False
            st.size = v.size
            st.add_view(v, gray)
            st.last_capture = time.monotonic()
            return True

        def auto_gate(self, st, prev, cc, ci):
            """Should this frame be captured automatically? Returns (bool, why)."""
            now = time.monotonic()
            if now - st.last_capture < 0.8:
                return False, ""
            if len(ci) < self.min_c.value():
                return False, f"only {len(ci)} corners"
            area = ch._hull_area(cc) / float(st.size[0] * st.size[1])
            if area < ch.MIN_AREA_FRAC:
                return False, "board too small / far"
            motion = ch.corner_motion(prev, (cc, ci))
            if motion is None:
                return False, "settling"
            if motion > 2.0:
                return False, "moving — hold still"
            cand = ch.measure_view(self.det, cc, ci, st.size,
                                   st.result.K if st.result else st.guess_K())
            if st.views:
                d = min(ch.pose_distance(cand, v) for v in st.views)
                if d < self.novel.value():
                    return False, "same pose — move the board"
            return True, ""

        def calibrate(self, devs):
            from PyQt6 import QtWidgets as W
            msgs = []
            for dev in devs:
                st = self.states[dev]
                if len(st.views) < 6:
                    msgs.append(f"{st.name}: only {len(st.views)} views")
                    continue
                self.status.showMessage(f"calibrating {st.name} ...")
                W.QApplication.processEvents()
                try:
                    if self.prune_cb.isChecked():
                        res, dropped = ch.calibrate_pruned(
                            st.views, self.det, st.size, st.model, st.guess_K())
                    else:
                        res = ch.calibrate(st.views, self.det, st.size, st.model,
                                           st.guess_K())
                    st.result = res
                    st._maps = None
                    msgs.append(f"{st.name}: {res.summary()}")
                except ch.CalibError as e:
                    msgs.append(f"{st.name}: FAILED — {e}")
            self.status.showMessage("  |  ".join(msgs)[:300], 15000)
            self.update_side()

        def save_all(self):
            n = 0
            for st in self.states.values():
                st.save_views()
                if st.save_result():
                    n += 1
            self.save_spec()
            self.status.showMessage(f"saved {n} calibration(s) under {self.root}", 6000)

        def clear_views(self):
            from PyQt6 import QtWidgets as W
            st = self.states[self.sel]
            r = W.QMessageBox.question(self, "Clear",
                                       f"Discard {len(st.views)} views of {st.name}?")
            if r == W.QMessageBox.StandardButton.Yes:
                st.views, st.result = [], None

        # -- main loop ----------------------------------------------------
        def tick(self):
            now = time.monotonic()
            for st in self.states.values():
                if st.busy or self.paused:
                    continue
                rate = SCAN_FPS if (now - st.last_seen) < 2.0 else IDLE_FPS
                if now - st.last_scan < 1.0 / rate:
                    continue
                st.last_scan = now
                st.busy = True
                self.pool.submit(self.scan, st)
            self.paint()

        def scan(self, st):
            """Worker: grab a frame, detect at half resolution for live feedback."""
            try:
                gray = self.source.pull_gray(st.dev)
                if gray is None:
                    return
                st.gray = gray
                st._fps_n += 1
                small = cv2.resize(gray, (gray.shape[1] // 2, gray.shape[0] // 2),
                                   interpolation=cv2.INTER_AREA)
                cc, ci, mc, mi = self.det.detect(small, refine=False)
                st.n_markers = 0 if mi is None else len(mi)
                prev = st.last_det
                if cc is not None:
                    cc = cc * 2.0                      # back to full-res coordinates
                    st.last_det = (cc, ci)
                    st.last_seen = time.monotonic()
                    if self.auto and not self.paused:
                        ok, why = self.auto_gate(st, prev, cc, ci)
                        st.reject = why
                        if ok:
                            self.capture(st)
                else:
                    st.last_det = None
                    st.reject = ""
                self.render_disp(st, gray)
            except Exception as e:                     # never kill the worker loop
                st.reject = f"error: {e}"
            finally:
                st.busy = False

        def render_disp(self, st, gray):
            if st.undistort and st.maps() is not None:
                m1, m2 = st.maps()
                gray = cv2.remap(gray, m1, m2, cv2.INTER_LINEAR)
            st.disp = np.ascontiguousarray(
                cv2.resize(gray, (480, 384), interpolation=cv2.INTER_AREA))

        def paint(self):
            now = time.monotonic()
            for st in self.states.values():
                if now - st._fps_t > 1.0:
                    st.fps = st._fps_n / (now - st._fps_t)
                    st._fps_t, st._fps_n = now, 0
                self.tiles[st.dev].update()
            self.update_side()
            tot = sum(len(s.views) for s in self.states.values())
            seen = sum(1 for s in self.states.values() if now - s.last_seen < 1.5)
            self.sb.setText(
                f"{len(self.states)} cameras   {tot} views total   "
                f"board visible in {seen}   "
                f"scan {sum(s.fps for s in self.states.values()):.1f} fps   "
                f"{'AUTO' if self.auto else 'manual'}"
                f"{'  PAUSED' if self.paused else ''}")

        def update_side(self):
            st = self.states[self.sel]
            self.sel_lbl.setText(
                f"{st.name}   lens {st.kind}   {len(st.views)} views   "
                f"{st.n_markers} markers now")
            q = ch.quality_report(st.views, st.size, st.result)
            live = None
            if st.last_det is not None:
                p = st.last_det[0].reshape(-1, 2)
                x0, y0 = p.min(0) / st.size
                x1, y1 = p.max(0) / st.size
                live = (x0, y0, x1 - x0, y1 - y0)
            self.heat.set(q["grid"], live)
            rows = []
            for lab, ok, detail in q["items"]:
                c = OK if ok else WARN
                rows.append(f"<tr><td style='color:{c}'>{'OK' if ok else '..'}</td>"
                            f"<td>&nbsp;{lab}</td>"
                            f"<td style='color:#8a8a8a'>&nbsp;{detail}</td></tr>")
            self.check.setText("<table cellspacing=0>" + "".join(rows) + "</table>")
            self.hint.setText(self.next_hint(st, q))
            if st.result is None:
                self.res_lbl.setText("<span style='color:#8a8a8a'>not calibrated</span>")
            else:
                r = st.result
                col = OK if r.rms < ch.RMS_GOOD else WARN
                txt = (f"<b style='color:{col}'>RMS {r.rms:.3f} px</b> "
                       f"({r.model}, {r.n_views} views)<br>"
                       f"fx {r.K[0,0]:.1f}&nbsp; fy {r.K[1,1]:.1f}&nbsp; "
                       f"cx {r.K[0,2]:.1f}&nbsp; cy {r.K[1,2]:.1f}<br>"
                       f"FOV {r.hfov:.1f} x {r.vfov:.1f}&deg;&nbsp; "
                       f"aspect {r.aspect:.4f}<br>"
                       f"<span style='color:#8a8a8a'>field covered to "
                       f"{r.theta_cover_deg:.0f}&deg; "
                       f"({r.radial_cover*100:.0f}% of frame radius)</span>")
                for w in r.warnings:
                    txt += f"<br><span style='color:{WARN}'>! {w}</span>"
                self.res_lbl.setText(txt)

        def next_hint(self, st, q):
            """One concrete instruction — what this camera needs next."""
            if st.reject:
                return st.reject
            if st.last_det is None:
                return "show the board to a camera"
            g = q["grid"]
            if len(st.views) and (g == 0).any():
                iy, ix = np.unravel_index(np.argmin(g), g.shape)
                col = ["far left", "left", "centre-left", "centre-right",
                       "right", "far right"][min(ix, 5)]
                row = ["top", "upper", "lower", "bottom"][min(iy, 3)]
                return f"move the board to the {row} {col} of the frame"
            if q["skew_frac"] < ch.SKEW_FRACTION:
                return "tilt the board more — half the views should be angled"
            if q["edge"] < ch.MIN_EDGE_VIEWS:
                return "let the board run off an edge of the frame"
            if len(st.views) < ch.GOOD_VIEWS:
                return f"{len(st.views)}/{ch.GOOD_VIEWS} views — keep going"
            return "coverage looks good — calibrate"

        def closeEvent(self, e):
            self.timer.stop()
            self.pool.shutdown(wait=False)
            try:
                self.source.stop()
            except Exception:
                pass
            e.accept()

    return QtWidgets, Main


# --------------------------------------------------------------------------
def offline(args):
    """Recalibrate from saved images without touching a camera."""
    root = args.from_dir
    spec = ch.BoardSpec()
    sp = os.path.join(os.path.dirname(root.rstrip("/")), "board.json")
    for p in (os.path.join(root, "board.json"), sp):
        if os.path.exists(p):
            d = json.load(open(p))
            spec = ch.BoardSpec(**{k: v for k, v in d.items()
                                   if k in ch.BoardSpec.__dataclass_fields__})
            break
    det = ch.Detector(spec)
    imgs = sorted(glob.glob(os.path.join(root, "**", "*.png"), recursive=True))
    imgs = [p for p in imgs if "board" not in os.path.basename(p)]
    if not imgs:
        print(f"no images under {root}")
        return 1
    print(f"{len(imgs)} images, board {spec.squares_x}x{spec.squares_y} {spec.dict_name}")
    views = ch.views_from_images(
        imgs, det, progress=lambda i, n, p, k: print(
            f"  [{i+1}/{n}] {os.path.basename(p)}: {k} corners", flush=True))
    if len(views) < 6:
        print(f"only {len(views)} usable views")
        return 1
    size = views[0].size
    for model in ([args.model] if args.model else ["pinhole", "rational", "fisheye"]):
        try:
            res, dropped = ch.calibrate_pruned(views, det, size, model,
                                               ch.guess_camera_matrix(size, 100, model))
        except ch.CalibError as e:
            print(f"{model:9s} FAILED: {e}")
            continue
        print(f"{model:9s} {res.summary()}  dropped {len(dropped)}")
        for w in res.warnings:
            print(f"           ! {w}")
        ch.save_result(os.path.join(root, f"intrinsics_{model}.json"), res)
    return 0


def gui_selftest(args):
    """Headless: drive the real widgets with synthetic frames and assert the
    pipeline captures, calibrates and exports."""
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    QtWidgets, Main = build_gui()
    app = QtWidgets.QApplication([])
    args.selftest = True
    w = Main(args)
    w.show()
    fails = []

    def chk(label, ok, detail=""):
        print(f"  [{'PASS' if ok else 'FAIL'}] {label}" + (f"  {detail}" if detail else ""))
        if not ok:
            fails.append(label)

    t0 = time.time()
    while time.time() - t0 < args.seconds:
        app.processEvents()
        time.sleep(0.01)
    st = list(w.states.values())[0]
    chk("frames arrive", st.gray is not None,
        f"{st.gray.shape if st.gray is not None else None}")
    chk("board detected live", st.last_det is not None,
        f"{st.n_markers} markers")
    chk("auto-capture fills views", len(st.views) >= 6,
        f"{len(st.views)} views in {args.seconds}s")
    if len(st.views) >= 6:
        w.calibrate([st.dev])
        chk("calibration runs", st.result is not None,
            st.result.summary() if st.result else "")
        if st.result:
            chk("RMS plausible", st.result.rms < 2.0, f"{st.result.rms:.3f} px")
        w.save_all()
        chk("intrinsics written",
            os.path.exists(os.path.join(st.dir, "intrinsics.json")))
    w.update_side()
    chk("hint is actionable", bool(w.hint.text()), w.hint.text())
    if args.screenshot:
        app.processEvents()
        chk("window renders", w.grab().save(args.screenshot), args.screenshot)
    w.close()
    print()
    if fails:
        print(f"FAILED ({len(fails)}): " + "; ".join(fails))
        return 1
    print("gui selftest passed")
    return 0


def corr_err_count():
    """CSI frame-discard errors this boot. The VI on this rig drops frames when
    the host process gets busy, so a calibration run has to be checked for it
    the same way a recording is."""
    try:
        out = subprocess.run(["journalctl", "-k", "-b", "0", "--no-pager",
                              "-g", "corr_err"], capture_output=True,
                             text=True, timeout=60).stdout
        return sum(1 for ln in out.splitlines() if "corr_err" in ln)
    except (OSError, subprocess.SubprocessError):
        return -1


def live_smoke(args):
    """Run the real app against the real cameras, headless, and report whether
    the rig stayed healthy. Safe to run with no board in view."""
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    QtWidgets, Main = build_gui()
    app = QtWidgets.QApplication([])
    before = corr_err_count()
    w = Main(args)
    w.show()
    t0 = time.time()
    while time.time() - t0 < args.seconds:
        app.processEvents()
        time.sleep(0.01)
    print(f"\nlive smoke test, {args.seconds:.0f}s, {len(w.states)} cameras")
    ok = True
    for st in w.states.values():
        got = st.gray is not None
        ok &= got
        print(f"  {st.name:22s} {st.kind:7s} frames {'yes' if got else 'NO'}  "
              f"{st.fps:4.1f} fps  markers now {st.n_markers:3d}  "
              f"views {len(st.views)}")
    w.close()
    app.processEvents()
    after = corr_err_count()
    if before >= 0 and after >= 0:
        d = after - before
        print(f"  kernel corr_err during run: {d}"
              + ("  <-- VI dropped frames, check CPU load" if d > 10 else ""))
    # devices must be released immediately, or the next run gets "device busy"
    time.sleep(1.0)
    busy = [c for c in discover_cameras(args.cams)
            if subprocess.run(["v4l2-ctl", "-d", f"/dev/video{c['dev']}",
                               "--set-fmt-video",
                               f"width={SENSOR_W},height={SENSOR_H},pixelformat=UYVY"],
                              capture_output=True).returncode != 0]
    print(f"  devices released after exit: "
          f"{'yes' if not busy else 'NO — ' + str([c['addr'] for c in busy])}")
    ok &= not busy
    print("\n" + ("live smoke passed" if ok else "LIVE SMOKE FAILED"))
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=DEFAULT_ROOT)
    ap.add_argument("--cams", type=lambda s: [int(x) for x in s.split(",")])
    ap.add_argument("--no-images", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--live-smoke", action="store_true")
    ap.add_argument("--screenshot")
    ap.add_argument("--seconds", type=float, default=25)
    ap.add_argument("--from-dir")
    ap.add_argument("--model", choices=ch.MODELS)
    ap.add_argument("--print-board")
    args = ap.parse_args()
    os.makedirs(args.root, exist_ok=True)

    if args.print_board:
        spec = ch.BoardSpec()
        p = os.path.join(args.root, "board.json")
        if os.path.exists(p):
            d = json.load(open(p))
            spec = ch.BoardSpec(**{k: v for k, v in d.items()
                                   if k in ch.BoardSpec.__dataclass_fields__})
        cv2.imwrite(args.print_board, ch.draw_board(spec, px_per_mm=8))
        print(f"wrote {args.print_board} — print at 100% scale (no fit-to-page), "
              f"then measure a square with calipers and enter the real size")
        return 0
    if args.from_dir:
        return offline(args)
    if args.live_smoke:
        return live_smoke(args)
    if args.selftest:
        return gui_selftest(args)

    QtWidgets, Main = build_gui()
    app = QtWidgets.QApplication(sys.argv)
    w = Main(args)
    w.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
