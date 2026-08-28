#!/usr/bin/env python3
"""
STURDeCAM31 production data-collection app.

6-camera live grid + 360 panorama tab + system metrics side panel, recording
hardware-encoded H.265 with per-frame kernel timestamps (same format as
~/econ-setup/timesync — aligned later with pair_frames.py).

Run:       python3 app.py
Self-test: python3 app.py --selftest 8 [--cycles 2]   (headless validation)

Stop recordings with the REC button (or R). Closing the window finalizes any
active recording. Never kill -9 this app while recording.
"""
import os, sys, json, time, signal, threading, datetime

if "--selftest" in sys.argv and "--onscreen" not in sys.argv:
    os.environ["QT_QPA_PLATFORM"] = "offscreen"

from PyQt6 import QtCore, QtGui, QtWidgets
from PyQt6.QtCore import Qt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rig import Rig, discover, host_info, FPS
from sysmon import SysMon
import theme

PREVIEW_W, PREVIEW_H = 480, 384   # output of rig.uyvy_preview_rgb

APPDIR = os.path.dirname(os.path.abspath(__file__))
CONFIG = os.path.join(APPDIR, "rig_config.json")
DEFAULT_ROOT = os.path.expanduser("~/econ-setup/data")
HFOV_WIDE = 128.7


def load_cfg():
    try:
        return json.load(open(CONFIG))
    except Exception:
        return {}


def save_cfg(cfg):
    try:
        json.dump(cfg, open(CONFIG, "w"), indent=2)
    except OSError:
        pass


# ------------------------------------------------------------------ widgets
class CamTile(QtWidgets.QFrame):
    def __init__(self, cam):
        super().__init__()
        self.setObjectName("tile")
        self.cam = cam
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(1, 1, 1, 1)
        lay.setSpacing(0)
        color = theme.WIDE if cam["kind"] == "wide" else theme.NARROW
        self.hdr = QtWidgets.QLabel()
        self.hdr.setObjectName("tileHdr")
        self.hdr.setTextFormat(Qt.TextFormat.RichText)
        self._hdr_left = (f"<b>cam{cam['dev']}</b> {cam['addr']} "
                          f"<span style='color:{color}'>{cam['kind'].upper()}</span>")
        self.hdr.setText(self._hdr_left)
        self.view = QtWidgets.QLabel()
        self.view.setMinimumSize(200, 160)
        self.view.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.view.setStyleSheet("background:#141414;")
        self.view.setSizePolicy(QtWidgets.QSizePolicy.Policy.Expanding,
                                QtWidgets.QSizePolicy.Policy.Expanding)
        lay.addWidget(self.hdr)
        lay.addWidget(self.view, 1)

    def set_image(self, img):
        if img is None:
            return
        pm = QtGui.QPixmap.fromImage(img).scaled(
            self.view.size(), Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.FastTransformation)
        self.view.setPixmap(pm)

    def set_stats(self, fps, drops):
        d = (f" <span style='color:#d43f3f'>drops {drops}</span>" if drops else "")
        self.hdr.setText(self._hdr_left +
                         f" <span style='color:#8a8a8a'>· {fps:.1f} fps</span>{d}")


class PanoramaView(QtWidgets.QWidget):
    """Approximate 360 strip: each wide camera occupies its HFOV span on a
    cylinder at its assigned yaw, seams alpha-feathered. Drag to pan."""
    def __init__(self, wides, images):
        super().__init__()
        self.images = images                       # shared {dev: QImage}
        self.order = [c["dev"] for c in wides][:4]  # yaw 0/90/180/270 slots
        self.pan = 0.0
        self._drag = None
        self.setMinimumHeight(240)
        self.setMouseTracking(False)

    def mousePressEvent(self, e):
        self._drag = (e.position().x(), self.pan)

    def mouseMoveEvent(self, e):
        if self._drag:
            x0, p0 = self._drag
            self.pan = (p0 - (e.position().x() - x0) / max(self.width(), 1) * 360) % 360

    def mouseReleaseEvent(self, e):
        self._drag = None

    def paintEvent(self, _):
        p = QtGui.QPainter(self)
        p.fillRect(self.rect(), QtGui.QColor("#141414"))
        W, H = self.width(), self.height()
        ppd = W / 360.0
        span = HFOV_WIDE * ppd
        overlap = (len(self.order) * HFOV_WIDE - 360) / max(len(self.order), 1) * ppd
        overlap = max(overlap, 1)
        img_h = min(H - 8, int(span * PREVIEW_H / PREVIEW_W))
        y = (H - img_h) // 2
        for i, dev in enumerate(self.order):
            img = self.images.get(dev)
            if img is None:
                continue
            scaled = img.scaled(int(span), img_h,
                                Qt.AspectRatioMode.IgnoreAspectRatio,
                                Qt.TransformationMode.FastTransformation)
            fe = self._feather(scaled, int(overlap))
            cx = (i * 90 - self.pan) % 360
            x = cx * ppd - span / 2
            for off in (-360 * ppd, 0, 360 * ppd):
                if x + off < W and x + off + span > 0:
                    p.drawImage(QtCore.QPointF(x + off, y), fe)
        p.setPen(QtGui.QColor("#666"))
        p.drawText(8, H - 8, f"yaw {self.pan:5.1f}°  ·  drag to pan  ·  "
                             f"approximate stitch (no geometric calibration)")
        p.end()

    @staticmethod
    def _feather(img, edge):
        out = img.convertToFormat(QtGui.QImage.Format.Format_ARGB32)
        pt = QtGui.QPainter(out)
        pt.setCompositionMode(QtGui.QPainter.CompositionMode.CompositionMode_DestinationIn)
        for x0, x1 in ((0, edge), (out.width(), out.width() - edge)):
            g = QtGui.QLinearGradient(x0, 0, x1, 0)
            g.setColorAt(0.0, QtGui.QColor(0, 0, 0, 0))
            g.setColorAt(1.0, QtGui.QColor(0, 0, 0, 255))
            pt.fillRect(min(x0, x1), 0, edge, out.height(), QtGui.QBrush(g))
        pt.end()
        return out


class PanoTab(QtWidgets.QWidget):
    def __init__(self, cams, images, cfg):
        super().__init__()
        wides = [c for c in cams if c["kind"] == "wide"]
        narrows = [c for c in cams if c["kind"] == "narrow"]
        self.narrow_devs = [c["dev"] for c in narrows]
        self.images = images
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(4, 4, 4, 4)
        lay.setSpacing(4)

        bar = QtWidgets.QHBoxLayout()
        bar.setSpacing(6)
        bar.addWidget(QtWidgets.QLabel("Ring assignment:"))
        self.combos = []
        saved = cfg.get("pano_order")
        order = saved if (saved and all(any(c["dev"] == d for c in wides) for d in saved)) \
            else [c["dev"] for c in wides][:4]
        for i, yaw in enumerate((0, 90, 180, 270)):
            bar.addWidget(QtWidgets.QLabel(f"{yaw}°"))
            cb = QtWidgets.QComboBox()
            for c in wides:
                cb.addItem(f"cam{c['dev']} ({c['addr']})", c["dev"])
            if i < len(order):
                ix = cb.findData(order[i])
                if ix >= 0:
                    cb.setCurrentIndex(ix)
            cb.currentIndexChanged.connect(self._changed)
            self.combos.append(cb)
            bar.addWidget(cb)
        bar.addStretch(1)
        lay.addLayout(bar)

        self.pano = PanoramaView(wides, images)
        self.pano.order = order
        lay.addWidget(self.pano, 1)

        nbar = QtWidgets.QHBoxLayout()
        self.ntiles = []
        for c in narrows:
            t = CamTile(c)
            t.setMaximumHeight(220)
            self.ntiles.append(t)
            nbar.addWidget(t)
        if narrows:
            lay.addLayout(nbar)

    def _changed(self, _):
        self.pano.order = [cb.currentData() for cb in self.combos]
        cfg = load_cfg()
        cfg["pano_order"] = self.pano.order
        save_cfg(cfg)

    def refresh(self):
        self.pano.update()
        for t in self.ntiles:
            t.set_image(self.images.get(t.cam["dev"]))


class Meter(QtWidgets.QWidget):
    def __init__(self, label, unit="", maxi=100, hot=None):
        super().__init__()
        self.unit, self.hot = unit, hot
        lay = QtWidgets.QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(6)
        lab = QtWidgets.QLabel(label)
        lab.setObjectName("dim")
        lab.setFixedWidth(52)
        self.bar = QtWidgets.QProgressBar()
        self.bar.setRange(0, int(maxi))
        self.bar.setFixedHeight(7)
        self.val = QtWidgets.QLabel("--")
        self.val.setObjectName("val")
        self.val.setFixedWidth(72)
        self.val.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        lay.addWidget(lab)
        lay.addWidget(self.bar, 1)
        lay.addWidget(self.val)

    def set(self, v, text=None):
        self.bar.setValue(int(min(max(v, 0), self.bar.maximum())))
        self.val.setText(text if text is not None else f"{v:.0f}{self.unit}")
        self.bar.setObjectName("hot" if (self.hot and v >= self.hot) else "")
        self.bar.style().unpolish(self.bar)
        self.bar.style().polish(self.bar)


# ------------------------------------------------------------------ main
class Main(QtWidgets.QMainWindow):
    def __init__(self, cams, selftest=None):
        super().__init__()
        self.setWindowTitle("STURDeCAM31 Data Collector")
        self.resize(1500, 860)
        self.cams = cams
        self.cfg = load_cfg()
        self.images = {}
        self.sysmon = SysMon()
        self.host = host_info()
        try:
            import subprocess
            self.pmode = subprocess.run(["nvpmodel", "-q"], capture_output=True,
                                        text=True, timeout=5).stdout.splitlines()[0].split(":")[-1].strip()
        except Exception:
            self.pmode = "?"

        self.rig = Rig(cams, bitrate=int(self.cfg.get("bitrate_mbps", 12)) * 1_000_000)

        self._prev_counts = {c["dev"]: 0 for c in cams}
        self._prev_t = time.monotonic()
        self._worker = None
        self._metrics_f = None
        self._events_f = None
        self._stall_since = None
        self._stall_msg = None
        self._pending_restart = False
        self._restarts = 0
        # A CSI error burst can kill camera channels MID-recording (observed:
        # 5 of 6 died 13 s before the end of a 5-min run and never came back).
        # Nothing in userspace can revive them, so roll over into a fresh
        # session instead of silently recording dead cameras for an hour.
        self.auto_restart = bool(self.cfg.get("auto_restart_on_stall", True))
        self.selftest = selftest

        self._build_ui()

        self.t_preview = QtCore.QTimer(self, interval=40, timeout=self._tick_preview)
        self.t_stats = QtCore.QTimer(self, interval=1000, timeout=self._tick_stats)
        self.t_bus = QtCore.QTimer(self, interval=500, timeout=self._tick_bus)
        for t in (self.t_preview, self.t_stats, self.t_bus):
            t.start()

        if selftest:
            QtCore.QTimer.singleShot(2500, self._selftest_run)

    # ---------- UI ----------
    def _build_ui(self):
        split = QtWidgets.QSplitter()
        self.setCentralWidget(split)

        self.tabs = QtWidgets.QTabWidget()
        grid_w = QtWidgets.QWidget()
        outer = QtWidgets.QVBoxLayout(grid_w)
        outer.setContentsMargins(4, 4, 4, 4)
        outer.setSpacing(4)
        self.banner = QtWidgets.QLabel()
        self.banner.setVisible(False)
        self.banner.setStyleSheet(
            "background:#7a2727; color:#fff; padding:5px 8px; border-radius:3px;"
            "font-weight:bold;")
        outer.addWidget(self.banner)
        gw = QtWidgets.QWidget()
        g = QtWidgets.QGridLayout(gw)
        g.setContentsMargins(0, 0, 0, 0)
        g.setSpacing(4)
        self.tiles = {}
        for i, c in enumerate(self.cams):
            t = CamTile(c)
            self.tiles[c["dev"]] = t
            g.addWidget(t, i // 3, i % 3)
        outer.addWidget(gw, 1)
        self.tabs.addTab(grid_w, "Cameras")
        self.pano_tab = PanoTab(self.cams, self.images, self.cfg)
        self.tabs.addTab(self.pano_tab, "360 View")
        split.addWidget(self.tabs)

        # ----- side panel (Blender N-panel style) -----
        panel = QtWidgets.QFrame()
        panel.setObjectName("panel")
        panel.setFixedWidth(300)
        pv = QtWidgets.QVBoxLayout(panel)
        pv.setContentsMargins(10, 8, 10, 8)
        pv.setSpacing(6)

        def header(txt):
            h = QtWidgets.QLabel(txt)
            h.setObjectName("h1")
            return h

        pv.addWidget(header("Recording"))
        form = QtWidgets.QGridLayout()
        form.setHorizontalSpacing(6)
        form.setVerticalSpacing(4)
        form.addWidget(QtWidgets.QLabel("Data root"), 0, 0)
        self.root_edit = QtWidgets.QLineEdit(self.cfg.get("data_root", DEFAULT_ROOT))
        form.addWidget(self.root_edit, 0, 1)
        b = QtWidgets.QPushButton("…")
        b.setFixedWidth(24)
        b.clicked.connect(self._browse)
        form.addWidget(b, 0, 2)
        form.addWidget(QtWidgets.QLabel("Bitrate"), 1, 0)
        self.br_spin = QtWidgets.QSpinBox()
        self.br_spin.setRange(4, 40)
        self.br_spin.setSuffix(" Mbps")
        self.br_spin.setValue(int(self.cfg.get("bitrate_mbps", 12)))
        form.addWidget(self.br_spin, 1, 1)
        pv.addLayout(form)

        # Preview costs CPU/GPU in this process, and that load correlates with
        # VI capture errors. Recording never depends on preview.
        self.cb_lowprev = QtWidgets.QCheckBox("Pause preview while recording")
        self.cb_lowprev.setChecked(bool(self.cfg.get("pause_preview", False)))
        self.cb_lowprev.setToolTip("Maximum capture stability: stop drawing the "
                                   "camera grid during a session.")
        self.cb_lowprev.stateChanged.connect(
            lambda _: save_cfg({**load_cfg(),
                                "pause_preview": self.cb_lowprev.isChecked()}))
        pv.addWidget(self.cb_lowprev)

        self.rec_btn = QtWidgets.QPushButton("●  REC")
        self.rec_btn.setObjectName("rec")
        self.rec_btn.setCheckable(True)
        self.rec_btn.setFixedHeight(30)
        self.rec_btn.clicked.connect(self._toggle_rec)
        QtGui.QShortcut(QtGui.QKeySequence("R"), self, self._toggle_rec)
        pv.addWidget(self.rec_btn)

        self.rec_info = QtWidgets.QLabel("idle")
        self.rec_info.setObjectName("dim")
        self.rec_info.setWordWrap(True)
        pv.addWidget(self.rec_info)

        pv.addSpacing(4)
        pv.addWidget(header("Cameras"))
        self.cam_rows = {}
        for c in self.cams:
            row = QtWidgets.QLabel()
            row.setTextFormat(Qt.TextFormat.RichText)
            self.cam_rows[c["dev"]] = row
            pv.addWidget(row)

        pv.addSpacing(4)
        pv.addWidget(header("System"))
        self.m_cpu = Meter("CPU", "%", 100, hot=90)
        self.m_mem = Meter("RAM", "", 64)
        self.m_tcpu = Meter("CPU °C", "°", 100, hot=85)
        self.m_tgpu = Meter("GPU °C", "°", 100, hot=85)
        self.m_disk = Meter("Disk", "", 100)
        self.m_wr = Meter("Write", "", 400)
        for m in (self.m_cpu, self.m_mem, self.m_tcpu, self.m_tgpu, self.m_disk, self.m_wr):
            pv.addWidget(m)
        self.m_buf = Meter("Buffer", "", 100, hot=60)
        pv.addWidget(self.m_buf)
        self.m_buf.setToolTip("Encoder queue fill. Sustained >60% means the "
                              "encoder/disk is falling behind — drops come next.")
        self.lbl_csi = QtWidgets.QLabel("CSI errors: --")
        self.lbl_csi.setObjectName("dim")
        pv.addWidget(self.lbl_csi)

        pv.addSpacing(4)
        pv.addWidget(header("Host"))
        hi = QtWidgets.QLabel(f"{self.host['model']}<br>"
                              f"<span style='color:#8a8a8a'>{self.host['kernel']} · "
                              f"{self.pmode}</span>")
        hi.setTextFormat(Qt.TextFormat.RichText)
        hi.setWordWrap(True)
        pv.addWidget(hi)
        pv.addStretch(1)

        note = QtWidgets.QLabel("Stop with REC / close window.\nNever kill -9 while recording.")
        note.setObjectName("dim")
        pv.addWidget(note)
        split.addWidget(panel)
        split.setStretchFactor(0, 1)

        self.status = self.statusBar()
        self.s_rec = QtWidgets.QLabel(" idle ")
        self.s_info = QtWidgets.QLabel("")
        self.status.addWidget(self.s_rec)
        self.status.addPermanentWidget(self.s_info)

    def _browse(self):
        d = QtWidgets.QFileDialog.getExistingDirectory(self, "Data root", self.root_edit.text())
        if d:
            self.root_edit.setText(d)

    # ---------- recording (pipeline swaps run in a worker thread) ----------
    def _toggle_rec(self):
        if self._worker is not None:
            return
        if self.rig.mode == "preview":
            warn = self._preflight()
            if warn:
                for w in warn:
                    print("[preflight] " + w.replace("\n", " "))
            if warn and not self.selftest:      # selftest must never block on a dialog
                box = QtWidgets.QMessageBox(self)
                box.setIcon(QtWidgets.QMessageBox.Icon.Warning)
                box.setWindowTitle("Pre-flight warnings")
                box.setText("\n\n".join(warn))
                box.setInformativeText("Record anyway?")
                box.setStandardButtons(QtWidgets.QMessageBox.StandardButton.Yes
                                       | QtWidgets.QMessageBox.StandardButton.Cancel)
                box.setDefaultButton(QtWidgets.QMessageBox.StandardButton.Cancel)
                if box.exec() != QtWidgets.QMessageBox.StandardButton.Yes:
                    self.rec_btn.setChecked(False)
                    return
            root = self.root_edit.text().strip() or DEFAULT_ROOT
            name = "session_" + datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            sdir = os.path.join(root, name)
            try:
                os.makedirs(sdir, exist_ok=True)
            except OSError as e:
                self._log_event(f"ERROR cannot create {sdir}: {e}")
                self.rec_btn.setChecked(False)
                return
            self.rig.bitrate = self.br_spin.value() * 1_000_000
            self.cfg.update(data_root=root, bitrate_mbps=self.br_spin.value())
            save_cfg(self.cfg)
            self._events_f = open(os.path.join(sdir, "events.log"), "a")
            self._metrics_f = open(os.path.join(sdir, "metrics.csv"), "w")
            self._metrics_f.write("mono_ns,cpu_pct,mem_used_gb,disk_free_gb,write_mbps,"
                                  "temp_cpu,temp_gpu,corr_err,frames_total\n")
            self._corr_at_start = self.sysmon.corr_err
            self._log_event(f"REC START {name} bitrate={self.rig.bitrate}")
            for w in warn:                       # now that events.log exists
                self._log_event("PREFLIGHT: " + w.replace("\n", " "))
            self._run_worker(lambda: self.rig.start_recording(sdir), self._started)
            self.rec_btn.setEnabled(False)
            self.rec_btn.setText("starting…")
            self.br_spin.setEnabled(False)
            self.root_edit.setEnabled(False)
        elif self.rig.mode == "recording":
            self.rec_btn.setEnabled(False)
            self.rec_btn.setText("finalizing…")
            self._run_worker(self.rig.stop_recording, self._stopped)

    def _preflight(self):
        """Checks that have actually cost us data in the field. Returns a list
        of human-readable warnings (empty = all clear)."""
        import subprocess as _sp
        warn = []
        try:
            # Sentigon's stale /dev/video0 relay + crash-loops kill capture
            # channels mid-recording — verified 2026-07-23.
            out = _sp.run(["systemctl", "--user", "list-units", "sentigon*",
                           "--state=running", "--no-legend"],
                          capture_output=True, text=True, timeout=5).stdout.strip()
            if out:
                warn.append(f"{len(out.splitlines())} Sentigon service(s) running — known to "
                            f"kill camera channels.\nFix:  systemctl --user stop 'sentigon-*'")
        except Exception:
            pass
        root = self.root_edit.text().strip() or DEFAULT_ROOT
        try:
            st = os.statvfs(root if os.path.isdir(root) else "/")
            free = st.f_bavail * st.f_frsize / 1e9
            gbh = self.br_spin.value() * 1e6 * len(self.cams) / 8 * 3600 / 1e9
            if free < gbh:            # less than an hour of headroom
                warn.append(f"Only {free:.0f} GB free — under 1 h at "
                            f"{gbh:.0f} GB/h. Recording auto-stops at 5 GB.")
        except OSError:
            pass
        try:
            out = _sp.run(["timedatectl", "show", "-p", "NTPSynchronized",
                           "--value"], capture_output=True, text=True, timeout=5).stdout.strip()
            if out != "yes":
                warn.append("System clock is NOT NTP-synchronized — the UTC column "
                            "in aligned.csv will be unreliable.")
        except Exception:
            pass
        missing = [c["addr"] for c in self.cams if c["kind"] == "?"]
        if missing:
            warn.append(f"Lens type unknown for {', '.join(missing)} (kernel log rotated). "
                        f"Recording is unaffected; metadata will say '?'.")
        return warn

    def _run_worker(self, fn, done_cb):
        self._worker_result = None
        self._worker_error = None

        def run():
            try:
                self._worker_result = fn()
            except Exception as e:
                self._worker_error = str(e)
        self._worker = threading.Thread(target=run, daemon=True)
        self._worker.start()
        self._poll_worker(done_cb)

    def _poll_worker(self, done_cb):
        if self._worker is not None and self._worker.is_alive():
            QtCore.QTimer.singleShot(150, lambda: self._poll_worker(done_cb))
            return
        self._worker = None
        if self._worker_error:
            self._log_event(f"ERROR: {self._worker_error}")
        self._prev_counts = {c["dev"]: 0 for c in self.cams}
        done_cb()

    def _started(self):
        if self.rig.mode == "recording":
            self.rec_btn.setEnabled(True)
            self.rec_btn.setChecked(True)
            self.rec_btn.setText("■  STOP")
        else:  # start failed — reopen controls
            self._close_session_files()
            self.rec_btn.setEnabled(True)
            self.rec_btn.setChecked(False)
            self.rec_btn.setText("●  REC")
            self.br_spin.setEnabled(True)
            self.root_edit.setEnabled(True)

    def _stopped(self):
        self._log_event(f"REC STOP frames={self._worker_result}")
        self._close_session_files()
        self.rec_btn.setEnabled(True)
        self.rec_btn.setChecked(False)
        self.rec_btn.setText("●  REC")
        self.br_spin.setEnabled(True)
        self.root_edit.setEnabled(True)
        self.rec_info.setText("idle — last session saved")
        if self._pending_restart:           # stall roll-over: begin the next part
            self._pending_restart = False
            QtCore.QTimer.singleShot(500, self._toggle_rec)

    def _close_session_files(self):
        if self._metrics_f:
            self._metrics_f.close()
            self._metrics_f = None
        if self._events_f:
            self._events_f.close()
            self._events_f = None

    def _log_event(self, msg):
        line = f"{datetime.datetime.now().isoformat(timespec='seconds')} {msg}"
        if self._events_f:
            self._events_f.write(line + "\n")
            self._events_f.flush()
        self.status.showMessage(msg, 5000)

    # ---------- timers ----------
    def _tick_preview(self):
        if self.rig.mode == "recording" and self.cb_lowprev.isChecked():
            return                      # banner handled by _update_banner
        pano_visible = self.tabs.currentIndex() == 1
        for c in self.cams:
            d = c["dev"]
            fr = self.rig.pull_preview(d)          # RGB numpy (h, w, 3) or None
            if fr is None:
                continue
            h, w, _ = fr.shape
            data = fr.tobytes()
            img = QtGui.QImage(data, w, h, w * 3,
                               QtGui.QImage.Format.Format_RGB888).copy()
            self.images[d] = img
            if not pano_visible:
                self.tiles[d].set_image(img)
        if pano_visible:
            self.pano_tab.refresh()

    def _tick_stats(self):
        now = time.monotonic()
        dt = max(now - self._prev_t, 1e-3)
        self._prev_t = now
        total_frames = 0
        for c in self.cams:
            d = c["dev"]
            st = self.rig.live[d]
            if st["count"] < self._prev_counts[d]:      # pipeline was swapped
                self._prev_counts[d] = 0
            fps = (st["count"] - self._prev_counts[d]) / dt
            self._prev_counts[d] = st["count"]
            total_frames += st["count"]
            self.tiles[d].set_stats(fps, st["drops"])
            color = theme.WIDE if c["kind"] == "wide" else theme.NARROW
            warn = "" if 29 <= fps <= 31 else " ⚠"
            drops = (f" <span style='color:#d43f3f'>drops {st['drops']}</span>"
                     if st["drops"] else "")
            self.cam_rows[d].setText(
                f"<span style='color:{color}'>▮</span> cam{d} {c['addr']} "
                f"<span style='color:#8a8a8a'>{fps:5.1f} fps</span>{warn}{drops}")

        s = self.sysmon.sample(self.root_edit.text().strip() or "/")
        self.m_cpu.set(s["cpu_pct"])
        self.m_mem.set(s["mem_used_gb"], f"{s['mem_used_gb']:.1f}/{s['mem_total_gb']:.0f} G")
        self.m_tcpu.set(s["temp_cpu"])
        self.m_tgpu.set(s["temp_gpu"])
        st_total = max(s["disk_free_gb"], 1)
        self.m_disk.bar.setRange(0, 100)
        used_pct = 100 - min(100, s["disk_free_gb"] / 9.15)  # 915G disk
        self.m_disk.set(used_pct, f"{s['disk_free_gb']:.0f} G free")
        self.m_wr.set(s["write_mbps"], f"{s['write_mbps']:.0f} MB/s")
        self._check_stall()
        h = self.rig.health
        if self.rig.mode == "recording" and h:
            pct = 100.0 * h.get("encq", 0) / max(h.get("encq_max", 1), 1)
            self.m_buf.set(pct, f"{h.get('encq',0)}/{h.get('encq_max',0)}")
        else:
            self.m_buf.set(0, "idle")
        ce = s["corr_err"]
        tot_drops = sum(self.rig.live[c["dev"]]["drops"] for c in self.cams)
        self.lbl_csi.setText(
            f"CSI errors this boot: {ce if ce >= 0 else '--'}"
            + (f"   |   <span style='color:#d43f3f'>dropped frames: {tot_drops}</span>"
               if tot_drops else "   |   dropped frames: 0"))
        self.lbl_csi.setTextFormat(Qt.TextFormat.RichText)

        if self.rig.mode == "recording" and not self.rig.transitioning \
                and self.rig.session_dir:
            el = (time.clock_gettime_ns(time.CLOCK_MONOTONIC) - self.rig.rec_start_mono) / 1e9
            size = 0
            try:
                with os.scandir(self.rig.session_dir) as it:
                    size = sum(e.stat().st_size for e in it if e.is_file())
            except (OSError, TypeError):
                pass
            rate_gbh = self.rig.bitrate * len(self.cams) / 8 * 3600 / 1e9
            left_h = s["disk_free_gb"] / max(rate_gbh, 0.01)
            self.rec_info.setText(f"{os.path.basename(self.rig.session_dir)}\n"
                                  f"{size/1e9:.2f} GB · {rate_gbh:.0f} GB/h · "
                                  f"space for {left_h:.1f} h more")
            blink = "#d43f3f" if int(el) % 2 == 0 else "#7a2727"
            self.s_rec.setText(f" ● REC {int(el)//3600:02d}:{int(el)%3600//60:02d}:{int(el)%60:02d} ")
            self.s_rec.setStyleSheet(f"color:{blink}; font-weight:bold;")
            if self._metrics_f:
                self._metrics_f.write(
                    f"{time.clock_gettime_ns(time.CLOCK_MONOTONIC)},{s['cpu_pct']},"
                    f"{s['mem_used_gb']},{s['disk_free_gb']},{s['write_mbps']},"
                    f"{s['temp_cpu']},{s['temp_gpu']},{s['corr_err']},{total_frames}\n")
                self._metrics_f.flush()
            if ce >= 0 and getattr(self, "_corr_at_start", -1) >= 0 and ce > self._corr_at_start:
                self._log_event(f"WARNING: CSI corr_err increased to {ce} during recording")
                self._corr_at_start = ce
        else:
            self.s_rec.setText(" idle ")
            self.s_rec.setStyleSheet("color:#8a8a8a;")
        self.s_info.setText(f"{len(self.cams)} cams · {s['disk_free_gb']:.0f} G free · "
                            f"CPU {s['cpu_pct']:.0f}% · {s['temp_cpu']:.0f}°C")

    STALL_GRACE_S = 5.0        # tolerate a brief hiccup before rolling over

    def _update_banner(self):
        """Single owner of the banner; stall warning outranks the paused note."""
        if self._stall_msg:
            self.banner.setStyleSheet("background:#7a2727; color:#fff; padding:5px 8px;"
                                      "border-radius:3px; font-weight:bold;")
            self.banner.setText(self._stall_msg)
            self.banner.setVisible(True)
        elif self.rig.mode == "recording" and self.cb_lowprev.isChecked():
            self.banner.setStyleSheet("background:#2f3d55; color:#cfe0ff; padding:5px 8px;"
                                      "border-radius:3px;")
            self.banner.setText("Preview paused while recording — "
                                "uncheck in the panel to re-enable")
            self.banner.setVisible(True)
        else:
            self.banner.setVisible(False)

    def _check_stall(self):
        """Camera channels can die mid-recording (CSI error burst). Surface it
        loudly and roll into a fresh session — a dead channel never recovers
        inside the running pipeline."""
        if self.rig.mode != "recording" or self._worker is not None:
            if self.rig.mode != "recording":
                self._stall_msg = None
                self._stall_since = None
            self._update_banner()
            return
        dead = list(self.rig.stalled)
        if not dead:
            self._stall_since = None
            self._stall_msg = None
            self._update_banner()
            return
        devs = [c["dev"] for c in self.cams]
        names = ", ".join(self.cams[devs.index(d)]["addr"] for d in dead if d in devs)
        if self._stall_since is None:
            self._stall_since = time.monotonic()
            self._log_event(f"STALL detected on {names}")
        held = time.monotonic() - self._stall_since
        self._stall_msg = (f"⚠  {len(dead)} camera(s) stopped: {names}"
                           + (f"   — restarting session in {max(0, self.STALL_GRACE_S-held):.0f}s"
                              if self.auto_restart else "   — STOP and restart the session"))
        self._update_banner()
        if self.auto_restart and held >= self.STALL_GRACE_S:
            self._restarts += 1
            self._log_event(f"AUTO-RESTART #{self._restarts}: {names} dead, rolling to a new session")
            self._pending_restart = True
            self._stall_since = None
            self._toggle_rec()              # finalize; _stopped() starts the next

    def _tick_bus(self):
        for e in self.rig.poll_bus():
            self._log_event(f"GST ERROR: {e}")

    # ---------- selftest ----------
    def _selftest_run(self):
        secs = self.selftest["secs"]
        self._st_cycle = 0
        self._st_dirs = []
        self._st_next()

    def _st_next(self):
        if self._st_cycle >= self.selftest["cycles"]:
            self._st_validate()
            return
        self._st_cycle += 1
        print(f"[selftest] cycle {self._st_cycle}: recording {self.selftest['secs']}s")
        self._toggle_rec()
        self._st_arm()

    def _st_arm(self):
        # start the duration timer only once recording has actually begun
        if self._worker is not None:
            QtCore.QTimer.singleShot(300, self._st_arm)
            return
        if self.rig.mode != "recording":
            print("[selftest] FAIL: recording did not start")
            self._st_ok = False
            self.close()
            return
        QtCore.QTimer.singleShot(self.selftest["secs"] * 1000, self._st_stop)

    def _st_stop(self):
        if self._worker is not None or self.rig.mode != "recording":
            QtCore.QTimer.singleShot(300, self._st_stop)
            return
        self._st_dirs.append(self.rig.session_dir)
        self._toggle_rec()
        QtCore.QTimer.singleShot(300, self._st_wait)

    def _st_wait(self):
        if self._worker is not None:
            QtCore.QTimer.singleShot(300, self._st_wait)
            return
        QtCore.QTimer.singleShot(1000, self._st_next)

    def _st_validate(self):
        import csv as _csv
        ok = True
        for sdir in self._st_dirs:
            meta = json.load(open(os.path.join(sdir, "session.json")))
            print(f"[selftest] {os.path.basename(sdir)}: frames={meta['frames']} "
                  f"drops={meta['dropped_frames']}")
            for f in os.listdir(sdir):
                p = os.path.join(sdir, f)
                if f.endswith(".mkv") and os.path.getsize(p) < 100_000:
                    print(f"[selftest] FAIL {f} too small"); ok = False
                if f.endswith(".ts.csv"):
                    rows = sum(1 for _ in open(p)) - 1
                    addr = f.split("_")[1].split(".")[0]
                    if rows != meta["frames"].get(addr, -1):
                        print(f"[selftest] FAIL {f} rows {rows} != frames"); ok = False
            exp = self.selftest["secs"] * FPS
            for a, n in meta["frames"].items():
                if n < exp * 0.9:
                    print(f"[selftest] FAIL {a}: only {n} frames (< {exp})"); ok = False
            # A camera that dies mid-run still passes an absolute threshold, so
            # compare cameras against each other: they are frequency-locked and
            # must finish within ~1% of the best one.
            top = max(meta["frames"].values())
            short = {a: n for a, n in meta["frames"].items() if n < top * 0.99}
            if short:
                print(f"[selftest] FAIL: cameras stopped early vs best ({top}): {short}")
                ok = False
            if not meta.get("captured_vs_encoded_match", True):
                print("[selftest] FAIL: captured != encoded frames"); ok = False
            drops = sum(meta["dropped_frames"].values())
            if drops:
                print(f"[selftest] WARN: {drops} dropped frames "
                      f"({100.0*drops/max(top,1):.3f}%)")
        print("[selftest]", "PASS" if ok else "FAIL")
        self._st_ok = ok
        self.close()

    # ---------- shutdown ----------
    def closeEvent(self, ev):
        for t in (self.t_preview, self.t_stats, self.t_bus):
            t.stop()
        if self._worker is not None:
            self._worker.join(timeout=20)
            self._worker = None
        if self.rig.mode == "recording":
            self.rec_info.setText("finalizing recording…")
            QtWidgets.QApplication.processEvents()
            self.rig.stop_recording()
        self._close_session_files()
        self.rig.shutdown()
        ev.accept()


def main():
    selftest = None
    if "--selftest" in sys.argv:
        i = sys.argv.index("--selftest")
        secs = int(sys.argv[i + 1]) if len(sys.argv) > i + 1 and sys.argv[i + 1].isdigit() else 8
        cycles = 2
        if "--cycles" in sys.argv:
            cycles = int(sys.argv[sys.argv.index("--cycles") + 1])
        selftest = {"secs": secs, "cycles": cycles}

    cams = discover()
    if not cams:
        print("No isx031 cameras found. Check GMSL cables and reboot (no hot-plug).")
        sys.exit(1)
    print(f"cameras: " + ", ".join(f"video{c['dev']}={c['addr']}({c['kind']})" for c in cams))

    app = QtWidgets.QApplication(sys.argv)
    app.setStyleSheet(theme.QSS)
    win = Main(cams, selftest=selftest)
    win.show()

    signal.signal(signal.SIGINT, lambda *_: win.close())
    keepalive = QtCore.QTimer(interval=200, timeout=lambda: None)
    keepalive.start()

    rc = app.exec()
    if selftest:
        sys.exit(0 if getattr(win, "_st_ok", False) else 2)
    sys.exit(rc)


if __name__ == "__main__":
    main()
