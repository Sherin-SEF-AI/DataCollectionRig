# blucap

Camera-only data collection for an NVIDIA Jetson AGX Orin 64 GB carrying six GMSL2
cameras (4 wide + 2 narrow e-con STURDeCAM31, Sony ISX031, 1920×1536 UYVY,
hardware-triggered at 30 fps by the deserializer FPGA).

It records annotation-ready H.265 with per-frame timestamps, verified frame
synchronisation and comprehensive fault diagnostics. It is designed to run unattended on
a commercial fleet vehicle, which shapes every decision in it: **every fault must be
attributable to a camera, a timestamp and a cause**, and a session that is not trustworthy
must say so rather than looking fine.

Built and verified on the target hardware — JetPack 7.2 / L4T R39.2.0, Ubuntu 24.04,
Python 3.12, GStreamer 1.24.2. See [docs/hardware-notes.md](docs/hardware-notes.md) for
the measurements behind the design decisions.

---

## Quickstart

### The short version — `blucap.sh`

[`blucap.sh`](blucap.sh) wraps all the setup, so recording is one command. It
creates the socket and session directories, starts the engine if it is not
already up, waits for the control socket to actually appear, then records.

```bash
./blucap.sh start "route 7 morning"   # engine + recording, from nothing
./blucap.sh stop                      # finalise (engine stays up for the next run)
./blucap.sh gui                       # open the GUI, starting the engine if needed
```

Also: `status`, `watch`, `logs`, `sessions`, `verify [id]`, `doctor [--full]`,
`shutdown` (stop the recording *and* the engine), and `help`.

Simulate mode needs no cameras and runs anywhere:

```bash
BLUCAP_SIM=1 ./blucap.sh start
```

Point it at a different config with `BLUCAP_CFG=/etc/blucap/config.yaml`.

Running `start` twice will not launch a second engine, and `stop` on a stopped
engine exits non-zero rather than pretending to succeed.

### The long version

The rest of this section spells out what `blucap.sh` does, for when you want to
run the pieces yourself. Two ready-to-run configs live in
[examples/](examples/); neither requires installing anything system-wide.

### A. No hardware — simulate mode

Works on any machine. `videotestsrc` + `x264enc` stand in for `v4l2src` + NVENC
with **identical** caps.

```bash
python3 -m venv --system-site-packages .venv     # --system-site-packages is required:
./.venv/bin/pip install -e .                      #   PyGObject is a SYSTEM package
mkdir -p /tmp/blucap-sim

# terminal 1 — the daemon
./.venv/bin/blucap-engine --config examples/simulate.yaml --simulate --socket-group ""

# terminal 2 — the client
./.venv/bin/blucap --config examples/simulate.yaml start --note "first run"
./.venv/bin/blucap --config examples/simulate.yaml status
./.venv/bin/blucap --config examples/simulate.yaml stop
```

To watch fault detection work, restart the engine with injection:

```bash
./.venv/bin/blucap-engine --config examples/simulate.yaml --simulate --socket-group "" \
    --inject-drops front_wide:60 --inject-spread 3000
# then, in another terminal:
./.venv/bin/blucap --config examples/simulate.yaml logs --follow --severity WARN
```

### B. Real cameras on this rig

`examples/hardware-bench.yaml` uses raw `/dev/video0..5` (the `/dev/cam_*`
symlinks only exist after the udev rules are installed) and writes to
`/var/tmp/blucap-sessions`.

```bash
mkdir -p /tmp/blucap-hw /var/tmp/blucap-sessions

./.venv/bin/blucap --config examples/hardware-bench.yaml doctor        # must PASS first
./.venv/bin/blucap-engine --config examples/hardware-bench.yaml --socket-group "" &

./.venv/bin/blucap --config examples/hardware-bench.yaml start --note "bench test"
./.venv/bin/blucap --config examples/hardware-bench.yaml status
./.venv/bin/blucap --config examples/hardware-bench.yaml stop
./.venv/bin/blucap --config examples/hardware-bench.yaml sessions
./.venv/bin/blucap --config examples/hardware-bench.yaml verify <SESSION_ID>
```

Verified output of exactly that sequence:

```
started session 20260731T063405Z-77553e8d
  camera        state    health  fps  fps60  frames  drops  age_ms  seg
  cam0_9_0043   running  OK      30   29.9   1250    0      33      0
  ... (6 cameras, all OK, 0 drops)
stopped ... verdict : CLEAN        verify exit 0
```

The GUI is a client of the same socket and can be started or killed at any
time without affecting a recording:

```bash
./.venv/bin/blucap-gui --config examples/hardware-bench.yaml
```

> `--socket-group ""` is only needed when running from the source tree as your
> own user. After `install.sh` the sockets are owned by group `blucap` and the
> flag is omitted.
>
> Sockets live under `/tmp` because AF_UNIX paths are capped at ~108 bytes; a
> long project path will fail with "AF_UNIX path too long".

### C. Production install

```bash
sudo ./install.sh
blucap doctor --full          # gate the shift on this
sudo systemctl start blucap-engine
```

`install.sh` creates the `blucap` user, installs to `/opt/blucap`, drops
`/etc/blucap/config.yaml`, the udev rules, tmpfiles config and the systemd unit,
and **enables but does not start** the service. It has not been executed on this
machine — see [Install on JetPack 7.2](#install-on-jetpack-72).

---

## Contents

- [Quickstart](#quickstart)
- [Architecture](#architecture)
- [Install on JetPack 7.2](#install-on-jetpack-72)
- [Device mapping](#device-mapping)
- [Full-rig verification](docs/full-rig-verification.md) — six cameras + GNSS + IMU on one
  timebase, measured; and why the cameras are frequency-locked but **not**
  exposure-synchronised
- [Capturing the known-good baseline](#capturing-the-known-good-baseline)
- [Shift workflow](#shift-workflow)
- [Session layout (for annotation teams)](#session-layout-for-annotation-teams)
- [BluCap Studio — reading a session back](#blucap-studio--reading-a-session-back)
- [Log and metric formats](#log-and-metric-formats)
- [Worked example: diagnosing a frame-drop incident](#worked-example-diagnosing-a-frame-drop-incident)
- [Simulate mode](#simulate-mode)
- [Control API](#control-api)
- [Tests](#tests)
- [Design decisions worth knowing](#design-decisions-worth-knowing)

---

## Architecture

Three strictly separated components:

| component | role |
|---|---|
| **`blucap-engine`** | The daemon. Owns every GStreamer pipeline and all session state. systemd `Type=notify`, `WatchdogSec=15`. Serves JSON-RPC 2.0 on `/run/blucap/control.sock` plus an event stream on `/run/blucap/events.sock`. |
| **`blucap`** | Thin CLI client of that socket. |
| **`blucap-gui`** | Thin PyQt6 client of the same socket. |

**Clients never own recordings.** Closing the GUI, losing the SSH session running the
CLI, or killing either one has no effect on a recording in progress.

Alongside these, and touching none of them, is
[**BluCap Studio**](#blucap-studio--reading-a-session-back) (`blucap-studio`,
`blucap-studio-gui`) — the offline reader. It opens recorded sessions strictly read-only and
never talks to the engine socket, so it can run on a workstation with the rig switched off.

### Threading model

Pinned deliberately; do not let it drift.

- One **`GLib.MainLoop` on a dedicated thread** owns all GStreamer bus handling and every
  pipeline state change. State changes can block — `set_state(NULL)` on a wedged
  `v4l2src` can take seconds — so they must never run on the loop answering the control
  socket.
- One **asyncio loop on the main thread** owns the control API, event fan-out, metrics
  sampling and the health state machine.
- GStreamer → asyncio: frozen messages via `call_soon_threadsafe`.
  asyncio → GStreamer: work queued via `GLib.idle_add`.
- No shared mutable state across the boundary. No Qt anywhere in the engine.

The systemd watchdog is pinged **from the asyncio loop**. That is the point: if the loop
stalls, the pings stop, systemd restarts the engine, and the next start detects and closes
out the orphaned session.

---

## Install on JetPack 7.2

PyGObject and the NVIDIA-patched GStreamer stack are **system packages** — pip cannot
provide them.

```bash
sudo apt install -y \
    python3-gi python3-venv v4l-utils \
    gir1.2-gstreamer-1.0 gir1.2-gst-plugins-base-1.0 \
    gstreamer1.0-plugins-good gstreamer1.0-plugins-bad gstreamer1.0-tools

sudo ./install.sh
```

`install.sh` is idempotent and:

- creates the system user/group `blucap`, in group `video`;
- installs into `/opt/blucap` using a venv created with **`--system-site-packages`**
  (required — the venv must see the system PyGObject);
- installs `/etc/blucap/config.yaml` only if absent (never clobbers a live config);
- installs the udev rules, tmpfiles config and systemd unit;
- creates `/data/sessions` and `/var/log/blucap`;
- **enables but does not start** the service — start it after `doctor` passes.

```bash
blucap doctor            # confirm the rig is healthy
sudo systemctl start blucap-engine
```

---

## Device mapping

Six stable symlinks are created by `/etc/udev/rules.d/99-blucap-cameras.rules`:

```
/dev/cam_front_wide  /dev/cam_front_narrow  /dev/cam_left
/dev/cam_right       /dev/cam_rear_wide     /dev/cam_rear_narrow
```

The rules match on `ATTR{name}` — the I²C bus-address string on the `video4linux`
device:

```
SUBSYSTEM=="video4linux", ATTR{name}=="vi-output, isx031 9-0043", \
    SYMLINK+="cam_front_wide", GROUP="video", MODE="0660"
```

**Do not use the bus path.** `platform:tegra-capture-vi:0` is shared by `/dev/video0` and
`/dev/video1`, so a rule keyed on it binds two cameras to one symlink. Discover the
attribute with:

```bash
udevadm info -a -n /dev/video0 | grep 'ATTR{name}'
#   ATTR{name}=="vi-output, isx031 9-0043"
```

> **The shipped mapping is address-ordered and UNVERIFIED.** Which physical camera sits at
> which I²C address must be confirmed on each vehicle, and wide vs narrow cannot be read
> from V4L2 at all — the STURDeCAM31 variants present an identical sensor. Follow the
> one-camera-at-a-time procedure in [docs/device-mapping.md](docs/device-mapping.md)
> before the first shift.

---

## Capturing the known-good baseline

`doctor` compares the live software stack against a recorded baseline and the engine
refuses to start on a mismatch unless `--force` is given (which is logged as a WARN
incident and recorded in the manifest). Capture it on a rig that has passed acceptance:

```bash
sudo blucap doctor --full --capture-baseline --note "post-acceptance, unit 07"
```

```
captured known-good baseline to /etc/blucap/baseline.json
  l4t_release          R39.2.0
  kernel_release       6.8.12-1021-tegra
  gstreamer_version    1.24.2
  camera_driver        isx031_camera
```

With `--full` it also records each camera's **frame period**, which future `doctor --full`
runs compare against. Only period is baselined — arrival *phase* is not reproducible
across restarts on this hardware, and baselining it produces false failures. See
[hardware-notes §6](docs/hardware-notes.md#6-inter-camera-synchronisation-rate-locked-phase-arbitrary).

---

## Shift workflow

```bash
blucap doctor --full || exit 1        # refuse to start a shift on a bad rig
blucap start --note "route 7 morning"
blucap status --watch                 # live dashboard (Ctrl-C to leave; recording continues)
blucap stop
blucap verify 20260731T054125Z-6be73fb0   # non-zero exit if the data is not usable
```

Every command supports `--json` and returns a meaningful exit code:

| code | meaning |
|---|---|
| 0 | success / clean |
| 1 | general failure (including `doctor` FAIL) |
| 2 | usage or configuration error |
| 3 | `verify`: session tainted |
| 4 | `verify`: session failed a threshold |
| 5 | `verify`: session unreadable |
| 6 | engine unavailable |

`doctor --full` additionally runs a **10 s live capture on all six cameras** and reports
measured frame period and inter-camera spread — this is what catches a trigger regression
*before* a shift rather than after eight hours of unusable data:

```
PASS  trigger_lock  6 cameras locked to the 33333 us trigger (all within 22 ppm,
                    mutual disagreement 9 ppm, spread 22357 us < one 33333 us frame)

camera        frames   fps    period_us  ppm  gaps
cam0_9_0043   312/300  30.00  33333.5    +14  2
cam1_9_0044   364/300  30.00  33333.7    +22  2
...
```

`blucap logs` reads the operational event log, live or historical:

```bash
blucap logs --follow --severity WARN
blucap logs --session 20260731T054125Z-6be73fb0 --category camera.frame_drop --camera cam3_9_0046
blucap logs --since 10m --json | jq 'select(.severity=="ERROR")'
```

---

## Session layout (for annotation teams)

```
/data/sessions/20260731T054125Z-6be73fb0/
├── manifest.json          # the one file to read first: config, versions, camera map,
│                          #   clock trust, segments, totals, incidents, tainted ranges, verdict
├── events.ndjson          # every operational fault and state change, one JSON per line
├── metrics.jsonl          # 2 s system + per-camera samples
├── sync_health.jsonl      # 1 Hz spread statistics
├── sync_report.json       # the verification verdict (also written by `blucap verify`)
├── engine.log
└── cam_front_wide/
    ├── cam_front_wide_00000.mp4          # fragmented MP4, 1 s fragments
    ├── frames_cam_front_wide_00000.csv   # per-frame timestamps for that segment
    └── ...
```

**Read `manifest.json` first.** Its `verdict` is `clean`, `tainted` or `failed`, and
`tainted_ranges` gives the exact wall-clock windows to exclude.

### Per-frame sidecars

```csv
frame_idx,v4l2_sequence,pts_ns,mono_ns,real_ns
0,0,390734556,77146573040137,1785474587781478427
1,1,424068223,77146606373804,1785474621115145094
```

| column | meaning |
|---|---|
| `frame_idx` | engine-assigned index, counts *received* buffers |
| `v4l2_sequence` | the driver's own frame counter (`GstBuffer.offset`) — a gap here is a frame the driver lost |
| `pts_ns` | GStreamer presentation timestamp |
| `mono_ns` | `CLOCK_MONOTONIC` at capture — **authoritative for inter-camera timing** |
| `real_ns` | `CLOCK_REALTIME` — only as trustworthy as `manifest.clock.trust_at_start` says |

### Clock trust

A GNSS receiver may be attached (see **Serial sensors**), but it **never disciplines
the system clock**: without a PPS line, GNSS time arrives inside a USB message carrying
an unmeasured, strictly positive latency of order tens of milliseconds. It is recorded
and *modelled*, never used to set the clock. `manifest.json` records the trust level
explicitly, and the note adapts to what the session actually had:

```json
"clock": {
  "note": "A GNSS receiver is attached and its navigation epochs are recorded, but NO
           PPS signal is wired and CLOCK_REALTIME was never disciplined from it: GNSS
           time reaches this host only over USB, so the absolute offset it implies
           carries an unmeasured, strictly positive transport latency of order 10 ms.
           See sensors.<id>.time_fit for the measured relationship between each
           sensor's own counter and CLOCK_MONOTONIC, with its stated uncertainty.
           CLOCK_MONOTONIC (mono_ns) is authoritative for inter-camera and
           cross-sensor synchronisation. CLOCK_REALTIME (real_ns) is only as
           trustworthy as 'trust_at_start' and the samples below indicate.",
  "trust_at_start": "synchronized",
  "ever_unsynchronized": false
}
```

### MCAP export

```bash
blucap export-mcap 20260731T054125Z-6be73fb0
```

Remuxes the existing H.265 with **no re-encode** into one MCAP per session:
`foxglove.CompressedVideo` on `/camera/<id>`, `log_time` taken from the sidecar's
`real_ns`, and a metadata record embedding `manifest.json` and `sync_report.json`. Opens
directly in Foxglove Studio.

Access units are paired to sidecar rows **by PTS, not by index** — the recording branch
uses a leaky queue so a slow encoder drops buffers rather than back-pressuring `v4l2src`,
and index pairing would shift every subsequent timestamp by one frame after any such drop.

---

## BluCap Studio — reading a session back

The engine writes sessions; `blucap-gui` watches one being recorded. **Studio** is the
offline tool that reads them: synchronised multi-camera playback, sensor graphs, frame-sync
diagnostics, a perception stack and an edge-case miner, in a Blender-styled PyQt6 window.

```bash
blucap-studio sessions                                # what is on disk, with verdicts
blucap-studio-gui                                     # then File ▸ Open Whole Session…
blucap-studio extract 2d8f5685 -o ~/data/win -n 1000  # or cut a window out
blucap-studio-gui ~/data/win                          # and open that
```

### Two ways in

**Whole session, played in place** (`File ▸ Open Whole Session…`, `Ctrl+Shift+O`).
Nothing is extracted; the H.265 is decoded on demand. A 44-minute six-camera
session opens as 79,802 instants with all 265,843 IMU samples and 13,287 GNSS
epochs on the same timeline.

**Extracted window** (`blucap-studio extract`). A fixed set of stills, so
scrubbing is instant and the dataset is portable and checksummed. Use this for a
stretch you intend to study closely, annotate or hand to someone else.

Both present identically; only the source of pixels differs.

### Playback

Position is driven by the **wall clock**, never by counting frames. Frames that
cannot be decoded in time are dropped rather than queued, so the GNSS and IMU
readouts always belong to the picture on screen. Measured drift over a 10-second
play is 7-9 ms.

Measured on this Orin, decoding 1920x1536 H.265:

| layout | display rate | notes |
|---|---|---|
| single camera | **30 fps** | true realtime, no dropped frames |
| 2 × 3 grid | ~17 fps | focused camera every frame, other five every sixth |
| montage | ~12 fps | |

Six-way realtime would need 180 decodes a second; software decode on this
machine sustains about 110, and skipping does not help because H.265 must decode
the frames it skips anyway. So the focused view is kept smooth and the
surrounding tiles refresh more slowly — each still labelled with its own true
capture time. The hardware decoder reaches 438 fps across six streams but cannot
seek (OpenCV's GStreamer backend refuses both `POS_FRAMES` and `POS_MSEC` on
these files), so it is not used.

First open of a session parses 270 sidecar CSVs and 279,000 sensor rows, about
14 seconds; the parsed index is cached as a single `.npz` keyed by the newest
sidecar's mtime, so re-opening takes about 2.5 seconds. Both happen on a worker
thread behind a progress bar. `blucap.studio.data.live.clear_index_cache()`
discards it.

### Extraction

`extract` decodes a contiguous window into a portable, checksummed directory. It reads only
the segments the window touches — a 1000-frame window is 12 mp4 files, ~2.2 GB, out of a
47 GB session. Omit `--start` and it picks the window for you, scoring candidates on GNSS
speed and fix quality so you do not get the ten minutes the vehicle spent parked.

```
<out>/frames/<camera>/<camera>_<frame_idx>.jpg
<out>/index/frames.csv        camera, frame_idx, mono_ns, real_ns, segment, frame_in_segment
<out>/index/sync_groups.csv   per instant: each camera's file, frame and offset_us, + spread
<out>/index/imu.csv  gnss.csv  clipped to the window
<out>/index/manifest.json     provenance, sync statistics, pairing issues
<out>/CHECKSUMS.sha256
```

Three correctness rules are enforced rather than assumed:

* **Frames are selected by `mono_ns`, never by index.** The cameras free-run, so equal
  indices across cameras can be most of a frame period apart.
* **Segments are walked from frame zero**, not seeked, so the *k*-th decoded frame provably
  is the *k*-th sidecar row.
* **`trun` sample count is checked against sidecar row count** for every segment touched, and
  a mismatch is reported with whether it actually falls inside the extracted range.

Note that `manifest.json`'s `segments[].frames` is **zero on every segment** and its
`first_frame_idx` is offset from the sidecar's own `frame_idx` by 30. The sidecars are
authoritative; Studio indexes off them exclusively.

### What the sync inspector is for

The Sync tab plots each camera's measured offset over time against the six-way spread
distribution, with an **unwrap to ±½ frame** toggle. Nearest-neighbour matching aliases:
when a camera's phase sits near the half-frame boundary its matched offset jumps a whole
frame period, which reads as violent jitter until it is unwrapped. On the reference session
the unwrapped view shows each camera holding a stable median offset — `left` at −13.8 ms sits
nearest the boundary, which is why it wraps most.

### Perception

Optional, and every model degrades to a disabled toggle rather than blocking the app.

| | |
|---|---|
| Detection | YOLO-family ONNX, 8 classes, distilled on Bengaluru dashcam footage. ~43 ms/frame. |
| Drivable area | PIDNet-S, 8 collapsed classes. **Partially-trained checkpoint (≈0.42 mIoU) trained on IDD 1024×512 rectilinear** — these cameras are 128.7° fisheye, so treat it as indicative. |
| Lane markings | **Classical** (top-hat + Hough), not a model. No pretrained lane ONNX was obtainable; a highway-trained model on fisheye city video would invent confident, wrong lanes. |
| Depth | MiDaS v2.1 small. **Relative inverse depth, unknown scale** — larger is nearer, and it cannot be made metric. |

Inference goes through **TensorRT**, because on JetPack aarch64 `onnxruntime` ships CPU-only
and PyTorch's published CUDA builds exclude Orin's `sm_87`. Engines are always rebuilt from
ONNX and cached under `~/.cache/blucap-studio/engines` — every prebuilt `.engine` on a typical
rig was serialised by a different TensorRT and will not deserialise. The first build of a
model takes several minutes and runs on a worker thread.

Segmentation evaluates only the top 75% of the frame by default. Below that is bonnet and
windscreen, and the windscreen carries a bright mirror image of the whole scene: including it
drops the measured drivable fraction from 19.6% to 8.2%, because the reflected street is
confidently segmented as vehicles sitting where the road should be. Excluded pixels are
marked *not evaluated*, never given a class.

**No camera calibration exists for this rig** — no intrinsics, no extrinsics, no mounting
angles. Every overlay is therefore image-space, and Studio offers no bird's-eye or
ground-plane projection.

### Edge-case miner

Ranks instants against the window's own distribution, so it needs no per-session tuning:
braking, acceleration, swerve and road shock from the IMU; speed change, heading change and
fix degradation from GNSS; and camera spread. Enabling overlays and running a sweep adds
object crowding, vulnerable-road-user proximity, drivable-area collapse and marking loss.

Two scoring choices worth knowing. Scoring is **one-sided** — every signal is "high is
unusual", so a two-sided score would flag the *best*-synchronised frames as anomalies. And
camera spread is scored against **one frame period** rather than its own distribution:
because the cameras free-run, almost every instant sits within a few hundred microseconds of
the same ~22 ms spread, so its MAD is nearly zero and robust-z gave an ordinary frame a score
of 474, burying every inertial signal beneath it.

### Install

```bash
pip install -e ".[studio]"        # PyQt6; numpy and OpenCV come from the system
pip install -e ".[studio-gpu]"    # cuda-python, for TensorRT inference
```

`numpy` and `cv2` are deliberately not declared: on JetPack the only OpenCV with **both**
FFMPEG and GStreamer enabled is the apt `python3-opencv`, and a pip wheel installed over it
would shadow it with a build that cannot open these fragmented-MP4 files through NVDEC. The
venv uses `--system-site-packages` for exactly this reason. TensorRT is likewise a system
package.

---

## Serial sensors (IMU and GNSS)

Optional. Both default to `enabled: false`, so a camera-only rig is unaffected.

| | |
|---|---|
| IMU | Xsens MTi-1 series over FTDI. XBus / MTData2. |
| GNSS | u-blox NEO-F9P over USB CDC-ACM. UBX, NMEA disabled at open. |

Enable them in `config.yaml` (the reference file carries a fully commented block),
install `packaging/99-blucap-sensors.rules`, and make sure the service user is in
`dialout` — the unit ships `SupplementaryGroups=video dialout`.

### What lands on disk

```
<session>/
  imu0/     imu_imu0_00000.csv      imu0_00000.xbus     # parsed + verbatim bytes
  gnss0/    gnss_gnss0_00000.csv    gnss0_00000.ubx
  sensor_health.jsonl                                   # clock fit, once per second
```

Sidecars rotate on `storage.segment_seconds`, independently of the camera segments:
those are keyframe-aligned and differ per camera by tens of milliseconds, so binding to
one would make the sensor layout depend on that camera's GOP structure. The manifest
records each file's true first and last timestamp, so the correspondence with video is
measured rather than assumed.

### Timing without PPS

Every sample carries `mono_ns` and `real_ns`, stamped by the same two calls in the same
order as the camera pad probe — so a sensor sample and a camera frame sit on one
timebase and are directly comparable.

Arrival time alone is not good enough to date an IMU sample. The FTDI bridge ships with
`latency_timer = 16 ms`, longer than one sample period at 100 Hz. The engine therefore
fits each device's own counter (Xsens `SampleTimeFine` at 10 kHz, GNSS `iTOW`) against
`CLOCK_MONOTONIC`, and publishes the fit **as a time series**, never baked into a sample
row — see `blucap/sensors/timefit.py` for why, including the measurement showing the
drift is genuinely time-varying.

Measured on this rig, 100 Hz over 40 s:

| `latency_timer` | residual p50 | p95 |
|---|---|---|
| 16 (factory default) | 26.160 ms | 52.553 ms |
| **1 (udev rule)** | **0.466 ms** | **1.050 ms** |

Nothing is ever disciplined from GNSS. Without PPS its absolute offset carries an
unmeasured, strictly positive USB latency, so `offset_ns` is reported with
`offset_is_upper_bound: true` and the drift — which is unbiased, because a constant
latency cancels out of a slope — is reported with a distribution-free confidence
interval.

> `/dev/pps0` on this host is `pps-ktimer`, the kernel's *software* 1 Hz source. Any
> real PPS integration must read `/sys/class/pps/*/name` and refuse `ktimer`.

### Failure policy

`required: false` (the default) means a missing or unplugged sensor logs `sensor.absent`
at WARN and the cameras keep recording — a loose USB plug must not cost a drive. Set
`required: true` and preflight blocks the session, exactly like a missing camera. A
mid-session drop opens a manifest tainted range, starts a new `fit_epoch` so no fit ever
spans a device reset, and the reader reconnects on its own.

Preflight also checks the link budget: at a measured 54 B/sample and 10 bits/byte,
400 Hz needs 188 % of a 115200 link, and the device does not report over-running it — it
just stops delivering samples. That check names both numbers and refuses to start.

## Log and metric formats

### `events.ndjson`

One JSON object per line:

```json
{"schema_version":1,"ts_real_ns":1785474898397654321,"ts_mono_ns":77146573040137,
 "severity":"WARN","category":"camera.frame_drop","camera_id":"cam3_9_0046",
 "session_id":"20260731T054125Z-6be73fb0","seq":412,
 "details":{"expected_seq":299,"got_seq":300,"gap_size":1,"frame_idx":295,"segment":0,
            "running_drop_total":5,"source":"seq_gap","startup_settling":false}}
```

Categories and their mandatory `details` keys:

| category | details |
|---|---|
| `camera.frame_drop` | `expected_seq`, `got_seq`, `gap_size`, `frame_idx`, `segment`, `running_drop_total`, `source` (`seq_gap` \| `count_shortfall` \| `encoder_backlog`) |
| `camera.stall` | `ms_since_last_frame`, `action` (`restart` \| `disable`), `restart_count` |
| `camera.pipeline_error` | `source`, `code`, `message`, `debug` |
| `camera.restart` | `outcome`, `downtime_ms` |
| `camera.disabled` | `reason`, `total_frames_recorded` |
| `sync.spread_warn` / `sync.spread_fail` | `slot_mono_ns`, `spread_us`, `per_camera_ts` |
| `sync.trigger_anomaly` | `expected_period_us`, `observed_period_us`, `deviation_ppm` |
| `disk.warn` / `disk.critical` | `free_gb`, `write_MBps`, `est_minutes_left` |
| `thermal.warn` / `thermal.critical` | `zone`, `temp_c`, `threshold` |
| `system.throttle` | `clocks`, `reduction` |
| `clock.sync_lost` / `clock.sync_regained` | `offset`, `source` |
| `engine.state` | `old`, `new`, `cause` |
| `session.start` / `session.stop` / `session.tainted_range` | `start_ns`, `end_ns`, `cameras`, `reason` |

Every event is mirrored to journald at matching severity, so
`journalctl -u blucap-engine -p warning` shows exactly the operational faults:

```bash
journalctl -u blucap-engine -p warning -f
```

### `metrics.jsonl` (2 s samples)

```json
{"schema_version":1,"ts_real_ns":...,"per_camera":{"cam0_9_0043":{"fps_1s":30.0,
 "fps_60s":30.01,"drops_total":0,"last_frame_age_ms":7.0,"spread_us_last":215}},
 "cpu_util_pct":31.5,"gpu_util_pct":42.0,"encoder_util_pct":null,"emc_util_pct":null,
 "ram_used_mb":12160.0,"thermal":{"tj-thermal":55.1,"cpu-thermal":55.1},
 "disk":{"free_gb":675.1,"est_minutes_left":642},"clock_synced":true}
```

> `encoder_util_pct` and `emc_util_pct` are **always `null` on L4T R39** — this JetPack's
> tegrastats emits no `NVENC` or `EMC_FREQ` field, verified under active hardware encode.
> They are never fabricated. If tegrastats is missing or unparseable the collector emits
> exactly one `metrics.degraded` WARN and falls back to sysfs/procfs.

---

## Worked example: diagnosing a frame-drop incident

A session comes back with `verdict: FAILED`. Here is the full path from verdict to root
cause, using only the recorded artefacts.

**1. Start with `verify`.** It recounts frames from the sidecars rather than trusting the
engine's bookkeeping, so a disagreement is itself a finding.

```
$ blucap verify 20260731T045448Z-2801fa4d

  camera      frames  sidecar  drops  seq_gap  shortfall  fps    off_us  rst  health
  front_wide  1917    1917     67     32       35         29.52  0       0    DEGRADED
  left        1799    1799     35     0        35         30.02  12495   0    DEGRADED

drop events (38, first 15):
  2026-07-31T04:54:50.397654Z  front_wide  seg=-  gap=1  seq_gap
  2026-07-31T04:54:52.397883Z  front_wide  seg=0  gap=1  seq_gap
  2026-07-31T04:54:54.397819Z  front_wide  seg=0  gap=1  seq_gap

FAIL  inter-camera spread exceeded the fail threshold (10000 us) in 60 of 60 samples
verdict  : FAILED
```

`front_wide` has 32 `seq_gap` drops; the others have none. `seq_gap` means the **driver**
lost the frames — its own sequence counter skipped.

**2. Get the exact events.**

```
$ blucap logs --session 20260731T045448Z-2801fa4d \
              --category camera.frame_drop --camera front_wide

04:54:50.397 WARN camera.frame_drop front_wide expected_seq=59  got_seq=60  gap_size=1 running_drop_total=1
04:54:52.397 WARN camera.frame_drop front_wide expected_seq=119 got_seq=120 gap_size=1 running_drop_total=2
04:54:54.397 WARN camera.frame_drop front_wide expected_seq=179 got_seq=180 gap_size=1 running_drop_total=3
04:54:56.397 WARN camera.frame_drop front_wide expected_seq=239 got_seq=240 gap_size=1 running_drop_total=4
```

The signature is decisive: **exactly one frame lost every 60 frames**, on one camera only,
perfectly periodic (2.000 s apart). A marginal GMSL link produces bursty, irregular loss;
a periodic single-frame loss on one channel is a systematic effect, not noise.

**3. Confirm the escalation was justified.** The health machine records its arithmetic:

```
$ blucap logs --session ... --category engine.state --camera front_wide

04:54:58.397 WARN engine.state front_wide old=WARN new=DEGRADED cause=drop_rate_critical
  drops_60s=5 frames_60s=296 expected_frames_60s=301 drop_rate_60s=0.0166
  drop_warn_rate=0.001 drop_degraded_rate=0.01
```

1.66 % over the trailing 60 s, against a 1 % DEGRADED threshold. The transition is
correct, and you can check it by hand.

**4. Rule out a system cause with `metrics.jsonl`.**

```bash
$ jq -r '[.ts_real_ns, .cpu_util_pct, .encoder_util_pct,
          .thermal["tj-thermal"], .disk.free_gb,
          .per_camera.front_wide.fps_1s] | @tsv' metrics.jsonl | head -5
1785474890  26.4  null  50.2  677.7  30
1785474892  27.1  null  50.4  677.7  30
1785474894  26.9  null  50.3  677.7  29
```

CPU 27 %, `tj` 50 °C (warn is 85), disk 677 GB free, and fps holding at 30 — the host was
not thermally throttled, not out of disk and not CPU-starved. Combined with the loss being
confined to one camera, that eliminates every system-wide explanation and points at that
camera's link or driver path.

> `encoder_util_pct` is `null` here. That is not missing data — L4T R39 does not report it
> (see above). It is recorded as `null` rather than 0 precisely so this step cannot mislead.

**5. Check whether the sync failure is related.** It is not:

```
$ blucap logs --session ... --category sync
04:54:54.348 ERROR sync.spread_fail spread_us=12588.055
  per_camera_ts={"front_wide":76211983267978,"left":76211995856033}
```

One `spread_fail` at session start, not 32 correlated events — a separate condition
(here, simulate mode's free-running sources; on real hardware, see
[hardware-notes §6](docs/hardware-notes.md#6-inter-camera-synchronisation-rate-locked-phase-arbitrary)).

**Conclusion.** One camera, periodic single-frame loss at the driver level, no host-level
cause, unrelated to synchronisation. Next step is that camera's GMSL link and deserializer
channel — reseat the coax, then `blucap doctor --full` and compare `gaps` per camera.

*(This session was produced with `--inject-drops front_wide:60`, so the "root cause" is
known: exactly one frame withheld in every 60. The injection withholds the observation at
the pad probe, leaving a genuine v4l2 sequence gap, so the entire diagnosis above ran
through the production detection path — not a test-only branch.)*

---

## Simulate mode

The whole system runs on a non-Jetson developer machine:

```bash
blucap-engine --config ./config.yaml --simulate \
    --inject-drops front_wide:60 --inject-spread 3000
```

`videotestsrc` replaces `v4l2src` and `x264enc` (H.264) replaces the NVIDIA H.265 encoder,
with **identical caps** (`1920×1536 UYVY 30/1`) so the same negotiation is exercised. The
substitution is a single switch (`encoder_profile()`), not a duplicated pipeline, so
everything downstream — probes, segment accounting, drop detection, sync, health,
watchdogs, reports — is the production code. The manifest records the substitution.

Fault injection withholds the frame *observation* at the pad probe while the buffer still
flows to the encoder, producing a real v4l2 sequence gap that the production detector
finds. `--inject-spread` skews reported monotonic timestamps to drive the sync monitor.

> **Simulate cannot demonstrate hardware synchronisation.** `videotestsrc` instances are
> free-running with no common trigger, so simulate sessions show a genuine steady
> inter-camera offset. That is honest behaviour, not a bug.

---

## Control API

JSON-RPC 2.0 over `/run/blucap/control.sock` (0660, group `blucap`), one object per line.

| method | returns |
|---|---|
| `start(note?, cameras?)` | session id |
| `stop()` | session summary |
| `status()` | health tree, per-camera stats, disk, temps, clock, session, uptime |
| `sessions(limit?)` / `verify(session_id)` / `doctor(full?)` / `rm(session_id, confirm)` | |
| `export_mcap(session_id, cameras?, output?)` | export result |
| `metrics_window(seconds)` | in-memory ring buffer for charts |
| `inject(camera?, drop_one_in?, spread_us?)` | fault injection state |
| `thumbnails(camera, enabled)` | preview toggle |
| `subscribe()` | where to connect for events |

Connecting to `/run/blucap/events.sock` **is** the subscription — newline-delimited JSON
carrying every event, a `status` frame every 2 s, and `thumbnail` frames for any camera
with previews enabled. A client that stops reading is disconnected rather than allowed to
apply back-pressure toward the recording path.

---

## Tests

```bash
./.venv/bin/python -m pytest tests/ -q
```

Unit coverage: config validation, sidecar writer, seq-gap detection, slot grouping and
spread maths, health transitions, the tegrastats parser (against captured JetPack 7.x
lines, plus a graceful-degrade path), event schema round-trip, the `sd_notify` writer and
clamp detection.

Two regressions are pinned because both failed **silently** — no error, healthy-looking
cameras, and an unusable or empty recording:

- `test_splitmuxsink_sets_async_finalize_true` — without it, `fragment-duration` is
  ignored and a power-cut file yields **0** recoverable frames instead of 68 of 120.
- `test_gated_thumbnail_sink_is_async_false` — without it, the closed preview valve stalls
  the pipeline and **no video is written at all** while the source pad reports 1842 frames.

The crash test SIGKILLs the engine mid-segment and asserts the partial fragmented MP4
still decodes (30 frames recovered from a segment that was never finalised) and that a
restarted engine closes out the orphaned session with `reason=engine_restart` and a taint.

---

## Design decisions worth knowing

**Config is read once, at engine start.** Changing `/etc/blucap/config.yaml` requires
`systemctl restart blucap-engine`. The encoder settings and camera map are snapshotted
into every manifest, and a mid-session change would invalidate that record. Unknown keys
are errors reported with their exact dotted path.

**Encoding is irreversible, so settings are part of the product.** Bitrate (25 Mbps CBR),
1 s GOP, the exact element chain and any simulate substitution are all recorded in the
manifest.

**The recording queue leaks downstream, deliberately.** If the encoder or disk stalls,
buffers are dropped there rather than back-pressuring `v4l2src` — back-pressure at the
source would disturb the hardware trigger cadence for *every* camera, turning one
camera's problem into six. Frames lost that way are counted separately as
`encoder_backlog` and included in the drop total, because a frame that never reached the
video is just as absent as one the driver lost.

**A disabled camera stays disabled for the session.** Silently re-enabling it mid-session
would produce a gap the annotation team cannot see in the data.

**Startup drops are recorded but not counted against the verdict.** The GMSL2 link loses
2 frames while locking, every time. They appear in `events.ndjson` at INFO with
`startup_settling: true`; counting a deterministic artefact as a fault would mark every
session tainted. Set `detection.startup_settle_ms: 0` to account for them like any other
loss.

**Nothing is ever fabricated.** A metric this platform does not report is `null`, not 0 —
`encoder_util_pct`, `emc_util_pct`, the unreadable `cv*-thermal` zones and the offset from
systemd-timesyncd all follow this rule. `verify` recounts frames from the sidecars
independently and reports any disagreement with the manifest rather than trusting it.
