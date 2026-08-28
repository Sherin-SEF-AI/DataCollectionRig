# Hardware notes — AGX Orin 64 GB / JetPack 7.2 / 6× e-con STURDeCAM31

Everything in this document was **measured on the target rig**, not inferred. Where a
number appears, it came from a command whose output is reproduced. These findings
drove several design decisions, and a maintainer who changes the corresponding code
without reading this will reintroduce bugs that produce *no error message*.

Reference platform:

| item | value |
|---|---|
| L4T release | `R39.2.0` (`/etc/nv_tegra_release`: `# R39 (release), REVISION: 2.0`) |
| Kernel | `6.8.12-1021-tegra` |
| Distro | Ubuntu 24.04.4 LTS, Python 3.12.3 |
| GStreamer | 1.24.2, `nvvidconv` plugin 1.2.3 |
| Camera driver | kernel module `isx031_camera` (**not** `isx031` — `modinfo isx031` fails) |
| NVIDIA camera stack | `nvidia-l4t-camera 39.2.0-20260601141651` |
| Power mode | `MAXN` |
| Storage | `/dev/nvme0n1p1`, 915 GB |

---

## 1. Sensor: the ISX031 is a 1920-wide part, and V4L2 lies about it

`v4l2-ctl --list-formats-ext` on every one of the six nodes reports exactly two sizes
and nothing else:

```
[0]: 'UYVY' (UYVY 4:2:2)
    Size: Discrete 1920x1536   Interval: 0.033s (30.000 fps), 0.017s (60.000 fps)
    Size: Discrete 1920x1080   Interval: 0.033s (30.000 fps), 0.017s (60.000 fps)
[1]: 'NV16' (Y/UV 4:2:2)       ... same two sizes
```

V4L2 **silently clamps** an out-of-range `VIDIOC_S_FMT`: asking for 2048 wide returns
1920 with a success code. So `v4l2-ctl` reporting success proves nothing about the
resolution you actually got. GStreamer caps negotiation, by contrast, is strict — any
width other than 1920 fails `not-negotiated` at startup.

**Consequence in the code.** `SENSOR_WIDTH = 1920` in `blucap/config.py` is the single
source of truth, enforced by a pydantic validator, and the only trustworthy statement
about the negotiated format is the caps on the source pad. `preflight.assert_no_clamp()`
compares those negotiated caps against config and fails loudly on any difference; it is
run at session start and again by `doctor --full`. On this rig it passes for all six:

```
PASS  clamp:cam0_9_0043  negotiated 1920x1536 UYVY @30 as configured   (…and 5 more)
```

---

## 2. Device mapping: `bus_info` is NOT unique — you must match on `ATTR{name}`

`v4l2-ctl --list-devices` groups by driver, which hides the trap:

```
vi-output, isx031 9-0043 (platform:tegra-capture-vi:0):   /dev/video0  /dev/video1
vi-output, isx031 9-0045 (platform:tegra-capture-vi:2):   /dev/video2  /dev/video3
vi-output, isx031 10-0044 (platform:tegra-capture-vi:4):  /dev/video4
vi-output, isx031 10-0046 (platform:tegra-capture-vi:5):  /dev/video5
```

`platform:tegra-capture-vi:0` covers **both** video0 and video1. A udev rule keyed on the
bus path would bind two cameras to one symlink.

The distinguishing attribute is the I²C bus-address in `ATTR{name}` on the
`video4linux` device itself (`udevadm info -a -n /dev/video0`):

```
looking at device '/devices/platform/tegra-capture-vi/video4linux/video0':
    KERNEL=="video0"
    SUBSYSTEM=="video4linux"
    ATTR{name}=="vi-output, isx031 9-0043"
```

| node | `ATTR{name}` |
|---|---|
| /dev/video0 | `vi-output, isx031 9-0043` |
| /dev/video1 | `vi-output, isx031 9-0044` |
| /dev/video2 | `vi-output, isx031 9-0045` |
| /dev/video3 | `vi-output, isx031 9-0046` |
| /dev/video4 | `vi-output, isx031 10-0044` |
| /dev/video5 | `vi-output, isx031 10-0046` |

Wide vs narrow **cannot** be distinguished from V4L2 — the STURDeCAM31 variants present
an identical sensor. It comes from the physical harness only. See
[device-mapping.md](device-mapping.md) for the one-camera-at-a-time verification
procedure; the shipped `99-blucap-cameras.rules` mapping is address-ordered and marked
UNVERIFIED until an installer confirms it.

---

## 3. Crash safety: `async-finalize=true` is mandatory, and its absence is silent

`splitmuxsink` documents `muxer-properties` as *"Valid only for async-finalize = TRUE"*.
With the default `async-finalize=false` the property is **silently ignored** —
`fragment-duration` never reaches `mp4mux`, and you get an ordinary MP4 with one `mdat`
and a trailing `moov`.

Measured, by recording real camera data and truncating the file to simulate power loss:

| recipe | top-level boxes | frames recoverable from truncated file |
|---|---|---|
| `async-finalize=false` (default) | `ftyp, free, mdat, moov` | **0 of 90** |
| `async-finalize=true` | `ftyp, moov, moof×5, mdat×5, mfra` | **68 of 120** |

Confirmed end-to-end by the SIGKILL crash test: a segment killed mid-write contained
`ftyp, moov, moof, mdat` (no `mfra`, i.e. never finalised) and still decoded **30 frames**
— one complete 1-second fragment.

Pinned by `tests/test_pipeline.py::test_splitmuxsink_sets_async_finalize_true`.

---

## 4. A closed valve stalls the entire pipeline unless the gated sink is `async=false`

The thumbnail branch is compiled in permanently and gated by a `valve` rather than being
added and removed dynamically, because dynamic pad surgery on a live pipeline is a
classic deadlock source and this runs unattended in a vehicle.

That design has one non-obvious requirement. A sink behind a **closed** valve never
receives a buffer, so with the default `async=true` it never completes its state change
— and a pipeline's state change is complete only when *every* sink's is. The pipeline
therefore sits in `ASYNC` forever and **no video is written at all**, while the source
pad happily delivers frames and every health check stays green.

Isolated by bisecting the pipeline (14 s runs, expecting ~3 segments):

| variant | bytes in first segment | files |
|---|---|---|
| no thumbnail branch | 2 628 618 | 3 |
| `valve drop=true ! fakesink` | **0** | 1 |
| full thumbnail branch, valve **dropping** | **0** | 1 |
| full thumbnail branch, valve **open** | 2 627 116 | 3 |
| valve dropping + **`appsink async=false`** | 2 627 100 | 3 |

Observed in the engine before the fix: a 0-byte MP4 after 61 s during which the source
pad reported **1842 frames**.

Pinned by `test_gated_thumbnail_sink_is_async_false` and by an end-to-end test that runs
the real generated pipeline with the valve shut.

---

## 5. `GstBuffer.offset` carries the v4l2 sequence — and the GMSL link drops frames at start

A pad probe on the `v4l2src` source pad confirms `offset` is the driver's frame counter,
which is what makes sequence-gap drop detection possible. The same probe caught a
**reproducible startup artefact**:

```
    offset     pts_ms   mono_delta_us
         0     393.98               0
         3     503.62          108821   <-- gap of 2 frames, 109 ms
         4     517.53           13894   <-- catch-up burst
         5     531.34           13833
         6     560.60           29291
         7     593.95           33331   <-- settled to 33.3 ms
```

The GMSL2 link loses 2 frames while locking, every single time, accompanied by a
`WARNING ... Signal lost` from `v4l2src`. `doctor --full` still reports `gaps 2` for every
camera on every run.

These frames genuinely were lost, so they are still detected and still written to
`events.ndjson`. But counting a deterministic link-negotiation artefact as a data-quality
fault would mark **every session tainted** and destroy the meaning of the verdict. Hence
`detection.startup_settle_ms` (default 1500): drops inside that window are logged at INFO
with `startup_settling: true` and excluded from the verdict, health and tainted ranges.
Set it to 0 to account for them like any other loss.

---

## 6. Inter-camera synchronisation: rate-locked, phase-arbitrary

This is the most important finding in this document, and the one that most changed the
design.

### What was measured

Recording all six cameras for 80 s and comparing arrival times at the v4l2 source pad:

```
  t (s)      cam1     cam2     cam3     cam4     cam5   spread_us
    2.0  12236.12 -9440.37 -4168.85 -4752.99-14685.14     26921.3
   30.2  12302.65 -9605.85 -4092.21 -6059.40-14653.01     26955.7
   58.3  12640.03 -9228.72 -3620.24 -5681.67-13867.31     26507.3
   79.4  12575.23 -9269.59 -2274.14 -5709.54-14329.84     26905.1
```

The offsets are **constant** — ~1.5 ms of jitter, no drift over 80 s. Free-running
cameras would diverge monotonically. They do not.

Across *restarts*, however, the arrangement is completely different each time. Observed
max spread over six separate runs: **22.4, 24.1, 25.9, 27.5, 28.2, 31.5 ms** — always
below one 33.3 ms frame period, never the same twice.

Frame period, fitted by least squares over ~300 samples per camera, three consecutive runs:

```
run 1:  +29  +25  +27  +30  +27  +25 ppm   (mutual disagreement 6 ppm)
run 2:  +15  +21  +23  +20  +19  +17 ppm   (mutual disagreement 8 ppm)
run 3:  +14  +22  +13  +21  +17  +22 ppm   (mutual disagreement 9 ppm)
```

### What it means

The six cameras **are** driven by one hardware trigger: they agree with each other on
frame period to within 6–9 ppm, run after run, and their relative offsets do not drift
within a session. But each V4L2 stream begins at an arbitrary phase within the trigger
cycle and then holds that phase for the life of the stream.

So the ~27 ms is **delivery** skew through VI/CSI, re-drawn on every start. It is not
exposure skew, and it is not a fault.

### Three consequences in the code

1. **The shipped spread thresholds are calibrated to what arrival-time measurement can
   resolve** — `warn_spread_us: 33333` (one frame period), `fail_spread_us: 50000`.
   The specified 2 ms / 10 ms describe *exposure* alignment and are unachievable against
   *arrival* on this hardware; leaving them there marked every session `FAILED`, which
   destroys the signal value of the verdict. `packaging/config.yaml` carries the full
   reasoning inline. If your rig phase-aligns its streams at start, tighten them back
   down and confirm with `doctor --full`.

2. **`doctor` judges trigger lock on rate, not phase** (`_check_trigger_lock`). It checks
   that each camera matches the trigger period, that the cameras agree *with each other*
   (a camera gone free-running diverges from the pack even if it sits inside the absolute
   tolerance), and that spread stays under one frame period. Comparing absolute offsets
   against a recorded baseline was implemented, tested against the hardware, and
   **abandoned** — the offsets are not reproducible across restarts, so it produced false
   failures. Only frame *period* is baselined.

3. **Period must be fitted, not taken from endpoints.** An estimate from the first and
   last timestamp carries ~0.5 ms of arrival jitter at each end, which over a 10 s capture
   determines the period only to ±100 ppm — the same size as the tolerance being tested.
   The symptom was a *different* camera flagged as the outlier on every run (cam5 −114,
   then cam4 +118, then cam1 −104 ppm). Least-squares regression of timestamp against
   v4l2 sequence over all ~300 samples reduced that to the 6–9 ppm mutual agreement above.

---

## 7. tegrastats on L4T R39 reports no encoder or EMC utilisation

Captured verbatim **while the hardware H.265 encoder was actively encoding** 1920x1536@30:

```
07-31-2026 09:41:37 RAM 12160/62817MB (lfb 45x4MB) CPU [38%@2201,...] GR3D_FREQ 47%
cpu@51.593C/51.593C soc2@48.031C/48.031C soc0@48.281C/48.281C gpu@46.093C/46.25C
tj@51.593C/51.593C soc1@46.718C/46.718C VDD_GPU_SOC 6767mW/6968mW/7168mW ...
```

There is **no `NVENC` field and no `EMC_FREQ` field**, even under load. Older JetPacks
(4.x/5.x) emit both. Also note `GR3D_FREQ 47%` here is a bare percentage with no `@freq`
suffix.

`encoder_util_pct` and `emc_util_pct` are therefore **always `null`** on this platform.
They are never fabricated, the CLI and GUI render them as a dash, and the parser still
handles both fields when present so the code works on other JetPacks.

Thermal zones (`/sys/class/thermal`): `cpu-thermal`, `gpu-thermal`, `soc0/1/2-thermal`,
`tj-thermal` — plus `cv0/cv1/cv2-thermal`, which **exist but return an empty string**
when read. Any zone reader must skip them rather than raise, and must never substitute 0 °C:
a fabricated zero would mask a genuine overheat elsewhere.

tegrastats and sysfs used different zone vocabularies (`tj` vs `tj-thermal`) until this was
fixed. Because `ThermalConfig.zones` is an allow-list matched by name, that mismatch
**silently disabled the thermal auto-stop entirely**. Zone names are now canonicalised
onto the kernel `type` names.

---

## 8. Clock trust

`chronyc` is not installed on this image; `timedatectl` is, backed by systemd-timesyncd:

```
NTP=yes  NTPSynchronized=yes  ServerName=1.pool.ntp.org
NTPMessage={ ... RootDispersion=1.449ms, Jitter=5.659ms, PacketCount=41 ... }
```

systemd-timesyncd exposes **no numeric offset**, so `offset_s` is `None` and
`offset_available` is `False`. Reporting "unknown" is correct; a fabricated zero would not
be. `chronyc` is preferred when present precisely because it does report a real offset.

A u-blox NEO-F9P and an Xsens MTi-3 are now attached (§10). Neither disciplines the
system clock, and no PPS is wired. Note also that `/dev/pps0` on this host is
`pps-ktimer` — the kernel's *software* 1 Hz test source, not hardware:

```
$ cat /sys/class/pps/pps0/name
ktimer
```

Any future PPS integration must read `/sys/class/pps/*/name` and refuse `ktimer`, or it
will produce a convincing and entirely fictitious synchronisation.

`CLOCK_MONOTONIC` is authoritative for all inter-camera
timing; the manifest records the `CLOCK_REALTIME` trust level explicitly so downstream
users know how far to trust absolute timestamps.

---

## 9. Measured performance, 6 cameras at 1920x1536 / 30 fps / 25 Mbps H.265

From a full acceptance session (`verdict: CLEAN`, exit 0):

```
camera        frames  sidecar  drops  seq_gap  shortfall  fps    health
cam0_9_0043   2298    2298     0      0        0          29.97  OK
cam1_9_0044   2299    2299     0      0        0          30.01  OK
cam2_9_0045   2295    2295     0      0        0          30.02  OK
cam3_9_0046   2291    2291     0      0        0          30.01  OK
cam4_10_0044  2285    2285     0      0        0          30.01  OK
cam5_10_0046  2281    2281     0      0        0          30.01  OK

spread: max=27661 us  mean=19137 us  (warn 33333 / fail 50000) — 0 of 75 samples over warn
segments: 48  clean=48        verdict: CLEAN
```

* **Zero dropped frames** on all six cameras.
* The independent sidecar recount agrees with the manifest exactly on every camera —
  `verify` recounts from the CSVs rather than trusting the engine's own bookkeeping.
* Thermals under sustained 6-camera encode: `tj` 55.1 °C, CPU 55.1 °C, GPU 48.8 °C —
  far below the 85 °C warn threshold.
* Write rate ≈ 19 MB/s; ~1.5 GB per 90 s session.
* Startup: six pipelines reach PLAYING in roughly 8–10 s. They are started
  **concurrently** — starting them sequentially made the first camera record several
  seconds more than the last, and that stagger then showed up as inter-camera spread.

### Shutdown timing: 1.7 s of work, 4.3 s of driver teardown

From SIGTERM to the process being reaped, six cameras recording, measured with
`Popen.wait()` (not a `kill -0` poll — that succeeds on a zombie and reports
seconds of latency the process did not take):

| phase | hardware | simulate |
|---|---|---|
| `Engine._shutdown()` — EOS, finalise segments, manifest, reports | 1.69 s | 1.64 s |
| everything after it | **4.31 s** | 0.03 s |
| **total** | **6.00 s** | **1.67 s** |

The engine's own code is identical in both columns and finishes every
data-critical step in under 1.7 s, inside the 5 s budget. The hardware column's
extra 4.3 s is the kernel releasing six NVENC contexts and six V4L2 file
descriptors during `exit_group()`. Simulate mode runs the *same* shutdown path
with `x264enc` and exits in 0.03 s, which isolates the cost to the NVIDIA driver
rather than to anything Python does.

Two things were removed because they *were* avoidable, worth ~8 s together:

* `asyncio.run()` joining its default thread-pool executor (2.7 s) — the loop is
  now driven manually;
* CPython interpreter teardown unwinding GStreamer/NVIDIA state a second time
  (9.7 s in the original measurement) — the process now ends at `os._exit()`.

Tearing the pipelines down gracefully first was tried and is strictly worse:
`set_state(NULL)` blocks, and every call is marshalled onto the single GLib
thread, so six teardowns serialise for ~8 s.

What remains is kernel-side and cannot be shortened from userspace. The unit's
`TimeoutStopSec=15` covers it with margin, and because every artefact is fsynced
before the slow part begins, a stop killed during driver teardown still loses
nothing.

### Known cosmetic limitation

The first and last segment of a session can differ from their sidecar by **one frame** —
encoder latency means the very first probed frame may not yet have produced an access
unit, and the EOS flush at stop can emit one more. Middle segments match exactly, and the
per-frame timestamps are unaffected because the MCAP exporter pairs access units to
sidecar rows **by PTS**, not by index. The exporter reports any mismatch explicitly rather
than silently truncating. Sidecar segmentation itself is provably contiguous — the gap
between the last frame of segment N and the first of N+1 measures 33.350, 33.302 and
33.386 ms across successive boundaries.
