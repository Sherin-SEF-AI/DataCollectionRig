# Full-rig verification — six cameras, GNSS and IMU on one timebase

Everything here was **measured on the target rig on 2026-08-16**, in session
`20260816T091715Z-29d6875e`. Where a number appears, it came from a command
whose output is reproduced. This is the first session in which all six cameras
and both serial sensors ran together: `/etc/blucap/config.yaml` had no `imu:` or
`gnss:` block at all, and the only config that enabled the sensors ran two
*simulated* cameras.

Reproduce with:

```bash
blucap-engine --config examples/full-rig.yaml          # terminal 1
blucap --socket /tmp/blucap-full/control.sock start    # terminal 2
blucap-gui --config examples/full-rig.yaml             # terminal 3
```

`examples/full-rig.yaml` is `/etc/blucap/config.yaml` plus the sensor blocks,
with every runtime path redirected to `/tmp/blucap-full` and storage to
`~/blucap-sessions` so it **cannot collide** with `blucap-engine.service`.

---

## 1. Result

`blucap verify 20260816T091715Z-29d6875e`, 1 m 40 s, **verdict CLEAN**:

```
  camera        frames  sidecar  drops  seq_gap  shortfall  fps    off_us  rst  health
  front_narrow  2888    2888     0      0        0          30.01  5120    0    OK
  front_wide    2904    2904     0      0        0          30.00  10705   0    OK
  left          2902    2902     0      0        0          30.01  -13666  0    OK
  rear_narrow   2884    2884     0      0        0          30.01  -12947  0    OK
  rear_wide     2890    2890     0      0        0          30.01  3557    0    OK
  right         2898    2898     0      0        0          30.01  -3557   0    OK

  sensor  kind  sidecar  manifest  gaps  hz      drift_ppm  resid_p95_ms  epochs
  gnss0   gnss  474      474       0     5.01    +2.35      5.25          1
  imu0    imu   9506     9506      0     100.01  -27.56     1.18          1

spread   : max=28043 us  mean=25175 us  p99=28043 us  (warn 33333 / fail 50000)
           over warn: 0  over fail: 0  of 93 samples
segments : 12  clean=12
```

Zero drops, zero sequence gaps, zero sensor gaps, twelve clean segments.

The IMU residual of **p95 1.18 ms** confirms the FTDI `latency_timer=1` udev
rule is live on this unit; the factory default of 16 ms would put it near 52 ms
(see [hardware-notes.md](hardware-notes.md) §"Timing without PPS").

---

## 2. The timebase is genuinely shared

Every camera sidecar, `imu_imu0_*.csv` and `gnss_gnss0_*.csv` carries `mono_ns`
and `real_ns` in the same units, stamped by the same two calls in the same
order. Taking one `front_wide` frame mid-session as the reference and finding
each other stream's nearest sample:

| stream | samples | nearest-sample delta |
|---|---|---|
| left | 2902 | +8.919 ms |
| right | 2898 | −14.273 ms |
| rear_wide | 2890 | −7.172 ms |
| front_narrow | 2888 | −5.620 ms |
| rear_narrow | 2884 | +9.589 ms |
| **imu0** | 9506 | **−1.445 ms** |
| **gnss0** | 474 | **−92.377 ms** |

The two sensor deltas are exactly what their rates predict — a 100 Hz stream
can never be more than 5 ms from an arbitrary instant, a 5 Hz stream never more
than 100 ms — which is the check that the sensors are on the camera timebase
rather than merely near it in wall-clock.

`offset_is_upper_bound: true` on both fits, and nothing is disciplined from
GNSS: no PPS is wired. `/dev/pps0` on this host is `pps-ktimer`, the kernel's
*software* source, and must be refused by any future PPS integration.

---

## 3. The cameras are frequency-locked but NOT exposure-synchronised

This is the one finding that materially affects a perception dataset, and it is
invisible in the CLEAN verdict.

All six cameras run at **30.01 fps** — frequency-locked to the deserializer's
trigger, well inside the 100 ppm tolerance. But their phases are **staggered**:
the per-camera slot offsets are stable at

```
front_wide +10705 us   front_narrow  +5120 us   rear_wide  +3557 us
right       -3557 us   rear_narrow  -12947 us   left      -13666 us
```

spanning **~24 ms of a 33.3 ms frame period**, and the measured inter-camera
spread holds at max 28043 µs / mean 25175 µs. This is a fixed stagger, not
jitter: it does not drift over the session and never crosses the configured
warn threshold of 33333 µs (one full frame period), which is why the engine
correctly reports `sync state=ok`.

**The cause is that hardware frame sync is switched off.** The `isx031` driver
exposes a `frame_sync_mode` V4L2 control, and it reads `0` on every node:

```
$ for d in 0 1 2 3 4 5; do v4l2-ctl -d /dev/video$d --get-ctrl frame_sync_mode; done
frame_sync_mode: 0     (x6)
```

So the six sensors free-run their exposures against a common frame rate rather
than exposing together.

**What this does and does not cost you.** Timestamps remain exact and every
frame is dated on the shared timebase, so anything that *interpolates* — IMU
integration, GNSS trajectory, pose lookup at a frame's `mono_ns` — is correct as
recorded. What is not valid is treating a same-index frame tuple across the six
cameras as one instant: on a vehicle at 50 km/h, 24 ms is **33 cm of travel**
between the first and last camera in the tuple. Stereo, cross-camera
triangulation and multi-camera fusion all assume simultaneity.

**This was subsequently enabled and measured — see §4.**

---

## 4. Enabling `frame_sync_mode` — measured, and it is a trade

Set on all six and re-run as session `20260816T092508Z-f1079ec0` (2 m 08 s):

```bash
for d in 0 1 2 3 4 5; do v4l2-ctl -d /dev/video$d --set-ctrl frame_sync_mode=1; done
```

The control is a plain V4L2 bool, persists across open/close and across an
engine restart, and reverts with `frame_sync_mode=0`. No camera stalled: all
six still delivered frames both in a standalone `v4l2-ctl --stream-mmap` smoke
test and under the six-pipeline engine.

### What got dramatically better

Per-camera slot offsets, the quantity that matters for simultaneity:

| camera | sync OFF | sync ON |
|---|---:|---:|
| front_wide | +10705 µs | **+53 µs** |
| left | −13666 µs | **−64 µs** |
| right | −3557 µs | **+96 µs** |
| rear_wide | +3557 µs | **−65 µs** |
| front_narrow | +5120 µs | **−77 µs** |
| rear_narrow | −12947 µs | **−83 µs** |

The stagger collapses from **±13.7 ms to ±96 µs — about 140×**. Steady-state
inter-camera spread reads **max 2083 µs / mean 1395 µs** live, against
28043 / 25175 with sync off. At 50 km/h the worst-case intra-tuple travel falls
from ~33 cm to ~1.3 mm. Frame tuples become usable for stereo and fusion.

### What got worse

**The session verdict went from CLEAN to TAINTED.**

| | sync OFF | sync ON |
|---|---|---|
| duration | 1 m 40 s | 2 m 08 s |
| frames dropped | **0** | **18** across all 6 cameras |
| segments | 12 clean | 9 clean, **9 tainted** |
| `sync.trigger_anomaly` | 0 | **9** (−3165 to +6117 ppm) |
| measured fps | 30.00–30.01 | 29.95–29.98 |
| spread max / mean | 28043 / 25175 µs | 16724 / 3925 µs |

The spread *max* is worse than the live steady-state reading because it includes
the drop instants themselves.

The drops are not random. They arrive in **simultaneous clusters within a
deserializer domain** — `front_wide`+`right`+`rear_wide` together at one
instant, then the two bus-10 narrows `front_narrow`+`rear_narrow` together at
another — each a `gap=2` sequence jump. That is the signature of a **missed
external trigger**, not of encoder back-pressure or disk stall: back-pressure
would hit cameras independently and in proportion to load.

So enabling the control genuinely slaves the six sensors to FSIN, and FSIN on
this unit is not clean enough to run a whole session on: roughly **8 dropped
frames per minute, rig-wide**.

### Master/slave topology was tested, and is not the fix

Session `20260816T093004Z-16172e48` (1 m 57 s), `front_wide` master (`0`), the
other five slaves (`1`). Measured from the sidecars, not the live readout —
median inter-camera spread over the steady-state middle 70 % of each session:

| topology | all six | slaves only | drops | verdict |
|---|---:|---:|---:|---|
| sync OFF, all free-running | 23938 µs | — | **0** | CLEAN |
| **all six slave (`=1`)** | **1412 µs** | — | 18 | TAINTED |
| master + 5 slaves | 8195 µs | **1229 µs** | 10 | TAINTED |

Two things settle it.

**The master free-runs, it does not drive the slaves.** Its phase offset against
the slave group grew steadily through the session — ~9 ms at 45 s, ~24 ms at
90 s — and the all-six max reached 33592 µs, a full frame period. The five
slaves meanwhile stayed tight with each other (median 1229 µs). The trigger
source is the deserializer FPGA's FSIN; electing a camera as master simply
removes that camera from the synchronised group, making whole-rig alignment
*worse*.

**The drops follow slave status exactly.** Every one of the five slaves dropped
2 frames; the master dropped **0**. Combined with the earlier run where all six
were slaves and all six dropped, the conclusion is that slaved sensors
periodically **miss an FSIN edge**, at roughly 1 drop per camera per minute.
The drop is always a `gap=2` sequence jump, and clusters simultaneously within
a deserializer domain.

So `frame_sync_mode` works as documented and buys a genuine ~20× improvement in
alignment. The residual ~1.4 ms is likely pad-probe arrival jitter rather than
exposure skew, since the sidecar stamps buffer arrival and not exposure.

**The open problem is FSIN reliability, and it is not solvable from the camera
side.** It needs the deserializer/serialiser FSIN configuration and the harness
wiring — trigger source, frequency, pulse width, and whether both I²C domains
are driven from one clean source. Until that is resolved, the rig chooses
between a CLEAN session with 24 ms stagger and a TAINTED session with ~1.4 ms
alignment.

### The setting does not survive a reboot

`frame_sync_mode` has `default=0` and lives in the driver instance. Nothing in
blucap sets it, so a reboot silently returns the rig to free-running: fps stays
nominal, no frames drop, the verdict is CLEAN, and the only symptom is that
frame tuples are 24 ms apart again. There is no error to notice.

`packaging/blucap-framesync.service` pins it, ordered `Before=blucap-engine.service`
so the control is set before the first pipeline opens a device. It writes the
control and then **reads it back**, failing the unit on any mismatch — the
driver clamps silently, so a successful write is not evidence the value took.

```bash
sudo cp packaging/blucap-framesync.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now blucap-framesync.service
```

### Re-measured 2026-08-28 — the FSIN drop problem is gone (WARM RIG ONLY)

The hardware changed underneath §4. Both deserializers failed after these
measurements were taken — deserializer 2 between 08-16 and 08-17, deserializer 1
at the reboot following 08-18 15:38 — and every camera port then NACKed at the
serializer (`serdes_config_init_failed`, `ser_status=f0`, probe `-5`) on every
boot until the board was serviced. The rig was also cycled through the
`e-CAM_CUOAGX_DESER_8` **SW2** trigger-select switch to external and back to
internal. The numbers below therefore describe a *different FSIN source* from
the one measured on 08-16.

Measured on 2026-08-28 with `econ-setup/measure_sync.py`, all six cameras,
`frame_sync_mode=1`, SW2 = internal:

| quantity | 2026-08-16 (§4) | 2026-08-28 |
|---|---:|---:|
| median inter-camera spread | 1412 µs | **58 µs** |
| p95 spread | — | 359 µs |
| per-camera offset vs ref | ±96 µs | **≤9 µs** |
| dropped frames, rig-wide | ~8 / min | **0 / min** |
| measured fps | 29.95–29.98 | **30.004** |
| triggered period | — | 33.3605 ms |
| free-run period (control) | — | 33.3336 ms |

Two independent confirmations that this is a real lock rather than a
measurement artefact: the **period changed** from the sensors' own 33.3336 ms
crystal to 33.3605 ms, i.e. the sensors are clocked by the PWM generator; and
frame counts converged to 885/886 across all six over 30 s, against offsets
spanning −7.8 to +12.6 ms free-running.

The drop test deliberately matched the duration of the TAINTED session in the
table above (2 m 00 s vs 2 m 08 s):

```
cam     frames   span_s     fps   gaps  dropped   max_gap
cam0      3585    119.5  30.004      0        0     38.2ms
cam1      3585    119.5  30.004      0        0     39.1ms
cam2      3585    119.5  30.004      0        0     39.6ms
cam3      3585    119.5  30.004      0        0     40.0ms
cam4      3586    119.5  30.004      0        0     40.5ms
cam5      3585    119.5  30.004      0        0     39.6ms

TOTAL dropped = 0 frames in 2.00 min  ->  0.00 frames/min rig-wide
```

**This does NOT clear §6, and does not make the unit safe to enable.** Every
number above was taken on a **warm** rig — `measure_sync.py` had already
streamed all six cameras twice before the drop test ran. That is precisely the
methodological error §6 identifies. The cold-boot path has *not* been re-tested
on the repaired hardware. See §6 for what would clear it.

**That unit was installed, and it broke the rig. Do not enable it — see §6.**

---

## 6. Persisting frame sync to boot FAILS: cold vs warm is not the same rig

`blucap-framesync.service` was installed and the machine rebooted. The unit
itself worked exactly as designed — at boot it logged
`frame_sync_mode=1 confirmed on all six nodes`, and all six read `1`. The
**rig** did not.

First session after that reboot, `20260816T110356Z-f1bfb4e3`:

```
verdict FAILED   39 s   289 segments   332 camera restarts
  front_narrow  0 frames  115 restarts  FAILED
  rear_narrow   0 frames  101 restarts  FAILED
  right         0 frames  111 restarts  FAILED
  rear_wide     0 frames    5 restarts  FAILED
  front_wide  907 frames  128 drops     DEGRADED
  left        900 frames  136 drops     DEGRADED
```

Four of six cameras never delivered a single frame. The first error is

```
camera.pipeline_warning  src_front_wide  "Signal lost"
  gstv4l2src.c(693): No input source was detected - video frames invalid
```

followed by 574 `camera.pipeline_error`, most of them
`Device '/dev/cam_right' is busy — Call to S_FMT failed`. That `busy` is
**self-inflicted**: the restart storm re-opens a node before the previous
pipeline has released it. It is a symptom, not the cause. The cause is that the
sensors produce no valid signal at all.

### Control experiment

Same engine, same config, same boot, devices released, `frame_sync_mode=0` on
all six, session `20260816T110632Z-9c4c713a`:

```
verdict CLEAN    6 segments
  all six: 0 drops, 0 restarts, health OK, spread ~26 ms
```

One variable changed. The result is unambiguous.

### Why this was not caught earlier

Every successful `frame_sync_mode=1` measurement in §4 was taken on a **warm**
rig — the control was set by hand after the cameras had already been streamed
repeatedly by `v4l2-ctl` smoke tests and prior engine sessions. The systemd
unit applies it **cold**, before anything has opened a node, and in that state
the sensors never come up.

A single-camera `v4l2-ctl --stream-mmap` smoke test does **not** reproduce the
failure: run individually after the failed session, all six delivered 30 frames
each with `frame_sync_mode=1` still set. Only the six-at-once engine case fails.
So the smoke test that gated the original change was not a sufficient gate.

### Current state and standing recommendation

* `frame_sync_mode` is **0** on all six — the known-CLEAN configuration.
* `blucap-framesync.service` must be **disabled**:
  ```bash
  sudo systemctl disable --now blucap-framesync.service
  ```
* Frame sync must not be persisted to boot until the FSIN source is understood.
  The open question is now sharper than in §4: not merely *why does FSIN drop
  edges*, but *why is there no valid signal at all until something has streamed
  the cameras once*. That points at deserializer/serialiser initialisation
  ordering rather than at the cameras.
* **Superseding hardware note (2026-08-28).** Both deserializers failed after
  the measurements in this section and the board was serviced; SW2 was also
  cycled. On the repaired hardware the §4 *warm* pathology is gone entirely —
  0 dropped frames/min and 58 µs spread, see the 08-28 subsection in §4. That
  is necessary but **not sufficient**: the failure documented here is a *cold*
  failure, and the cold path has not been re-tested. This section still stands.

  **The experiment that would clear it**, and the only one that would:

  1. `sudo systemctl enable blucap-framesync.service` and reboot.
  2. Without streaming anything first, start the six-pipeline engine as the
     **first** consumer of the nodes and record a session.
  3. Pass condition: verdict CLEAN, all six delivering frames, no
     `"Signal lost — No input source was detected"`, no restart storm.

  A single-camera `v4l2-ctl --stream-mmap` smoke test does **not** reproduce
  the failure and must not be used as the gate — that is the mistake recorded
  above. If step 2 fails, `sudo systemctl disable blucap-framesync.service`
  and reboot restores the known-CLEAN configuration.
* The rig currently collects **CLEAN data with the ~24 ms stagger**. That is the
  correct trade until the trigger chain is fixed at the hardware level.

---

## 5. What is still unverified

* **Camera position mapping.** Unchanged from
  [device-mapping.md](device-mapping.md): `position:` is assigned in ascending
  I²C address order by convention. Nobody has confirmed which camera looks
  forward. A wrong mapping produces flawless, silently mislabelled video.
* **GNSS fix.** The session ran indoors: `fix none (0 sv)`, so `lat_deg`/
  `lon_deg` are empty and `h_acc_m` is the 4294967.295 no-fix sentinel. The
  clock fit still converged — it is fitted against `iTOW`, which the receiver
  produces without a position fix — but the *positioning* path is unproven.
  Re-run with sky view.
