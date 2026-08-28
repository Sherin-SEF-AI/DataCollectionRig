# STURDeCAM31 Data Collector

Production 6-camera recording app: PyQt6 GUI (Blender-style dark UI), live
camera grid, approximate 360° panorama tab, system metrics, and
hardware-encoded H.265 recording with per-frame kernel timestamps.

```bash
python3 ~/econ-setup/datacollect/app.py          # GUI
python3 app.py --selftest 30 --cycles 2          # headless validation
```

`R` or the REC button starts/stops a session. Sessions land in the data root
(default `~/econ-setup/data/session_YYYYmmdd_HHMMSS/`):

| file | content |
|---|---|
| `camN_<bus-addr>.mkv` | H.265 video (HW encoder), one per camera |
| `camN_<bus-addr>.ts.csv` | `frame_index, pts_ns, abs_monotonic_ns, utc_ns` — 1:1 with video frames |
| `session.json` | clock anchors, camera map/lenses, frame counts, drop counts, `clean_eos`, `encoded_frames`, `captured_vs_encoded_match`, `drop_events`, `queue_peak`, `stop_reason` |
| `metrics.csv` | 1 Hz system samples during recording |
| `events.log` | session events |

Cross-camera alignment: `python3 ~/econ-setup/timesync/pair_frames.py <session> --utc`
→ `aligned.csv` (same format as the timesync tools; cameras free-run, so
simultaneity is frame-limited until e-con fixes hardware SOF sync — per-frame
*time* is sub-ms).

## BEFORE RECORDING (field checklist)

1. **Stop the Sentigon stack**: `systemctl --user stop 'sentigon-*'`
   Crash-looping Sentigon services (and its mediasource ffmpeg relay that
   retries `/dev/video0` — a GMSL camera when the USB webcam is unplugged)
   randomly KILL camera capture channels mid-recording. Verified 2026-07-23:
   with Sentigon running, every 3-min recording lost 1-4 cameras; with it
   stopped, 0 dropped frames. Services auto-start at boot — stop them every
   time, or fix the root causes (see below).
2. Give the rig ~1 min after boot before the first recording.
3. Watch the per-camera fps + drop counters in the side panel; a red
   "stalled" warning means stop + restart the session.
4. The app pre-flights on REC (Sentigon running, <1 h disk headroom, clock not
   NTP-synced, unknown lens) and asks before continuing.
5. Recording auto-stops at 5 GB free (`MIN_FREE_GB`) so files always finalize.

### Video for training
Every second is a clean seek point: `idrinterval=30` + `insert-sps-pps=1`
(stock encoder defaults gave an IDR only every 256 frames ≈ 8.5 s, with SPS/PPS
written once at the very start — bad for random frame extraction and
unrecoverable if a file is truncated). Verified: 64 keyframes per 1920 frames.

## Frame drops: root cause (found 2026-07-30)

**Drops were caused by CPU load in the GUI process, not by the video pipeline.**
Isolation, 90 s each with all 6 cameras:

| Configuration | CSI errors |
|---|---|
| Raw capture, no encoder | 0 |
| Encode, no preview | 1 |
| Encode + full-rate preview | 0 |
| **Same pipeline driven by the GUI app** | **23–34** |

The pipeline is clean in every standalone form; only the app was lossy. The
main offender was `sysmon.py` re-grepping the **entire** boot journal every
10 s to count CSI errors — spawning journalctl to scan an ever-growing log
while 6 cameras capture, producing exactly the scheduling jitter that makes
the VI drop frames. It now counts incrementally (`--since` the last poll,
every 30 s).

After the fix, two consecutive 5-minute on-screen runs: **0 dropped frames on
all 6 cameras**, 1 and 4 CSI errors, all cameras within 3 frames of each other,
`captured == encoded == ts.csv rows` exactly.

Anything expensive added to the GUI process can bring the drops back. There is
a **"Pause preview while recording"** checkbox for maximum stability, and
recording never depends on preview.

Instrumented queue levels during clean sessions peak at **0–1 buffers out of
4 (encoder) and 300 (disk)** — the encoder and NVMe are never the bottleneck.
The other failure mode is a bad *start*: bringing up 6 GMSL channels at once is
not atomic, so a start can come up with channels delivering nothing (observed:
all 6 stuck at 7 frames).

Mitigations now in place:
- **Start-health gate** — the recorder verifies every camera is delivering
  ≥20 fps for 4 s *before* declaring the session live. A bad start deletes its
  stub files and exits, and the app retries (up to 3x) instead of silently
  recording a session with a dead camera.
- **Settle time** — 8 s of enforced quiet between stop and the next start;
  rapid start/stop cycling is what makes bad starts likely.
- **Integrity check** — captured frames, encoded frames and `ts.csv` rows are
  compared; `session.json.captured_vs_encoded_match` must be `true` (verified
  1:1 across validation sessions).
- **Stall watchdog + auto roll-over** — a CSI burst can kill camera channels
  *mid*-recording and they never recover inside a running pipeline (observed:
  5 of 6 died 13 s before the end of a 5-min run, at exactly 30.00 fps until
  they stopped). If any camera stops for >5 s the app shows a red banner,
  logs it, finalizes the session and immediately starts a new one, so a long
  drive does not silently continue with dead cameras. Disable with
  `auto_restart_on_stall: false` in `rig_config.json`.

⚠️ **Do not tune the queue depths.** Run-to-run variance with a *fixed* config
spans 0 drops to all-6-channels-stalled, so single-run A/B tests are
meaningless — an earlier "deeper queues are better" conclusion turned out to
be noise and was reverted. The current values are the ones proven by 15-min
soaks. Growing the raw queue (removing its byte cap) or nvvidconv's NVMM pool
adds VI/allocation pressure and *costs* frames. `RAW_QUEUE`, `ENC_QUEUE`,
`NVCONV_OUT`, `RAW_BYTES`, `HEALTH_S`, `SETTLE_S` are env-overridable for
experiments only.

## Architecture (do not "simplify" — each choice is load-bearing)

- **Recording runs in `recorder.py`, a separate process** spawned per session
  (SIGINT → EOS → finalize → exit). In-process pipeline swaps leak kernel-side
  v4l2 buffer refs for minutes ("device busy"); process exit frees instantly.
  Also: GUI crash can't corrupt a recording, recorder crash can't kill the GUI.
- **Nothing touches raw v4l2 buffers.** The v4l2 side is exactly the proven
  chain (`v4l2src → queue(12) → nvvidconv`). Preview-while-recording tees the
  **NVMM domain after nvvidconv** (VIC downscale → BGRx appsink). Teeing or
  probe-copying the raw buffers starves the VI → `corr_err` → dead channel.
- **GUI preview** (idle mode) is a soft pipeline (no NV elements): UYVY →
  CPU downsample+convert. Its teardown is clean, so the recorder can start.
- Cameras are **auto-discovered by card type** each launch (node numbers are
  not stable). Never SIGKILL the app or recorder while recording.

## Sentigon root causes to fix (user's stack)

- `configs/media_sources.local.yaml` still defines `cam_usb0 → /dev/video0`
  (MJPEG USB webcam). With the webcam unplugged, video0 IS a GMSL camera and
  the relay open-retries every 30 s. Remove the source or key it to
  `/dev/v4l/by-id/...` instead of a bare node number.
- Several services crash-loop endlessly when qdrant is down
  (`Connection refused` → restart storm, ~10 log lines/s). Add backoff or
  make them wait for the dependency.

## Checking a session (run this after every collection)

```bash
python3 ~/econ-setup/datacollect/check_session.py <session_dir>
```
Decodes **every** video end to end and verifies `decoded == ts.csv rows ==
metadata` (if those disagree, frame N of the video is not row N of the
timestamps — silent dataset corruption), checks for dropped frames, cameras
that stopped early, clean finalisation, exposure/clipping/colour/sharpness on a
real decoded frame, and writes `qc_contact_sheet.png` so you can eyeball all
six cameras at once. Exit code 1 = do not use the data.
