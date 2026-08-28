# Timestamped multi-camera capture + alignment

Records all 6 STURDeCAM31 cameras with a **precise per-frame capture timestamp**
on one shared clock, so frames can be aligned across cameras (and with GPS / LiDAR
/ IMU later) in post. This is the correct time-sync approach while hardware
SOF-sync is pending an e-con driver fix — see `../WORKING-SETUP.md` §7.

## Why this instead of hardware sync
The cameras are **GMSL frequency-locked** (identical 33.3433 ms/frame, no drift),
but without a working SOF trigger they free-run at a **random-but-stable phase**
each session. So:
- **Per-frame time is known to ~tens of µs** (kernel V4L2 EOF timestamp). ← what
  multi-sensor fusion actually needs.
- **Simultaneity of paired frames is frame-quantized** (≤ ~16.7 ms at 30 fps),
  whatever the session's phase happens to be. You pair nearest frames and know the
  exact offset; you don't get identical exposure instants (that needs the trigger).

## Record

```bash
python3 record_synced.py <seconds> <outdir>          # env BITRATE (default 12 Mbps)
```
The isx031 nodes are **auto-discovered** (it prints the map it found), not assumed
to be `video0-5` — plugging in any other V4L2 device renumbers them. As of
2026-07-20, with a USB webcam attached, the cameras are `video4`–`video9`.

Dropped frames are detected from **gaps in the timestamps**, not frame counts:
the count always overruns `seconds×30` (in-flight frames flush on EOS) and each
camera starts/stops on its own SOF, so counts differ by a few even when clean.

Per camera it writes `camN_<label>.mkv` (HW H.265) and `camN_<label>.ts.csv`
(`frame_index, pts_ns, abs_monotonic_ns` — one row per frame, 1:1 with the video
frames). `session.json` stores the clock anchors:
`utc_ns = realtime_at_start_ns + (abs_monotonic_ns − monotonic_at_start_ns)`.

Key detail: `v4l2src do-timestamp=false` → GStreamer uses the **driver's kernel
timestamp** (µs-clean), not buffer-arrival time (which jitters 1–4 ms). Do not
change that back.

## Align

```bash
python3 pair_frames.py <outdir> [--utc]
```
Reports timestamp precision (inter-frame jitter), each camera's stable phase
offset, and the achievable simultaneity; writes `aligned.csv` — one row per
synchronized set giving the frame index to use from **each** camera's `.mkv`,
its offset from the reference (ms), and the set spread. With `--utc`, each set
also gets a wall-clock time (only meaningful once the host clock is disciplined,
e.g. chrony + GPS/PPS).

## Using it downstream
1. Record a session.
2. `pair_frames.py … --utc` → `aligned.csv`.
3. For synchronized set *k*, decode frame `camN_idx` from each camera's `.mkv`.
   Use `camN_dms` (offset) to motion-compensate/interpolate if you need better
   than frame-level simultaneity.

## When hardware SOF-sync is fixed (e-con)
Nothing here changes — the phase offsets simply collapse toward 0, `aligned.csv`
spreads shrink to sub-ms, and the same timestamps still drive fusion. Adding a
GPS/PPS-disciplined host clock (chrony) makes the `--utc` column true UTC for
cross-vehicle / cross-sensor datasets.
