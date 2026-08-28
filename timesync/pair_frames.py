#!/usr/bin/env python3
"""
Cross-camera frame alignment from a record_synced.py session.

For every frame of a reference camera (within the window all cameras cover),
finds the nearest-capture-time frame in each other camera on the shared
CLOCK_MONOTONIC timeline, and reports two DIFFERENT things people conflate:

  1. TIMESTAMP PRECISION  -- how accurately each frame's capture time is known
     (sub-ms here; this is what multi-sensor fusion with LiDAR/GPS/IMU needs).
  2. SIMULTANEITY         -- how close in time the paired frames actually are.
     Without hardware SOF-sync the cameras free-run at a random-but-stable phase,
     so this is frame-quantized (<= ~16.7 ms at 30 fps) and varies per session.

Outputs <dir>/aligned.csv: one row per synchronized set with each camera's frame
index, its offset from the reference (ms), and the set spread. Add --utc for a
wall-clock column (needs a disciplined host clock to be meaningful).

Usage:  pair_frames.py <session_dir> [--utc]
"""
import sys, os, json, glob, csv, datetime
import numpy as np

D = sys.argv[1]
UTC = "--utc" in sys.argv[2:]
sess = json.load(open(f"{D}/session.json"))
mono0, real0 = sess["monotonic_at_start_ns"], sess["realtime_at_start_ns"]

ts = {}
for f in sorted(glob.glob(f"{D}/cam*.ts.csv")):
    d = int(os.path.basename(f)[3:os.path.basename(f).index("_")])
    a = [int(r["abs_monotonic_ns"]) for r in csv.DictReader(open(f))
         if r["abs_monotonic_ns"] not in ("", "-1")]
    if a:
        ts[d] = np.array(a, dtype=np.int64)
ids = sorted(ts)
if len(ids) < 2:
    sys.exit("need >=2 cameras with timestamps")
lab = sess.get("cameras", {})

# --- 1. timestamp precision (inter-frame interval jitter) ---
print(f"session: {len(ids)} cameras, {sess.get('duration_s','?')}s\n")
print("  TIMESTAMP PRECISION  (inter-frame interval; tight std => trustworthy per-frame time):")
for d in ids:
    dt = np.diff(ts[d]) / 1e6
    print(f"    cam{d} {lab.get(str(d),''):8}  {dt.mean():.3f} ms/frame  jitter std {dt.std()*1000:5.0f} us")

# --- restrict to the window every camera covers (kills start/stop edge artifacts) ---
lo = max(a[0] for a in ts.values()); hi = min(a[-1] for a in ts.values())
ref = max(ids, key=lambda d: len(ts[d]))
refts = ts[ref][(ts[ref] >= lo) & (ts[ref] <= hi)]

rows, spreads, offs = [], [], {d: [] for d in ids}
for i, t in enumerate(refts):
    cells, deltas = [], []
    for d in ids:
        j = int(np.searchsorted(ts[d], t))
        k = min([x for x in (j - 1, j) if 0 <= x < len(ts[d])],
                key=lambda x: abs(int(ts[d][x]) - int(t)))
        dms = (int(ts[d][k]) - int(t)) / 1e6
        deltas.append(dms); offs[d].append(dms); cells += [k, round(dms, 3)]
    spreads.append(max(deltas) - min(deltas))
    tcol = (datetime.datetime.fromtimestamp((real0 + (int(t) - mono0)) / 1e9,
            datetime.timezone.utc).isoformat(timespec="microseconds")) if UTC else int(t)
    rows.append([i, ref, tcol] + cells + [round(spreads[-1], 3)])

with open(f"{D}/aligned.csv", "w") as fo:
    w = csv.writer(fo)
    hdr = ["set", "ref_cam", "utc" if UTC else "ref_monotonic_ns"]
    for d in ids: hdr += [f"cam{d}_idx", f"cam{d}_dms"]
    w.writerow(hdr + ["spread_ms"]); w.writerows(rows)

sp = np.array(spreads)
def circ_median(x):                       # phase offset, robust to +/-period/2 wrap
    p = 33.3333; ang = np.angle(np.mean(np.exp(1j * np.array(x) / p * 2*np.pi)))
    return ang / (2*np.pi) * p
print("\n  PER-CAMERA PHASE OFFSET vs reference (stable => frequency-locked):")
for d in ids:
    print(f"    cam{d} {lab.get(str(d),''):8}  {circ_median(offs[d]):+6.2f} ms")
print(f"\n  SIMULTANEITY of paired frames  ({len(sp)} sets in the common window):")
print(f"    median {np.median(sp):.2f} ms | p95 {np.percentile(sp,95):.2f} ms | max {sp.max():.2f} ms")
for tol in (1, 2, 5, 10):
    print(f"    within {tol:2d} ms: {100*(sp<=tol).mean():5.1f}%")
print(f"\n  -> per-frame TIME is known to ~tens of us; SIMULTANEITY is frame-limited")
print(f"     (~{np.median(sp):.0f} ms this session, random phase) until hardware SOF-sync is fixed.")
print(f"  wrote {D}/aligned.csv" + ("" if UTC else "   (add --utc for wall-clock)"))
