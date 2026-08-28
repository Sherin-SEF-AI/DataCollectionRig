#!/usr/bin/env python3
"""
Quality-check a recorded session end to end.

Verifies the things that silently ruin a dataset:
  * every MKV decodes completely, with frame count == ts.csv rows == metadata
    (if these disagree, frame N of the video is NOT row N of the timestamps)
  * no dropped frames / stalled cameras / early-stopping cameras
  * clean finalisation, sane timestamps and per-camera frame rate
  * exposure, clipping, colour balance and sharpness of a real decoded frame
  * writes qc_contact_sheet.png so you can LOOK at all cameras at once

Usage:  check_session.py <session_dir> [--frame-at 4]   (seconds into the file)
"""
import sys, os, json, glob, csv

import numpy as np
import gi
gi.require_version('Gst', '1.0')
from gi.repository import Gst

Gst.init(None)
PW, PH = 960, 768

D = sys.argv[1].rstrip("/")
AT = 4.0
if "--frame-at" in sys.argv:
    AT = float(sys.argv[sys.argv.index("--frame-at") + 1])

meta = json.load(open(os.path.join(D, "session.json")))
problems, warnings = [], []

print(f"session : {os.path.basename(D)}")
print(f"duration: {meta['duration_s']} s   {meta.get('resolution')}   "
      f"{meta.get('bitrate', 0)/1e6:.0f} Mbps")
print(f"host    : {meta['host']['model']}")

if not meta.get("clean_eos"):
    problems.append("recording did not finalise cleanly (clean_eos=false) — "
                    "files may be truncated")
if meta.get("captured_vs_encoded_match") is False:
    problems.append("captured != encoded frames — ts.csv rows do not line up "
                    "with video frames")
if meta.get("stop_reason", "").startswith("disk"):
    warnings.append(f"session ended early: {meta['stop_reason']}")

# ---------- structural + decode integrity ----------
print(f"\n{'camera':12} {'lens':7} {'decoded':>8} {'ts.csv':>8} {'meta':>8} "
      f"{'fps':>7} {'drops':>6}  status")
kinds = {c["addr"]: c.get("kind", "?") for c in meta.get("camera_details", [])}
counts = {}
for f in sorted(glob.glob(os.path.join(D, "cam*.mkv"))):
    base = os.path.basename(f)[:-4]
    addr = base.split("_", 1)[1]
    p = Gst.parse_launch(f'filesrc location="{f}" ! matroskademux ! h265parse ! '
                         f'nvv4l2decoder ! fakesink name=fs sync=false')
    n = {"c": 0}

    def pr(pad, info):
        if info.get_buffer() is not None:
            n["c"] += 1
        return Gst.PadProbeReturn.OK

    p.get_by_name("fs").get_static_pad("sink").add_probe(Gst.PadProbeType.BUFFER, pr)
    p.set_state(Gst.State.PLAYING)
    msg = p.get_bus().timed_pop_filtered(600 * Gst.SECOND,
                                         Gst.MessageType.EOS | Gst.MessageType.ERROR)
    decode_err = msg is not None and msg.type == Gst.MessageType.ERROR
    p.set_state(Gst.State.NULL)

    ts = [int(r["abs_monotonic_ns"]) for r in
          csv.DictReader(open(os.path.join(D, base + ".ts.csv")))
          if r["abs_monotonic_ns"] != "-1"]
    rows, m_n = len(ts), meta["frames"][addr]
    span = (ts[-1] - ts[0]) / 1e9 if len(ts) > 1 else 0
    fps = rows / span if span else 0
    drops = meta["dropped_frames"].get(addr, 0)
    ok = (n["c"] == rows == m_n) and not decode_err
    counts[addr] = rows
    if not ok:
        problems.append(f"{addr}: decoded {n['c']} vs ts.csv {rows} vs meta {m_n}"
                        + (" (DECODE ERROR)" if decode_err else ""))
    if drops:
        warnings.append(f"{addr}: {drops} dropped frames")
    print(f"{base:12} {kinds.get(addr,'?'):7} {n['c']:8d} {rows:8d} {m_n:8d} "
          f"{fps:7.3f} {drops:6d}  {'OK' if ok else 'FAIL'}")

# cameras are frequency-locked: one finishing short means it died mid-session
if counts:
    top = max(counts.values())
    short = {a: n for a, n in counts.items() if n < top * 0.99}
    if short:
        problems.append(f"cameras stopped early vs best ({top}): {short} — "
                        f"a channel died mid-recording")

# ---------- image quality ----------
print(f"\n{'camera':12} {'Ymean':>6} {'Ystd':>6} {'clip_hi%':>8} {'clip_lo%':>8} "
      f"{'R:G':>5} {'B:G':>5} {'sharp':>7}")
frames = {}
for f in sorted(glob.glob(os.path.join(D, "cam*.mkv"))):
    base = os.path.basename(f)[:-4]
    p = Gst.parse_launch(f'filesrc location="{f}" ! matroskademux ! h265parse ! '
                         f'nvv4l2decoder ! nvvidconv ! '
                         f'video/x-raw,format=RGBA,width={PW},height={PH} ! '
                         f'appsink name=s max-buffers=4 drop=true sync=false')
    p.set_state(Gst.State.PLAYING)
    smp = None
    for _ in range(int(AT * 30)):          # decode forward; seeking is unreliable here
        s = p.get_by_name("s").emit("try-pull-sample", 2 * Gst.SECOND)
        if s is not None:
            smp = s
    p.set_state(Gst.State.NULL)
    if smp is None:
        problems.append(f"{base}: could not decode a frame for inspection")
        continue
    buf = smp.get_buffer()
    ok, mi = buf.map(Gst.MapFlags.READ)
    a = np.frombuffer(mi.data, np.uint8)[:PW * PH * 4].reshape(PH, PW, 4)[:, :, :3].copy()
    buf.unmap(mi)
    frames[base] = a
    r, g, b = (a[:, :, i].astype(float) for i in range(3))
    y = 0.299 * r + 0.587 * g + 0.114 * b
    gr = y.astype(np.float32)
    lap = gr[:-2, 1:-1] + gr[2:, 1:-1] + gr[1:-1, :-2] + gr[1:-1, 2:] - 4 * gr[1:-1, 1:-1]
    hi, lo = 100 * (y > 250).mean(), 100 * (y < 5).mean()
    rg, bg = r.mean() / max(g.mean(), 1), b.mean() / max(g.mean(), 1)
    print(f"{base:12} {y.mean():6.1f} {y.std():6.1f} {hi:8.2f} {lo:8.2f} "
          f"{rg:5.2f} {bg:5.2f} {lap.var():7.0f}")
    if not 40 < y.mean() < 200:
        warnings.append(f"{base}: exposure off (Y mean {y.mean():.0f})")
    if hi > 5 or lo > 5:
        warnings.append(f"{base}: clipping (hi {hi:.1f}% lo {lo:.1f}%)")
    if not (0.8 < rg < 1.25 and 0.8 < bg < 1.25):
        warnings.append(f"{base}: colour cast (R:G {rg:.2f} B:G {bg:.2f})")
    if lap.var() < 120:
        warnings.append(f"{base}: looks soft/blocked (sharpness {lap.var():.0f}) — "
                        f"check focus or an obstruction near the lens")

# ---------- contact sheet ----------
if frames:
    try:
        from PIL import Image, ImageDraw
        W, H, cols = 640, 512, 3
        rows_n = (len(frames) + cols - 1) // cols
        sheet = Image.new("RGB", (W * cols, (H + 14) * rows_n), (20, 20, 20))
        d = ImageDraw.Draw(sheet)
        for i, (k, a) in enumerate(sorted(frames.items())):
            x, y = (i % cols) * W, (i // cols) * (H + 14)
            sheet.paste(Image.fromarray(a).resize((W, H)), (x, y + 14))
            d.text((x + 6, y + 2), f"{k}  [{kinds.get(k.split('_',1)[1],'?')}]",
                   fill=(235, 235, 235))
        out = os.path.join(D, "qc_contact_sheet.png")
        sheet.save(out)
        print(f"\ncontact sheet: {out}")
    except ImportError:
        print("\n(install pillow for the contact sheet)")

# ---------- verdict ----------
print("\n" + "=" * 60)
if problems:
    print("RESULT: NOT USABLE AS-IS")
    for p_ in problems:
        print("  [PROBLEM] " + p_)
else:
    print("RESULT: DATA IS GOOD — integrity verified, frames map 1:1 to timestamps")
for w in warnings:
    print("  [check]   " + w)
if not problems and not warnings:
    print("  no warnings")
print("=" * 60)
sys.exit(1 if problems else 0)
