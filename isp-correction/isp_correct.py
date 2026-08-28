#!/usr/bin/env python3
"""
Downstream ISP correction for STURDeCAM31 cameras.

Recovers geometry / shading / color in the capture pipeline instead of in the
camera's on-chip ISP. This is the independent fix for the narrow cameras whose
ISP boot data was never provisioned (they run generic tuning) -- but it works
for every camera and is standard AV practice (you calibrate each camera anyway).

Cameras are addressed by STABLE sensor id (bus-addr, e.g. 9-0043), never by the
volatile /dev/videoN number. bus 9 = deserializer #1 (wide 128.7deg),
bus 10 = deserializer #2 (narrow 54deg).

Subcommands:
  capture      grab frame(s) from a camera -> PNG (+ .npy BGR)
  color-gray   gray-world white balance a frame            [any scene]
  undistort    FOV-based fisheye straighten, no calibration [any scene]
  shade-calib  build vignetting gain map from flat-field frames
  shade-apply  apply a shading gain map to a frame
  calibrate    checkerboard intrinsics (fisheye|pinhole)
  apply        compose shading + undistort + WB on a frame
Run `isp_correct.py <sub> -h` for options.
"""
import argparse, subprocess, sys, os, glob
import numpy as np
import cv2

W, H = 1920, 1536
FRAME_BYTES = W * H * 2

# ---------- camera I/O -------------------------------------------------------

def node_for(cam):
    """cam = 'N' (video node) or 'bus-addr' (e.g. 9-0043) -> /dev/videoN path."""
    if cam.isdigit():
        return f"/dev/video{cam}"
    out = subprocess.run(["v4l2-ctl", "--list-devices"], capture_output=True, text=True).stdout
    dev = None
    for line in out.splitlines():
        if line and not line.startswith(("\t", " ")):
            dev = line
        elif "/dev/video" in line and dev and f"isx031 {cam}" in dev:
            return line.strip()
    # fallback: scan each node's card name
    for p in sorted(glob.glob("/dev/video*")):
        info = subprocess.run(["v4l2-ctl", "-d", p, "--info"], capture_output=True, text=True).stdout
        if f"isx031 {cam}" in info:
            return p
    sys.exit(f"camera '{cam}' not found")

def uyvy_to_bgr(raw):
    f = raw.reshape(H, W, 2)
    Y = f[:, :, 1].astype(np.float32)
    uv = f[:, :, 0].astype(np.float32).reshape(H, W // 2, 2)
    U = np.repeat(uv[:, :, 0], 2, axis=1)
    V = np.repeat(uv[:, :, 1], 2, axis=1)
    yy = (Y - 16.0) * (255.0 / 219.0)
    uu, vv = U - 128.0, V - 128.0
    B = yy + 2.018 * uu
    G = yy - 0.391 * uu - 0.813 * vv
    R = yy + 1.596 * vv
    return np.clip(np.dstack([B, G, R]), 0, 255).astype(np.uint8)

def grab(cam, frames=20):
    """Stream `frames` frames, return the LAST as BGR (AE settled)."""
    dev = node_for(cam)
    tmp = "/tmp/_isp_grab.uyvy"
    subprocess.run(["v4l2-ctl", "-d", dev,
                    "--set-fmt-video=width=1920,height=1536,pixelformat=UYVY",
                    "--stream-mmap", f"--stream-count={frames}",
                    f"--stream-to={tmp}"],
                   check=True, capture_output=True, timeout=40)
    data = np.fromfile(tmp, dtype=np.uint8)
    n = len(data) // FRAME_BYTES
    if n == 0:
        sys.exit(f"no frames from {dev}")
    last = data[(n - 1) * FRAME_BYTES:n * FRAME_BYTES]
    os.remove(tmp)
    return uyvy_to_bgr(last)

# ---------- corrections ------------------------------------------------------

def gray_world(bgr):
    """Gray-world white balance: scale each channel so its mean == global mean."""
    b, g, r = [bgr[:, :, i].astype(np.float32) for i in range(3)]
    mb, mg, mr = b.mean(), g.mean(), r.mean()
    mgray = (mb + mg + mr) / 3.0
    b *= mgray / max(mb, 1e-6); g *= mgray / max(mg, 1e-6); r *= mgray / max(mr, 1e-6)
    return np.clip(np.dstack([b, g, r]), 0, 255).astype(np.uint8)

def undistort_fov(bgr, hfov_deg, out_hfov_deg=90.0):
    """Equidistant-fisheye -> rectilinear remap using only the known lens HFOV.
    No calibration; approximate but straightens lines. Crops FOV to out_hfov."""
    h, w = bgr.shape[:2]
    cx, cy = w / 2.0, h / 2.0
    theta_max = np.radians(hfov_deg) / 2.0
    f_fish = (w / 2.0) / theta_max                       # r_in = f_fish * theta
    f_out = (w / 2.0) / np.tan(np.radians(out_hfov_deg) / 2.0)
    xs, ys = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    x = (xs - cx) / f_out
    y = (ys - cy) / f_out
    theta = np.arctan(np.sqrt(x * x + y * y))
    phi = np.arctan2(y, x)
    r_in = f_fish * theta
    map_x = (cx + r_in * np.cos(phi)).astype(np.float32)
    map_y = (cy + r_in * np.sin(phi)).astype(np.float32)
    return cv2.remap(bgr, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)

def shade_calibrate(flat_bgrs):
    """From flat-field (uniform illumination) frames, build a per-channel gain
    map that flattens vignetting: gain = max_channel_value / local_value."""
    stack = np.mean([b.astype(np.float32) for b in flat_bgrs], axis=0)
    stack = cv2.GaussianBlur(stack, (0, 0), 25)          # smooth: shading is low-freq
    gain = np.zeros_like(stack)
    for c in range(3):
        ch = stack[:, :, c]
        gain[:, :, c] = ch.max() / np.clip(ch, 1e-3, None)
    return gain.astype(np.float32)

def shade_apply(bgr, gain):
    return np.clip(bgr.astype(np.float32) * gain, 0, 255).astype(np.uint8)

# ---------- CLI --------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("capture"); p.add_argument("--cam", required=True)
    p.add_argument("--frames", type=int, default=20); p.add_argument("--out", required=True)

    p = sub.add_parser("color-gray"); p.add_argument("--in", dest="inp", required=True)
    p.add_argument("--out", required=True)

    p = sub.add_parser("undistort"); p.add_argument("--in", dest="inp", required=True)
    p.add_argument("--hfov", type=float, required=True)
    p.add_argument("--out-hfov", type=float, default=90.0); p.add_argument("--out", required=True)

    p = sub.add_parser("shade-calib"); p.add_argument("--flat", nargs="+", required=True)
    p.add_argument("--out", required=True)

    p = sub.add_parser("shade-apply"); p.add_argument("--in", dest="inp", required=True)
    p.add_argument("--map", required=True); p.add_argument("--out", required=True)

    p = sub.add_parser("calibrate"); p.add_argument("--images", nargs="+", required=True)
    p.add_argument("--model", choices=["fisheye", "pinhole"], required=True)
    p.add_argument("--cols", type=int, required=True); p.add_argument("--rows", type=int, required=True)
    p.add_argument("--square-mm", type=float, default=25.0); p.add_argument("--out", required=True)

    p = sub.add_parser("apply"); p.add_argument("--in", dest="inp", required=True)
    p.add_argument("--shade"); p.add_argument("--undistort-hfov", type=float)
    p.add_argument("--wb", action="store_true"); p.add_argument("--out", required=True)

    a = ap.parse_args()

    if a.cmd == "capture":
        img = grab(a.cam, a.frames)
        cv2.imwrite(a.out, img); np.save(a.out + ".npy", img)
        print(f"saved {a.out} ({img.shape[1]}x{img.shape[0]})")

    elif a.cmd == "color-gray":
        img = cv2.imread(a.inp); out = gray_world(img)
        cv2.imwrite(a.out, out)
        print(f"WB: means {img.reshape(-1,3).mean(0).round(1)} -> {out.reshape(-1,3).mean(0).round(1)}")

    elif a.cmd == "undistort":
        img = cv2.imread(a.inp); cv2.imwrite(a.out, undistort_fov(img, a.hfov, a.out_hfov))
        print(f"undistorted {a.hfov}deg fisheye -> {a.out_hfov}deg rectilinear -> {a.out}")

    elif a.cmd == "shade-calib":
        flats = []
        for g in a.flat:
            for f in sorted(glob.glob(g)):
                im = cv2.imread(f); flats.append(im) if im is not None else None
        if not flats: sys.exit("no flat-field images loaded")
        gain = shade_calibrate(flats)
        np.savez_compressed(a.out, gain=gain)
        print(f"shading map from {len(flats)} flats -> {a.out}  gain range {gain.min():.2f}..{gain.max():.2f}")

    elif a.cmd == "shade-apply":
        img = cv2.imread(a.inp); gain = np.load(a.map)["gain"]
        cv2.imwrite(a.out, shade_apply(img, gain)); print(f"shading applied -> {a.out}")

    elif a.cmd == "calibrate":
        calibrate(a)

    elif a.cmd == "apply":
        img = cv2.imread(a.inp); steps = []
        if a.shade:
            img = shade_apply(img, np.load(a.shade)["gain"]); steps.append("shade")
        if a.undistort_hfov:
            img = undistort_fov(img, a.undistort_hfov); steps.append("undistort")
        if a.wb:
            img = gray_world(img); steps.append("wb")
        cv2.imwrite(a.out, img); print(f"applied [{'+'.join(steps) or 'none'}] -> {a.out}")

def calibrate(a):
    """Checkerboard intrinsics. `cols`x`rows` = INNER corners."""
    objp = np.zeros((a.rows * a.cols, 3), np.float32)
    objp[:, :2] = np.mgrid[0:a.cols, 0:a.rows].T.reshape(-1, 2) * a.square_mm
    objpoints, imgpoints, shape = [], [], None
    files = [f for g in a.images for f in sorted(glob.glob(g))]
    for f in files:
        img = cv2.imread(f); gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY); shape = gray.shape[::-1]
        ok, corners = cv2.findChessboardCorners(gray, (a.cols, a.rows), None)
        print(f"  {os.path.basename(f)}: {'found' if ok else 'NOT found'}")
        if ok:
            corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1),
                                       (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.1))
            objpoints.append(objp); imgpoints.append(corners)
    if len(objpoints) < 5:
        sys.exit(f"need >=5 good views, got {len(objpoints)}")
    if a.model == "fisheye":
        K = np.zeros((3, 3)); D = np.zeros((4, 1))
        objp2 = [o.reshape(-1, 1, 3) for o in objpoints]
        rms, K, D, *_ = cv2.fisheye.calibrate(
            objp2, imgpoints, shape, K, D, flags=cv2.fisheye.CALIB_RECOMPUTE_EXTRINSIC)
    else:
        rms, K, D, *_ = cv2.calibrateCamera(objpoints, imgpoints, shape, None, None)
    np.savez(a.out, K=K, D=D, model=a.model, shape=shape)
    print(f"\n  RMS reproj error: {rms:.3f} px   ({len(objpoints)} views)\n  K=\n{K}\n  D={D.ravel()}\n  saved {a.out}")

if __name__ == "__main__":
    main()
