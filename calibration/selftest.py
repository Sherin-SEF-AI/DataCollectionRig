"""
Ground-truth validation for charuco.py — no cameras needed.

  python3 selftest.py            # analytic + rendered tests
  python3 selftest.py --quick    # analytic only (~2 s)

Analytic tests project the board with a KNOWN K/D and check the solver gets it
back. Rendered tests additionally synthesize photo-like images (perspective
warp of the printed board through the real distortion model) and run the whole
detect -> measure -> calibrate path on them, so a broken board convention or
detector setting fails here rather than in the field.
"""
import sys
import math
import time
import tempfile

import cv2
import numpy as np

import charuco as ch

WIDE = dict(name="wide FQ 128.7deg", model="fisheye", size=(960, 768), hfov=128.7,
            f=428.0, D=np.array([-0.021, 0.004, -0.0012, 0.0002]),
            dist=(0.20, 0.55), theta_max=72.0)
NARROW = dict(name="narrow FS 54deg", model="pinhole", size=(960, 768), hfov=54.04,
              f=942.0, D=np.array([-0.291, 0.113, 0.0004, -0.0006, -0.021]),
              dist=(0.45, 1.30), theta_max=31.0)
FAILS = []


def check(label, ok, detail=""):
    print(f"  [{'PASS' if ok else 'FAIL'}] {label}" + (f"  {detail}" if detail else ""))
    if not ok:
        FAILS.append(label)
    return ok


def truth_K(cam):
    if "K" in cam:
        return cam["K"]
    w, h = cam["size"]
    k = w / 960.0                      # offsets are quoted at 960x768
    return np.array([[cam["f"], 0, w / 2 - 7.5 * k],
                     [0, cam["f"], h / 2 + 5.0 * k], [0, 0, 1]], np.float64)


def _rot_to(v):
    """Rotation taking the board normal (0,0,1) onto unit vector v."""
    a = np.cross([0, 0, 1.0], v)
    s, c = np.linalg.norm(a), float(np.dot([0, 0, 1.0], v))
    if s < 1e-9:
        return np.eye(3) if c > 0 else np.diag([1.0, -1.0, -1.0])
    return cv2.Rodrigues(a / s * math.atan2(s, c))[0]


def poses(n, spec, dist_range, theta_max_deg, tilt_deg=40.0):
    """Board poses spread over the field of view, deterministic (fixed seed).

    Boards are placed at an explicit FIELD ANGLE from the optical axis rather
    than at a lateral offset — on a 128.7deg lens the two are wildly different,
    and the image rim only gets data if you aim at it. A third of the poses go
    to the outer rim on purpose; without that the fisheye fit extrapolates
    garbage past the observed field (see test_extrapolation).
    """
    rng = np.random.default_rng(7)
    bw = spec.squares_x * spec.square_mm / 1000.0
    bh = spec.squares_y * spec.square_mm / 1000.0
    tmax = math.radians(theta_max_deg)
    out = []
    for i in range(n):
        z = rng.uniform(*dist_range)
        if i % 3 == 0:                       # rim
            th = tmax * rng.uniform(0.75, 1.0)
        else:                                # uniform over the disc
            th = tmax * math.sqrt(rng.uniform(0, 1))
        ph = rng.uniform(0, 2 * math.pi)
        d = np.array([math.sin(th) * math.cos(ph),
                      math.sin(th) * math.sin(ph), math.cos(th)])
        centre = z * d
        # Square on to the camera, then tilted for foreshortening. The board
        # normal follows +d, NOT -d: at identity OpenCV's board faces the
        # camera with its normal pointing away along +z, and flipping it
        # renders the board mirrored, which no marker detector will accept.
        R = _rot_to(d)
        ax = rng.normal(size=3)
        ax /= np.linalg.norm(ax)
        R = cv2.Rodrigues(ax * math.radians(rng.uniform(-tilt_deg, tilt_deg)))[0] @ R
        t = (centre - R @ np.array([bw / 2, bh / 2, 0.0])).reshape(3, 1)
        out.append((cv2.Rodrigues(R)[0].reshape(3, 1), t))
    return out


def project(objp, rvec, tvec, K, D, model):
    if model == "fisheye":
        p, _ = cv2.fisheye.projectPoints(objp.reshape(1, -1, 3).astype(np.float64),
                                         rvec, tvec, K, D.reshape(4, 1))
    else:
        p, _ = cv2.projectPoints(objp.astype(np.float64), rvec, tvec, K, D)
    return p.reshape(-1, 2)


# --------------------------------------------------------------------------
def analytic_views(cam, spec, det, n=36, noise=0.10, seed=3, theta_max=None):
    """Synthetic detections: project the true corners, keep the ones that land
    in frame, add sub-pixel noise like a real corner refiner would have."""
    rng = np.random.default_rng(seed)
    K, D, model, size = truth_K(cam), cam["D"], cam["model"], cam["size"]
    w, h = size
    views = []
    for rvec, tvec in poses(n, spec, cam["dist"], theta_max or cam["theta_max"]):
        p = project(det.objp, rvec, tvec, K, D, model)
        if not np.isfinite(p).all():
            continue
        inside = (p[:, 0] > 1) & (p[:, 0] < w - 2) & (p[:, 1] > 1) & (p[:, 1] < h - 2)
        # a board seen from behind projects "valid" points; reject it
        R, _ = cv2.Rodrigues(rvec)
        if (R @ det.objp.T + tvec)[2].min() <= 0.05:
            continue
        if inside.sum() < 20:
            continue
        idx = np.nonzero(inside)[0]
        pts = p[idx] + rng.normal(0, noise, (len(idx), 2))
        v = ch.measure_view(
            det, pts.reshape(-1, 1, 2).astype(np.float32),
            idx.reshape(-1, 1).astype(np.int32), size,
            ch.guess_camera_matrix(size, cam["hfov"], model), sharpness=200.0)
        # a board this small in frame would never be detected for real, and it
        # is geometrically degenerate — the app rejects these too
        if v.area_frac < ch.MIN_AREA_FRAC:
            continue
        views.append(v)
    return views


def test_analytic(cam):
    print(f"\n{cam['name']} — analytic ({cam['model']})")
    spec = ch.BoardSpec()
    det = ch.Detector(spec)
    views = analytic_views(cam, spec, det, n=48)
    check("enough usable views", len(views) >= 15, f"{len(views)} views")
    if len(views) < 8:
        return
    hfov = cam["hfov"]
    K0 = ch.guess_camera_matrix(cam["size"], hfov, cam["model"])
    t0 = time.time()
    res = ch.calibrate(views, det, cam["size"], cam["model"], K0)
    dt = time.time() - t0
    Kt = truth_K(cam)
    ef = abs(res.K[0, 0] - Kt[0, 0]) / Kt[0, 0] * 100
    ec = math.hypot(res.K[0, 2] - Kt[0, 2], res.K[1, 2] - Kt[1, 2])
    check("focal length within 1%", ef < 1.0, f"{ef:.3f}% off ({res.K[0,0]:.1f} vs {Kt[0,0]:.1f})")
    check("principal point within 8 px", ec < 8.0, f"{ec:.2f} px off")
    check("RMS below noise+0.15 px", res.rms < 0.25, f"RMS {res.rms:.3f} px ({dt:.1f}s)")
    check("pixel aspect ~1", abs(res.aspect - 1) <= 0.01, f"{res.aspect:.5f}")
    check("FOV recovered", abs(res.hfov - hfov) < 6.0, f"{res.hfov:.1f}deg vs {hfov}deg")
    check("no extrapolation warning on good coverage", not res.extrapolating,
          f"radial coverage {res.radial_cover*100:.0f}%, "
          f"field angle {res.theta_cover_deg:.0f}deg" +
          ("; " + " | ".join(res.warnings) if res.warnings else ""))

    # undistortion must be numerically sane over the whole frame
    m1, m2 = ch.undistort_maps(res)
    check("undistort maps finite", bool(np.isfinite(m1).all()), f"{m1.shape}")

    # outlier pruning: three views wrecked by 3 px of noise must be dropped
    rng = np.random.default_rng(11)
    bad = []
    for v in views[:3]:
        b = ch.measure_view(det, (v.ch_corners + rng.normal(0, 3.0, v.ch_corners.shape)
                                  ).astype(np.float32), v.ch_ids, v.size, K0)
        bad.append(b)
    mixed = views + bad
    pruned, dropped = ch.calibrate_pruned(mixed, det, cam["size"], cam["model"], K0)
    hit = sum(1 for i in dropped if i >= len(views))
    check("pruning finds the corrupted views", hit >= 2,
          f"dropped {len(dropped)} views, {hit}/3 were the bad ones, "
          f"RMS {pruned.rms:.3f}")

    # persistence round-trip
    with tempfile.TemporaryDirectory() as d:
        pj, py = ch.save_result(f"{d}/i.json", res)
        back = ch.load_result(pj)
        fs = cv2.FileStorage(py, cv2.FILE_STORAGE_READ)   # must outlive getNode()
        yk = fs.getNode("camera_matrix").mat()
        fs.release()
        check("save/load intrinsics round-trip",
              np.allclose(back.K, res.K) and np.allclose(back.D, res.D)
              and yk is not None and np.allclose(yk, res.K))
        ch.save_views(f"{d}/v.npz", views)
        vb = ch.load_views(f"{d}/v.npz")
        check("save/load views round-trip",
              len(vb) == len(views) and np.allclose(vb[0].ch_corners, views[0].ch_corners))


# --------------------------------------------------------------------------
def test_extrapolation():
    """The silent killer: a fisheye fit from centre-only views has a fine RMS
    but invents the distortion at the rim. It must be flagged."""
    print("\nextrapolation detection (fisheye, centre-only views)")
    spec = ch.BoardSpec()
    det = ch.Detector(spec)
    cam = WIDE
    views = analytic_views(cam, spec, det, n=40, theta_max=22.0)
    K0 = ch.guess_camera_matrix(cam["size"], cam["hfov"], "fisheye")
    res = ch.calibrate(views, det, cam["size"], "fisheye", K0)
    check("RMS still looks good (that's the trap)", res.rms < 0.3,
          f"RMS {res.rms:.3f} px from {res.n_views} views")
    check("flagged as extrapolating", res.extrapolating,
          f"radial coverage {res.radial_cover*100:.0f}%")
    check("warning explains what to do", any("corner" in w.lower() for w in res.warnings),
          res.warnings[0][:80] if res.warnings else "no warning")


_RAY_CACHE = {}
_TEX_CACHE = {}


def _rays(cam):
    """Unit-depth ray direction for every pixel. Depends only on K/D/size, so
    it is computed once per camera instead of once per rendered frame."""
    K, D, model, (w, h) = truth_K(cam), cam["D"], cam["model"], cam["size"]
    key = (w, h, model, K.tobytes(), D.tobytes())
    if key not in _RAY_CACHE:
        # +0.5 here and -0.5 on the texture coordinate below: the image grid is
        # centre-referenced (integer u == pixel centre, as projectPoints
        # assumes) while the texture is edge-referenced. Getting this wrong
        # leaves a 0.5*(1-minification) px bias in every rendered corner —
        # invisible in the RMS, fatal to a ground-truth comparison.
        u, v = np.meshgrid(np.arange(w, dtype=np.float64) + 0.5,
                           np.arange(h, dtype=np.float64) + 0.5)
        pix = np.stack([u.ravel(), v.ravel()], 1).reshape(-1, 1, 2)
        if model == "fisheye":
            nrm = cv2.fisheye.undistortPoints(pix, K, D.reshape(4, 1))
        else:
            nrm = cv2.undistortPoints(pix, K, D)
        _RAY_CACHE[key] = (np.concatenate([nrm.reshape(-1, 2),
                                           np.ones((w * h, 1))], 1),
                           u.ravel(), v.ravel())
    return _RAY_CACHE[key]


def render(spec, cam, rvec, tvec, texture, px_per_m, bg=90):
    """Photo-like synthetic frame: inverse-map every output pixel through the
    true camera model onto the board plane and sample the printed texture."""
    w, h = cam["size"]
    d, u, v = _rays(cam)
    R, _ = cv2.Rodrigues(rvec)
    n = R[:, 2]
    t = tvec.ravel()
    denom = d @ n
    with np.errstate(divide="ignore", invalid="ignore"):
        s = (n @ t) / denom
    P = d * s[:, None]
    B = (P - t) @ R                       # camera -> board coords
    mx = (B[:, 0] * px_per_m - 0.5).astype(np.float32)
    my = (B[:, 1] * px_per_m - 0.5).astype(np.float32)
    behind = (s <= 0) | ~np.isfinite(s)
    mx[behind] = -1
    my[behind] = -1
    # INTER_AREA is NOT supported by remap (it silently returns an empty
    # frame), and plain INTER_LINEAR aliases badly when the board is minified
    # — that alone biased detected corners by ~1 px. Prefilter the texture by
    # the actual minification factor instead.
    th, tw = texture.shape[:2]
    # only pixels that actually land ON the board tell us the minification;
    # grazing rays hit the plane kilometres away and would suggest an absurd
    # blur radius
    ok = (~behind) & (mx >= 0) & (mx < tw) & (my >= 0) & (my < th)
    if ok.sum() > 100:
        span = math.hypot(np.ptp(mx[ok]), np.ptp(my[ok]))         # texture px
        img_span = math.hypot(np.ptp(u[ok]), np.ptp(v[ok]))       # image px
        scale = img_span / max(span, 1e-6)
        if scale < 0.95:
            sig = round(min(0.5 / max(scale, 1e-3), 12.0), 1)
            key = (id(texture), sig)
            if key not in _TEX_CACHE:
                if len(_TEX_CACHE) > 12:
                    _TEX_CACHE.clear()
                k = int(sig * 6) | 1
                _TEX_CACHE[key] = cv2.GaussianBlur(texture, (k, k), sig)
            texture = _TEX_CACHE[key]
    img = cv2.remap(texture, mx.reshape(h, w), my.reshape(h, w),
                    cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                    borderValue=bg)
    # a touch of blur + sensor noise so subpixel refinement has something real
    img = cv2.GaussianBlur(img, (3, 3), 0.7)
    rng = np.random.default_rng(int(abs(tvec[2, 0]) * 1e5) % 9999)
    return np.clip(img.astype(np.int16) + rng.normal(0, 2.0, img.shape), 0, 255
                   ).astype(np.uint8)


def scaled(cam, k=2):
    """Same lens at the rig's real 1920x1536. Detection needs ~4 px per marker
    module; at 960x768 a board filling a third of the frame only gives ~3, so
    the rendered test must run at full sensor size to mean anything."""
    c = dict(cam)
    c["size"] = (cam["size"][0] * k, cam["size"][1] * k)
    c["f"] = cam["f"] * k
    c["name"] = f"{cam['name']} @{c['size'][0]}x{c['size'][1]}"
    return c


def test_rendered(cam, n=18):
    cam = scaled(cam)
    print(f"\n{cam['name']} — rendered images ({cam['model']})")
    spec = ch.BoardSpec()
    det = ch.Detector(spec)
    px_per_mm = 10.0
    px_per_m = px_per_mm * 1000.0
    tex = ch.draw_board(spec, px_per_mm=px_per_mm, margin_mm=6.0)
    # draw_board pads by margin, so shift the board origin to match
    m = int(round(6.0 * px_per_mm))
    tex = tex[m:, m:]
    size = cam["size"]
    K0 = ch.guess_camera_matrix(size, cam["hfov"], cam["model"])
    views, detected, t0 = [], 0, time.time()
    # keep the whole board inside the frame here: this test validates the
    # detect -> calibrate path, while rim coverage is the analytic tests' job
    for rvec, tvec in poses(n, spec, cam["dist"], cam["theta_max"] * 0.5, 32.0):
        R, _ = cv2.Rodrigues(rvec)
        if (R @ det.objp.T + tvec)[2].min() <= 0.05:
            continue
        img = render(spec, cam, rvec, tvec, tex, px_per_m)
        cc, ci, _, _ = det.detect(img)
        if cc is None or len(ci) < 12:
            continue
        detected += 1
        # ground-truth corner positions for the ids we detected
        gt = project(det.objp[ci.ravel()], rvec, tvec, truth_K(cam), cam["D"], cam["model"])
        err = np.linalg.norm(gt - cc.reshape(-1, 2), axis=1)
        if err.mean() > 5:                 # a mis-associated board, not noise
            continue
        v = ch.measure_view(det, cc, ci, size, K0, ch.sharpness_of(img, cc))
        v._gt_err = float(err.mean())
        views.append(v)
    dt = time.time() - t0
    check("most rendered boards detect", detected >= n * 0.5,
          f"{detected}/{n} frames, {len(views)} kept ({dt:.1f}s)")
    if len(views) < 8:
        return
    gt_err = np.mean([v._gt_err for v in views])
    # Bounded by the renderer, not the detector: a plain inverse warp cannot
    # reproduce a real sensor's anisotropic footprint under perspective
    # foreshortening. Absolute sub-pixel accuracy is proven on the analytic
    # path instead; what this catches is detection actually breaking.
    check("detected corners match ground truth (renderer-limited)", gt_err < 0.5,
          f"mean {gt_err:.3f} px from true projection")
    res, dropped = ch.calibrate_pruned(views, det, size, cam["model"], K0)
    Kt = truth_K(cam)
    ef = abs(res.K[0, 0] - Kt[0, 0]) / Kt[0, 0] * 100
    ec = math.hypot(res.K[0, 2] - Kt[0, 2], res.K[1, 2] - Kt[1, 2])
    check("focal length within 2%", ef < 2.0, f"{ef:.2f}% off")
    check("principal point within 12 px", ec < 12.0, f"{ec:.1f} px off")
    check("RMS tracks the renderer's own corner error",
          res.rms < max(ch.RMS_GOOD, 3.5 * gt_err),
          f"RMS {res.rms:.3f} px vs {gt_err:.3f} px input error, "
          f"{res.n_views} views")
    q = ch.quality_report(views, size, res)
    print(f"    coverage {q['coverage']*100:.0f}%  foreshortened {q['skew_frac']*100:.0f}%  "
          f"edge views {q['edge']}")


def test_board_and_metrics():
    print("\nboard + metrics")
    spec = ch.BoardSpec()
    check("default board validates", spec.validate() == [], "11x8 DICT_5X5_100")
    check("corner count", spec.n_corners == 70, f"{spec.n_corners} interior corners")
    bad = ch.BoardSpec(squares_x=20, squares_y=20, dict_name="DICT_5X5_100")
    check("too-few-markers board is rejected", bad.validate() != [],
          bad.validate()[0] if bad.validate() else "")
    det = ch.Detector(spec)
    img = ch.draw_board(spec, px_per_mm=5)
    cc, ci, _, _ = det.detect(img)
    check("detects its own printable board", cc is not None and len(ci) == 70,
          f"{0 if ci is None else len(ci)}/70 corners")
    # a flat-on view must read as low tilt, a rotated one as high tilt
    size = (960, 768)
    K = ch.guess_camera_matrix(size, 60)
    flat = project(det.objp, np.zeros((3, 1)), np.array([[-0.11], [-0.08], [0.9]]),
                   K, np.zeros(5), "pinhole")
    vf = ch.measure_view(det, flat.reshape(-1, 1, 2).astype(np.float32),
                         np.arange(70).reshape(-1, 1).astype(np.int32), size, K)
    tilted = project(det.objp, np.array([[0.0], [0.7], [0.0]]),
                     np.array([[-0.11], [-0.08], [0.9]]), K, np.zeros(5), "pinhole")
    vt = ch.measure_view(det, tilted.reshape(-1, 1, 2).astype(np.float32),
                         np.arange(70).reshape(-1, 1).astype(np.int32), size, K)
    check("tilt metric tracks board rotation", vf.tilt_deg < 5 and vt.tilt_deg > 30,
          f"flat {vf.tilt_deg:.1f}deg, rotated {vt.tilt_deg:.1f}deg")
    check("pose distance separates them", ch.pose_distance(vf, vt) > 0.5,
          f"d = {ch.pose_distance(vf, vt):.2f}")
    check("identical views have ~zero distance", ch.pose_distance(vf, vf) < 1e-6)
    q = ch.quality_report([vf], size)
    check("quality report flags a single view", not q["ready"],
          f"{sum(1 for _, ok, _ in q['items'] if ok)}/{len(q['items'])} checks pass")


def main():
    quick = "--quick" in sys.argv
    print(f"charuco selftest — OpenCV {cv2.__version__}")
    test_board_and_metrics()
    for cam in (WIDE, NARROW):
        test_analytic(cam)
    test_extrapolation()
    if not quick:
        for cam in (WIDE, NARROW):
            test_rendered(cam)
    print()
    if FAILS:
        print(f"FAILED ({len(FAILS)}): " + "; ".join(FAILS))
        return 1
    print("all checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
