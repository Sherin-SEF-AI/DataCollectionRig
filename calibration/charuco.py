"""
ChArUco calibration core for the STURDeCAM31 rig — no Qt, no cameras, so it
can be unit-tested and run offline over saved images.

Default board is the Limelight one (11x8 squares, DICT_5X5_100); square and
marker length must be MEASURED WITH CALIPERS and entered in millimetres.

Note on scale: the intrinsics (fx, fy, cx, cy, distortion) do NOT depend on the
absolute square size — only on the marker/square ratio, which affects nothing
but detection geometry. Square size sets the unit of the per-view translations
(and of any rig extrinsics computed later), so get it right anyway.

OpenCV here is 4.6, which has the legacy free-function aruco API
(Dictionary_get / CharucoBoard_create / interpolateCornersCharuco). Shims below
keep it working on 4.7+ where those moved onto classes.
"""
import os
import json
import math
import time
from dataclasses import dataclass, field, asdict

import cv2
import numpy as np

CV_MAJOR, CV_MINOR = (int(x) for x in cv2.__version__.split(".")[:2])
NEW_API = (CV_MAJOR, CV_MINOR) >= (4, 7)

DICTS = [
    "DICT_4X4_50", "DICT_4X4_100", "DICT_4X4_250", "DICT_4X4_1000",
    "DICT_5X5_50", "DICT_5X5_100", "DICT_5X5_250", "DICT_5X5_1000",
    "DICT_6X6_50", "DICT_6X6_100", "DICT_6X6_250", "DICT_6X6_1000",
    "DICT_7X7_50", "DICT_7X7_100", "DICT_7X7_250", "DICT_7X7_1000",
    "DICT_APRILTAG_36h11",
]

MODELS = ["pinhole", "rational", "fisheye"]

# Coverage grid used for the "have I filled the frame?" heatmap.
GRID_X, GRID_Y = 6, 4

# Quality targets, from Limelight's ChArUco guide.
MIN_VIEWS = 25            # "at least 25 snapshots to begin"
GOOD_VIEWS = 50           # "at least 50 images" once familiar
SKEW_DEG = 25.0           # a view counts as foreshortened past this tilt
SKEW_FRACTION = 0.5       # "50% of your images should illustrate foreshortening"
MIN_EDGE_VIEWS = 4        # board must run off an edge/corner in some views
MIN_AREA_FRAC = 0.02      # a board smaller than this is too far to localise well
RMS_GOOD = 1.0            # "less than 1 pixel is considered good"
ASPECT_TOL = 0.01         # fx/fy within 0.99..1.01


# --------------------------------------------------------------------------
# board
# --------------------------------------------------------------------------
@dataclass
class BoardSpec:
    squares_x: int = 11
    squares_y: int = 8
    square_mm: float = 20.0
    marker_mm: float = 15.0
    dict_name: str = "DICT_5X5_100"
    legacy: bool = True     # 4.6-style marker layout; see make_board()

    @property
    def n_corners(self):
        return (self.squares_x - 1) * (self.squares_y - 1)

    @property
    def n_markers(self):
        return (self.squares_x * self.squares_y) // 2

    def key(self):
        return (self.squares_x, self.squares_y, round(self.square_mm, 4),
                round(self.marker_mm, 4), self.dict_name)

    def validate(self):
        """Return a list of human-readable problems ([] == fine)."""
        p = []
        if self.squares_x < 3 or self.squares_y < 3:
            p.append("board must be at least 3x3 squares")
        if not 0 < self.marker_mm < self.square_mm:
            p.append("marker length must be >0 and smaller than the square length")
        if self.dict_name not in DICTS:
            p.append(f"unknown dictionary {self.dict_name}")
        else:
            avail = int(self.dict_name.rsplit("_", 1)[1]) if "APRIL" not in self.dict_name else 587
            if self.n_markers > avail:
                p.append(f"board needs {self.n_markers} markers, "
                         f"{self.dict_name} only has {avail}")
        return p


def make_dictionary(spec):
    d = getattr(cv2.aruco, spec.dict_name)
    return (cv2.aruco.getPredefinedDictionary(d) if NEW_API
            else cv2.aruco.Dictionary_get(d))


def make_board(spec):
    """Build the CharucoBoard in METRES (square_mm is what the user measured)."""
    dictionary = make_dictionary(spec)
    sq, mk = spec.square_mm / 1000.0, spec.marker_mm / 1000.0
    if NEW_API:
        b = cv2.aruco.CharucoBoard((spec.squares_x, spec.squares_y), sq, mk, dictionary)
        # 4.6 and 4.7+ number/orient the markers differently; boards printed
        # from the old API (Limelight's included) need legacy mode or the
        # marker ids will not line up with the chessboard corners.
        if spec.legacy and hasattr(b, "setLegacyPattern"):
            b.setLegacyPattern(True)
        return b
    return cv2.aruco.CharucoBoard_create(spec.squares_x, spec.squares_y, sq, mk, dictionary)


def board_object_points(board):
    return np.asarray(board.getChessboardCorners() if NEW_API
                      else board.chessboardCorners, np.float32).reshape(-1, 3)


def draw_board(spec, px_per_mm=4.0, margin_mm=10.0):
    """Printable image of the configured board (for checking the dictionary
    matches the sheet you actually own, or printing a new one)."""
    board = make_board(spec)
    w = int(round(spec.squares_x * spec.square_mm * px_per_mm))
    h = int(round(spec.squares_y * spec.square_mm * px_per_mm))
    img = (board.generateImage((w, h)) if NEW_API else board.draw((w, h)))
    m = int(round(margin_mm * px_per_mm))
    out = np.full((h + 2 * m, w + 2 * m), 255, np.uint8)
    out[m:m + h, m:m + w] = img
    return out


# --------------------------------------------------------------------------
# detection
# --------------------------------------------------------------------------
class Detector:
    """Wraps the aruco detector + charuco interpolation for one board spec."""

    def __init__(self, spec):
        self.spec = spec
        self.dictionary = make_dictionary(spec)
        self.board = make_board(spec)
        self.objp = board_object_points(self.board)
        if NEW_API:
            self.params = cv2.aruco.DetectorParameters()
        else:
            self.params = cv2.aruco.DetectorParameters_create()
        self.params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        self.params.cornerRefinementWinSize = 5
        # Wide-angle lenses bend the marker borders; the default 0.03 polygon
        # tolerance rejects markers near the frame edge, which is exactly where
        # we need them most for distortion estimation.
        self.params.polygonalApproxAccuracyRate = 0.05
        self.params.adaptiveThreshWinSizeMax = 45
        if NEW_API:
            self._det = cv2.aruco.ArucoDetector(self.dictionary, self.params)

    def _detect_markers(self, gray):
        if NEW_API:
            return self._det.detectMarkers(gray)
        return cv2.aruco.detectMarkers(gray, self.dictionary, parameters=self.params)

    def detect(self, gray, refine=True):
        """gray -> (charuco_corners (N,1,2) float32, charuco_ids (N,1) int32,
        marker_corners, marker_ids). Empty arrays when nothing is found."""
        corners, ids, rejected = self._detect_markers(gray)
        if ids is None or len(ids) == 0:
            return None, None, [], None
        if refine and len(rejected) and not NEW_API:
            corners, ids, rejected, _ = cv2.aruco.refineDetectedMarkers(
                gray, self.board, corners, ids, rejected)
        elif refine and len(rejected) and NEW_API:
            corners, ids, rejected, _ = self._det.refineDetectedMarkers(
                gray, self.board, corners, ids, rejected)
        if ids is None or len(ids) < 2:
            return None, None, corners, ids
        n, ch_c, ch_i = cv2.aruco.interpolateCornersCharuco(
            corners, ids, gray, self.board)
        if n is None or n < 1:
            return None, None, corners, ids
        # interpolateCornersCharuco already subpixel-refines against the image.
        return (np.asarray(ch_c, np.float32).reshape(-1, 1, 2),
                np.asarray(ch_i, np.int32).reshape(-1, 1),
                corners, ids)

    def object_points(self, ch_ids):
        return self.objp[np.asarray(ch_ids).ravel()].reshape(-1, 1, 3).astype(np.float32)


# --------------------------------------------------------------------------
# per-view metrics
# --------------------------------------------------------------------------
def guess_camera_matrix(size, hfov_deg, model="pinhole"):
    """Seed K from the datasheet FOV — 128.7deg for the wide (FQ) lenses,
    54.04deg for the narrow (FS). A sane starting point matters a lot for
    fisheye convergence."""
    w, h = size
    half = math.radians(hfov_deg) / 2.0
    f = (w / 2.0) / (half if model == "fisheye" else math.tan(half))
    return np.array([[f, 0, w / 2.0], [0, f, h / 2.0], [0, 0, 1]], np.float64)


def _hull_area(pts):
    if len(pts) < 3:
        return 0.0
    return float(cv2.contourArea(cv2.convexHull(pts.reshape(-1, 2).astype(np.float32))))


@dataclass
class View:
    """One accepted snapshot: just the detected corners (the image itself is
    optional and only kept so calibration can be re-run offline)."""
    ch_corners: np.ndarray
    ch_ids: np.ndarray
    size: tuple
    tilt_deg: float = 0.0
    area_frac: float = 0.0
    centroid: tuple = (0.0, 0.0)
    edge_touch: bool = False
    sharpness: float = 0.0
    rvec: np.ndarray = None
    tvec: np.ndarray = None
    t: float = 0.0
    path: str = None

    @property
    def n(self):
        return len(self.ch_ids)


def measure_view(det, ch_corners, ch_ids, size, K=None, sharpness=0.0):
    """Pose/coverage metrics for a candidate view. K may be a rough guess; the
    tilt is only used for diversity bucketing, so a biased estimate is fine."""
    w, h = size
    pts = ch_corners.reshape(-1, 2)
    cx, cy = pts.mean(axis=0)
    area = _hull_area(ch_corners) / float(w * h)
    m = 0.03
    edge = bool((pts[:, 0] < m * w).any() or (pts[:, 0] > (1 - m) * w).any() or
                (pts[:, 1] < m * h).any() or (pts[:, 1] > (1 - m) * h).any())
    tilt, rvec, tvec = 0.0, None, None
    if K is None:
        K = guess_camera_matrix(size, 100.0)
    if len(ch_ids) >= 6:
        objp = det.object_points(ch_ids)
        ok, rvec, tvec = cv2.solvePnP(objp, ch_corners, K, None,
                                      flags=cv2.SOLVEPNP_ITERATIVE)
        if ok:
            R, _ = cv2.Rodrigues(rvec)
            # angle between the board normal and the camera's optical axis
            nz = abs(float(R[2, 2]))
            tilt = math.degrees(math.acos(min(1.0, max(0.0, nz))))
        else:
            rvec = tvec = None
    return View(ch_corners=ch_corners, ch_ids=ch_ids, size=size,
                tilt_deg=tilt, area_frac=area, centroid=(float(cx), float(cy)),
                edge_touch=edge, sharpness=float(sharpness),
                rvec=rvec, tvec=tvec, t=time.time())


def pose_distance(a, b):
    """How different two views are (0 == identical). Combines board centre,
    apparent size and orientation so 'novelty' means something visual."""
    w, h = a.size
    d = math.hypot((a.centroid[0] - b.centroid[0]) / w,
                   (a.centroid[1] - b.centroid[1]) / h) * 2.0
    d += abs(math.sqrt(max(a.area_frac, 1e-9)) - math.sqrt(max(b.area_frac, 1e-9))) * 3.0
    if a.rvec is not None and b.rvec is not None:
        Ra, _ = cv2.Rodrigues(a.rvec)
        Rb, _ = cv2.Rodrigues(b.rvec)
        c = (np.trace(Ra.T @ Rb) - 1.0) / 2.0
        d += math.degrees(math.acos(min(1.0, max(-1.0, c)))) / 45.0
    return d


def corner_motion(prev, cur):
    """Mean pixel displacement between two detections, over the corners they
    have in common. Matching by ID matters: the detected count fluctuates from
    frame to frame even on a perfectly still board, so comparing whole arrays
    would report 'moving' forever."""
    if prev is None or cur is None:
        return None
    (pc, pi), (cc, ci) = prev, cur
    common, ia, ib = np.intersect1d(np.asarray(pi).ravel(), np.asarray(ci).ravel(),
                                    return_indices=True)
    if len(common) < 6:
        return None
    d = pc.reshape(-1, 2)[ia] - cc.reshape(-1, 2)[ib]
    return float(np.linalg.norm(d, axis=1).mean())


def sharpness_of(gray, ch_corners):
    """Laplacian variance inside the board's bounding box — catches motion
    blur, which silently biases corner positions."""
    pts = ch_corners.reshape(-1, 2)
    x0, y0 = np.maximum(pts.min(axis=0).astype(int) - 4, 0)
    x1, y1 = pts.max(axis=0).astype(int) + 4
    x1 = min(int(x1), gray.shape[1]); y1 = min(int(y1), gray.shape[0])
    if x1 - x0 < 16 or y1 - y0 < 16:
        return 0.0
    roi = gray[y0:y1, x0:x1]
    if roi.shape[0] > 512:                    # variance is scale-dependent;
        s = roi.shape[0] // 512 + 1           # normalise the sampling a bit
        roi = roi[::s, ::s]
    return float(cv2.Laplacian(roi, cv2.CV_32F).var())


# --------------------------------------------------------------------------
# coverage
# --------------------------------------------------------------------------
def coverage_grid(views, size, gx=GRID_X, gy=GRID_Y):
    """Counts of corners per cell over all views."""
    g = np.zeros((gy, gx), np.int32)
    w, h = size
    for v in views:
        p = v.ch_corners.reshape(-1, 2)
        ix = np.clip((p[:, 0] / w * gx).astype(int), 0, gx - 1)
        iy = np.clip((p[:, 1] / h * gy).astype(int), 0, gy - 1)
        np.add.at(g, (iy, ix), 1)
    return g


def quality_report(views, size, result=None):
    """The checklist the GUI shows: (label, ok, detail) tuples + a summary."""
    n = len(views)
    g = coverage_grid(views, size)
    cells = g.size
    covered = int((g > 0).sum())
    cov = covered / cells if cells else 0.0
    skew = sum(1 for v in views if v.tilt_deg >= SKEW_DEG)
    skew_f = skew / n if n else 0.0
    edge = sum(1 for v in views if v.edge_touch)
    near = sum(1 for v in views if v.area_frac >= 0.30)
    far = sum(1 for v in views if v.area_frac <= 0.12)
    items = [
        ("views >= 25", n >= MIN_VIEWS, f"{n} captured (50+ is better)"),
        ("frame coverage", cov >= 0.9, f"{covered}/{cells} cells ({cov*100:.0f}%)"),
        (f"foreshortened >= {int(SKEW_FRACTION*100)}%", skew_f >= SKEW_FRACTION,
         f"{skew}/{n} views tilted >{SKEW_DEG:.0f}deg" if n else "none"),
        ("board off an edge", edge >= MIN_EDGE_VIEWS,
         f"{edge} views touch the border"),
        ("near + far views", near >= 3 and far >= 3,
         f"{near} close, {far} distant"),
    ]
    if result is not None:
        items.append(("reprojection < 1 px", result.rms < RMS_GOOD,
                      f"RMS {result.rms:.3f} px"))
        items.append(("pixel aspect 0.99-1.01",
                      abs(result.aspect - 1.0) <= ASPECT_TOL,
                      f"fx/fy = {result.aspect:.4f}"))
    ready = n >= MIN_VIEWS and cov >= 0.9 and skew_f >= SKEW_FRACTION
    return {"items": items, "ready": ready, "coverage": cov, "grid": g,
            "n": n, "skew_frac": skew_f, "edge": edge}


# --------------------------------------------------------------------------
# calibration
# --------------------------------------------------------------------------
@dataclass
class CalibResult:
    model: str
    K: np.ndarray
    D: np.ndarray
    size: tuple
    rms: float
    per_view: np.ndarray            # mean reprojection error per view, px
    n_views: int
    n_points: int
    hfov: float = 0.0
    vfov: float = 0.0
    aspect: float = 1.0
    used_idx: list = field(default_factory=list)
    dropped_idx: list = field(default_factory=list)
    board: dict = None
    stamp: str = ""
    radial_cover: float = 0.0     # furthest corner seen / image corner radius
    theta_cover_deg: float = 0.0  # field angle actually constrained by data
    extrapolating: bool = False   # model is guessing past the observed field
    warnings: list = field(default_factory=list)

    def summary(self):
        fx, fy = self.K[0, 0], self.K[1, 1]
        return (f"{self.model}  RMS {self.rms:.3f} px  |  "
                f"fx {fx:.1f} fy {fy:.1f} cx {self.K[0,2]:.1f} cy {self.K[1,2]:.1f}  |  "
                f"FOV {self.hfov:.1f}x{self.vfov:.1f}deg  |  {self.n_views} views")


class CalibError(RuntimeError):
    pass


def _kb_radius(theta, f, D):
    k1, k2, k3, k4 = (list(np.asarray(D, np.float64).ravel()) + [0, 0, 0, 0])[:4]
    t2 = theta * theta
    return f * theta * (1 + k1 * t2 + k2 * t2 ** 2 + k3 * t2 ** 3 + k4 * t2 ** 4)


def fisheye_valid_radius(f, D, max_theta=2.7):
    """(theta, r) at which the fitted Kannala-Brandt curve stops increasing.
    A well-conditioned fit rises monotonically past the image corner; one fitted
    from data that never reached the corners turns over early, and every pixel
    beyond that radius is pure extrapolation."""
    th = np.linspace(1e-6, max_theta, 2000)
    r = _kb_radius(th, f, D)
    turn = np.nonzero(np.diff(r) <= 0)[0]
    i = int(turn[0]) if len(turn) else len(th) - 1
    return float(th[i]), float(r[i])


def fisheye_angle(r_px, f, D):
    """Incidence angle (rad) for a point r_px from the principal point, by
    inverting the KB polynomial. Bisection, not cv2.fisheye.undistortPoints:
    that returns tan(theta), which blows up at exactly the >=90deg field angles
    these 128.7deg lenses actually have. NaN past the model's valid radius."""
    th_max, r_max = fisheye_valid_radius(f, D)
    if not np.isfinite(r_px) or r_px > r_max:
        return float("nan")
    lo, hi = 0.0, th_max
    for _ in range(60):
        mid = (lo + hi) / 2
        if _kb_radius(mid, f, D) < r_px:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def _fov_from(K, D, size, model):
    w, h = size
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    if model == "fisheye":
        th_max, _ = fisheye_valid_radius(fx, D)
        a = [fisheye_angle(cx, fx, D), fisheye_angle(w - 1 - cx, fx, D),
             fisheye_angle(cy, fy, D), fisheye_angle(h - 1 - cy, fy, D)]
        # past the model's valid radius the best we can state is a lower bound
        a = [math.degrees(th_max if math.isnan(x) else x) for x in a]
        return a[0] + a[1], a[2] + a[3]
    try:
        vals = cv2.calibrationMatrixValues(K, (w, h), w, h)
        return float(vals[0]), float(vals[1])   # 5-tuple in 4.6, 6 in some builds
    except cv2.error:
        return 0.0, 0.0


def _pack(views, det):
    obj = [det.object_points(v.ch_ids).astype(np.float64) for v in views]
    img = [v.ch_corners.reshape(-1, 1, 2).astype(np.float64) for v in views]
    return obj, img


def calibrate(views, det, size, model="pinhole", K_guess=None, min_corners=6):
    """Calibrate from accepted views. Returns CalibResult; raises CalibError
    when there is not enough usable data or the solver fails."""
    if model not in MODELS:
        raise CalibError(f"unknown model {model}")
    good = [i for i, v in enumerate(views) if v.n >= min_corners]
    if len(good) < 6:
        raise CalibError(f"need at least 6 views with >={min_corners} corners "
                         f"(have {len(good)})")
    sel = [views[i] for i in good]
    K0 = (K_guess if K_guess is not None
          else guess_camera_matrix(size, 100.0, model)).astype(np.float64).copy()

    if model == "fisheye":
        res = _calibrate_fisheye(sel, det, size, K0)
    else:
        res = _calibrate_pinhole(sel, det, size, K0, model)

    res.used_idx = [good[i] for i in res.used_idx]
    res.dropped_idx = sorted(set(range(len(views))) - set(res.used_idx))
    res.hfov, res.vfov = _fov_from(res.K, res.D, size, model)
    res.aspect = float(res.K[0, 0] / res.K[1, 1])
    res.stamp = time.strftime("%Y-%m-%d %H:%M:%S")
    res.board = asdict(det.spec)
    _diagnose(res, [views[i] for i in res.used_idx])
    return res


def _diagnose(res, used):
    """Flag the failure modes that hide behind a good-looking RMS."""
    w, h = res.size
    cx, cy = res.K[0, 2], res.K[1, 2]
    r_img = math.hypot(max(cx, w - cx), max(cy, h - cy))
    r_obs = 0.0
    for v in used:
        p = v.ch_corners.reshape(-1, 2)
        r_obs = max(r_obs, float(np.hypot(p[:, 0] - cx, p[:, 1] - cy).max()))
    res.radial_cover = r_obs / r_img if r_img else 0.0
    warn = []
    if res.model == "fisheye":
        th_max, r_max = fisheye_valid_radius(res.K[0, 0], res.D)
        res.theta_cover_deg = math.degrees(fisheye_angle(min(r_obs, r_max),
                                                         res.K[0, 0], res.D) or 0.0)
        if r_max < r_img:
            res.extrapolating = True
            warn.append(
                "the fitted fisheye curve turns over before the image corner — "
                "distortion beyond {:.0f}% of the frame radius is extrapolated. "
                "Capture views with the board in the CORNERS.".format(
                    100 * r_max / r_img))
    else:
        res.theta_cover_deg = math.degrees(math.atan(r_obs / res.K[0, 0]))
    if res.radial_cover < 0.85:
        res.extrapolating = True
        warn.append(
            f"corners were only ever seen out to {res.radial_cover*100:.0f}% of the "
            "frame radius; the distortion tail is unconstrained")
    if res.rms >= RMS_GOOD:
        warn.append(f"RMS {res.rms:.2f} px is above the 1 px target")
    if abs(res.aspect - 1.0) > ASPECT_TOL:
        warn.append(f"pixel aspect {res.aspect:.4f} is outside 0.99-1.01")
    if res.model == "rational" and np.abs(res.D).max() > 5:
        warn.append("rational coefficients are huge — the 8-term model is "
                    "over-parameterised for this lens; try pinhole")
    res.warnings = warn


def _calibrate_pinhole(views, det, size, K0, model):
    flags = cv2.CALIB_USE_INTRINSIC_GUESS
    if model == "rational":
        flags |= cv2.CALIB_RATIONAL_MODEL
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 1e-7)
    corners = [v.ch_corners for v in views]
    ids = [v.ch_ids for v in views]
    D0 = np.zeros((8 if model == "rational" else 5, 1))
    try:
        out = cv2.aruco.calibrateCameraCharucoExtended(
            corners, ids, det.board, size, K0, D0, flags=flags, criteria=crit)
    except cv2.error as e:
        raise CalibError(str(e).strip().splitlines()[-1])
    rms, K, D, rvecs, tvecs, _, _, per_view = out
    per_view = np.asarray(per_view, np.float64).ravel()
    return CalibResult(model=model, K=np.asarray(K), D=np.asarray(D).ravel(),
                       size=size, rms=float(rms), per_view=per_view,
                       n_views=len(views), n_points=sum(v.n for v in views),
                       used_idx=list(range(len(views))))


def _calibrate_fisheye(views, det, size, K0):
    """cv2.fisheye needs per-view point arrays and gives no per-view errors,
    so we reproject ourselves. CALIB_CHECK_COND is deliberately off: it throws
    on a single degenerate view instead of just fitting the rest."""
    obj, img = _pack(views, det)
    obj = [o.reshape(1, -1, 3) for o in obj]
    img = [p.reshape(1, -1, 2) for p in img]
    K = K0.copy()
    D = np.zeros((4, 1))
    flags = (cv2.fisheye.CALIB_RECOMPUTE_EXTRINSIC |
             cv2.fisheye.CALIB_FIX_SKEW |
             cv2.fisheye.CALIB_USE_INTRINSIC_GUESS)
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 1e-7)
    try:
        rms, K, D, rvecs, tvecs = cv2.fisheye.calibrate(
            obj, img, size, K, D, flags=flags, criteria=crit)
    except cv2.error as e:
        raise CalibError(str(e).strip().splitlines()[-1])
    per_view, sse, npts = [], 0.0, 0
    for o, p, rv, tv in zip(obj, img, rvecs, tvecs):
        proj, _ = cv2.fisheye.projectPoints(o, rv, tv, K, D)
        e = np.linalg.norm(proj.reshape(-1, 2) - p.reshape(-1, 2), axis=1)
        per_view.append(float(np.sqrt((e ** 2).mean())))
        sse += float((e ** 2).sum())
        npts += len(e)
    return CalibResult(model="fisheye", K=np.asarray(K),
                       D=np.asarray(D).ravel(), size=size,
                       rms=math.sqrt(sse / max(npts, 1)),
                       per_view=np.array(per_view), n_views=len(views),
                       n_points=npts, used_idx=list(range(len(views))))


def calibrate_pruned(views, det, size, model="pinhole", K_guess=None,
                     max_err=None, sigma=2.5, min_keep=15):
    """Calibrate, drop the views whose reprojection error is an outlier, then
    calibrate again. Returns (result, dropped_indices). A handful of bad views
    (blurred, mis-detected) dominate the RMS and skew the distortion tail."""
    first = calibrate(views, det, size, model, K_guess)
    e = first.per_view
    if len(e) < min_keep + 3:
        return first, []
    if max_err:
        thr = max_err
    else:
        # median + MAD, not mean + std: a few wrecked views inflate the mean
        # and the std together, so a mean-based threshold hides exactly the
        # outliers it is supposed to catch.
        med = float(np.median(e))
        mad = float(np.median(np.abs(e - med))) * 1.4826
        thr = med + sigma * max(mad, 0.02)
    thr = max(thr, 0.25)
    keep_local = [i for i, x in enumerate(e) if x <= thr]
    # never throw away a large fraction of the data on the strength of a
    # threshold; that is a sign the whole set is bad, not a few views
    if len(keep_local) < max(min_keep, int(0.7 * len(e))) or len(keep_local) == len(e):
        return first, []
    keep_global = [first.used_idx[i] for i in keep_local]
    sub = [views[i] for i in keep_global]
    try:
        second = calibrate(sub, det, size, model, K_guess)
    except CalibError:
        return first, []
    if second.rms > first.rms:                 # pruning must actually help
        return first, []
    second.used_idx = [keep_global[i] for i in second.used_idx]
    second.dropped_idx = sorted(set(range(len(views))) - set(second.used_idx))
    return second, second.dropped_idx


# --------------------------------------------------------------------------
# undistortion preview
# --------------------------------------------------------------------------
def undistort_maps(res, balance=0.35, size=None):
    size = size or res.size
    w, h = size
    if res.model == "fisheye":
        newK = cv2.fisheye.estimateNewCameraMatrixForUndistortRectify(
            res.K, res.D.reshape(4, 1), (w, h), np.eye(3), balance=balance)
        return cv2.fisheye.initUndistortRectifyMap(
            res.K, res.D.reshape(4, 1), np.eye(3), newK, (w, h), cv2.CV_16SC2)
    newK, _ = cv2.getOptimalNewCameraMatrix(res.K, res.D, (w, h), balance)
    return cv2.initUndistortRectifyMap(res.K, res.D, np.eye(3), newK,
                                       (w, h), cv2.CV_16SC2)


# --------------------------------------------------------------------------
# persistence
# --------------------------------------------------------------------------
def result_to_dict(res, extra=None):
    d = {
        "format": "sturdecam31-charuco-intrinsics-v1",
        "model": res.model,
        "image_width": res.size[0], "image_height": res.size[1],
        "camera_matrix": np.asarray(res.K).tolist(),
        "distortion_coefficients": np.asarray(res.D).ravel().tolist(),
        "dist_model": {"pinhole": "plumb_bob(k1,k2,p1,p2,k3)",
                       "rational": "rational(k1,k2,p1,p2,k3,k4,k5,k6)",
                       "fisheye": "equidistant/kannala-brandt(k1,k2,k3,k4)"}[res.model],
        "rms_reprojection_px": res.rms,
        "per_view_error_px": np.asarray(res.per_view).round(4).tolist(),
        "n_views": res.n_views, "n_points": res.n_points,
        "hfov_deg": res.hfov, "vfov_deg": res.vfov,
        "pixel_aspect": res.aspect,
        "radial_coverage": res.radial_cover,
        "field_angle_covered_deg": res.theta_cover_deg,
        "extrapolating": res.extrapolating,
        "warnings": list(res.warnings),
        "dropped_views": list(res.dropped_idx),
        "board": res.board,
        "opencv": cv2.__version__,
        "calibrated_at": res.stamp,
    }
    d.update(extra or {})
    return d


def save_result(path_json, res, extra=None):
    os.makedirs(os.path.dirname(path_json) or ".", exist_ok=True)
    with open(path_json, "w") as f:
        json.dump(result_to_dict(res, extra), f, indent=2)
    yml = os.path.splitext(path_json)[0] + ".yaml"
    fs = cv2.FileStorage(yml, cv2.FILE_STORAGE_WRITE)
    fs.write("image_width", res.size[0])
    fs.write("image_height", res.size[1])
    fs.write("model", res.model)
    fs.write("camera_matrix", np.asarray(res.K, np.float64))
    fs.write("distortion_coefficients",
             np.asarray(res.D, np.float64).reshape(-1, 1))
    fs.write("rms_reprojection_px", float(res.rms))
    fs.release()
    return path_json, yml


def load_result(path_json):
    d = json.load(open(path_json))
    return CalibResult(
        model=d["model"], K=np.array(d["camera_matrix"], np.float64),
        D=np.array(d["distortion_coefficients"], np.float64),
        size=(d["image_width"], d["image_height"]), rms=d["rms_reprojection_px"],
        per_view=np.array(d.get("per_view_error_px", []), np.float64),
        n_views=d.get("n_views", 0), n_points=d.get("n_points", 0),
        hfov=d.get("hfov_deg", 0.0), vfov=d.get("vfov_deg", 0.0),
        aspect=d.get("pixel_aspect", 1.0), board=d.get("board"),
        stamp=d.get("calibrated_at", ""))


def save_views(path_npz, views):
    """Detections only — small, and enough to re-run calibration instantly."""
    os.makedirs(os.path.dirname(path_npz) or ".", exist_ok=True)
    np.savez_compressed(
        path_npz,
        n=np.array([v.n for v in views], np.int32),
        corners=np.concatenate([v.ch_corners.reshape(-1, 2) for v in views]) if views else np.zeros((0, 2), np.float32),
        ids=np.concatenate([v.ch_ids.reshape(-1) for v in views]) if views else np.zeros((0,), np.int32),
        size=np.array(views[0].size if views else (0, 0), np.int32),
        tilt=np.array([v.tilt_deg for v in views], np.float32),
        area=np.array([v.area_frac for v in views], np.float32),
        cxy=np.array([v.centroid for v in views], np.float32),
        edge=np.array([v.edge_touch for v in views], bool),
        sharp=np.array([v.sharpness for v in views], np.float32),
        t=np.array([v.t for v in views], np.float64),
        paths=np.array([v.path or "" for v in views]),
    )


def load_views(path_npz):
    z = np.load(path_npz, allow_pickle=False)
    size = tuple(int(x) for x in z["size"])
    out, off = [], 0
    for i, n in enumerate(z["n"]):
        n = int(n)
        out.append(View(
            ch_corners=z["corners"][off:off + n].reshape(-1, 1, 2).astype(np.float32),
            ch_ids=z["ids"][off:off + n].reshape(-1, 1).astype(np.int32),
            size=size, tilt_deg=float(z["tilt"][i]), area_frac=float(z["area"][i]),
            centroid=tuple(float(x) for x in z["cxy"][i]),
            edge_touch=bool(z["edge"][i]), sharpness=float(z["sharp"][i]),
            t=float(z["t"][i]), path=str(z["paths"][i]) or None))
        off += n
    return out


def views_from_images(paths, det, K_guess=None, progress=None):
    """Offline path: re-detect from saved PNGs (also used by --from-dir)."""
    views = []
    for i, p in enumerate(paths):
        img = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        cc, ci, _, _ = det.detect(img)
        if cc is None or len(ci) < 6:
            if progress:
                progress(i, len(paths), p, 0)
            continue
        v = measure_view(det, cc, ci, (img.shape[1], img.shape[0]), K_guess,
                         sharpness_of(img, cc))
        v.path = p
        views.append(v)
        if progress:
            progress(i, len(paths), p, len(ci))
    return views
