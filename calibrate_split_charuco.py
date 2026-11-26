"""
BINgo - Stereo ChArUco calibration for the OBS side-by-side feed (Phase 2b)

Reads the folder written by capture_split_charuco.py and produces

    stereo_charuco_calibration_split.npz      (NEW name: does not overwrite your old file)

What it does, in order
  1. Detects the board in every saved image (both phones).
  2. For EACH phone separately:
       - removes bad images (per-image error far above the median)
       - tries 4 lens models and picks one by CROSS-VALIDATION: it calibrates on
         80% of the images and measures the error on the other 20% (never on
         images it trained on). More freedom always lowers the training error, so
         the training RMS cannot tell you whether a model is really better.
  3. Stereo calibration (R, T between the phones) with the intrinsics held fixed.
  4. Metric check: triangulates the board corners and compares them with the
     board's TRUE geometry. This gives an error in millimetres, which is closer
     to what you care about than pixels.

Usage
    python3 calibrate_split_charuco.py --dir calib_split --square-mm 44.0

IMPORTANT: measure one printed square with calipers or a ruler and pass it as
--square-mm. Printers often scale the page; a 2% scale error is a 2% error in
every distance you measure afterwards.
"""

import argparse
import json
import re
from pathlib import Path

import cv2
import numpy as np

SQUARES_X, SQUARES_Y = 12, 8
MARKER_RATIO = 32.0 / 44.0                 # marker / square, from your printed board

MIN_CORNERS_INTR = 35                      # per image, for a phone's own calibration
MIN_SHARED = 30                            # shared corners for a stereo pair
CV_FOLDS = 5
PRUNE_FLOOR_PX = 0.8                       # an image must be worse than this ...
PRUNE_FACTOR = 2.5                         # ... AND than this x the median to be dropped
SIMPLER_TOL = 1.05                         # prefer the simpler model unless >5% worse CV
STEREO_PRUNE_FLOOR_PX = 1.0

FA, ZT = cv2.CALIB_FIX_ASPECT_RATIO, cv2.CALIB_ZERO_TANGENT_DIST
# (name, flags, may_be_chosen). 'fixPP' is shown for reference ONLY. On a synthetic
# rig with known truth its pixel error was indistinguishable from the free models
# (0.367 vs 0.363 px) yet its 3D error at 2-4 m was ~4x worse (17 mm vs 4 mm),
# because the principal point is almost invisible in single-camera pixel error
# but shifts triangulated positions. So it is never selected.
# 'freeAspect' (fx != fy) is also reference-only: phone pixels are square, so an
# fx/fy difference is almost always a printed-board scale error leaking into the
# lens model. On a synthetic board printed 1.2% too wide it absorbed the error and
# reported a "good" 0.37 px while the intrinsics were wrong. Fixed aspect lets the
# error show up as board error, where diagnose_calibration.py can see it.
MODELS = [   # simplest candidate first
    ("fixPP (reference)",  FA | ZT | cv2.CALIB_FIX_PRINCIPAL_POINT, False),
    ("freePP_k3fixed",     FA | ZT | cv2.CALIB_FIX_K3,              True),
    ("freePP",             FA | ZT,                                 True),
    ("freePP_freeAspect (reference)", ZT,                            False),
]
PP_STD_WARN_PX = 3.0


# =====================================================================
# board + loading
# =====================================================================

def make_board(square_m):
    d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    return cv2.aruco.CharucoBoard((SQUARES_X, SQUARES_Y), square_m,
                                  square_m * MARKER_RATIO, d)


def detect(img, detector):
    try:
        c, ids, _, _ = detector.detectBoard(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
    except cv2.error:
        return None
    if c is None or ids is None or len(ids) < MIN_CORNERS_INTR:
        return None
    c = np.asarray(c, np.float32).reshape(-1, 2)
    ids = np.asarray(ids, np.int32).reshape(-1)
    n = min(len(c), len(ids))
    return c[:n], ids[:n]


def load_observations(folder, detector):
    """-> (list of {'index', 'det': [det0 or None, det1 or None]}, (w, h))."""
    files = {0: {}, 1: {}}
    for p in folder.glob("cam[01]_*.png"):
        m = re.fullmatch(r"cam([01])_(\d+)\.png", p.name)
        if m:
            files[int(m.group(1))][int(m.group(2))] = p
    indices = sorted(set(files[0]) & set(files[1]))
    if not indices:
        raise SystemExit(f"No cam0_/cam1_ image pairs in {folder}/")

    size, obs = None, []
    for i in indices:
        a, b = cv2.imread(str(files[0][i])), cv2.imread(str(files[1][i]))
        if a is None or b is None:
            print(f"  skip {i:03d}: unreadable")
            continue
        if a.shape != b.shape:
            print(f"  skip {i:03d}: the two halves differ in size")
            continue
        s = (a.shape[1], a.shape[0])
        if size is None:
            size = s
        elif s != size:
            print(f"  skip {i:03d}: size {s} != {size}")
            continue
        obs.append({"index": i, "det": [detect(a, detector), detect(b, detector)]})
    if size is None:
        raise SystemExit("No readable images.")
    return obs, size


def check_info(folder, size):
    p = folder / "capture_info.json"
    if p.exists():
        info = json.loads(p.read_text())
        if (info.get("width"), info.get("height")) != size:
            raise SystemExit(f"capture_info.json says {info.get('width')}x"
                             f"{info.get('height')} but images are {size[0]}x{size[1]}")


# =====================================================================
# intrinsics
# =====================================================================

def calibrate(items, size, flags):
    w, h = size
    K0 = np.array([[0.8 * w, 0, w / 2], [0, 0.8 * w, h / 2], [0, 0, 1.0]])
    rms, K, dist, _, _, stdI, _, per = cv2.calibrateCameraExtended(
        [o for _, o, _ in items], [p for _, _, p in items], size, K0.copy(), None,
        flags=flags | cv2.CALIB_USE_INTRINSIC_GUESS)
    return float(rms), K, dist, per.reshape(-1), stdI.reshape(-1)


def heldout_rms(K, dist, items):
    """RMS reprojection error on images the model was NOT trained on."""
    sq, n = 0.0, 0
    for _, obj, img in items:
        ok, rv, tv = cv2.solvePnP(obj, img, K, dist)
        if not ok:
            continue
        proj, _ = cv2.projectPoints(obj, rv, tv, K, dist)
        sq += float(np.sum((proj - img) ** 2))
        n += len(obj)
    return float(np.sqrt(sq / max(n, 1)))


def cross_validate(items, size, flags, folds=CV_FOLDS):
    idx = np.random.default_rng(0).permutation(len(items))
    errs = []
    for f in range(folds):
        test = set(idx[f::folds].tolist())
        train = [it for k, it in enumerate(items) if k not in test]
        held = [it for k, it in enumerate(items) if k in test]
        if len(train) < 10 or not held:
            continue
        try:
            _, K, dist, _, _ = calibrate(train, size, flags)
        except cv2.error:
            continue
        errs.append(heldout_rms(K, dist, held))
    return float(np.mean(errs)) if errs else float("inf")


def per_image_rms(K, dist, items):
    """Reprojection RMS of each image under a FIXED lens model (pose fitted per image)."""
    out = []
    for _, obj, img in items:
        ok, rv, tv = cv2.solvePnP(obj, img, K, dist)
        if not ok:
            out.append(float("inf"))
            continue
        proj, _ = cv2.projectPoints(obj, rv, tv, K, dist)
        out.append(float(np.sqrt(np.mean(np.sum((proj - img) ** 2, axis=2)))))
    return np.array(out)


FOCAL_WARN_PCT = 1.5


def refit_focal(K, dist, items, size):
    """Re-estimate ONLY the focal length on the new images (everything else held at the old
    values). A per-image pose fit hides a focal change (it just moves the board in depth),
    so reprojection error alone cannot reveal a changed lens; this can."""
    flags = (cv2.CALIB_USE_INTRINSIC_GUESS | cv2.CALIB_FIX_PRINCIPAL_POINT |
             cv2.CALIB_FIX_ASPECT_RATIO | cv2.CALIB_ZERO_TANGENT_DIST |
             cv2.CALIB_FIX_K1 | cv2.CALIB_FIX_K2 | cv2.CALIB_FIX_K3)
    d = np.zeros((5, 1)); d[:min(5, dist.size), 0] = dist.ravel()[:5]
    try:
        _, K2, _, _, _, std, _, _ = cv2.calibrateCameraExtended(
            [o for _, o, _ in items], [p for _, _, p in items], size, K.copy(), d, flags=flags)
    except cv2.error:
        return None
    return float(K2[0, 0]), float(np.asarray(std).reshape(-1)[0])


def reuse_phone(old, c, items, name, size):
    """Use the lens model from an earlier calibration; only check how well it fits NOW."""
    K = old[f"K{c}"].astype(np.float64)
    dist = old[f"dist{c}"].astype(np.float64).reshape(-1, 1)
    old_cv = float(old[f"cv_rms{c}"]) if f"cv_rms{c}" in old.files else float("nan")
    print(f"\n--- {name}: reusing the old lens model ({len(items)} images)")
    if len(items) < 8:
        raise SystemExit(f"{name}: only {len(items)} usable images; need at least 8.")
    per = per_image_rms(K, dist, items)
    now = heldout_rms(K, dist, items)
    cut = max(PRUNE_FLOOR_PX, PRUNE_FACTOR * float(np.median(per)))
    dropped = [items[k][0] for k, e in enumerate(per) if e > cut]
    print(f"  old model on the NEW images: {now:.3f} px   (old held-out error {old_cv:.3f} px)")
    if dropped:
        print(f"  ignoring {len(dropped)} bad image(s) (error > {cut:.2f}px): {dropped}")
    if np.isfinite(old_cv) and now > max(1.5 * old_cv, old_cv + 0.5):
        print("  WARNING: the old lens model fits clearly WORSE than it did originally. "
              "Most likely the focus / zoom / resolution changed (or the phone was swapped). "
              "Do a full recalibration (run without --reuse-intrinsics).")
    fr = refit_focal(K, dist, items, size)
    if fr is not None:
        fx_new, fx_std = fr
        pct = 100.0 * (fx_new - K[0, 0]) / K[0, 0]
        print(f"  focal length check: old fx={K[0,0]:.1f}, re-estimated on new images "
              f"{fx_new:.1f}  ({pct:+.2f}%)")
        if abs(pct) > FOCAL_WARN_PCT:
            print(f"  WARNING: focal length differs by {pct:+.1f}%. Focus/zoom/lens changed since "
                  "the old calibration (a 1% focal error is ~1% error in ball distance). "
                  "Do a full recalibration (run without --reuse-intrinsics).")
    else:
        print("  focal length check: could not be computed (too few/too flat views)")
    return dict(K=K, dist=dist, model="reused", cv=now, train=float("nan"), dropped=dropped)



def coverage_pct(items, size, gx=10, gy=6):
    cells = set()
    for _, _, img in items:
        p = img.reshape(-1, 2)
        cx = np.clip((p[:, 0] / size[0] * gx).astype(int), 0, gx - 1)
        cy = np.clip((p[:, 1] / size[1] * gy).astype(int), 0, gy - 1)
        cells.update(zip(cx.tolist(), cy.tolist()))
    return 100.0 * len(cells) / (gx * gy)


def calibrate_phone(items, size, name):
    print(f"\n--- {name}: {len(items)} usable images, "
          f"image coverage {coverage_pct(items, size):.0f}% of a 10x6 grid")
    if len(items) < 15:
        raise SystemExit(f"{name}: need at least 15 usable images, have {len(items)}.")

    # 1) prune bad images using a flexible model
    _, _, _, per, _ = calibrate(items, size, FA | ZT)
    cut = max(PRUNE_FLOOR_PX, PRUNE_FACTOR * float(np.median(per)))
    keep = [k for k, e in enumerate(per) if e <= cut]
    dropped = [items[k][0] for k in range(len(items)) if k not in keep]
    if dropped and len(keep) >= 15:
        print(f"  dropped {len(dropped)} bad image(s) (error > {cut:.2f}px): "
              f"{dropped}")
        items = [items[k] for k in keep]
    else:
        dropped = []

    # 2) choose the lens model by cross-validation
    print("  model                 train RMS   held-out RMS")
    results = []
    for mname, flags, allowed in MODELS:
        try:
            rms, *_ = calibrate(items, size, flags)
            cv = cross_validate(items, size, flags)
        except cv2.error as e:
            print(f"  {mname:20s}  failed ({str(e)[:40]})")
            continue
        results.append((mname, flags, rms, cv, allowed))
        print(f"  {mname:20s}  {rms:8.3f}    {cv:8.3f}")
    cands = [r for r in results if r[4]]
    best_cv = min(r[3] for r in cands)
    chosen = next(r for r in cands if r[3] <= best_cv * SIMPLER_TOL)
    mname, flags, _, cv, _ = chosen
    rms, K, dist, per, std = calibrate(items, size, flags)
    print(f"  -> chosen: {mname}   (held-out error {cv:.3f}px)")
    print(f"     fx={K[0,0]:.1f} fy={K[1,1]:.1f} cx={K[0,2]:.1f} cy={K[1,2]:.1f}"
          f"   k1,k2={dist.ravel()[0]:+.4f},{dist.ravel()[1]:+.4f}")
    print(f"     uncertainty (1 sigma): fx +-{std[0]:.1f}px  cx +-{std[2]:.1f}px "
          f"cy +-{std[3]:.1f}px")
    if max(std[2], std[3]) > PP_STD_WARN_PX:
        print(f"     WARNING: principal point is poorly determined (>{PP_STD_WARN_PX:.0f}px). "
              "Add close-up views with STRONG tilts (30-45 deg) for this phone.")
    return dict(K=K, dist=dist, model=mname, cv=cv, train=rms, dropped=dropped)


# =====================================================================
# stereo + metric check
# =====================================================================

def kabsch_rms(A, B):
    """RMS residual after the best rigid transform taking A onto B."""
    ca, cb = A.mean(0), B.mean(0)
    H = (A - ca).T @ (B - cb)
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1, 1, d]) @ U.T
    return float(np.sqrt(np.mean(np.sum((A @ R.T + (cb - R @ ca) - B) ** 2, axis=1))))


def triangulate(c0, c1, K0, d0, K1, d1, R, T):
    n0 = cv2.undistortPoints(c0.reshape(-1, 1, 2), K0, d0).reshape(-1, 2).T
    n1 = cv2.undistortPoints(c1.reshape(-1, 1, 2), K1, d1).reshape(-1, 2).T
    P0 = np.hstack([np.eye(3), np.zeros((3, 1))])
    P1 = np.hstack([R, T.reshape(3, 1)])
    X = cv2.triangulatePoints(P0, P1, n0, n1)
    return (X[:3] / X[3]).T


def run_stereo(pairs, K0, d0, K1, d1, size):
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 200, 1e-7)
    res = cv2.stereoCalibrateExtended(
        [p["obj"] for p in pairs], [p["p0"] for p in pairs], [p["p1"] for p in pairs],
        K0.copy(), d0.copy(), K1.copy(), d1.copy(), size, None, None,
        flags=cv2.CALIB_FIX_INTRINSIC, criteria=crit)
    rms, R, T, E, F, per = res[0], res[5], res[6], res[7], res[8], res[-1]
    return float(rms), R, T.reshape(3), E, F, np.asarray(per).reshape(-1, 2).mean(axis=1)


def build_pairs(obs, board_pts, bad0, bad1):
    pairs = []
    for o in obs:
        d0, d1 = o["det"]
        if d0 is None or d1 is None or o["index"] in bad0 or o["index"] in bad1:
            continue
        shared = np.intersect1d(d0[1], d1[1])
        if len(shared) < MIN_SHARED:
            continue
        i0 = [int(np.where(d0[1] == s)[0][0]) for s in shared]
        i1 = [int(np.where(d1[1] == s)[0][0]) for s in shared]
        pairs.append(dict(index=o["index"], ids=shared,
                          obj=board_pts[shared].reshape(-1, 1, 3).astype(np.float32),
                          p0=d0[0][i0].reshape(-1, 1, 2),
                          p1=d1[0][i1].reshape(-1, 1, 2)))
    return pairs


def calibrate_stereo(pairs, ph0, ph1, size, board_pts, min_pairs=15):
    K0, d0, K1, d1 = ph0["K"], ph0["dist"], ph1["K"], ph1["dist"]
    if len(pairs) < min_pairs:
        raise SystemExit(f"Only {len(pairs)} usable stereo pairs; need at least {min_pairs} "
                         f"with >= {MIN_SHARED} shared corners.")
    rms, R, T, E, F, per = run_stereo(pairs, K0, d0, K1, d1, size)
    cut = max(STEREO_PRUNE_FLOOR_PX, PRUNE_FACTOR * float(np.median(per)))
    keep = [k for k, e in enumerate(per) if e <= cut]
    dropped = [pairs[k]["index"] for k in range(len(pairs)) if k not in keep]
    if dropped and len(keep) >= min_pairs:
        print(f"\nStereo: dropping {len(dropped)} pair(s) with error > {cut:.2f}px: "
              f"{dropped}")
        pairs = [pairs[k] for k in keep]
        rms, R, T, E, F, per = run_stereo(pairs, K0, d0, K1, d1, size)

    rows = []
    for p, e in zip(pairs, per):
        X = triangulate(p["p0"], p["p1"], K0, d0, K1, d1, R, T)
        rows.append((p["index"], len(p["ids"]), float(e),
                     kabsch_rms(board_pts[p["ids"]].astype(np.float64), X) * 1000.0,
                     float(X[:, 2].mean())))
    return dict(R=R, T=T, E=E, F=F, rms=rms, rows=rows, dropped=dropped)


# =====================================================================
# main
# =====================================================================

def verdict_px(v):
    return "good" if v < 0.5 else "acceptable" if v < 1.0 else "POOR"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="calib_split")
    ap.add_argument("--out", default="stereo_charuco_calibration_split.npz")
    ap.add_argument("--square-mm", type=float, default=44.0,
                    help="MEASURED printed square size in mm")
    ap.add_argument("--reuse-intrinsics", metavar="OLD.npz", default=None,
                    help="keep the lens model (K, distortion) from an earlier calibration and "
                         "fit only the phone-to-phone pose R,T on the images in --dir. Valid only "
                         "if focus/zoom/resolution did not change; the fit is checked and a "
                         "warning is printed if it did. Needs only ~20 pairs.")
    args = ap.parse_args()

    folder, square_m = Path(args.dir), args.square_mm / 1000.0
    board = make_board(square_m)
    detector = cv2.aruco.CharucoDetector(board)
    board_pts = np.asarray(board.getChessboardCorners(), np.float32).reshape(-1, 3)

    print(f"Loading {folder}/ ...")
    obs, size = load_observations(folder, detector)
    check_info(folder, size)
    print(f"{len(obs)} image pairs, each phone {size[0]}x{size[1]}, "
          f"square = {args.square_mm:.2f} mm")

    items, bad = [], [set(), set()]
    for c in (0, 1):
        items.append([(o["index"], board_pts[o["det"][c][1]].reshape(-1, 1, 3),
                       o["det"][c][0].reshape(-1, 1, 2))
                      for o in obs if o["det"][c] is not None])
    if args.reuse_intrinsics:
        old = np.load(args.reuse_intrinsics)
        if tuple(int(v) for v in old["image_size"]) != tuple(size):
            raise SystemExit(f"Old calibration is for {tuple(old['image_size'])} but the new "
                             f"images are {size}: the lens model cannot be reused.")
        old_sq = float(old["square_length_m"].reshape(-1)[0])
        if abs(old_sq - square_m) > 1e-6:
            print(f"NOTE: old file used square {old_sq*1000:.2f} mm, now {args.square_mm:.2f} mm. "
                  "Lens model is independent of that; R,T scale follows the NEW value.")
        ph = [reuse_phone(old, c, items[c], f"Phone {'AB'[c]} (cam{c})", size) for c in (0, 1)]
    else:
        ph = [calibrate_phone(items[c], size, f"Phone {'AB'[c]} (cam{c})") for c in (0, 1)]
    for c in (0, 1):
        bad[c] = set(ph[c]["dropped"])

    pairs = build_pairs(obs, board_pts, bad[0], bad[1])
    print(f"\n--- Stereo: {len(pairs)} usable pairs (>= {MIN_SHARED} shared corners)")
    st = calibrate_stereo(pairs, ph[0], ph[1], size, board_pts,
                          min_pairs=10 if args.reuse_intrinsics else 15)

    print("\n pair  shared  stereo px   3D board error (mm)   board distance (m)")
    for idx, n, e, mm, z in st["rows"]:
        print(f" {idx:4d}  {n:5d}   {e:8.3f}   {mm:14.2f}   {z:16.2f}")
    mm = np.array([r[3] for r in st["rows"]])
    z = np.array([r[4] for r in st["rows"]])
    print(f"\n3D board error: median {np.median(mm):.2f} mm, mean {mm.mean():.2f} mm, "
          f"max {mm.max():.2f} mm")
    far = z > 2.5
    if far.sum() >= 3 and (~far).sum() >= 3:
        print(f"  boards nearer than 2.5 m: {np.median(mm[~far]):.2f} mm | "
              f"farther: {np.median(mm[far]):.2f} mm (median)")

    T = st["T"]
    print("\n==================== RESULT ====================")
    for c in (0, 1):
        what = "old lens model on new images" if ph[c]["model"] == "reused" else "held-out error"
        print(f"Phone {'AB'[c]}: model {ph[c]['model']}, {what} "
              f"{ph[c]['cv']:.3f} px ({verdict_px(ph[c]['cv'])})")
    print(f"Stereo RMS: {st['rms']:.3f} px | 3D board error median "
          f"{np.median(mm):.2f} mm")
    print(f"Baseline |T| = {np.linalg.norm(T):.3f} m   T = "
          f"[{T[0]:+.3f}, {T[1]:+.3f}, {T[2]:+.3f}] m   "
          f"rotation {np.degrees(np.linalg.norm(cv2.Rodrigues(st['R'])[0])):.1f} deg")
    print("NOTE: the 3D board error above is measured on the calibration images "
          "themselves. On a synthetic test it stayed at ~1.5 mm while the real error "
          "at 2-4 m was ~4 mm (and ~17 mm with a wrong principal point), so it cannot "
          "catch systematic errors. The real test is Phase 4: markers at KNOWN floor "
          "positions, measured with a tape.")
    print("CHECK: measure the distance between the two lenses with a tape. It should "
          "match |T| to within ~2-3 cm (lens positions inside the phone are hard to "
          "measure, so a perfect match is not expected).")
    if max(ph[0]["cv"], ph[1]["cv"]) >= 1.0:
        print("\nHeld-out error is still high. Most likely causes, in order: board not "
              "flat or not rigid; blurry frames (use more light / faster shutter); "
              "focus moved during capture; wrong --square-mm; too few tilted views.")
    print("================================================")

    P0 = ph[0]["K"] @ np.hstack([np.eye(3), np.zeros((3, 1))])
    P1 = ph[1]["K"] @ np.hstack([st["R"], T.reshape(3, 1)])
    np.savez(args.out, K0=ph[0]["K"], dist0=ph[0]["dist"], K1=ph[1]["K"],
             dist1=ph[1]["dist"], R=st["R"], T=T.reshape(3, 1), E=st["E"], F=st["F"],
             P0=P0, P1=P1, image_size=np.array(size),
             square_length_m=np.array([square_m]),
             marker_length_m=np.array([square_m * MARKER_RATIO]),
             model0=ph[0]["model"], model1=ph[1]["model"],
             cv_rms0=ph[0]["cv"], cv_rms1=ph[1]["cv"], stereo_rms=st["rms"],
             board_error_mm_median=float(np.median(mm)))
    print(f"\nSaved: {args.out}")


if __name__ == "__main__":
    main()
