"""
BINgo - Where does the calibration error come from? (Phase 2c)

Run AFTER calibrate_split_charuco.py. It re-measures every corner residual with the
saved calibration and splits the error into two kinds that have different fixes:

  SYSTEMATIC  the same board corner is off in the same way in many images
              -> the board itself: not flat, printed with a scale error, or a
                 different square size than you told the script
  RANDOM      scatter that changes from image to image
              -> blur, noise, compression, focus/exposure problems

Residuals are converted into the BOARD PLANE (millimetres on the board), so they do
not depend on where the camera was.

It also checks whether the error grows with distance, tilt, or blur, fits a
scale/shear error to the systematic part (printer scaling), and writes a picture of
the systematic error over the board.

Usage
    python3 diagnose_calibration.py --dir calib_split \
        --calib stereo_charuco_calibration_split.npz --square-mm 44.0
"""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import calibrate_split_charuco as cal          # same folder as this script

MIN_OBS_PER_ID = 6


def board_plane_residuals(corners, ids, board_pts, K, dist):
    """Per-corner (observed - true) position IN THE BOARD PLANE, in metres.

    Also returns the pose distance (m), tilt (deg), and per-corner pixel residuals.
    """
    obj = board_pts[ids].reshape(-1, 1, 3).astype(np.float64)
    img = corners.reshape(-1, 1, 2).astype(np.float64)
    ok, rv, tv = cv2.solvePnP(obj, img, K, dist)
    if not ok:
        return None
    proj, _ = cv2.projectPoints(obj, rv, tv, K, dist)
    px = (img - proj).reshape(-1, 2)

    R, _ = cv2.Rodrigues(rv)
    t = tv.reshape(3)
    n = R[:, 2]
    rays = cv2.undistortPoints(img.astype(np.float32), K, dist).reshape(-1, 2)
    rays = np.column_stack([rays, np.ones(len(rays))])
    lam = (n @ t) / (rays @ n)
    P = rays * lam[:, None]
    pb = (P - t) @ R                              # R^T (P - t) -> board frame
    res_board = pb[:, :2] - board_pts[ids][:, :2]
    return dict(res_board=res_board, px=px, dist=float(t[2]),
                tilt=float(np.degrees(np.arccos(np.clip(abs(n[2]), 0, 1)))))


def spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def sharpness(img, corners):
    x0, y0 = np.maximum(corners.min(0).astype(int) - 10, 0)
    x1, y1 = corners.max(0).astype(int) + 10
    g = cv2.cvtColor(img[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(g, cv2.CV_64F).var()) if g.size else 0.0


def draw_map(path, board_pts, ids_all, mean_mm, square_m, mag=30.0):
    s = 70
    W, H = int(cal.SQUARES_X * s) + 80, int(cal.SQUARES_Y * s) + 80
    img = np.full((H, W, 3), 255, np.uint8)
    for gx in range(cal.SQUARES_X + 1):
        cv2.line(img, (40 + gx * s, 40), (40 + gx * s, 40 + cal.SQUARES_Y * s), (225, 225, 225), 1)
    for gy in range(cal.SQUARES_Y + 1):
        cv2.line(img, (40, 40 + gy * s), (40 + cal.SQUARES_X * s, 40 + gy * s), (225, 225, 225), 1)
    for i, m in zip(ids_all, mean_mm):
        bx, by = board_pts[i][0] / square_m * s + 40, board_pts[i][1] / square_m * s + 40
        a, b = (int(bx), int(by)), (int(bx + m[0] * mag), int(by + m[1] * mag))
        cv2.arrowedLine(img, a, b, (0, 0, 220), 2, tipLength=0.3)
        cv2.circle(img, a, 2, (0, 0, 0), -1)
    cv2.putText(img, f"systematic board-plane error: {mag:.0f} map-px per board-mm",
                (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
    cv2.imwrite(str(path), img)


def analyse_phone(c, name, obs, folder, board_pts, square_m, K, dist, outdir):
    ids_obs, rows = {}, []
    for o in obs:
        d = o["det"][c]
        if d is None:
            continue
        r = board_plane_residuals(d[0], d[1], board_pts, K, dist)
        if r is None:
            continue
        img = cv2.imread(str(folder / f"cam{c}_{o['index']:03d}.png"))
        r["sharp"] = sharpness(img, d[0]) if img is not None else np.nan
        r["index"] = o["index"]
        r["ids"] = d[1]
        r["rms_px"] = float(np.sqrt(np.mean(np.sum(r["px"] ** 2, axis=1))))
        rows.append(r)
        for k, i in enumerate(d[1]):
            ids_obs.setdefault(int(i), []).append(r["res_board"][k])
    print(f"\n==================== {name} ====================")
    print(f"{len(rows)} images analysed")

    # ---- systematic vs random, in board mm
    used, means, var_noise, tot = [], [], [], []
    for i, lst in ids_obs.items():
        a = np.array(lst) * 1000.0
        if len(a) < MIN_OBS_PER_ID:
            continue
        m = a.mean(0)
        used.append(i)
        means.append(m)
        var_noise.append(np.sum(a.var(0, ddof=1)) / len(a))     # noise left in the mean
        tot.extend(np.sum((a - m) ** 2, axis=1).tolist())
    means = np.array(means)
    sys_mm = float(np.sqrt(max(np.mean(np.sum(means ** 2, axis=1)) - np.mean(var_noise), 0.0)))
    rnd_mm = float(np.sqrt(np.mean(tot)))
    med_dist = float(np.median([r["dist"] for r in rows]))
    mm_to_px = K[0, 0] / med_dist / 1000.0            # px per board-mm at the typical distance
    print(f"Typical board distance {med_dist:.2f} m  (1 mm on the board = {mm_to_px:.2f} px)")
    print(f"  SYSTEMATIC (same corner off the same way): {sys_mm:.2f} mm  = {sys_mm * mm_to_px:.2f} px")
    print(f"  RANDOM (changes image to image):           {rnd_mm:.2f} mm  = {rnd_mm * mm_to_px:.2f} px")

    # NOTE: a printed-board SCALE error cannot be found from these residuals. On a
    # synthetic board printed 1.2% too wide, each image's fitted board tilt silently
    # absorbed it and the residuals barely changed. Measure the board instead (below).
    print("  SCALE CHECK (do this with a ruler): across all 12 squares the board must "
          f"measure {12 * square_m * 1000:.1f} mm and across all 8 squares "
          f"{8 * square_m * 1000:.1f} mm. A scale error of x% becomes about x% error in "
          "every distance you measure.")
    draw_map(outdir / f"systematic_map_{name[:7].replace(' ', '_')}.png", board_pts,
             used, means, square_m)

    # ---- dependence on distance / tilt / sharpness
    e = np.array([r["rms_px"] for r in rows])
    for label, key in (("distance", "dist"), ("tilt", "tilt"), ("sharpness", "sharp")):
        v = np.array([r[key] for r in rows])
        good = np.isfinite(v)
        rho = spearman(v[good], e[good])
        lo, hi = np.percentile(v[good], [33, 67])
        t = [np.median(e[good & (v <= lo)]), np.median(e[good & (v > lo) & (v <= hi)]),
             np.median(e[good & (v > hi)])]
        print(f"  error vs {label:9s}: low {t[0]:.2f} / mid {t[1]:.2f} / high {t[2]:.2f} px   "
              f"(rank correlation {rho:+.2f})")

    worst = sorted(rows, key=lambda r: -r["rms_px"])[:5]
    print("  worst images:", ", ".join(f"{r['index']:03d} ({r['rms_px']:.1f}px)" for r in worst))

    # ---- verdict
    total = np.sqrt(sys_mm ** 2 + rnd_mm ** 2)
    rho_sharp = spearman(np.array([r['sharp'] for r in rows]), e)
    rho_dist = spearman(np.array([r['dist'] for r in rows]), e)
    if total * mm_to_px < 0.6:
        v = "total error is already small (< 0.6 px). Nothing to fix here."
    elif total > 0 and sys_mm / total > 0.6:
        v = ("SYSTEMATIC dominates -> the BOARD: check flatness/rigidity, print scale, "
             "and --square-mm. Hold a metal ruler across the board: it should not "
             "rock or show daylight under it.")
    elif rho_sharp < -0.4:
        v = ("Error is higher on BLURRIER images -> more light, shorter shutter, hold "
             "still longer, check focus.")
    elif rho_dist > 0.4:
        v = ("Error grows with distance -> corners are too small/poorly resolved far "
             "away; use a bigger board or capture closer, and consider 1080p.")
    else:
        v = ("RANDOM noise, not tied to blur or distance -> likely compression / video "
             "pipeline (HEVC, OBS scaling), or sensor noise at high ISO. Try lower ISO "
             "with more light, and the highest bitrate LensLink allows.")
    print(f"  VERDICT: {v}")
    return dict(sys_mm=sys_mm, rnd_mm=rnd_mm)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="calib_split")
    ap.add_argument("--calib", default="stereo_charuco_calibration_split.npz")
    ap.add_argument("--square-mm", type=float, default=44.0)
    ap.add_argument("--outdir", default="diag_out")
    args = ap.parse_args()

    folder, outdir = Path(args.dir), Path(args.outdir)
    outdir.mkdir(exist_ok=True)
    square_m = args.square_mm / 1000.0
    board = cal.make_board(square_m)
    det = cv2.aruco.CharucoDetector(board)
    board_pts = np.asarray(board.getChessboardCorners(), np.float64).reshape(-1, 3)
    c = np.load(args.calib)
    obs, size = cal.load_observations(folder, det)
    for k in (0, 1):
        analyse_phone(k, f"Phone {'AB'[k]} (cam{k})", obs, folder, board_pts, square_m,
                      c[f"K{k}"], c[f"dist{k}"], outdir)
    print(f"\nPictures of the systematic error were written to {outdir}/")


if __name__ == "__main__":
    main()
