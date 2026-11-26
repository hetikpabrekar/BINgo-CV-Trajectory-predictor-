"""
BINgo - Stereo ChArUco capture from the OBS side-by-side feed (Phase 2)

Reads ONE camera (the OBS Virtual Camera, canvas 2560x720 = two 1280x720 phones
side by side), splits it, and saves synchronized pairs:

    <out>/cam0_000.png  cam1_000.png  ...   (left phone = cam0, right = cam1)
    <out>/capture_info.json
    <out>/capture_log.csv                    (pose of every saved pair)

File names match calibrate_stereo_charuco.py (point its IMAGE_DIR at <out>).

Modes
    stereo (default)  both phones must see the board  -> used for stereo + intrinsics
    left / right      only that phone must see it      -> extra close-up views for
                                                          that phone's intrinsics
Typical session: ~40 stereo pairs, then ~15 'left' and ~15 'right' close-ups.

Controls
    Q = quit      U = undo (delete the last saved pair)

Rules this script enforces
    * never forces a size with cap.set() (macOS may silently change format)
    * refuses to mix this feed with an older folder from a different pipeline
    * saves only when the board is held still AND is a new pose
Do NOT change focus, shutter, ISO, zoom, phone position, or OBS layout while
capturing, and keep people out of the view.
"""

import argparse
import csv
import json
import time
from pathlib import Path

import cv2
import numpy as np

# ---------------- board ----------------
SQUARES_X, SQUARES_Y = 12, 8
SQUARE_LENGTH_M, MARKER_LENGTH_M = 0.044, 0.032
TOTAL_CORNERS = (SQUARES_X - 1) * (SQUARES_Y - 1)          # 77

# ---------------- feed ----------------
EXPECT_CANVAS = (2560, 720)
ASPECT_TOL = 0.02                       # canvas must be 32:9 (two 16:9 phones)

# ---------------- save rules ----------------
MIN_CORNERS = 40                        # per phone, stereo mode
MIN_SHARED = 30                         # same corner IDs seen by both phones
SOLO_MIN_CORNERS = 50                   # the one phone that matters, solo modes
STILL_PX = 0.5                          # max mean corner motion between frames (px).
                                        # 1.5 let a hand-held board shake ~1 px during the
                                        # exposure, about the size of the calibration error
HOLD_SECONDS = 3.0
NEW_POSE_CENTROID_PX = 60               # a pose is "new" if ANY of these changed
NEW_POSE_SCALE = 0.12                   #   (fractional change in board size)
NEW_POSE_TILT_DEG = 8.0

# ---------------- coverage guidance ----------------
K_GUESS_FX = 1000.0                     # ONLY to classify distance/tilt for the
                                        # on-screen checklist, never for calibration
DIST_EDGES_M = (1.5, 2.5)               # near | mid | far
TILT_EDGES_DEG = (15.0, 30.0)           # flat | tilted | steep
GRID = 3
TARGET_PER_BIN = 5
TARGET_CELLS = 8                        # of 9 image regions

PREVIEW = (768, 432)                    # per-phone preview size
CSV_FIELDS = (["index", "mode", "n0", "n1", "shared", "time"]
              + [f"{k}{c}" for c in (0, 1)
                 for k in ("cx", "cy", "scale", "dist", "tilt")])


# =====================================================================
# board / detection / pose
# =====================================================================

def make_board():
    d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    return cv2.aruco.CharucoBoard((SQUARES_X, SQUARES_Y), SQUARE_LENGTH_M,
                                  MARKER_LENGTH_M, d)


def make_detector(board):
    return cv2.aruco.CharucoDetector(board)


def split_frame(frame):
    """Split the OBS canvas into (left, right). Raises if it is not 32:9."""
    h, w = frame.shape[:2]
    if abs((w / h) / (32 / 9) - 1.0) > ASPECT_TOL:
        raise ValueError(f"Canvas {w}x{h} is not 32:9 (two 16:9 phones).")
    half = w // 2
    return frame[:, :half], frame[:, half:2 * half]


def detect(img, detector):
    """-> (corners Nx2 float32, ids N int32); empty arrays if nothing found."""
    empty = (np.empty((0, 2), np.float32), np.empty((0,), np.int32))
    try:
        c, ids, mc, mi = detector.detectBoard(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
    except cv2.error:
        return empty
    if c is None or ids is None or len(ids) == 0:
        return empty
    c = np.asarray(c, np.float32).reshape(-1, 2)
    ids = np.asarray(ids, np.int32).reshape(-1)
    n = min(len(c), len(ids))
    return c[:n], ids[:n]


def board_signature(corners, ids, board_pts, size):
    """Pose summary of the board in ONE phone's image.

    Returns dict(cx, cy, scale, dist, tilt) or None. dist/tilt come from a
    solvePnP with a GUESSED focal length, so they are only good enough to sort
    poses into bins, not for measurement.
    """
    if len(ids) < 8:
        return None
    w, h = size
    cx, cy = corners.mean(axis=0)
    span = corners.max(axis=0) - corners.min(axis=0)
    scale = float(np.sqrt(span[0] * span[1]))
    K = np.array([[K_GUESS_FX, 0, w / 2], [0, K_GUESS_FX, h / 2], [0, 0, 1]])
    ok, rvec, tvec = cv2.solvePnP(board_pts[ids].reshape(-1, 1, 3),
                                  corners.reshape(-1, 1, 2), K, None)
    if not ok:
        return None
    Rm, _ = cv2.Rodrigues(rvec)
    tilt = float(np.degrees(np.arccos(np.clip(abs(Rm[2, 2]), 0.0, 1.0))))
    return dict(cx=float(cx), cy=float(cy), scale=scale,
                dist=float(tvec[2, 0]), tilt=tilt)


def is_new_pose(prev, cur):
    """True if the board moved enough from the last saved pose in this phone."""
    if prev is None:
        return True
    shift = np.hypot(cur["cx"] - prev["cx"], cur["cy"] - prev["cy"])
    dscale = abs(cur["scale"] / prev["scale"] - 1.0)
    dtilt = abs(cur["tilt"] - prev["tilt"])
    return (shift > NEW_POSE_CENTROID_PX or dscale > NEW_POSE_SCALE
            or dtilt > NEW_POSE_TILT_DEG)


# =====================================================================
# coverage checklist
# =====================================================================

def bin_index(value, edges):
    return int(sum(value > e for e in edges))


def coverage_summary(records, cam, size):
    """-> (cells_covered, dist_counts[3], tilt_counts[3]) for phone `cam`."""
    w, h = size
    cells, dist, tilt = set(), [0, 0, 0], [0, 0, 0]
    for r in records:
        if r.get(f"cx{cam}") in (None, ""):
            continue
        gx = min(GRID - 1, int(float(r[f"cx{cam}"]) / w * GRID))
        gy = min(GRID - 1, int(float(r[f"cy{cam}"]) / h * GRID))
        cells.add((gx, gy))
        dist[bin_index(float(r[f"dist{cam}"]), DIST_EDGES_M)] += 1
        tilt[bin_index(float(r[f"tilt{cam}"]), TILT_EDGES_DEG)] += 1
    return len(cells), dist, tilt


def todo_text(cells, dist, tilt):
    todo = []
    for name, cnt in zip(("NEAR", "MID", "FAR"), dist):
        if cnt < TARGET_PER_BIN:
            todo.append(f"{name} x{TARGET_PER_BIN - cnt}")
    for name, cnt in zip(("FLAT", "TILTED", "STEEP"), tilt):
        if cnt < TARGET_PER_BIN:
            todo.append(f"{name} x{TARGET_PER_BIN - cnt}")
    if cells < TARGET_CELLS:
        todo.append("cover more image regions")
    return "need: " + (", ".join(todo) if todo else "DONE - coverage ok")


# =====================================================================
# folder bookkeeping
# =====================================================================

def prepare_folder(out, canvas):
    out.mkdir(parents=True, exist_ok=True)
    info_path = out / "capture_info.json"
    info = {
        "source": "obs_split",
        "canvas_width": canvas[0], "canvas_height": canvas[1],
        "width": canvas[0] // 2, "height": canvas[1],   # per-phone image size
        "squares_x": SQUARES_X, "squares_y": SQUARES_Y,
        "square_length_m": SQUARE_LENGTH_M, "marker_length_m": MARKER_LENGTH_M,
        "dictionary": "DICT_4X4_50",
    }
    if info_path.exists():
        old = json.loads(info_path.read_text())
        if old.get("source") != "obs_split" or \
                (old.get("canvas_width"), old.get("canvas_height")) != canvas:
            raise SystemExit(
                f"{out}/ holds images from a different pipeline or size "
                f"({old.get('source')}, {old.get('canvas_width')}x"
                f"{old.get('canvas_height')}). Use a NEW --out folder. "
                "Never mix pipelines in one calibration.")
    else:
        info_path.write_text(json.dumps(info, indent=2))


def load_records(out):
    p = out / "capture_log.csv"
    if not p.exists():
        return []
    with open(p, newline="") as f:
        return list(csv.DictReader(f))


def write_records(out, records):
    with open(out / "capture_log.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        w.writeheader()
        for r in records:
            w.writerow({k: r.get(k, "") for k in CSV_FIELDS})


def next_index(records):
    return 1 + max((int(r["index"]) for r in records), default=-1)


# =====================================================================
# main
# =====================================================================

def put(img, text, org, color=(255, 255, 255), scale=0.6, thick=2):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cam", type=int, default=1, help="OBS Virtual Camera index")
    ap.add_argument("--out", default="calib_split",
                    help="output folder (use a NEW one for this pipeline)")
    ap.add_argument("--mode", choices=("stereo", "left", "right"), default="stereo")
    ap.add_argument("--still-px", type=float, default=STILL_PX,
                    help="max mean corner motion (px/frame) to count as still")
    ap.add_argument("--hold", type=float, default=HOLD_SECONDS,
                    help="seconds the board must stay still before saving")
    args = ap.parse_args()

    out = Path(args.out)
    cap = cv2.VideoCapture(args.cam, cv2.CAP_AVFOUNDATION)
    if not cap.isOpened():
        raise SystemExit(f"Could not open camera {args.cam}. Is OBS Virtual Camera on?")
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)          # NOT width/height: see header
    time.sleep(1.0)
    ok, first = cap.read()
    if not ok:
        raise SystemExit("Camera opened but gave no frame.")
    CH, CW = first.shape[:2]
    split_frame(first)                           # validates 32:9
    size = (CW // 2, CH)
    print(f"Canvas {CW}x{CH}  ->  each phone {size[0]}x{size[1]}")
    if (CW, CH) != EXPECT_CANVAS:
        print(f"NOTE: expected {EXPECT_CANVAS[0]}x{EXPECT_CANVAS[1]}. Fine only if "
              "you use this same size for EVERYTHING that follows.")

    prepare_folder(out, (CW, CH))
    records = load_records(out)
    board = make_board()
    detector = make_detector(board)
    board_pts = np.asarray(board.getChessboardCorners(), np.float32).reshape(-1, 3)
    need = {"stereo": (0, 1), "left": (0,), "right": (1,)}[args.mode]

    print(f"\nMode: {args.mode}   folder: {out}/   existing pairs: {len(records)}")
    print("Q = quit, U = undo last pair. Hold the board still until it saves.\n")

    prev_corners = [{}, {}]
    last_sig = [None, None]
    for r in reversed(records):                  # resume: last saved pose per phone
        for c in (0, 1):
            if last_sig[c] is None and r.get(f"cx{c}") not in (None, ""):
                last_sig[c] = dict(cx=float(r[f"cx{c}"]), cy=float(r[f"cy{c}"]),
                                   scale=float(r[f"scale{c}"]),
                                   dist=float(r[f"dist{c}"]), tilt=float(r[f"tilt{c}"]))
    hold_start = None
    flash_text, flash_until = "", 0.0

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("Camera stopped delivering frames.")
                break
            left, right = split_frame(frame)
            raws = (left.copy(), right.copy())
            views = [left.copy(), right.copy()]

            det = [detect(raws[0], detector), detect(raws[1], detector)]
            n = [len(det[0][1]), len(det[1][1])]
            shared = len(set(det[0][1].tolist()) & set(det[1][1].tolist()))

            motion = []
            for c in (0, 1):
                corners, ids = det[c]
                prev = prev_corners[c]
                d = [np.linalg.norm(corners[k] - prev[int(i)])
                     for k, i in enumerate(ids) if int(i) in prev]
                motion.append(float(np.mean(d)) if len(d) >= 10 else None)
                prev_corners[c] = {int(i): p for i, p in zip(ids, corners)}
                if len(ids):
                    cv2.aruco.drawDetectedCornersCharuco(
                        views[c], corners.reshape(-1, 1, 2), ids.reshape(-1, 1),
                        (0, 255, 0))

            if args.mode == "stereo":
                enough = (n[0] >= MIN_CORNERS and n[1] >= MIN_CORNERS
                          and shared >= MIN_SHARED)
            else:
                enough = n[need[0]] >= SOLO_MIN_CORNERS
            still = all(motion[c] is not None and motion[c] < args.still_px for c in need)

            sigs = [board_signature(*det[c], board_pts, size) if n[c] else None
                    for c in (0, 1)]
            new_pose = all(sigs[c] is not None and is_new_pose(last_sig[c], sigs[c])
                           for c in need)

            if enough and still and new_pose:
                hold_start = hold_start or time.time()
                remaining = max(0.0, args.hold - (time.time() - hold_start))
                status, col = f"SAVING IN {remaining:.1f}s - hold still", (0, 255, 0)
                if remaining <= 0.0:
                    idx = next_index(records)
                    p0, p1 = out / f"cam0_{idx:03d}.png", out / f"cam1_{idx:03d}.png"
                    if cv2.imwrite(str(p0), raws[0]) and cv2.imwrite(str(p1), raws[1]):
                        row = dict(index=idx, mode=args.mode, n0=n[0], n1=n[1],
                                   shared=shared, time=round(time.time(), 2))
                        for c in (0, 1):
                            if sigs[c]:
                                for k, v in sigs[c].items():
                                    row[f"{k}{c}"] = round(v, 3)
                                last_sig[c] = sigs[c] if c in need else last_sig[c]
                        records.append(row)
                        write_records(out, records)
                        flash_text, flash_until = f"saved pair {idx:03d}", time.time() + 1.5
                        print(f"Saved {idx:03d} | corners {n[0]}/{n[1]} shared {shared}")
                    else:
                        print("ERROR: could not write images.")
                    hold_start = None
            else:
                hold_start = None
                if not enough:
                    status, col = "MOVE BOARD: not enough corners/shared corners", (0, 165, 255)
                elif not still:
                    status, col = "HOLD STILL", (0, 255, 255)
                else:
                    status, col = "MOVE BOARD to a NEW pose", (255, 255, 0)

            combined = cv2.hconcat([cv2.resize(v, PREVIEW, interpolation=cv2.INTER_AREA)
                                    for v in views])
            put(combined, f"A (cam0) corners {n[0]}/{TOTAL_CORNERS}", (12, 28))
            put(combined, f"B (cam1) corners {n[1]}/{TOTAL_CORNERS}", (PREVIEW[0] + 12, 28))
            put(combined, f"{args.mode.upper()}   pairs: {len(records)}   shared: {shared}",
                (12, 58))
            put(combined, status, (12, 88), col, 0.7)
            if time.time() < flash_until:
                put(combined, flash_text, (12, 118), (255, 255, 0), 0.7)
            for c in (0, 1):
                cells, dist, tilt = coverage_summary(records, c, size)
                x0 = c * PREVIEW[0] + 12
                put(combined, f"cells {cells}/9  dist N/M/F {dist}  tilt F/T/S {tilt}",
                    (x0, PREVIEW[1] - 36), (255, 255, 255), 0.45, 1)
                put(combined, todo_text(cells, dist, tilt), (x0, PREVIEW[1] - 14),
                    (0, 255, 255), 0.45, 1)

            cv2.imshow("BINgo capture (Q quit, U undo)", combined)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("u") and records:
                last = records.pop()
                for c in (0, 1):
                    (out / f"cam{c}_{int(last['index']):03d}.png").unlink(missing_ok=True)
                write_records(out, records)
                last_sig = [None, None]
                print(f"Undid pair {int(last['index']):03d}")
    finally:
        cap.release()
        cv2.destroyAllWindows()
        print(f"\nDone. {len(records)} pairs in {out}/")


if __name__ == "__main__":
    main()
