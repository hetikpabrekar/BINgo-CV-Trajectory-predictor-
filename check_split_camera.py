"""
BINgo - Side-by-side OBS camera check (Phase 1)

OBS scene: iPhone A on the LEFT half, iPhone B on the RIGHT half of one
2560x720 canvas -> OBS Virtual Camera -> this script splits it in two.

What it tells you:
  1. Delivered frame size + real FPS            (must be 2560x720 @ ~30)
  2. Per-camera brightness / sharpness drift    (are focus + exposure locked?)
  3. A 'safe zone' box so you can test camera placement with your hand/ball
  4. ChArUco corners seen by each half          (can both see the board?)

Usage:
    python check_split_camera.py --cam 1        # OBS Virtual Camera (2560x720)
    python check_split_camera.py --list         # CAUTION: opens ALL cameras and
                                                # steals them from OBS. Close OBS first.
Keys:  R = reset drift statistics    Q = quit

Lock test: keep lights CONSTANT. Put something with texture (a printed page, a
book) in the cyan corner patch of each camera and leave it there. Press R, then
wave a big bright/dark object or the ChArUco board elsewhere in the frame.
  EXPOSURE drift green = exposure is locked
  FOCUS drift green    = focus is locked
The two numbers are measured only inside the corner patch, so things moving
elsewhere cannot change them directly. Do not judge the lock by switching room
lights: a locked camera SHOULD get darker when the room does.
"""

import argparse
import time
from collections import deque

import cv2
import numpy as np

# We do NOT force a size with cap.set(): on macOS that can silently switch the
# virtual camera to a different video format. We read what OBS delivers instead.
EXPECT_W, EXPECT_H = 2560, 720            # target OBS canvas (two 1280x720 halves)
ASPECT_TOL = 0.02                         # canvas must be 32:9 (two 16:9 halves)
SAFE_MARGIN_PX = 100                      # keep the ball this far from the edges
DRIFT_WARN_PCT = 3.0                      # corner-patch brightness drift limit
PATCH = (10, 210)                         # corner patch rows/cols 10..210 px (top-left)
SHARP_WARN_PCT = 20.0                     # corner-patch sharpness drift limit
MIN_PATCH_TEXTURE = 40.0                  # below this the patch is too flat to judge focus (untuned guess)

SQUARES_X, SQUARES_Y = 12, 8
SQUARE_LENGTH_M, MARKER_LENGTH_M = 0.044, 0.032


def split_frame(frame):
    """Split the OBS canvas into (left, right) halves at the middle.

    Raises only if the canvas is not two 16:9 halves side by side (32:9).
    A size other than 2560x720 is allowed here but reported on screen.
    """
    h, w = frame.shape[:2]
    if abs((w / h) / (32 / 9) - 1.0) > ASPECT_TOL:
        raise ValueError(
            f"Got {w}x{h} (aspect {w / h:.2f}); need 32:9 = two 16:9 phones "
            "side by side. Check the OBS source sizes/positions."
        )
    half = w // 2
    return frame[:, :half], frame[:, half:2 * half]


def brightness_and_sharpness(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return float(gray.mean()), float(cv2.Laplacian(gray, cv2.CV_64F).var())


def patch_stats(img):
    """(mean brightness, sharpness) of a small fixed corner patch.

    Both numbers come from the SAME patch, so objects moving elsewhere in the
    frame (hand, ChArUco board) cannot change them directly. If they change
    anyway, the camera itself changed exposure (brightness) or focus (sharpness).
    The patch must contain some texture (tape a printed page or a book there),
    otherwise sharpness is meaningless.
    """
    r0, r1 = PATCH
    g = cv2.cvtColor(img[r0:r1, r0:r1], cv2.COLOR_BGR2GRAY)
    return float(g.mean()), float(cv2.Laplacian(g, cv2.CV_64F).var())


def drift_pct(history):
    """Peak-to-peak change as % of the mean over the stored window."""
    if len(history) < 10:
        return None
    a = np.asarray(history, dtype=float)
    return float(100.0 * np.ptp(a) / max(abs(a.mean()), 1e-9))


def make_detector():
    d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    b = cv2.aruco.CharucoBoard((SQUARES_X, SQUARES_Y), SQUARE_LENGTH_M,
                               MARKER_LENGTH_M, d)
    return cv2.aruco.CharucoDetector(b)


def count_corners(det, img):
    try:
        c, ids, _, _ = det.detectBoard(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
    except cv2.error:
        return 0
    return 0 if ids is None else len(ids)


def list_cameras(max_index=4):
    print("WARNING: this OPENS every camera index. Any camera that OBS is using\n"
          "will be taken away from OBS and its source will go black.\n"
          "Only continue if OBS and LensLink are closed.")
    if input("Continue? [y/N] ").strip().lower() != "y":
        return
    for i in range(max_index):
        cap = cv2.VideoCapture(i, cv2.CAP_AVFOUNDATION)
        if cap.isOpened():
            time.sleep(0.5)
            ok, f = cap.read()
            print(f"index {i}: {'%dx%d' % (f.shape[1], f.shape[0]) if ok else 'no frame'}")
        cap.release()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cam", type=int, default=1, help="OBS Virtual Camera index")
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args()

    if args.list:
        list_cameras()
        return

    cap = cv2.VideoCapture(args.cam, cv2.CAP_AVFOUNDATION)
    if not cap.isOpened():
        raise SystemExit(f"Could not open camera {args.cam}. Try --list.")
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    time.sleep(1.0)
    ok, first = cap.read()
    if not ok:
        raise SystemExit("Camera opened but returned no frame.")
    FH, FW = first.shape[:2]
    HALF = FW // 2
    print(f"Delivered canvas: {FW}x{FH}  ->  each half {HALF}x{FH}")
    if (FW, FH) != (EXPECT_W, EXPECT_H):
        print(f"NOTE: target is {EXPECT_W}x{EXPECT_H}. Fix in OBS: Settings > Video, "
              "Base AND Output resolution, then restart the Virtual Camera. "
              "Whatever size you settle on, use it for ALL later steps.")

    det = make_detector()
    win = 150                                  # frames kept for drift stats (~5 s)
    hist = {k: deque(maxlen=win) for k in ("s0", "s1", "p0", "p1")}
    stamps = deque(maxlen=60)
    last_corner_check, corners = 0.0, (0, 0)

    reason = "unknown"
    print("Running. A window named 'BINgo split-camera check' should open "
          "(it may be BEHIND your terminal: check the Dock / Mission Control).\n"
          "Click on that window, then press Q to quit or R to reset drift.")
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                reason = "camera stopped delivering frames"
                print("No frame from camera.")
                break
            stamps.append(time.perf_counter())
            left, right = split_frame(frame)
            fps = (len(stamps) - 1) / (stamps[-1] - stamps[0]) if len(stamps) > 1 else 0.0

            p0, s0 = patch_stats(left)
            p1, s1 = patch_stats(right)
            for k, v in zip(("s0", "s1", "p0", "p1"), (s0, s1, p0, p1)):
                hist[k].append(v)

            if time.time() - last_corner_check > 0.5:     # detection is slow; 2 Hz
                corners = (count_corners(det, left), count_corners(det, right))
                last_corner_check = time.time()

            view = frame.copy()
            fh, fw = frame.shape[:2]
            half = fw // 2
            m = int(round(SAFE_MARGIN_PX * fh / 720))     # margin scales with size
            for x0 in (0, half):                          # safe-zone boxes
                cv2.rectangle(view, (x0 + m, m), (x0 + half - m, fh - m),
                              (0, 255, 255), 2)
            cv2.line(view, (half, 0), (half, fh), (255, 255, 255), 2)
            for x0 in (0, half):                          # corner lock-test patch
                cv2.rectangle(view, (x0 + PATCH[0], PATCH[0]),
                              (x0 + PATCH[1], PATCH[1]), (255, 255, 0), 2)

            for name, x0, s_key, p_key, c in (
                    ("A (left)", 0, "s0", "p0", corners[0]),
                    ("B (right)", half, "s1", "p1", corners[1])):
                dp, ds = drift_pct(hist[p_key]), drift_pct(hist[s_key])
                col_p = (0, 0, 255) if (dp is not None and dp > DRIFT_WARN_PCT) else (0, 255, 0)
                col_s = (0, 0, 255) if (ds is not None and ds > SHARP_WARN_PCT) else (0, 255, 0)
                texture = float(np.mean(hist[s_key])) if len(hist[s_key]) else 0.0
                flat = texture < MIN_PATCH_TEXTURE
                focus_txt = ("FOCUS: patch too flat, add texture" if flat else
                             f"FOCUS drift:    {'-' if ds is None else f'{ds:.0f}%'}")
                if flat:
                    col_s = (0, 255, 255)
                lines = [
                    (f"{name}  corners={c}", (255, 255, 255)),
                    (f"EXPOSURE drift: {'-' if dp is None else f'{dp:.1f}%'}", col_p),
                    (focus_txt, col_s),
                ]
                for i, (t, col) in enumerate(lines):
                    cv2.putText(view, t, (x0 + 230, 40 + 34 * i),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.9, col, 2)

            cv2.putText(view, f"{fw}x{fh}  FPS={fps:.1f}  (R reset, Q quit)",
                        (20, fh - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                        (255, 255, 255), 2)
            cv2.imshow("BINgo split-camera check",
                       cv2.resize(view, None, fx=0.5, fy=0.5,
                                  interpolation=cv2.INTER_AREA))
            k = cv2.waitKey(1) & 0xFF
            if k == ord("q"):
                reason = "Q pressed"
                break
            if k == ord("r"):
                for d in hist.values():
                    d.clear()
    except KeyboardInterrupt:
        reason = "Ctrl-C"
    finally:
        print(f"Stopped: {reason}")
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
