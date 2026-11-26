"""
BINgo - Known-point accuracy test (roadmap step 5)

Does the system report the right floor position for a ball at a place you KNOW?
Put the ball (or any ball-like marker) at several tape-measured floor points, press SPACE
at each, and this script reports how far off the measured X, Y and height are, and WHY:
a pure offset, a scale error, a rotation of the floor frame, or a tilt of the floor plane.

Prepare
  * The setup must be final: phones in place, calibration + define_world_frame_split.py done.
  * Lay a tape along the world X axis and another along the world Y axis from the world
    origin (the board's outer corner). READ THE SIGNS FROM THE AXES the world-frame script
    drew: with the board facing the usual way, Y may point TOWARD the phones, so points away
    from the phones have NEGATIVE Y. If a sign is wrong, the report will show errors of
    exactly twice the coordinate on that axis.
  * Pick 6-10 points spread over the area where the ball will actually fly/land, including
    the far ones. Coordinates are in CM, relative to the world origin.
  * Put the ball at each point (centre of the ball over the mark). Ball centre height is
    --ball-radius-cm above the floor (default 3.3 cm).

Usage
    python3 check_known_points_split.py --cam 1 --points "50,-40; 100,-40; 150,-40; 50,-100; 100,-100; 150,-100"
    python3 check_known_points_split.py --cam 1 --points "..." --manual     # click the ball instead of YOLO

Controls:  SPACE = measure this point   S = skip this point   Q = finish and report
Output: known_points_report.csv, known_points_map.png
"""

import argparse
import csv
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bingo_split_common as bc

DEFAULT_MODEL = "yolov8_model/weights/best.pt"
FRAMES = 45
MAX_REPROJ_PX = 4.0          # a triangulated point whose two views disagree by more is a mis-match
MIN_GOOD_FRAMES = 15


# =====================================================================
# pure analysis (tested separately, no camera needed)
# =====================================================================

def parse_points(text):
    pts = []
    for chunk in text.replace("\n", ";").split(";"):
        chunk = chunk.strip()
        if not chunk:
            continue
        try:
            x, y = (float(v) for v in chunk.split(","))
        except ValueError:
            raise SystemExit(f"Cannot read point '{chunk}'. Format: --points \"x,y; x,y\" in cm.")
        pts.append((x, y))
    if not pts:
        raise SystemExit("No points given.")
    return np.array(pts, np.float64)


def similarity_fit_2d(truth, meas):
    """Least-squares meas ~= s * R(theta) * truth + t  (Umeyama). Returns s, theta_deg, t."""
    mt, mm = truth.mean(0), meas.mean(0)
    A, B = truth - mt, meas - mm
    H = A.T @ B
    U, S, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    D = np.diag([1.0, d])
    R = Vt.T @ D @ U.T
    s = float(np.sum(S * np.diag(D)) / np.sum(A ** 2))
    t = mm - s * R @ mt
    return s, float(np.degrees(np.arctan2(R[1, 0], R[0, 0]))), t


def analyze(truth_xy_cm, truth_h_cm, meas_xyh_cm, cam_xy_cm=None):
    """All inputs in cm. meas_xyh is (N,3) = X, Y, height. Returns a dict of results."""
    truth_xy = np.asarray(truth_xy_cm, float)
    meas_xy = np.asarray(meas_xyh_cm, float)[:, :2]
    meas_h = np.asarray(meas_xyh_cm, float)[:, 2]
    dxy = meas_xy - truth_xy
    dh = meas_h - truth_h_cm
    horiz = np.linalg.norm(dxy, axis=1)
    out = dict(dx=dxy[:, 0], dy=dxy[:, 1], dh=dh, horiz=horiz,
               rms_horiz=float(np.sqrt(np.mean(horiz ** 2))), max_horiz=float(horiz.max()),
               rms_h=float(np.sqrt(np.mean(dh ** 2))), max_h=float(np.abs(dh).max()),
               mean_dx=float(dxy[:, 0].mean()), mean_dy=float(dxy[:, 1].mean()), mean_dh=float(dh.mean()))
    n = len(truth_xy)
    out["n"] = n
    notes = []
    if n >= 4:
        s, th, t = similarity_fit_2d(truth_xy, meas_xy)
        resid = meas_xy - (s * (truth_xy @ _rot(th).T) + t)
        out.update(scale=s, rot_deg=th, offset=t, resid_rms=float(np.sqrt(np.mean(np.sum(resid ** 2, 1)))))
        if abs(s - 1) > 0.01:
            notes.append(f"SCALE: measured distances are {100*(s-1):+.1f}% off. Likely the calibration "
                         "baseline/--square-mm scale, or focal length. Check the tape-measured phone "
                         "spacing against the calibration baseline and the printed square size.")
        if abs(th) > 1.0:
            notes.append(f"ROTATION: the floor frame is rotated {th:+.1f} deg about the vertical. The "
                         "board was not square to the tape axes, or the world-frame pose is off.")
        off = float(np.linalg.norm(t))
        if off > 3.0:
            notes.append(f"OFFSET: constant shift of {off:.1f} cm (dx {t[0]:+.1f}, dy {t[1]:+.1f}). "
                         "A constant shift is harmless for catching if the robot is localised in "
                         "the same frame, but check your tape origin.")
    # sign check: errors ~2x the coordinate on one axis means that axis sign is flipped
    for ax, name in ((0, "X"), (1, "Y")):
        c = truth_xy[:, ax]
        if np.ptp(c) > 20 and np.abs(c).mean() > 20:
            slope = float(np.polyfit(c, meas_xy[:, ax], 1)[0])
            if slope < -0.7:
                notes.append(f"SIGN: measured {name} moves OPPOSITE to your tape {name} (slope {slope:+.2f}). "
                             f"Your tape {name} direction is reversed compared with the world axes. "
                             "Re-read the axes in the world-frame window and re-enter the points.")
    # height vs distance (floor-plane tilt / scale in depth)
    if cam_xy_cm is not None and n >= 4:
        dist = np.linalg.norm(truth_xy - np.asarray(cam_xy_cm, float), axis=1)
        if np.ptp(dist) > 30:
            a, b = np.polyfit(dist, dh, 1)
            out["h_slope_cm_per_m"] = float(a * 100)
            if abs(a * 100) > 2.0 and abs(a) * np.ptp(dist) > 2.0:
                notes.append(f"HEIGHT TILT: height error grows {a*100:+.1f} cm per metre of distance from "
                             "the phones. The floor plane is tilted in the world frame (board was not "
                             "flat/taped down, or the pose is noisy). Predicted landing heights will "
                             "be wrong far away. Redo the world frame with the board flat and taped.")
    if any(x.startswith("SIGN") for x in notes):
        notes = [x for x in notes if x.startswith("SIGN")]     # the other fits are meaningless then
    elif not notes:
        notes.append("No systematic pattern found (scale, rotation, offset, tilt); what is left is "
                     "random scatter.")
    if out["rms_horiz"] <= 5 and out["max_h"] <= 7 and out["rms_h"] <= 5:
        verdict = "GOOD for catching: errors within about 5 cm."
    elif out["rms_horiz"] <= 10 and out["rms_h"] <= 10:
        verdict = "USABLE for a first test, but the catch tolerance of the robot must be generous (>10 cm)."
    else:
        verdict = "NOT good enough yet. Fix the largest systematic cause below before building on it."
    out["verdict"], out["notes"] = verdict, notes
    return out


def _rot(deg):
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    return np.array([[c, -s], [s, c]])


# =====================================================================
# ball detection
# =====================================================================

class YoloBall:
    def __init__(self, model_path, imgsz, conf, device=None):
        try:
            from ultralytics import YOLO
        except ImportError:
            raise SystemExit("ultralytics is not installed. Run: pip install ultralytics  "
                             "(or use --manual to click the ball)")
        if not Path(model_path).exists():
            raise SystemExit(f"YOLO weights not found: {model_path}. Use --model or --manual.")
        self.model, self.imgsz, self.conf = YOLO(model_path), imgsz, conf
        self.kw = dict(imgsz=imgsz, conf=conf, verbose=False)
        if device:
            self.kw["device"] = device

    @staticmethod
    def _centre(r):
        if r.boxes is None or len(r.boxes) == 0:
            return None
        k = int(r.boxes.conf.argmax())
        x1, y1, x2, y2 = r.boxes.xyxy[k].tolist()
        return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)

    def __call__(self, left, right):
        res = self.model.predict([left, right], **self.kw)          # one batched call for both halves
        a, b = self._centre(res[0]), self._centre(res[1])
        return (a, b) if a is not None and b is not None else None


def click_ball(left, right):
    """Manual mode: click the ball centre in the left image, then the right image."""
    pts = []
    view = cv2.hconcat([left, right])
    scale = min(1.0, 1800 / view.shape[1])
    shown = cv2.resize(view, None, fx=scale, fy=scale)
    w = left.shape[1]

    def cb(ev, x, y, *_):
        if ev == cv2.EVENT_LBUTTONDOWN and len(pts) < 2:
            pts.append((x / scale, y / scale))
            cv2.circle(shown, (x, y), 5, (0, 0, 255), -1)

    cv2.namedWindow("click ball: LEFT image then RIGHT image")
    cv2.setMouseCallback("click ball: LEFT image then RIGHT image", cb)
    while len(pts) < 2:
        cv2.imshow("click ball: LEFT image then RIGHT image", shown)
        if cv2.waitKey(30) & 0xFF == ord("q"):
            cv2.destroyWindow("click ball: LEFT image then RIGHT image")
            return None
    cv2.waitKey(200)
    cv2.destroyWindow("click ball: LEFT image then RIGHT image")
    return (pts[0][0], pts[0][1]), (pts[1][0] - w, pts[1][1])


# =====================================================================
# measurement
# =====================================================================

def measure_point(read_frame, detect, calib, world, n_frames, timeout_s=30.0, show=None):
    """Average n_frames triangulated positions -> (xyh_cm, info) or None."""
    xyh, reproj = [], []
    start = time.time()
    while len(xyh) < n_frames and time.time() - start < timeout_s:
        ok, left, right, _ = read_frame()
        if not ok:
            return None
        det = detect(left, right)
        if show is not None:
            show(left, right, det, len(xyh), n_frames)
        if det is None:
            continue
        xyz, err = bc.triangulate(calib, [det[0]], [det[1]])
        if err[0] > MAX_REPROJ_PX or xyz[0, 2] <= 0:
            continue
        x, y, h = world.to_xyh(xyz)
        xyh.append([x[0] * 100, y[0] * 100, h[0] * 100])
        reproj.append(err[0])
    if len(xyh) < MIN_GOOD_FRAMES:
        return None
    a = np.array(xyh)
    med = np.median(a, axis=0)
    return med, dict(n=len(a), spread_cm=a.std(axis=0), reproj_px=float(np.median(reproj)))


def draw_preview(left, right, det, k, n, label):
    v = [left.copy(), right.copy()]
    if det is not None:
        for img, p in zip(v, det):
            cv2.circle(img, (int(p[0]), int(p[1])), 12, (0, 255, 0), 2)
    cv2.putText(v[0], f"{label}  {k}/{n}  " + ("ball found" if det else "no ball found (manual mode: ignore)"),
                (15, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0) if det else (0, 0, 255), 2)
    return cv2.resize(cv2.hconcat(v), None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)


# =====================================================================
# report
# =====================================================================

def print_report(rows, res):
    print("\n point  tape (x,y) cm     measured (x,y,h) cm         error dx   dy   dh   horiz  | frames spread(cm)")
    for r in rows:
        print(f"  {r['i']:3d}   ({r['tx']:6.1f},{r['ty']:6.1f})   ({r['mx']:6.1f},{r['my']:6.1f},{r['mh']:5.1f})"
              f"      {r['dx']:+6.1f} {r['dy']:+6.1f} {r['dh']:+5.1f}  {r['horiz']:5.1f}  |  {r['n']:3d}   "
              f"{r['sx']:.1f}/{r['sy']:.1f}/{r['sh']:.1f}")
    print("\n=================== RESULT ===================")
    print(f"Horizontal error: RMS {res['rms_horiz']:.1f} cm, worst {res['max_horiz']:.1f} cm")
    print(f"Height error:     RMS {res['rms_h']:.1f} cm, worst {res['max_h']:.1f} cm (mean {res['mean_dh']:+.1f})")
    if "scale" in res:
        print(f"Best-fit similarity: scale {res['scale']:.3f}, rotation {res['rot_deg']:+.2f} deg, "
              f"offset ({res['offset'][0]:+.1f}, {res['offset'][1]:+.1f}) cm, "
              f"leftover scatter RMS {res['resid_rms']:.1f} cm")
    if "h_slope_cm_per_m" in res:
        print(f"Height error trend: {res['h_slope_cm_per_m']:+.1f} cm per metre of distance from the phones")
    print(res["verdict"])
    for n in res["notes"]:
        print(" - " + n)
    print("NOTE: this tests ball positions at REST on the floor. A flying ball adds timing error "
          "(about 8 cm at 5 m/s per 15 ms of desync); that is measured in the next step.")
    print("==============================================")


def save_outputs(rows, res, prefix):
    with open(f"{prefix}_report.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("(matplotlib not installed: skipped the PNG map)")
        return
    t = np.array([[r["tx"], r["ty"]] for r in rows])
    m = np.array([[r["mx"], r["my"]] for r in rows])
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.scatter(t[:, 0], t[:, 1], c="k", label="tape (truth)")
    ax.scatter(m[:, 0], m[:, 1], c="r", marker="x", label="measured")
    for a, b in zip(t, m):
        ax.annotate("", xy=b, xytext=a, arrowprops=dict(arrowstyle="->", color="r"))
    ax.set_aspect("equal"); ax.grid(alpha=0.3); ax.legend()
    ax.set_xlabel("world X (cm)"); ax.set_ylabel("world Y (cm)")
    ax.set_title(f"Known points: RMS {res['rms_horiz']:.1f} cm horizontal, {res['rms_h']:.1f} cm height")
    fig.tight_layout(); fig.savefig(f"{prefix}_map.png", dpi=130); plt.close(fig)
    print(f"Saved: {prefix}_report.csv, {prefix}_map.png")


def run(points, ball_h_cm, read_frame, detect, calib, world, n_frames, interactive=True,
        measure=None):
    """Loop over the points. With interactive=False every point is measured immediately (tests)."""
    cam_xy = (world.cam0_position_world()[:2] + world.cam1_position_world(calib)[:2]) / 2 * 100
    rows = []
    for i, (tx, ty) in enumerate(points):
        if interactive:
            label = f"point {i+1}/{len(points)} tape ({tx:.0f},{ty:.0f}) cm"
            print(f"\n{label}: place the ball, press SPACE (S = skip, Q = finish)")
            go = None
            n_prev, shown_det = 0, None
            while go is None:
                ok, left, right, _ = read_frame()
                if not ok:
                    return rows, cam_xy
                if n_prev % 4 == 0:                  # detect on every 4th preview frame only (keeps the view smooth)
                    shown_det = detect(left, right)
                n_prev += 1
                cv2.imshow("BINgo known points", draw_preview(left, right, shown_det, 0, n_frames, label))
                k = cv2.waitKey(1) & 0xFF
                go = {ord(" "): "go", ord("s"): "skip", ord("q"): "quit"}.get(k)
            if go == "quit":
                break
            if go == "skip":
                continue
        got = (measure or measure_point)(read_frame, detect, calib, world, n_frames)
        if got is None:
            print("  not enough good frames (ball not seen by both phones?). Skipped.")
            continue
        (mx, my, mh), info = got
        rows.append(dict(i=i + 1, tx=tx, ty=ty, mx=mx, my=my, mh=mh, dx=mx - tx, dy=my - ty,
                         dh=mh - ball_h_cm, horiz=float(np.hypot(mx - tx, my - ty)), n=info["n"],
                         sx=info["spread_cm"][0], sy=info["spread_cm"][1], sh=info["spread_cm"][2],
                         reproj_px=info["reproj_px"]))
        r = rows[-1]
        print(f"  measured ({mx:.1f},{my:.1f}) h={mh:.1f}  error dx {r['dx']:+.1f} dy {r['dy']:+.1f} dh {r['dh']:+.1f} cm")
    return rows, cam_xy


def summarize(rows, ball_h_cm, cam_xy, prefix):
    if len(rows) < 3:
        print("\nFewer than 3 points measured: no report. Measure at least 4 (6-10 is better).")
        return None
    res = analyze([[r["tx"], r["ty"]] for r in rows], ball_h_cm,
                  [[r["mx"], r["my"], r["mh"]] for r in rows], cam_xy)
    print_report(rows, res)
    save_outputs(rows, res, prefix)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cam", type=int, default=1)
    ap.add_argument("--calib", default=bc.DEFAULT_CALIBRATION)
    ap.add_argument("--world", default=bc.DEFAULT_WORLD)
    ap.add_argument("--points", required=True, help='tape-measured floor points in cm, e.g. "50,-40; 100,-40"')
    ap.add_argument("--ball-radius-cm", type=float, default=3.3, help="ball centre height above the floor")
    ap.add_argument("--frames", type=int, default=FRAMES)
    ap.add_argument("--manual", action="store_true", help="click the ball instead of using YOLO")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.3)
    ap.add_argument("--device", default=None, help="mps (Apple GPU) or cpu. mps is much faster on a Mac")
    ap.add_argument("--prefix", default="known_points")
    args = ap.parse_args()

    points = parse_points(args.points)
    calib = bc.load_calibration(args.calib)
    world = bc.WorldFrame.load(args.world, calib)
    cam = bc.SplitCamera(args.cam, calib.size)
    print(f"{len(points)} points. Camera 0 at world {np.round(world.cam0_position_world()[:2]*100)} cm, "
          f"camera 1 at {np.round(world.cam1_position_world(calib)[:2]*100)} cm.")

    try:
        if args.manual:
            def read_frame():
                return cam.read()

            def detect(left, right):
                return None   # preview only; clicks happen in measure()

            def measure(read_frame_, detect_, calib_, world_, n):
                for _ in range(5):
                    ok, left, right, _ = cam.read()
                if not ok:
                    return None
                p = click_ball(left, right)
                if p is None:
                    return None
                xyz, err = bc.triangulate(calib, [p[0]], [p[1]])
                x, y, h = world.to_xyh(xyz)
                return (np.array([x[0] * 100, y[0] * 100, h[0] * 100]),
                        dict(n=1, spread_cm=np.zeros(3), reproj_px=float(err[0])))

            rows, cam_xy = run(points, args.ball_radius_cm, read_frame, detect, calib, world, 1,
                               measure=measure)
        else:
            from check_timing_split import LatestReader
            yolo = YoloBall(args.model, args.imgsz, args.conf, args.device)
            ok_, l_, r_, _ = cam.read()
            yolo(l_, r_)                                  # warm-up
            reader = LatestReader(cam)                    # always the NEWEST frame: no stale-frame lag
            last = {"seq": 0}

            def read_latest():
                p = reader.get(last["seq"], timeout=2.0)
                if p is None:
                    return False, None, None, 0.0
                last["seq"] = p[0]
                return True, p[1], p[2], p[3]

            try:
                rows, cam_xy = run(points, args.ball_radius_cm, read_latest, yolo, calib, world, args.frames)
            finally:
                reader.stop()
    finally:
        cam.release()
        cv2.destroyAllWindows()
    summarize(rows, args.ball_radius_cm, cam_xy, args.prefix)


if __name__ == "__main__":
    main()