"""
BINgo - Live Projectile Predictor
=================================

Camera convention — MUST match stereo calibration:
    Camera 0 = Native Continuity iPhone, OpenCV index 3
    Camera 1 = OBS Virtual Camera iPhone, OpenCV index 1

Controls:
    S = arm next throw
    R = reset current throw state
    Q = quit

Workflow:
    1. Hold ball in shared ROI.
    2. Press S to arm.
    3. Gently lob ball.
    4. Script uses a pre-throw buffer plus live points to fit:
         X(t) = X0 + Vx*t
         Y(t) = Y0 + Vy*t
         H(t) = H0 + Vz*t - 0.5*g*t^2
    5. Predicts:
         - ball crossing at catch height (50 cm)
         - floor landing point
"""

import os
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"

import cv2
import csv
import time
import argparse
from pathlib import Path
from collections import deque

import numpy as np
from ultralytics import YOLO


# ============================================================
# FILES / CAMERA SETTINGS
# ============================================================

CALIBRATION_FILE = "stereo_charuco_calibration.npz"
WORLD_FRAME_FILE = "bingo_world_frame_iphone.npz"
MODEL_PATH = "yolov8_model/weights/best.pt"

DEFAULT_CAM0 = 3
DEFAULT_CAM1 = 1

CAMERA0_LABEL = "Cam 0 Native"
CAMERA1_LABEL = "Cam 1 OBS"

REQ_WIDTH = 1280
REQ_HEIGHT = 720
REQ_FPS = 30

DISPLAY_SCALE = 0.50
LOG_DIR = "trajectory_logs"


# ============================================================
# YOLO / DETECTION FILTER SETTINGS
# ============================================================

CONFIDENCE_THRESHOLD = 0.30

# Both camera detections must meet this threshold for 3D tracking.
MIN_TRACK_CONFIDENCE = 0.60

# Reject false boxes near image edges.
EDGE_MARGIN_PX = 30

YOLO_IMGSZ = 640
YOLO_DEVICE = "mps"


# ============================================================
# TRACKING / THROW SETTINGS
# ============================================================

# Keep six accepted positions before throw triggering.
# At ~10 FPS this is ~0.6 seconds of pre-throw history.
PRE_THROW_BUFFER_SIZE = 4

# Gentle-lob trigger speed.
MIN_THROW_SPEED_CM_S = 30.0

# Minimum points before fitting trajectory.
MIN_FIT_POINTS = 5

# Maximum accepted points retained during one throw.
MAX_THROW_POINTS = 50

# Reject impossible jump between accepted XYZ positions.
MAX_TRACK_SPEED_CM_S = 1800.0

# After this gap, old point is not used to calculate speed.
TRACK_GAP_RESET_SEC = 0.40

# Catch basket target height, BALL CENTER, cm.
CATCH_HEIGHT_CM = 50.0

# Floor is close to zero; end active throw once ball is here.
FLOOR_NEAR_CM = 8.0

# Do not predict more than this far forward.
MAX_PREDICTION_TIME_S = 3.0

# Physical gravity.
GRAVITY_CM_S2 = 981.0

# Broad valid floor/world workspace.
VALID_X_RANGE_CM = (-200.0, 250.0)
VALID_Y_RANGE_CM = (-200.0, 250.0)
VALID_HEIGHT_RANGE_CM = (-10.0, 200.0)

MAX_DEPTH_M = 10.0


# ============================================================
# LOAD CALIBRATION / WORLD FRAME
# ============================================================

cal = np.load(CALIBRATION_FILE)

K0 = cal["K0"]
dist0 = cal["dist0"]
K1 = cal["K1"]
dist1 = cal["dist1"]

# Point_cam1 = R_10 @ Point_cam0 + T_10
R_10 = cal["R"]
T_10 = cal["T"].reshape(3, 1)

CAL_SIZE = tuple(int(v) for v in cal["image_size"])
baseline_m = float(np.linalg.norm(T_10))

world = np.load(WORLD_FRAME_FILE)

# Point_cam1 = R_cam1_from_world @ Point_world + t_cam1_from_world
R_cam1_from_world = world["R_cam1_from_world"]
t_cam1_from_world = world["t_cam1_from_world"].reshape(3, 1)

# Point_world = R_world_from_cam1 @ (Point_cam1 - t_cam1_from_world)
R_world_from_cam1 = R_cam1_from_world.T


# ============================================================
# CAMERA FUNCTIONS
# ============================================================

def open_camera(index, name):
    cap = cv2.VideoCapture(index, cv2.CAP_AVFOUNDATION)

    if not cap.isOpened():
        cap.release()
        raise RuntimeError(f"Could not open {name} at index {index}")

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, REQ_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, REQ_HEIGHT)
    cap.set(cv2.CAP_PROP_FPS, REQ_FPS)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    time.sleep(1.0)

    ok, frame = cap.read()

    if not ok:
        cap.release()
        raise RuntimeError(f"{name}: could not read initial frame")

    actual_size = (frame.shape[1], frame.shape[0])

    print(f"{name}: index={index}, frame={actual_size[0]}x{actual_size[1]}")

    if actual_size != CAL_SIZE:
        cap.release()
        raise RuntimeError(
            f"{name} is {actual_size}, but calibration is {CAL_SIZE}. "
            "Do not use a different resolution than calibration."
        )

    return cap


# ============================================================
# YOLO FUNCTIONS
# ============================================================

def detect_ball_from_result(result):
    """Return highest-confidence YOLO box or None."""

    boxes = result.boxes

    if boxes is None or len(boxes) == 0:
        return None

    best = max(boxes, key=lambda box: float(box.conf[0]))
    conf = float(best.conf[0])

    if conf < CONFIDENCE_THRESHOLD:
        return None

    x1, y1, x2, y2 = best.xyxy[0].cpu().numpy().tolist()

    cx = float((x1 + x2) / 2.0)
    cy = float((y1 + y2) / 2.0)

    return cx, cy, conf, (int(x1), int(y1), int(x2), int(y2))


def detection_is_trackable(det, width, height):
    """Require confidence and reject edge detections."""

    if det is None:
        return False

    cx, cy, conf, _ = det

    if conf < MIN_TRACK_CONFIDENCE:
        return False

    return (
        EDGE_MARGIN_PX < cx < width - EDGE_MARGIN_PX
        and EDGE_MARGIN_PX < cy < height - EDGE_MARGIN_PX
    )


def draw_detection(frame, det, name):
    """Draw YOLO bounding box and detection center."""

    if det is None:
        cv2.putText(
            frame,
            f"{name}: NO BALL",
            (15, 32),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 0, 255),
            2
        )
        return

    cx, cy, conf, (x1, y1, x2, y2) = det

    if conf >= MIN_TRACK_CONFIDENCE:
        color = (0, 255, 0)
    else:
        color = (0, 165, 255)

    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    cv2.circle(frame, (int(cx), int(cy)), 5, (0, 0, 255), -1)

    cv2.putText(
        frame,
        f"{name}: {conf:.2f}",
        (15, 32),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        color,
        2
    )


# ============================================================
# STEREO / FLOOR GEOMETRY
# ============================================================

def triangulate_to_camera0(det0, det1):
    """
    Triangulate detections into Camera-0 coordinates, meters.
    """

    p0 = np.array([[[det0[0], det0[1]]]], dtype=np.float32)
    p1 = np.array([[[det1[0], det1[1]]]], dtype=np.float32)

    n0 = cv2.undistortPoints(p0, K0, dist0).reshape(2, 1)
    n1 = cv2.undistortPoints(p1, K1, dist1).reshape(2, 1)

    P0 = np.hstack((np.eye(3), np.zeros((3, 1))))
    P1 = np.hstack((R_10, T_10))

    homogeneous = cv2.triangulatePoints(P0, P1, n0, n1)

    w = float(homogeneous[3, 0])

    if abs(w) < 1e-10:
        raise ValueError("Invalid homogeneous triangulation coordinate")

    xyz = homogeneous[:3, 0] / w

    if not np.all(np.isfinite(xyz)):
        raise ValueError("Non-finite triangulation result")

    return xyz.astype(np.float64)


def camera0_to_world_cm(point_cam0):
    """
    Camera 0 -> Camera 1 -> ChArUco floor frame.

    Returns:
        X cm, Y cm, ball-center height above floor cm
    """

    p0 = np.asarray(point_cam0, dtype=np.float64).reshape(3, 1)

    p1 = R_10 @ p0 + T_10
    pw = R_world_from_cam1 @ (p1 - t_cam1_from_world)

    x_cm = float(pw[0, 0] * 100.0)
    y_cm = float(pw[1, 0] * 100.0)

    # Native ChArUco Z points into floor.
    height_cm = float(-pw[2, 0] * 100.0)

    return x_cm, y_cm, height_cm


# ============================================================
# PROJECTILE FITTING
# ============================================================

def solve_future_height_crossing(h0, vz0, current_t, target_h):
    """
    Solve:
        h(t) = h0 + vz0*t - 0.5*g*t^2 = target_h

    Returns the future descending root, in time from throw start.
    """

    a = -0.5 * GRAVITY_CM_S2
    b = vz0
    c = h0 - target_h

    discriminant = b * b - 4.0 * a * c

    if discriminant < 0:
        return None

    root1 = (-b + np.sqrt(discriminant)) / (2.0 * a)
    root2 = (-b - np.sqrt(discriminant)) / (2.0 * a)

    candidates = []

    for root in (root1, root2):
        if root <= current_t:
            continue

        if root - current_t > MAX_PREDICTION_TIME_S:
            continue

        # Require descending crossing.
        vertical_velocity = vz0 - GRAVITY_CM_S2 * root

        if vertical_velocity < 0:
            candidates.append(root)

    return min(candidates) if candidates else None


def robust_projectile_fit(points):
    """
    Fit:
        X(t) = X0 + Vx*t
        Y(t) = Y0 + Vy*t
        H(t) = H0 + Vz*t - 0.5*g*t^2

    Uses one residual-based outlier-removal/refit pass.
    """

    if len(points) < MIN_FIT_POINTS:
        return None

    t = np.asarray([p["t"] for p in points], dtype=float)
    x = np.asarray([p["x"] for p in points], dtype=float)
    y = np.asarray([p["y"] for p in points], dtype=float)
    h = np.asarray([p["h"] for p in points], dtype=float)

    # Need enough timestamp variation.
    if np.ptp(t) < 0.10:
        return None

    x_coeff = np.polyfit(t, x, 1)
    y_coeff = np.polyfit(t, y, 1)

    # H + 0.5*g*t^2 = H0 + Vz*t
    A = np.column_stack((np.ones_like(t), t))
    rhs = h + 0.5 * GRAVITY_CM_S2 * t * t

    h0, vz = np.linalg.lstsq(A, rhs, rcond=None)[0]

    x_fit = np.polyval(x_coeff, t)
    y_fit = np.polyval(y_coeff, t)
    h_fit = h0 + vz * t - 0.5 * GRAVITY_CM_S2 * t * t

    residual = np.sqrt(
        (x - x_fit) ** 2 +
        (y - y_fit) ** 2 +
        (h - h_fit) ** 2
    )

    median_residual = float(np.median(residual))
    mad = float(np.median(np.abs(residual - median_residual)))

    # Never use a rejection threshold below 10 cm.
    residual_limit = max(
        10.0,
        median_residual + 3.0 * max(mad, 1.0)
    )

    inliers = residual <= residual_limit

    if np.count_nonzero(inliers) >= MIN_FIT_POINTS:
        t2 = t[inliers]
        x2 = x[inliers]
        y2 = y[inliers]
        h2 = h[inliers]

        x_coeff = np.polyfit(t2, x2, 1)
        y_coeff = np.polyfit(t2, y2, 1)

        A2 = np.column_stack((np.ones_like(t2), t2))
        rhs2 = h2 + 0.5 * GRAVITY_CM_S2 * t2 * t2

        h0, vz = np.linalg.lstsq(A2, rhs2, rcond=None)[0]
        used_points = int(np.count_nonzero(inliers))

    else:
        used_points = len(points)

    return {
        "x0": float(x_coeff[1]),
        "vx": float(x_coeff[0]),
        "y0": float(y_coeff[1]),
        "vy": float(y_coeff[0]),
        "h0": float(h0),
        "vz": float(vz),
        "used_points": used_points,
    }


def predict_position_at_time(model, t):
    """Evaluate fitted projectile model at time t."""

    x = model["x0"] + model["vx"] * t
    y = model["y0"] + model["vy"] * t
    h = model["h0"] + model["vz"] * t - 0.5 * GRAVITY_CM_S2 * t * t

    return float(x), float(y), float(h)


# ============================================================
# MAIN
# ============================================================

def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--cam0", type=int, default=DEFAULT_CAM0)
    parser.add_argument("--cam1", type=int, default=DEFAULT_CAM1)

    parser.add_argument(
        "--label",
        type=str,
        default="trajectory_test",
        help="CSV filename label"
    )

    args = parser.parse_args()

    Path(LOG_DIR).mkdir(parents=True, exist_ok=True)

    session_name = time.strftime("%Y%m%d_%H%M%S")
    csv_path = Path(LOG_DIR) / f"{session_name}_{args.label}.csv"

    cap0 = None
    cap1 = None

    print("\n================================================")
    print(" BINgo Live Projectile Predictor")
    print("================================================")
    print(f"Calibration size: {CAL_SIZE[0]}x{CAL_SIZE[1]}")
    print(f"Stereo baseline:  {baseline_m:.3f} m")
    print(f"Catch height:     {CATCH_HEIGHT_CM:.1f} cm")
    print(f"Throw threshold:  {MIN_THROW_SPEED_CM_S:.1f} cm/s")
    print(f"CSV log:          {csv_path}")
    print("================================================\n")

    try:
        print("Loading YOLO model...")
        model = YOLO(MODEL_PATH)

        cap0 = open_camera(args.cam0, CAMERA0_LABEL)
        cap1 = open_camera(args.cam1, CAMERA1_LABEL)

        cv2.namedWindow(
            "BINgo - Live Projectile Predictor",
            cv2.WINDOW_NORMAL
        )

        # ----------------------------------------------------
        # State
        # ----------------------------------------------------

        armed = False
        throw_active = False

        previous_point = None
        previous_time = None

        # Stores accepted valid points while armed.
        pre_throw_points = deque(maxlen=PRE_THROW_BUFFER_SIZE)

        throw_start_time = None
        throw_points = deque(maxlen=MAX_THROW_POINTS)

        latest_prediction = None
        last_fit_points = 0

        start_time = time.perf_counter()
        last_loop_time = start_time
        pipeline_fps = 0.0

        with open(csv_path, "w", newline="") as csv_file:
            writer = csv.DictWriter(
                csv_file,
                fieldnames=[
                    "timestamp_s",
                    "armed",
                    "throw_active",
                    "accepted",
                    "x_cm",
                    "y_cm",
                    "height_cm",
                    "speed_cm_s",
                    "cam0_conf",
                    "cam1_conf",
                    "prethrow_points",
                    "throw_points",
                    "pred_catch_x_cm",
                    "pred_catch_y_cm",
                    "pred_catch_time_s",
                    "pred_land_x_cm",
                    "pred_land_y_cm",
                    "pred_land_time_s",
                    "fit_points",
                    "pipeline_fps",
                ]
            )

            writer.writeheader()

            print("Press S to arm a throw.")
            print("Press R to reset current throw.")
            print("Press Q to quit.\n")

            while True:
                # Retrieve frames as close together as available.
                ok0 = cap0.grab()
                ok1 = cap1.grab()

                if ok0:
                    ok0, frame0 = cap0.retrieve()

                if ok1:
                    ok1, frame1 = cap1.retrieve()

                if not ok0 or not ok1:
                    print("Could not read one or both camera streams.")
                    break

                now = time.perf_counter()
                session_t = now - start_time

                loop_dt = now - last_loop_time
                last_loop_time = now

                if loop_dt > 0:
                    instant_fps = 1.0 / loop_dt

                    if pipeline_fps == 0:
                        pipeline_fps = instant_fps
                    else:
                        pipeline_fps = (
                            0.9 * pipeline_fps +
                            0.1 * instant_fps
                        )

                results = model.predict(
                    [frame0, frame1],
                    conf=CONFIDENCE_THRESHOLD,
                    imgsz=YOLO_IMGSZ,
                    device=YOLO_DEVICE,
                    verbose=False
                )

                det0 = detect_ball_from_result(results[0])
                det1 = detect_ball_from_result(results[1])

                draw_detection(frame0, det0, CAMERA0_LABEL)
                draw_detection(frame1, det1, CAMERA1_LABEL)

                accepted = False
                just_started_throw = False

                x_cm = None
                y_cm = None
                h_cm = None
                speed_cm_s = None

                pred_catch_x = None
                pred_catch_y = None
                pred_catch_time = None

                pred_land_x = None
                pred_land_y = None
                pred_land_time = None

                status_lines = []
                status_color = (0, 165, 255)

                trackable = (
                    detection_is_trackable(
                        det0,
                        frame0.shape[1],
                        frame0.shape[0]
                    )
                    and detection_is_trackable(
                        det1,
                        frame1.shape[1],
                        frame1.shape[0]
                    )
                )

                if trackable:
                    try:
                        point_cam0 = triangulate_to_camera0(det0, det1)

                        z0 = float(point_cam0[2])
                        z1 = float(
                            (R_10 @ point_cam0.reshape(3, 1) + T_10)[2, 0]
                        )

                        if 0.0 < z0 < MAX_DEPTH_M and z1 > 0.0:
                            x_cm, y_cm, h_cm = camera0_to_world_cm(
                                point_cam0
                            )

                            candidate = np.array(
                                [x_cm, y_cm, h_cm],
                                dtype=float
                            )

                            in_workspace = (
                                VALID_X_RANGE_CM[0] <= x_cm <= VALID_X_RANGE_CM[1]
                                and VALID_Y_RANGE_CM[0] <= y_cm <= VALID_Y_RANGE_CM[1]
                                and VALID_HEIGHT_RANGE_CM[0] <= h_cm <= VALID_HEIGHT_RANGE_CM[1]
                            )

                            speed_ok = True

                            if (
                                previous_point is not None
                                and previous_time is not None
                            ):
                                elapsed = now - previous_time

                                if 0.0 < elapsed < TRACK_GAP_RESET_SEC:
                                    speed_cm_s = float(
                                        np.linalg.norm(
                                            candidate - previous_point
                                        ) / elapsed
                                    )

                                    speed_ok = (
                                        speed_cm_s <= MAX_TRACK_SPEED_CM_S
                                    )

                                elif elapsed >= TRACK_GAP_RESET_SEC:
                                    # Old velocity reference is stale.
                                    previous_point = None
                                    previous_time = None

                            if in_workspace and speed_ok:
                                accepted = True

                            else:
                                if not in_workspace:
                                    print(
                                        f"\nRejected outside workspace: "
                                        f"X={x_cm:+.1f}, Y={y_cm:+.1f}, H={h_cm:+.1f}"
                                    )

                                elif speed_cm_s is not None:
                                    print(
                                        f"\nRejected speed: {speed_cm_s:.1f} cm/s "
                                        f"(limit {MAX_TRACK_SPEED_CM_S:.1f})"
                                    )

                            if accepted:
                                # ------------------------------------------------
                                # PRE-THROW BUFFER
                                # Store accepted points only while armed and before
                                # throw is active.
                                # ------------------------------------------------

                                if armed and not throw_active:
                                    # Keep only points where movement has begun.
                                    # The first point has speed_cm_s = None, so keep it as a reference.
                                    if speed_cm_s is None or speed_cm_s >= 10.0:
                                        pre_throw_points.append({
                                            "time_abs": now,
                                            "x": x_cm,
                                            "y": y_cm,
                                            "h": h_cm,
                                        })

                                # ------------------------------------------------
                                # THROW START
                                # Transfer pre-throw observations into active fit.
                                # ------------------------------------------------

                                if (
                                    armed
                                    and not throw_active
                                    and speed_cm_s is not None
                                    and speed_cm_s >= MIN_THROW_SPEED_CM_S
                                    and h_cm > FLOOR_NEAR_CM
                                ):
                                    throw_active = True
                                    armed = False
                                    just_started_throw = True

                                    throw_start_time = now
                                    throw_points.clear()
                                    latest_prediction = None
                                    last_fit_points = 0

                                    # Earlier buffered points receive negative t.
                                    for old in pre_throw_points:
                                        throw_points.append({
                                            "t": old["time_abs"] - throw_start_time,
                                            "x": old["x"],
                                            "y": old["y"],
                                            "h": old["h"],
                                        })

                                    # Add current trigger point once.
                                    throw_points.append({
                                        "t": 0.0,
                                        "x": x_cm,
                                        "y": y_cm,
                                        "h": h_cm,
                                    })

                                    print(
                                        f"\nTHROW DETECTED: "
                                        f"seeded fit with {len(throw_points)} "
                                        f"pre/current points."
                                    )

                                # ------------------------------------------------
                                # ACTIVE THROW TRACKING
                                # ------------------------------------------------

                                if throw_active:
                                    throw_t = now - throw_start_time

                                    # Do not duplicate the trigger point.
                                    if not just_started_throw:
                                        throw_points.append({
                                            "t": throw_t,
                                            "x": x_cm,
                                            "y": y_cm,
                                            "h": h_cm,
                                        })

                                    fitted = robust_projectile_fit(
                                        list(throw_points)
                                    )

                                    if fitted is not None:
                                        last_fit_points = fitted["used_points"]

                                        # Catch-height prediction.
                                        t_catch = solve_future_height_crossing(
                                            fitted["h0"],
                                            fitted["vz"],
                                            throw_t,
                                            CATCH_HEIGHT_CM
                                        )

                                        # Floor landing prediction.
                                        t_floor = solve_future_height_crossing(
                                            fitted["h0"],
                                            fitted["vz"],
                                            throw_t,
                                            0.0
                                        )

                                        if t_catch is not None:
                                            px, py, _ = predict_position_at_time(
                                                fitted,
                                                t_catch
                                            )

                                            pred_catch_x = px
                                            pred_catch_y = py
                                            pred_catch_time = (
                                                t_catch - throw_t
                                            )

                                        if t_floor is not None:
                                            px, py, _ = predict_position_at_time(
                                                fitted,
                                                t_floor
                                            )

                                            pred_land_x = px
                                            pred_land_y = py
                                            pred_land_time = (
                                                t_floor - throw_t
                                            )

                                        latest_prediction = {
                                            "catch_x": pred_catch_x,
                                            "catch_y": pred_catch_y,
                                            "catch_time": pred_catch_time,
                                            "land_x": pred_land_x,
                                            "land_y": pred_land_y,
                                            "land_time": pred_land_time,
                                            "fit_points": last_fit_points,
                                        }

                                    # End after reaching floor region.
                                    if (
                                        len(throw_points) >= MIN_FIT_POINTS
                                        and h_cm <= FLOOR_NEAR_CM
                                        and throw_t > 0.40
                                    ):
                                        throw_active = False
                                        armed = False

                                # Update previous accepted point after handling
                                # trigger logic.
                                previous_point = candidate
                                previous_time = now

                                status_color = (0, 255, 0)

                    except (
                        cv2.error,
                        ValueError,
                        np.linalg.LinAlgError
                    ):
                        accepted = False

                # ------------------------------------------------
                # Use current prediction if available.
                # If current frame lost ball, use last prediction.
                # ------------------------------------------------

                if latest_prediction is not None:
                    pred_catch_x = latest_prediction["catch_x"]
                    pred_catch_y = latest_prediction["catch_y"]
                    pred_catch_time = latest_prediction["catch_time"]

                    pred_land_x = latest_prediction["land_x"]
                    pred_land_y = latest_prediction["land_y"]
                    pred_land_time = latest_prediction["land_time"]

                    last_fit_points = latest_prediction["fit_points"]

                # ------------------------------------------------
                # STATUS TEXT
                # ------------------------------------------------

                if throw_active:
                    status_lines = ["THROW TRACKING"]

                    if (
                        x_cm is not None
                        and y_cm is not None
                        and h_cm is not None
                    ):
                        status_lines.append(
                            f"Ball: X={x_cm:+.1f}, "
                            f"Y={y_cm:+.1f}, "
                            f"H={h_cm:+.1f} cm"
                        )
                    else:
                        status_lines.append(
                            "Ball temporarily missing — holding prediction"
                        )

                    if (
                        pred_catch_x is not None
                        and pred_catch_y is not None
                        and pred_catch_time is not None
                    ):
                        status_lines.append(
                            f"CATCH @{CATCH_HEIGHT_CM:.0f}cm: "
                            f"X={pred_catch_x:+.1f}, "
                            f"Y={pred_catch_y:+.1f} cm "
                            f"in {pred_catch_time:.2f}s"
                        )

                    if (
                        pred_land_x is not None
                        and pred_land_y is not None
                        and pred_land_time is not None
                    ):
                        status_lines.append(
                            f"LAND: X={pred_land_x:+.1f}, "
                            f"Y={pred_land_y:+.1f} cm "
                            f"in {pred_land_time:.2f}s"
                        )

                    status_lines.append(
                        f"fit={last_fit_points} | FPS={pipeline_fps:.1f}"
                    )

                    status_color = (0, 255, 0)

                elif armed:
                    status_lines = [
                        "ARMED — waiting for throw motion",
                        f"Pre-buffer: {len(pre_throw_points)}/"
                        f"{PRE_THROW_BUFFER_SIZE} points",
                        f"Trigger speed: {MIN_THROW_SPEED_CM_S:.0f} cm/s",
                        f"FPS={pipeline_fps:.1f}",
                    ]

                else:
                    status_lines = [
                        "Press S to arm next throw",
                        f"FPS={pipeline_fps:.1f}",
                    ]

                # ------------------------------------------------
                # CSV LOG
                # ------------------------------------------------

                writer.writerow({
                    "timestamp_s": round(session_t, 6),
                    "armed": int(armed),
                    "throw_active": int(throw_active),
                    "accepted": int(accepted),

                    "x_cm": "" if x_cm is None else round(x_cm, 3),
                    "y_cm": "" if y_cm is None else round(y_cm, 3),
                    "height_cm": "" if h_cm is None else round(h_cm, 3),
                    "speed_cm_s": (
                        "" if speed_cm_s is None
                        else round(speed_cm_s, 3)
                    ),

                    "cam0_conf": (
                        "" if det0 is None
                        else round(det0[2], 4)
                    ),

                    "cam1_conf": (
                        "" if det1 is None
                        else round(det1[2], 4)
                    ),

                    "prethrow_points": len(pre_throw_points),
                    "throw_points": len(throw_points),

                    "pred_catch_x_cm": (
                        "" if pred_catch_x is None
                        else round(pred_catch_x, 3)
                    ),

                    "pred_catch_y_cm": (
                        "" if pred_catch_y is None
                        else round(pred_catch_y, 3)
                    ),

                    "pred_catch_time_s": (
                        "" if pred_catch_time is None
                        else round(pred_catch_time, 4)
                    ),

                    "pred_land_x_cm": (
                        "" if pred_land_x is None
                        else round(pred_land_x, 3)
                    ),

                    "pred_land_y_cm": (
                        "" if pred_land_y is None
                        else round(pred_land_y, 3)
                    ),

                    "pred_land_time_s": (
                        "" if pred_land_time is None
                        else round(pred_land_time, 4)
                    ),

                    "fit_points": last_fit_points,
                    "pipeline_fps": round(pipeline_fps, 3),
                })

                csv_file.flush()

                # ------------------------------------------------
                # CONSOLE / CAMERA DISPLAY
                # ------------------------------------------------

                if accepted:
                    print(
                        f"\rFPS={pipeline_fps:4.1f} | "
                        f"throw={'YES' if throw_active else 'no '} | "
                        f"X={x_cm:+.1f} "
                        f"Y={y_cm:+.1f} "
                        f"H={h_cm:+.1f} cm",
                        end="",
                        flush=True
                    )

                for frame in (frame0, frame1):
                    for i, line in enumerate(status_lines):
                        cv2.putText(
                            frame,
                            line,
                            (15, 70 + i * 28),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.52,
                            status_color,
                            2
                        )

                    cv2.putText(
                        frame,
                        "S arm | R reset | Q quit",
                        (15, frame.shape[0] - 18),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.50,
                        (255, 255, 255),
                        2
                    )

                d0 = cv2.resize(
                    frame0,
                    None,
                    fx=DISPLAY_SCALE,
                    fy=DISPLAY_SCALE,
                    interpolation=cv2.INTER_AREA
                )

                d1 = cv2.resize(
                    frame1,
                    None,
                    fx=DISPLAY_SCALE,
                    fy=DISPLAY_SCALE,
                    interpolation=cv2.INTER_AREA
                )

                cv2.imshow(
                    "BINgo - Live Projectile Predictor",
                    cv2.hconcat([d0, d1])
                )

                key = cv2.waitKey(1) & 0xFF

                if key == ord("q"):
                    break

                elif key == ord("s"):
                    armed = True
                    throw_active = False

                    pre_throw_points.clear()
                    throw_points.clear()

                    latest_prediction = None
                    last_fit_points = 0

                    previous_point = None
                    previous_time = None

                    print("\nArmed for next throw.")

                elif key == ord("r"):
                    armed = False
                    throw_active = False

                    pre_throw_points.clear()
                    throw_points.clear()

                    latest_prediction = None
                    last_fit_points = 0

                    previous_point = None
                    previous_time = None

                    print("\nThrow state reset.")

    finally:
        if cap0 is not None:
            cap0.release()

        if cap1 is not None:
            cap1.release()

        cv2.destroyAllWindows()

        print("\n\nProjectile predictor stopped.")
        print(f"CSV saved to: {csv_path}")


if __name__ == "__main__":
    main()