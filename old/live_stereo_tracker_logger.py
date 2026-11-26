"""
BINgo - Live Stereo XYZ Tracker + CSV Logger
=============================================

Camera convention — MUST match calibration:
    Camera 0 = native Continuity iPhone, OpenCV index 3
    Camera 1 = OBS Virtual Camera iPhone, OpenCV index 1

Pipeline:
    both cameras -> YOLO -> stereo triangulation -> floor XYZ -> CSV log

No Matplotlib plotting is used here.
Use this script to measure the actual YOLO + stereo tracking rate and
to collect data for the later Kalman filter / trajectory predictor.

Controls:
    Q = quit
    C = clear current console counters (does NOT delete CSV)
"""

import os
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"

import cv2
import csv
import time
import argparse
from pathlib import Path
import numpy as np
from ultralytics import YOLO


# ============================================================
# SETTINGS
# ============================================================

CALIBRATION_FILE = "stereo_charuco_calibration.npz"
WORLD_FRAME_FILE = "bingo_world_frame_iphone.npz"
MODEL_PATH = "yolov8_model/weights/best.pt"

DEFAULT_CAM0 = 3       # Native Continuity iPhone
DEFAULT_CAM1 = 1       # OBS Virtual Camera / second iPhone

CAMERA0_LABEL = "Cam 0 Native"
CAMERA1_LABEL = "Cam 1 OBS"

CONFIDENCE_THRESHOLD = 0.30
YOLO_IMGSZ = 320
YOLO_DEVICE = "mps"

REQ_WIDTH = 1280
REQ_HEIGHT = 720
REQ_FPS = 30

MAX_DEPTH_M = 10.0

# This is only a broad physical sanity range.
# Do not make it too tight yet.
VALID_X_RANGE_CM = (-200, 250)
VALID_Y_RANGE_CM = (-200, 250)
VALID_HEIGHT_RANGE_CM = (-20, 200)

DISPLAY_SCALE = 0.50

# Your current planned catch height.
CATCH_HEIGHT_CM = 50.0

LOG_DIR = "tracking_logs"


# ============================================================
# LOAD CALIBRATION
# ============================================================

cal = np.load(CALIBRATION_FILE)

K0 = cal["K0"]
dist0 = cal["dist0"]

K1 = cal["K1"]
dist1 = cal["dist1"]

# point_cam1 = R_10 @ point_cam0 + T_10
R_10 = cal["R"]
T_10 = cal["T"].reshape(3, 1)

CAL_SIZE = tuple(int(v) for v in cal["image_size"])
baseline_m = float(np.linalg.norm(T_10))


# ============================================================
# LOAD WORLD FRAME
# ============================================================

world = np.load(WORLD_FRAME_FILE)

# point_cam1 = R_cam1_from_world @ point_world + t_cam1_from_world
R_cam1_from_world = world["R_cam1_from_world"]
t_cam1_from_world = world["t_cam1_from_world"].reshape(3, 1)

# point_world = R_world_from_cam1 @ (point_cam1 - t_cam1_from_world)
R_world_from_cam1 = R_cam1_from_world.T


# ============================================================
# CAMERA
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

    print(
        f"{name}: index={index}, "
        f"actual={actual_size[0]}x{actual_size[1]}"
    )

    if actual_size != CAL_SIZE:
        cap.release()
        raise RuntimeError(
            f"{name} delivers {actual_size[0]}x{actual_size[1]}, "
            f"but calibration uses {CAL_SIZE[0]}x{CAL_SIZE[1]}."
        )

    return cap


# ============================================================
# YOLO
# ============================================================

def detect_ball_from_result(result):
    """Return highest-confidence YOLO detection or None."""

    boxes = result.boxes

    if boxes is None or len(boxes) == 0:
        return None

    best = max(boxes, key=lambda box: float(box.conf[0]))
    confidence = float(best.conf[0])

    if confidence < CONFIDENCE_THRESHOLD:
        return None

    x1, y1, x2, y2 = best.xyxy[0].cpu().numpy().tolist()

    cx = float((x1 + x2) / 2.0)
    cy = float((y1 + y2) / 2.0)

    return (
        cx,
        cy,
        confidence,
        (int(x1), int(y1), int(x2), int(y2))
    )


def draw_detection(frame, detection, label):
    if detection is None:
        cv2.putText(
            frame,
            f"{label}: NO BALL",
            (15, 32),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 0, 255),
            2
        )
        return

    cx, cy, confidence, (x1, y1, x2, y2) = detection

    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
    cv2.circle(frame, (int(cx), int(cy)), 5, (0, 0, 255), -1)

    cv2.putText(
        frame,
        f"{label}: conf={confidence:.2f}",
        (15, 32),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (0, 255, 0),
        2
    )


# ============================================================
# STEREO / WORLD GEOMETRY
# ============================================================

def triangulate_to_camera0(det0, det1):
    """Triangulate YOLO centers into Camera-0 coordinates, meters."""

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
        raise ValueError("Non-finite triangulated coordinate")

    return xyz.astype(np.float64)


def camera0_to_world_cm(point_cam0):
    """
    Camera 0 -> Camera 1 -> floor/world frame.

    Returns:
        X cm, Y cm, height-above-floor cm
    """

    p0 = np.asarray(point_cam0, dtype=np.float64).reshape(3, 1)

    p1 = R_10 @ p0 + T_10

    world_point = R_world_from_cam1 @ (
        p1 - t_cam1_from_world
    )

    x_cm = float(world_point[0, 0] * 100.0)
    y_cm = float(world_point[1, 0] * 100.0)

    # Board Z points into floor; flip for positive physical height.
    h_cm = float(-world_point[2, 0] * 100.0)

    return x_cm, y_cm, h_cm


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
        default="session",
        help="Short CSV filename label, e.g. still, slow_move, lob_01"
    )

    args = parser.parse_args()

    Path(LOG_DIR).mkdir(parents=True, exist_ok=True)

    timestamp_name = time.strftime("%Y%m%d_%H%M%S")
    csv_path = Path(LOG_DIR) / f"{timestamp_name}_{args.label}.csv"

    cap0 = None
    cap1 = None

    print("\n================================================")
    print(" BINgo Stereo XYZ Tracker + Logger")
    print("================================================")
    print(f"Calibration size: {CAL_SIZE[0]}x{CAL_SIZE[1]}")
    print(f"Stereo baseline:  {baseline_m:.3f} m")
    print(f"Catch height:     {CATCH_HEIGHT_CM:.1f} cm")
    print(f"CSV output:       {csv_path}")
    print("================================================\n")

    try:
        print("Loading YOLO model...")
        model = YOLO(MODEL_PATH)

        cap0 = open_camera(args.cam0, CAMERA0_LABEL)
        cap1 = open_camera(args.cam1, CAMERA1_LABEL)

        cv2.namedWindow(
            "BINgo - Stereo Tracker Camera Grid",
            cv2.WINDOW_NORMAL
        )

        start_time = time.perf_counter()
        last_loop_time = start_time

        loop_fps = 0.0
        valid_count = 0
        total_count = 0

        with open(csv_path, "w", newline="") as csv_file:
            writer = csv.DictWriter(
                csv_file,
                fieldnames=[
                    "timestamp_s",
                    "valid",
                    "x_cm",
                    "y_cm",
                    "height_cm",
                    "cam0_confidence",
                    "cam1_confidence",
                    "cam0_u",
                    "cam0_v",
                    "cam1_u",
                    "cam1_v",
                    "pipeline_fps",
                ]
            )

            writer.writeheader()

            print("Tracking started.")
            print("Q = quit | C = reset counters\n")

            while True:
                total_count += 1

                # Grab both streams before retrieving frames.
                # Not true hardware sync, but better than sequential read().
                ok0 = cap0.grab()
                ok1 = cap1.grab()

                if ok0:
                    ok0, frame0 = cap0.retrieve()

                if ok1:
                    ok1, frame1 = cap1.retrieve()

                if not ok0 or not ok1:
                    print("\nCould not read one or both cameras.")
                    break

                now = time.perf_counter()
                elapsed_s = now - start_time

                dt = now - last_loop_time
                last_loop_time = now

                if dt > 0:
                    instantaneous_fps = 1.0 / dt
                    loop_fps = (
                        instantaneous_fps
                        if loop_fps == 0
                        else 0.90 * loop_fps + 0.10 * instantaneous_fps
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

                valid = False
                x_cm = y_cm = h_cm = None

                if det0 is not None and det1 is not None:
                    try:
                        point_cam0 = triangulate_to_camera0(det0, det1)

                        z0 = float(point_cam0[2])
                        point_cam1 = R_10 @ point_cam0.reshape(3, 1) + T_10
                        z1 = float(point_cam1[2, 0])

                        if 0.0 < z0 < MAX_DEPTH_M and z1 > 0.0:
                            x_cm, y_cm, h_cm = camera0_to_world_cm(point_cam0)

                            inside_workspace = (
                                VALID_X_RANGE_CM[0] <= x_cm <= VALID_X_RANGE_CM[1]
                                and VALID_Y_RANGE_CM[0] <= y_cm <= VALID_Y_RANGE_CM[1]
                                and VALID_HEIGHT_RANGE_CM[0] <= h_cm <= VALID_HEIGHT_RANGE_CM[1]
                            )

                            if inside_workspace:
                                valid = True
                                valid_count += 1

                    except (cv2.error, ValueError, np.linalg.LinAlgError):
                        valid = False

                detection_rate = (
                    100.0 * valid_count / total_count
                    if total_count > 0
                    else 0.0
                )

                row = {
                    "timestamp_s": round(elapsed_s, 6),
                    "valid": int(valid),
                    "x_cm": "" if x_cm is None else round(x_cm, 3),
                    "y_cm": "" if y_cm is None else round(y_cm, 3),
                    "height_cm": "" if h_cm is None else round(h_cm, 3),
                    "cam0_confidence": "" if det0 is None else round(det0[2], 4),
                    "cam1_confidence": "" if det1 is None else round(det1[2], 4),
                    "cam0_u": "" if det0 is None else round(det0[0], 3),
                    "cam0_v": "" if det0 is None else round(det0[1], 3),
                    "cam1_u": "" if det1 is None else round(det1[0], 3),
                    "cam1_v": "" if det1 is None else round(det1[1], 3),
                    "pipeline_fps": round(loop_fps, 3),
                }

                writer.writerow(row)

                # Save to disk continuously so data remains available
                # if the program is stopped manually.
                csv_file.flush()

                if valid:
                    status = (
                        f"XYZ: X={x_cm:+.1f} cm | "
                        f"Y={y_cm:+.1f} cm | "
                        f"H={h_cm:+.1f} cm"
                    )
                    status_color = (0, 255, 0)

                    print(
                        f"\rFPS={loop_fps:4.1f} | "
                        f"valid={detection_rate:5.1f}% | "
                        f"{status}",
                        end="",
                        flush=True
                    )
                else:
                    status = "Waiting for valid ball in BOTH cameras"
                    status_color = (0, 165, 255)

                for frame in (frame0, frame1):
                    cv2.putText(
                        frame,
                        status,
                        (15, 70),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.55,
                        status_color,
                        2
                    )

                    cv2.putText(
                        frame,
                        f"Pipeline FPS: {loop_fps:.1f} | "
                        f"valid: {detection_rate:.1f}%",
                        (15, 100),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.55,
                        (255, 255, 255),
                        2
                    )

                    cv2.putText(
                        frame,
                        "Q = quit | C = reset counters",
                        (15, frame.shape[0] - 18),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.48,
                        (255, 255, 255),
                        2
                    )

                display0 = cv2.resize(
                    frame0,
                    None,
                    fx=DISPLAY_SCALE,
                    fy=DISPLAY_SCALE,
                    interpolation=cv2.INTER_AREA
                )

                display1 = cv2.resize(
                    frame1,
                    None,
                    fx=DISPLAY_SCALE,
                    fy=DISPLAY_SCALE,
                    interpolation=cv2.INTER_AREA
                )

                camera_grid = cv2.hconcat([display0, display1])

                cv2.imshow(
                    "BINgo - Stereo Tracker Camera Grid",
                    camera_grid
                )

                key = cv2.waitKey(1) & 0xFF

                if key == ord("q"):
                    break

                if key == ord("c"):
                    valid_count = 0
                    total_count = 0
                    start_time = time.perf_counter()
                    print("\nCounters reset.")

    finally:
        if cap0 is not None:
            cap0.release()

        if cap1 is not None:
            cap1.release()

        cv2.destroyAllWindows()

        print("\n\nTracker stopped.")
        print(f"CSV saved to: {csv_path}")


if __name__ == "__main__":
    main()