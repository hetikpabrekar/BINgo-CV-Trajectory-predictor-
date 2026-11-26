"""
BINgo - Live YOLO Stereo Ball Triangulation

Uses:
    - stereo_charuco_calibration.npz
    - bingo_world_frame_iphone.npz
    - Two fixed iPhones (same resolution as calibration: 1280x720)
    - YOLO object detection model

Output:
    Live ball XYZ position in the floor/world frame.
    Height is the BALL CENTER's height above the floor.

Controls:
    Q = quit
    C = clear smoothing history

IMPORTANT:
    - Do not move either phone or the floor board after calibration.
    - Camera 0 = iPhone 1, Camera 1 = iPhone 2.
"""

import os
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"

import cv2
import numpy as np
import time
import argparse

from collections import deque
from ultralytics import YOLO

# ============================================================
# SETTINGS
# ============================================================

CALIBRATION_FILE = "stereo_charuco_calibration.npz"
WORLD_FRAME_FILE = "bingo_world_frame_iphone.npz"
MODEL_PATH = "yolov8_model/weights/best.pt"

# YOLO
CONFIDENCE_THRESHOLD = 0.30
YOLO_IMGSZ = 640          # 320 can lose a small ball at 1280x720; lower if FPS suffers
YOLO_DEVICE = "mps"

# Smoothing (frames)
SMOOTHING_WINDOW = 5

# Camera request (must match calibration; verified against real frames)
REQ_WIDTH = 1280
REQ_HEIGHT = 720
REQ_FPS = 30

# Sanity limits
MAX_DEPTH_M = 10.0
MAX_REPROJ_PX = 6.0       # reject if reprojection error is larger than this
MIN_HEIGHT_M = -0.10      # below the floor by more than this = suspicious
MAX_HEIGHT_M = 3.0

# Overlay (sized for 1280x720)
FONT_SCALE = 0.9
FONT_THICK = 2
LINE_SPACING = 36
TEXT_X, TEXT_Y = 20, 90
DISPLAY_SIZE = (960, 540)

WIN0 = "Camera 0 - iPhone 1 YOLO"
WIN1 = "Camera 1 - iPhone 2 YOLO"


# ============================================================
# LOAD CALIBRATION + WORLD FRAME
# ============================================================

cal = np.load(CALIBRATION_FILE)

K0 = cal["K0"]
dist0 = cal["dist0"]
K1 = cal["K1"]
dist1 = cal["dist1"]
R = cal["R"]
T = cal["T"].reshape(3, 1)
CAL_SIZE = tuple(int(v) for v in cal["image_size"])

baseline_m = float(np.linalg.norm(T))

world = np.load(WORLD_FRAME_FILE)

# P_cam1 = R_cam1_from_world @ P_world + t_cam1_from_world
R_cam1_from_world = world["R_cam1_from_world"]
t_cam1_from_world = world["t_cam1_from_world"].reshape(3, 1)
R_world_from_cam1 = R_cam1_from_world.T

if "image_size" in world.files:
    world_size = tuple(int(v) for v in world["image_size"])
    if world_size != CAL_SIZE:
        raise SystemExit(
            f"World frame was made at {world_size}, but the stereo "
            f"calibration is {CAL_SIZE}. Redo the world frame."
        )

rvec_01, _ = cv2.Rodrigues(R)   # for projecting cam0 points into cam1

print("\n================================================")
print(" BINgo Live YOLO Stereo Triangulation")
print("================================================")
print(f"Calibration: {CALIBRATION_FILE}  ({CAL_SIZE[0]}x{CAL_SIZE[1]})")
print(f"World frame: {WORLD_FRAME_FILE}")
print(f"Baseline: {baseline_m:.4f} m")
print(f"YOLO: {MODEL_PATH} | device={YOLO_DEVICE} | imgsz={YOLO_IMGSZ}")
print("================================================\n")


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

    # Real frame, not cap.get(), which can echo the request.
    ok, frame = cap.read()
    if not ok:
        cap.release()
        raise RuntimeError(f"{name}: could not read a frame")

    live = (frame.shape[1], frame.shape[0])
    print(f"{name}: index={index}, actual frame={live[0]}x{live[1]}")

    if live != CAL_SIZE:
        cap.release()
        raise RuntimeError(
            f"{name} delivers {live[0]}x{live[1]} but the calibration is "
            f"{CAL_SIZE[0]}x{CAL_SIZE[1]}. Positions would be wrong."
        )

    return cap


# ============================================================
# YOLO
# ============================================================

def detect_ball_from_result(result):
    """Highest-confidence detection -> (cx, cy, conf, (x1,y1,x2,y2)) or None."""
    boxes = result.boxes

    if boxes is None or len(boxes) == 0:
        return None

    best = max(boxes, key=lambda b: float(b.conf[0]))
    confidence = float(best.conf[0])

    if confidence < CONFIDENCE_THRESHOLD:
        return None

    x1, y1, x2, y2 = best.xyxy[0].cpu().numpy().tolist()

    return ((x1 + x2) / 2.0, (y1 + y2) / 2.0, confidence,
            (int(x1), int(y1), int(x2), int(y2)))


def draw_detection(frame, detection, camera_name):
    if detection is None:
        cv2.putText(frame, f"{camera_name}: NO BALL", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
        return

    cx, cy, conf, (x1, y1, x2, y2) = detection

    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
    cv2.circle(frame, (int(cx), int(cy)), 5, (0, 0, 255), -1)
    cv2.putText(frame, f"{camera_name}: BALL conf={conf:.2f}", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)


# ============================================================
# GEOMETRY
# ============================================================

def triangulate_ball(det0, det1):
    """Returns (xyz in camera 0 frame [m], reprojection error [px])."""
    pts0 = np.array([[[det0[0], det0[1]]]], dtype=np.float32)
    pts1 = np.array([[[det1[0], det1[1]]]], dtype=np.float32)

    n0 = cv2.undistortPoints(pts0, K0, dist0).reshape(2, 1)
    n1 = cv2.undistortPoints(pts1, K1, dist1).reshape(2, 1)

    P0 = np.hstack((np.eye(3), np.zeros((3, 1))))
    P1 = np.hstack((R, T))

    h = cv2.triangulatePoints(P0, P1, n0, n1)
    w = float(h[3, 0])

    if abs(w) < 1e-10:
        raise ValueError("Invalid homogeneous coordinate.")

    xyz = (h[:3, 0] / w).astype(np.float64)

    if not np.all(np.isfinite(xyz)):
        raise ValueError("Non-finite triangulation result.")

    # Reprojection check: project the 3D point back into both images.
    obj = xyz.reshape(1, 1, 3)
    proj0, _ = cv2.projectPoints(obj, np.zeros(3), np.zeros(3), K0, dist0)
    proj1, _ = cv2.projectPoints(obj, rvec_01, T, K1, dist1)

    e0 = np.linalg.norm(proj0.reshape(2) - np.array([det0[0], det0[1]]))
    e1 = np.linalg.norm(proj1.reshape(2) - np.array([det1[0], det1[1]]))

    return xyz, float(max(e0, e1))


def camera0_to_floor_world(p_cam0):
    """
    Camera 0 -> Camera 1 -> floor/world.

    The board's Z axis points INTO the floor, so a point above the floor
    has negative world Z. Verified: iPhone 2's world Z matched its measured
    height with a negative sign.

    Returns (X_floor, Y_floor, height_above_floor).
    """
    p0 = np.asarray(p_cam0, dtype=np.float64).reshape(3, 1)

    p1 = R @ p0 + T
    pw = R_world_from_cam1 @ (p1 - t_cam1_from_world)

    return float(pw[0, 0]), float(pw[1, 0]), float(-pw[2, 0])


# ============================================================
# MAIN
# ============================================================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cam0", type=int, default=3,
                        help="Camera 0 / Hetik native Continuity iPhone")
    parser.add_argument("--cam1", type=int, default=1,
                        help="Camera 1 / OBS Virtual Camera iPhone")
    args = parser.parse_args()

    cap0 = None
    cap1 = None

    try:
        print("Loading YOLO model...")
        model = YOLO(MODEL_PATH)

        cap0 = open_camera(args.cam0, "Camera 0 / iPhone 1")
        cap1 = open_camera(args.cam1, "Camera 1 / iPhone 2")

        cv2.namedWindow(WIN0, cv2.WINDOW_NORMAL)
        cv2.namedWindow(WIN1, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(WIN0, *DISPLAY_SIZE)
        cv2.resizeWindow(WIN1, *DISPLAY_SIZE)
        cv2.moveWindow(WIN0, 0, 40)
        cv2.moveWindow(WIN1, DISPLAY_SIZE[0] + 10, 40)

        history = deque(maxlen=SMOOTHING_WINDOW)

        print("\n================================================")
        print("Hold a ball where BOTH cameras can see it.")
        print("Q = quit | C = clear smoothing history")
        print("================================================\n")

        last_time = time.time()
        loop_fps = 0.0

        while True:
            # grab both first so the frames are as close in time as possible
            ok0 = cap0.grab()
            ok1 = cap1.grab()
            if ok0:
                ok0, frame0 = cap0.retrieve()
            if ok1:
                ok1, frame1 = cap1.retrieve()

            if not ok0 or not ok1:
                print("\nCould not read one or both camera frames.")
                break

            results = model.predict(
                [frame0, frame1],
                conf=CONFIDENCE_THRESHOLD,
                imgsz=YOLO_IMGSZ,
                device=YOLO_DEVICE,
                verbose=False
            )

            det0 = detect_ball_from_result(results[0])
            det1 = detect_ball_from_result(results[1])

            draw_detection(frame0, det0, "iPhone 1")
            draw_detection(frame1, det1, "iPhone 2")

            lines = []
            color = (0, 165, 255)

            if det0 is not None and det1 is not None:
                try:
                    xyz, reproj = triangulate_ball(det0, det1)
                    z0 = xyz[2]
                    z1 = float((R @ xyz.reshape(3, 1) + T)[2, 0])

                    if z0 <= 0 or z1 <= 0:
                        history.clear()
                        lines = ["Rejected: point behind a camera."]
                        color = (0, 0, 255)

                    elif z0 > MAX_DEPTH_M:
                        history.clear()
                        lines = ["Rejected:", f"Invalid depth Z={z0:.2f} m"]
                        color = (0, 0, 255)

                    elif reproj > MAX_REPROJ_PX:
                        history.clear()
                        lines = ["Rejected: cameras disagree",
                                 f"(reproj error {reproj:.1f} px).",
                                 "Different objects, or a fast ball?"]
                        color = (0, 0, 255)

                    else:
                        history.append(xyz)
                        smoothed = np.mean(np.asarray(history), axis=0)

                        xf, yf, hf = camera0_to_floor_world(smoothed)

                        lines = [
                            "BALL - FLOOR FRAME",
                            f"X = {xf:+.3f} m ({xf * 100:+.1f} cm)",
                            f"Y = {yf:+.3f} m ({yf * 100:+.1f} cm)",
                            f"Height = {hf:+.3f} m ({hf * 100:+.1f} cm)",
                            f"reproj {reproj:.1f} px",
                        ]
                        color = (0, 255, 0)

                        if hf < MIN_HEIGHT_M or hf > MAX_HEIGHT_M:
                            lines.append("WARNING: height implausible")
                            color = (0, 165, 255)

                        print(f"\rFLOOR XYZ: X={xf:+.3f} m, Y={yf:+.3f} m, "
                              f"H={hf:+.3f} m   ", end="", flush=True)

                except (cv2.error, ValueError, np.linalg.LinAlgError) as err:
                    history.clear()
                    lines = ["Triangulation error:", str(err)[:60]]
                    color = (0, 0, 255)

            else:
                history.clear()
                lines = ["Waiting for ball in BOTH cameras..."]

            now = time.time()
            dt = now - last_time
            last_time = now
            if dt > 0:
                loop_fps = 0.9 * loop_fps + 0.1 * (1.0 / dt)

            for frame in (frame0, frame1):
                for i, line in enumerate(lines):
                    cv2.putText(frame, line,
                                (TEXT_X, TEXT_Y + i * LINE_SPACING),
                                cv2.FONT_HERSHEY_SIMPLEX, FONT_SCALE,
                                color, FONT_THICK)

                cv2.putText(frame, f"Pipeline FPS: {loop_fps:.1f}",
                            (15, frame.shape[0] - 42),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                            (255, 255, 255), 2)
                cv2.putText(frame, "Q = quit | C = clear smoothing",
                            (15, frame.shape[0] - 15),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                            (255, 255, 255), 2)

            cv2.imshow(WIN0, cv2.resize(frame0, DISPLAY_SIZE))
            cv2.imshow(WIN1, cv2.resize(frame1, DISPLAY_SIZE))

            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):
                break
            if key == ord("c"):
                history.clear()
                print("\nSmoothing history cleared.")

    finally:
        if cap0 is not None:
            cap0.release()
        if cap1 is not None:
            cap1.release()
        cv2.destroyAllWindows()
        print("\nLive YOLO stereo triangulation stopped.")


if __name__ == "__main__":
    main()