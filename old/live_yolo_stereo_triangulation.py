"""
BINgo - Live YOLO Stereo Ball Triangulation

Uses:
    - stereo_charuco_calibration.npz
    - two fixed calibrated webcams
    - YOLO object detection model

Output:
    Live ball XYZ position in the Camera 0 / Creative coordinate frame.

Controls:
    Q = quit
    C = clear displayed trail

IMPORTANT:
    - Do not move either camera after calibration.
    - Keep cameras at 1280x720, the same resolution used during calibration.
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
MODEL_PATH = "yolov8_model/weights/best.pt"

CONFIDENCE_THRESHOLD = 0.30

YOLO_IMGSZ = 320       # Start here; later try 320 if needed
YOLO_DEVICE = "mps"    # Apple Silicon GPU acceleration

# Display-only smoothing. Set to 1 for raw triangulated values.
SMOOTHING_WINDOW = 5

# Number of recent positions to draw as a trail.
TRAIL_LENGTH = 50


# ============================================================
# LOAD CALIBRATION
# ============================================================

cal = np.load(CALIBRATION_FILE)

K0 = cal["K0"]
dist0 = cal["dist0"]
K1 = cal["K1"]
dist1 = cal["dist1"]
R = cal["R"]
T = cal["T"]

baseline_m = float(np.linalg.norm(T))

print("\n================================================")
print(" BINgo Live YOLO Stereo Triangulation")
print("================================================")
print(f"Calibration file: {CALIBRATION_FILE}")
print(f"Calibrated baseline: {baseline_m:.4f} m")
print(f"YOLO model: {MODEL_PATH}")
print("================================================\n")


# ============================================================
# CAMERA FUNCTIONS
# ============================================================

def open_camera(index, name):
    """Open a macOS camera with the calibrated resolution."""

    cap = cv2.VideoCapture(index, cv2.CAP_AVFOUNDATION)

    if not cap.isOpened():
        raise RuntimeError(f"Could not open {name} at index {index}")

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    cap.set(cv2.CAP_PROP_FPS, 30)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    time.sleep(1.0)

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)

    print(f"{name}: {width}x{height}, reported FPS={fps:.1f}")

    if (width, height) != (1280, 720):
        print(
            f"WARNING: {name} is not running at 1280x720. "
            "Triangulation may be inaccurate because calibration used 1280x720."
        )

    return cap


# ============================================================
# YOLO DETECTION
# ============================================================

def detect_ball_from_result(result):
    """
    Take one already-computed YOLO result and return the
    highest-confidence bounding-box center.
    """

    boxes = result.boxes

    if boxes is None or len(boxes) == 0:
        return None

    best = max(boxes, key=lambda box: float(box.conf[0]))

    confidence = float(best.conf[0])
    x1, y1, x2, y2 = best.xyxy[0].cpu().numpy().tolist()

    center_x = float((x1 + x2) / 2.0)
    center_y = float((y1 + y2) / 2.0)

    bounding_box = (
        int(x1), int(y1),
        int(x2), int(y2)
    )

    return center_x, center_y, confidence, bounding_box


def draw_detection(frame, detection, camera_name):
    """Draw YOLO box, center point, and confidence."""

    if detection is None:
        cv2.putText(
            frame,
            f"{camera_name}: NO BALL",
            (15, 32),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            (0, 0, 255),
            2
        )
        return

    center_x, center_y, confidence, (x1, y1, x2, y2) = detection

    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

    cv2.circle(
        frame,
        (int(center_x), int(center_y)),
        6,
        (0, 0, 255),
        -1
    )

    cv2.putText(
        frame,
        f"{camera_name}: BALL  conf={confidence:.2f}",
        (15, 32),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.70,
        (0, 255, 0),
        2
    )


# ============================================================
# STEREO TRIANGULATION
# ============================================================

def triangulate_ball(detection0, detection1):
    """
    Triangulate YOLO box centers into a 3D point.

    Output coordinates are expressed in Camera 0 / Creative frame.

    Returns:
        X, Y, Z in meters
    """

    u0, v0 = detection0[0], detection0[1]
    u1, v1 = detection1[0], detection1[1]

    points0 = np.array([[[u0, v0]]], dtype=np.float32)
    points1 = np.array([[[u1, v1]]], dtype=np.float32)

    # Convert distorted pixel positions into normalized camera rays.
    normalized0 = cv2.undistortPoints(
        points0,
        K0,
        dist0
    ).reshape(2, 1)

    normalized1 = cv2.undistortPoints(
        points1,
        K1,
        dist1
    ).reshape(2, 1)

    # Projection matrices for normalized coordinates.
    P0 = np.hstack((
        np.eye(3),
        np.zeros((3, 1))
    ))

    P1 = np.hstack((R, T))

    homogeneous = cv2.triangulatePoints(
        P0,
        P1,
        normalized0,
        normalized1
    )

    xyz = homogeneous[:3] / homogeneous[3]

    return (
        float(xyz[0, 0]),
        float(xyz[1, 0]),
        float(xyz[2, 0])
    )


# ============================================================
# MAIN
# ============================================================

def main():
    parser = argparse.ArgumentParser()

    # Set these to the exact indices used in your successful calibration.
    parser.add_argument(
        "--cam0",
        type=int,
        default=0,
        help="Camera 0 / Creative OpenCV index"
    )

    parser.add_argument(
        "--cam1",
        type=int,
        default=1,
        help="Camera 1 / Iphone OpenCV index"
    )

    args = parser.parse_args()

    print("Loading YOLO model...")
    model = YOLO(MODEL_PATH)

    cap0 = open_camera(args.cam0, "Camera 0 / Creative")
    cap1 = open_camera(args.cam1, "Camera 1 / Iphone")

    raw_history = deque(maxlen=SMOOTHING_WINDOW)
    trail = deque(maxlen=TRAIL_LENGTH)

    print("\n================================================")
    print("Running live triangulation.")
    print("Hold the green ball where BOTH cameras can see it.")
    print("Q = quit | C = clear position trail")
    print("================================================\n")

    last_loop_time = time.time()
    loop_fps = 0.0

    try:
        while True:
            ret0, frame0 = cap0.read()
            ret1, frame1 = cap1.read()

            if not ret0 or not ret1:
                print("Could not read one or both camera frames.")
                break

            results = model.predict(
            [frame0, frame1],
            conf=CONFIDENCE_THRESHOLD,
            imgsz=YOLO_IMGSZ,
            device=YOLO_DEVICE,
            verbose=False
            )

            detection0 = detect_ball_from_result(results[0])
            detection1 = detect_ball_from_result(results[1])

            draw_detection(frame0, detection0, "Creative")
            draw_detection(frame1, detection1, "Iphone")

            message_lines = []

            if detection0 is not None and detection1 is not None:
                try:
                    x, y, z = triangulate_ball(detection0, detection1)

                    # Reject impossible/unstable depth values.
                    if z <= 0 or z > 10:
                        message_lines = [
                            "Triangulation rejected:",
                            f"invalid depth Z={z:.2f} m"
                        ]
                        display_color = (0, 0, 255)

                    else:
                        raw_history.append([x, y, z])
                        smoothed_xyz = np.mean(
                            np.array(raw_history),
                            axis=0
                        )

                        x_s, y_s, z_s = smoothed_xyz
                        trail.append((x_s, y_s, z_s))

                        message_lines = [
                            "STEREO BALL POSITION",
                            f"X = {x_s:+.3f} m  ({x_s * 100:+.1f} cm)",
                            f"Y = {y_s:+.3f} m  ({y_s * 100:+.1f} cm)",
                            f"Z = {z_s:+.3f} m  ({z_s * 100:+.1f} cm)",
                            f"Distance from Cam0 = "
                            f"{np.linalg.norm(smoothed_xyz):.3f} m"
                        ]

                        display_color = (0, 255, 0)

                        print(
                            f"\rXYZ (Camera 0 frame): "
                            f"X={x_s:+.3f} m, "
                            f"Y={y_s:+.3f} m, "
                            f"Z={z_s:+.3f} m",
                            end="",
                            flush=True
                        )

                except cv2.error as error:
                    message_lines = [
                        "Triangulation error:",
                        str(error)[:70]
                    ]
                    display_color = (0, 0, 255)

            else:
                message_lines = [
                    "Waiting for ball in BOTH cameras..."
                ]
                display_color = (0, 165, 255)

            # Loop FPS display
            now = time.time()
            dt = now - last_loop_time
            last_loop_time = now

            if dt > 0:
                loop_fps = 1.0 / dt

            for frame in (frame0, frame1):
                for i, line in enumerate(message_lines):
                    cv2.putText(
                        frame,
                        line,
                        (15, 65 + i * 28),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.55,
                        display_color,
                        2
                    )

                cv2.putText(
                    frame,
                    f"Pipeline FPS: {loop_fps:.1f}",
                    (15, frame.shape[0] - 42),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (255, 255, 255),
                    2
                )

                cv2.putText(
                    frame,
                    "Q = quit | C = clear trail",
                    (15, frame.shape[0] - 15),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.50,
                    (255, 255, 255),
                    2
                )

            cv2.imshow("Camera 0 - Creative YOLO", frame0)
            cv2.imshow("Camera 1 - Iphone YOLO", frame1)

            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):
                break

            if key == ord("c"):
                raw_history.clear()
                trail.clear()
                print("\nDisplay smoothing/trail cleared.")

    finally:
        cap0.release()
        cap1.release()
        cv2.destroyAllWindows()
        print("\nLive YOLO stereo triangulation stopped.")


if __name__ == "__main__":
    main()