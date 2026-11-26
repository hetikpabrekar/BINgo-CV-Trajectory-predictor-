"""
BINgo Stage 2 — Motion Speed Test
----------------------------------
Measures YOLOv8 detection performance at different object-motion speeds.

Tests:
0 = Unlabeled
1 = Stationary
2 = Slow motion
3 = Medium motion
4 = Fast motion
5 = Actual toss

Press 'q' to quit.

Results are saved to:
    cv_motion_test_log.csv
"""

import cv2
import time
import csv
import argparse
from collections import deque

MODEL_PATH = "yolov8_model/weights/best.pt"
LOG_PATH = "cv_motion_test_log.csv"

parser = argparse.ArgumentParser()
parser.add_argument("--cam", type=int, default=0, help="camera index")
parser.add_argument(
    "--model",
    type=str,
    default=MODEL_PATH,
    help="path to YOLO .pt weights"
)
parser.add_argument(
    "--conf",
    type=float,
    default=0.25,
    help="confidence threshold"
)
args = parser.parse_args()

try:
    from ultralytics import YOLO
except ImportError:
    raise SystemExit("Run: pip install ultralytics")

print(f"Loading model from {args.model} ...")
model = YOLO(args.model)

cap = cv2.VideoCapture(args.cam)

if not cap.isOpened():
    raise SystemExit(f"Could not open camera index {args.cam}")

# ---------------------------------------------------------
# Test phases
# ---------------------------------------------------------

PHASE_LABELS = {
    ord('0'): "unlabeled",
    ord('1'): "stationary",
    ord('2'): "slow_motion",
    ord('3'): "medium_motion",
    ord('4'): "fast_motion",
    ord('5'): "actual_toss",
}

current_phase = "unlabeled"

# ---------------------------------------------------------
# FPS tracking
# ---------------------------------------------------------

fps_window = deque(maxlen=30)

# ---------------------------------------------------------
# CSV logging
# ---------------------------------------------------------

log_file = open(LOG_PATH, "w", newline="")
writer = csv.writer(log_file)

writer.writerow([
    "frame",
    "timestamp",
    "phase",
    "detected",
    "confidence",
    "x",
    "y",
    "w",
    "h",
    "center_x",
    "center_y",
    "fps"
])

frame_idx = 0

print("\n==============================================")
print(" BINgo Stage 2 — Motion Speed Test")
print("==============================================")
print("Controls:")
print("  1 = Stationary")
print("  2 = Slow motion")
print("  3 = Medium motion")
print("  4 = Fast motion")
print("  5 = Actual toss")
print("  0 = Unlabeled")
print("  q = Quit")
print("==============================================\n")

while True:

    t0 = time.time()

    ret, frame = cap.read()

    if not ret:
        print("Could not read frame.")
        break

    # -----------------------------------------------------
    # YOLO detection
    # -----------------------------------------------------

    results = model.predict(
        frame,
        conf=args.conf,
        verbose=False
    )

    r = results[0]

    detected = 0
    conf_val = 0.0

    bx = by = bw = bh = 0
    center_x = center_y = 0

    if len(r.boxes) > 0:

        # Highest-confidence detection
        best = max(
            r.boxes,
            key=lambda b: float(b.conf[0])
        )

        conf_val = float(best.conf[0])

        x1, y1, x2, y2 = best.xyxy[0].tolist()

        bx = int(x1)
        by = int(y1)
        bw = int(x2 - x1)
        bh = int(y2 - y1)

        center_x = int((x1 + x2) / 2)
        center_y = int((y1 + y2) / 2)

        detected = 1

        # Draw bounding box
        cv2.rectangle(
            frame,
            (bx, by),
            (bx + bw, by + bh),
            (0, 255, 0),
            2
        )

        # Draw center
        cv2.circle(
            frame,
            (center_x, center_y),
            5,
            (0, 0, 255),
            -1
        )

        cv2.putText(
            frame,
            f"Conf: {conf_val:.2f}",
            (bx, by - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 0),
            2
        )

    # -----------------------------------------------------
    # FPS
    # -----------------------------------------------------

    t1 = time.time()

    dt = t1 - t0

    fps = 1.0 / dt if dt > 0 else 0

    fps_window.append(fps)

    avg_fps = sum(fps_window) / len(fps_window)

    # -----------------------------------------------------
    # Save frame data
    # -----------------------------------------------------

    writer.writerow([
        frame_idx,
        t1,
        current_phase,
        detected,
        conf_val,
        bx,
        by,
        bw,
        bh,
        center_x,
        center_y,
        round(avg_fps, 1)
    ])

    frame_idx += 1

    # -----------------------------------------------------
    # Display information
    # -----------------------------------------------------

    cv2.putText(
        frame,
        f"FPS: {avg_fps:.1f}",
        (10, 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2
    )

    cv2.putText(
        frame,
        f"Phase: {current_phase}",
        (10, 50),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0, 255, 255),
        2
    )

    cv2.putText(
        frame,
        "1:stationary 2:slow 3:medium 4:fast 5:toss 0:none q:quit",
        (10, frame.shape[0] - 12),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (200, 200, 200),
        1
    )

    cv2.imshow("BINgo Stage 2 - Motion Test", frame)

    # -----------------------------------------------------
    # Keyboard input
    # -----------------------------------------------------

    key = cv2.waitKey(1) & 0xFF

    if key == ord('q'):
        break

    elif key in PHASE_LABELS:

        current_phase = PHASE_LABELS[key]

        print(
            f"-> switched to phase: {current_phase}"
        )

cap.release()
cv2.destroyAllWindows()

log_file.close()

print("\n==============================================")
print("Test complete.")
print(f"Log saved to: {LOG_PATH}")
print("==============================================")