"""
BINgo CV Test Suite
--------------------
Runs your YOLOv8 model live on a webcam feed, overlays FPS/detection info,
and logs every frame to a CSV so you can analyze results afterward with
analyze_cv_test.py.

SETUP
-----
    pip install ultralytics opencv-python numpy

Edit MODEL_PATH below to point at your downloaded model weights (the .pt
file from Roboflow/flatypus's model, or your own).

HOW TO USE TONIGHT
-------------------
Run:  python cv_test_suite.py --cam 0

While it's running, press number keys to TAG which test you're currently
doing (this gets saved in the log so analyze_cv_test.py can break results
down by test phase). Switch phases as you go through each test:

1 = Held still, GREEN object          (jitter test)
2 = Tossed across frame, GREEN        (motion blur test)
3 = Far distance (~2-3m), GREEN       (range test)
4 = No object in frame                (false positive test)
0 = Unlabeled / just looking around

Press 'q' to quit when you're done with all tests. Then run:
    python analyze_cv_test.py
to get a summary.
"""

import cv2
import time
import csv
import argparse
from collections import deque

MODEL_PATH = "yolov8_model/weights/best.pt" 
LOG_PATH = "cv_test_log.csv"

parser = argparse.ArgumentParser()
parser.add_argument("--cam", type=int, default=0, help="camera index")
parser.add_argument("--model", type=str, default=MODEL_PATH, help="path to YOLO .pt weights")
parser.add_argument("--conf", type=float, default=0.25, help="confidence threshold")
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

PHASE_LABELS = {
    ord('0'): "unlabeled",
    ord('1'): "still_green_jitter",
    ord('2'): "tossed_motion_blur",
    ord('3'): "far_distance",
    ord('4'): "false_positive_empty",
}
current_phase = "unlabeled"

fps_window = deque(maxlen=30)
frame_idx = 0

log_file = open(LOG_PATH, "w", newline="")
writer = csv.writer(log_file)
writer.writerow(["frame", "timestamp", "phase", "detected", "confidence", "x", "y", "w", "h", "fps"])

print("Running. Press 1-5 to tag test phase, 'q' to quit.")

while True:
    t0 = time.time()
    ret, frame = cap.read()
    if not ret:
        break

    results = model.predict(frame, conf=args.conf, verbose=False)
    r = results[0]

    detected = 0
    conf_val = 0.0
    bx = by = bw = bh = 0

    if len(r.boxes) > 0:
        # take the highest-confidence detection this frame
        best = max(r.boxes, key=lambda b: float(b.conf[0]))
        conf_val = float(best.conf[0])
        x1, y1, x2, y2 = best.xyxy[0].tolist()
        bx, by, bw, bh = int(x1), int(y1), int(x2 - x1), int(y2 - y1)
        detected = 1
        cv2.rectangle(frame, (bx, by), (bx + bw, by + bh), (0, 255, 0), 2)
        cv2.putText(frame, f"{conf_val:.2f}", (bx, by - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

    t1 = time.time()
    dt = t1 - t0
    fps = 1.0 / dt if dt > 0 else 0
    fps_window.append(fps)
    avg_fps = sum(fps_window) / len(fps_window)

    writer.writerow([frame_idx, t1, current_phase, detected, conf_val, bx, by, bw, bh, round(avg_fps, 1)])
    frame_idx += 1

    cv2.putText(frame, f"FPS: {avg_fps:.1f}", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    cv2.putText(frame, f"Phase: {current_phase}", (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    cv2.putText(frame, "1:still-green 2:toss 3:far 4:empty 0:unlabeled q:quit",
                (10, frame.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)

    cv2.imshow("BINgo CV Test", frame)
    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    elif key in PHASE_LABELS:
        current_phase = PHASE_LABELS[key]
        print(f"-> switched to phase: {current_phase}")

cap.release()
cv2.destroyAllWindows()
log_file.close()
print(f"Log saved to {LOG_PATH}. Run analyze_cv_test.py next.")
