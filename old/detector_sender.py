"""
BINgo - Two Laptop Detection Sender

Runs YOLO on this laptop's camera and sends:
- camera ID
- detection status
- bounding-box center pixel
- confidence
- local timestamp

to the coordinator laptop using UDP.

Example:
Laptop A:
python detector_sender.py --camera-id 0 --server-ip 127.0.0.1 --cam 0

Laptop B:
python detector_sender.py --camera-id 1 --server-ip 192.168.1.50 --cam 0
"""

import cv2
import time
import json
import socket
import argparse
from collections import deque
from ultralytics import YOLO

# Change this only if your YOLO model is somewhere else
MODEL_PATH = "yolov8_model/weights/best.pt"
PORT = 5005


parser = argparse.ArgumentParser()
parser.add_argument("--camera-id", type=int, required=True,
                    help="0 for Laptop A, 1 for Laptop B")
parser.add_argument("--server-ip", type=str, required=True,
                    help="IP address of Laptop A / coordinator")
parser.add_argument("--cam", type=int, default=0,
                    help="OpenCV camera index, usually 0")
parser.add_argument("--conf", type=float, default=0.25,
                    help="YOLO confidence threshold")
args = parser.parse_args()


# -------------------- Load YOLO --------------------
print(f"Loading YOLO model: {MODEL_PATH}")
model = YOLO(MODEL_PATH)

# -------------------- Open camera --------------------
cap = cv2.VideoCapture(args.cam)

# These may or may not work depending on the laptop camera driver,
# but they are safe to try.
cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

if not cap.isOpened():
    raise SystemExit(f"ERROR: Could not open camera {args.cam}")

# -------------------- UDP socket --------------------
sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
server_address = (args.server_ip, PORT)

fps_window = deque(maxlen=30)
frame_number = 0

print("\nRunning.")
print(f"Camera ID: {args.camera_id}")
print(f"Sending UDP detections to: {args.server_ip}:{PORT}")
print("Press Q to quit.\n")


while True:
    t0 = time.time()

    ret, frame = cap.read()
    if not ret:
        print("ERROR: Could not read camera frame.")
        break

    # -------------------- YOLO detection --------------------
    results = model.predict(
        frame,
        conf=args.conf,
        verbose=False
    )

    boxes = results[0].boxes

    detected = False
    confidence = 0.0
    center_x = None
    center_y = None
    x1 = y1 = x2 = y2 = None

    if boxes is not None and len(boxes) > 0:
        # Select highest-confidence box, same basic logic as your test script
        best = max(boxes, key=lambda b: float(b.conf[0]))

        confidence = float(best.conf[0])
        x1, y1, x2, y2 = best.xyxy[0].tolist()

        center_x = int((x1 + x2) / 2)
        center_y = int((y1 + y2) / 2)
        detected = True

        # Draw detection
        cv2.rectangle(
            frame,
            (int(x1), int(y1)),
            (int(x2), int(y2)),
            (0, 255, 0),
            2
        )
        cv2.circle(
            frame,
            (center_x, center_y),
            5,
            (0, 0, 255),
            -1
        )

        cv2.putText(
            frame,
            f"Ball: {confidence:.2f}",
            (int(x1), max(25, int(y1) - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2
        )

    # -------------------- Send compact detection message --------------------
    message = {
        "camera_id": args.camera_id,
        "frame": frame_number,
        "timestamp": time.time(),
        "detected": detected,
        "confidence": round(confidence, 3),
        "u": center_x,       # image x coordinate
        "v": center_y        # image y coordinate
    }

    try:
        sock.sendto(
            json.dumps(message).encode("utf-8"),
            server_address
        )
    except OSError as e:
        print(f"UDP send error: {e}")

    # -------------------- FPS --------------------
    t1 = time.time()
    fps = 1.0 / (t1 - t0) if t1 > t0 else 0.0
    fps_window.append(fps)
    avg_fps = sum(fps_window) / len(fps_window)

    cv2.putText(
        frame,
        f"Camera {args.camera_id} | FPS: {avg_fps:.1f}",
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2
    )

    status = "DETECTED" if detected else "NO BALL"
    color = (0, 255, 0) if detected else (0, 0, 255)

    cv2.putText(
        frame,
        status,
        (10, 60),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        color,
        2
    )

    cv2.imshow(f"BINgo Camera {args.camera_id}", frame)

    frame_number += 1

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break


cap.release()
cv2.destroyAllWindows()
sock.close()