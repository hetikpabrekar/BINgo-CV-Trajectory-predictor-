"""
BINgo - Live Stereo 3D Validation Collector

Purpose:
    Test the saved two-camera mapping model using NEW real-world points
    that were NOT part of the original 24 calibration positions.

Run on:
    MacBook / coordinator laptop

Required running programs:
    - detector_sender.py on MacBook (camera_id 0)
    - detector_sender.py on Windows laptop (camera_id 1)
    - this script on MacBook

Output:
    stereo_validation_results.csv
"""

import socket
import select
import json
import time
import csv
import math
import statistics
from collections import deque

import numpy as np
import joblib


# ============================================================
# SETTINGS
# ============================================================

PORT = 5005
MODEL_PATH = "bingo_3d_pixel_mapping.joblib"
OUTPUT_CSV = "stereo_validation_results.csv"

# Static-ball validation settings
MAX_PAIR_GAP_SEC = 0.100       # 100 ms is okay because ball is held still
SAMPLES_PER_POINT = 25
COLLECTION_TIMEOUT_SEC = 30.0

# These should NOT be calibration locations.
# Coordinates are ball CENTER locations, in inches.
VALIDATION_POINTS = [
    ("P1", 8.0,  8.0,  8.0),
    ("P2", 19.0, 8.0, 16.0),
    ("P3", 8.0, 11.0, 24.0),
    ("P4", 19.0, 11.0, 10.0),
]


# ============================================================
# LOAD THE SAVED 3D MAPPING MODEL
# ============================================================

try:
    model = joblib.load(MODEL_PATH)
except FileNotFoundError:
    raise SystemExit(
        f"\nERROR: Could not find '{MODEL_PATH}'.\n"
        "Make sure this script is in the same folder as the saved model."
    )

print(f"\nLoaded 3D mapping model: {MODEL_PATH}")


# ============================================================
# UDP SETUP
# ============================================================

sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
sock.bind(("", PORT))

queues = {
    0: deque(maxlen=80),
    1: deque(maxlen=80),
}


def clear_old_messages():
    """Clear Python queues and any old UDP packets waiting in the socket."""
    queues[0].clear()
    queues[1].clear()

    cleared = 0

    while True:
        readable, _, _ = select.select([sock], [], [], 0)

        if not readable:
            break

        try:
            sock.recvfrom(4096)
            cleared += 1
        except BlockingIOError:
            break

    return cleared


def receive_messages():
    """
    Read a limited number of currently available UDP messages.
    Limiting this prevents continuous detector traffic from blocking
    the validation loop.
    """
    messages_read = 0
    max_messages_per_call = 30

    while messages_read < max_messages_per_call:
        readable, _, _ = select.select([sock], [], [], 0)

        if not readable:
            break

        try:
            data, address = sock.recvfrom(4096)
            msg = json.loads(data.decode("utf-8"))

            cam_id = int(msg["camera_id"])

            if cam_id not in [0, 1]:
                continue

            msg["received_at"] = time.time()
            msg["source_ip"] = address[0]

            queues[cam_id].append(msg)
            messages_read += 1

        except (json.JSONDecodeError, KeyError, ValueError):
            # Ignore malformed packets rather than stopping the test.
            pass


def find_and_pop_best_pair(after_time):
    """
    Find the closest valid Camera 0 / Camera 1 pair.

    Once selected, remove that exact pair from the queues so it cannot
    be reused for another sample.
    """

    best_msg0 = None
    best_msg1 = None
    best_gap = float("inf")

    for msg0 in queues[0]:
        for msg1 in queues[1]:

            # Only use fresh messages received after collection began.
            if msg0["received_at"] < after_time:
                continue
            if msg1["received_at"] < after_time:
                continue

            # Both must detect the ball.
            if not msg0.get("detected", False):
                continue
            if not msg1.get("detected", False):
                continue

            # Both need valid box-center pixels.
            if msg0.get("u") is None or msg0.get("v") is None:
                continue
            if msg1.get("u") is None or msg1.get("v") is None:
                continue

            gap_sec = abs(msg0["received_at"] - msg1["received_at"])

            if gap_sec <= MAX_PAIR_GAP_SEC and gap_sec < best_gap:
                best_gap = gap_sec
                best_msg0 = msg0
                best_msg1 = msg1

    if best_msg0 is None:
        return None

    # Consume the messages: one detection frame is used only once.
    queues[0].remove(best_msg0)
    queues[1].remove(best_msg1)

    return best_msg0, best_msg1, best_gap


def predict_position(msg0, msg1):
    """
    Converts both camera pixel centers into estimated ball position.

    Returns:
        X, Y, Z in inches
    """
    pixels = np.array([[
        float(msg0["u"]),
        float(msg0["v"]),
        float(msg1["u"]),
        float(msg1["v"]),
    ]])

    prediction = model.predict(pixels)[0]

    return float(prediction[0]), float(prediction[1]), float(prediction[2])


def collect_validation_point(label, actual_x, actual_y, actual_z):
    """Collect and average predictions for one physically measured point."""

    print("\n" + "=" * 68)
    print(f"VALIDATION POINT: {label}")
    print(f"Place BALL CENTER at:")
    print(f"  Actual X = {actual_x:.1f} in")
    print(f"  Actual Y = {actual_y:.1f} in")
    print(f"  Actual Z = {actual_z:.1f} in")
    print("=" * 68)

    input(
        "Hold ball completely still, confirm both green boxes appear, "
        "then press ENTER to begin collection..."
    )

    cleared = clear_old_messages()
    start_time = time.time()

    print(f"\nCleared {cleared} old UDP packets.")
    print(f"Collecting {SAMPLES_PER_POINT} fresh predicted positions...\n")

    samples = []

    while len(samples) < SAMPLES_PER_POINT:
        receive_messages()

        if time.time() - start_time > COLLECTION_TIMEOUT_SEC:
            print("\nTIMEOUT: Not enough valid matched pairs.")
            return None

        pair = find_and_pop_best_pair(start_time)

        if pair is None:
            time.sleep(0.003)
            continue

        msg0, msg1, gap_sec = pair
        pred_x, pred_y, pred_z = predict_position(msg0, msg1)

        samples.append({
            "pred_x": pred_x,
            "pred_y": pred_y,
            "pred_z": pred_z,
            "gap_ms": gap_sec * 1000.0,
        })

        print(
            f"  {len(samples):2d}/{SAMPLES_PER_POINT} | "
            f"estimate = ({pred_x:5.2f}, {pred_y:5.2f}, {pred_z:5.2f}) in | "
            f"gap = {gap_sec * 1000.0:5.1f} ms"
        )

    # Average the 25 predicted positions.
    mean_x = statistics.mean(s["pred_x"] for s in samples)
    mean_y = statistics.mean(s["pred_y"] for s in samples)
    mean_z = statistics.mean(s["pred_z"] for s in samples)

    std_x = statistics.stdev(s["pred_x"] for s in samples)
    std_y = statistics.stdev(s["pred_y"] for s in samples)
    std_z = statistics.stdev(s["pred_z"] for s in samples)

    error_x = mean_x - actual_x
    error_y = mean_y - actual_y
    error_z = mean_z - actual_z

    total_error_in = math.sqrt(
        error_x ** 2 +
        error_y ** 2 +
        error_z ** 2
    )

    result = {
        "label": label,

        "actual_x_in": actual_x,
        "actual_y_in": actual_y,
        "actual_z_in": actual_z,

        "estimated_x_in": mean_x,
        "estimated_y_in": mean_y,
        "estimated_z_in": mean_z,

        "error_x_in": error_x,
        "error_y_in": error_y,
        "error_z_in": error_z,

        "total_3d_error_in": total_error_in,
        "total_3d_error_cm": total_error_in * 2.54,

        "estimate_std_x_in": std_x,
        "estimate_std_y_in": std_y,
        "estimate_std_z_in": std_z,

        "gap_ms_mean": statistics.mean(s["gap_ms"] for s in samples),
        "gap_ms_max": max(s["gap_ms"] for s in samples),
    }

    print("\nRESULT")
    print(f"  Actual:    ({actual_x:.2f}, {actual_y:.2f}, {actual_z:.2f}) in")
    print(f"  Estimated: ({mean_x:.2f}, {mean_y:.2f}, {mean_z:.2f}) in")
    print(f"  Error:     ({error_x:+.2f}, {error_y:+.2f}, {error_z:+.2f}) in")
    print(f"  3D error:  {total_error_in:.2f} in ({total_error_in * 2.54:.1f} cm)")
    print(f"  Estimate repeatability std: "
          f"X={std_x:.2f}, Y={std_y:.2f}, Z={std_z:.2f} in")

    return result


# ============================================================
# MAIN
# ============================================================

print("\n============================================================")
print(" BINgo Live Two-Camera 3D Validation")
print("============================================================")
print(f"Listening on UDP port: {PORT}")
print(f"Samples per test point: {SAMPLES_PER_POINT}")
print(f"Output: {OUTPUT_CSV}")
print("\nKeep BOTH laptops absolutely fixed.")
print("Make sure both detector_sender.py programs are running.")
print("Do NOT run pair_two_cameras.py or another UDP receiver.")
print("============================================================")

input("\nPress ENTER when ready to validate...\n")

results = []

try:
    for label, x, y, z in VALIDATION_POINTS:
        result = collect_validation_point(label, x, y, z)

        while result is None:
            answer = input(
                "\nPress ENTER to retry this point, "
                "or type 'skip' then ENTER: "
            ).strip().lower()

            if answer == "skip":
                print(f"Skipping {label}.")
                break

            result = collect_validation_point(label, x, y, z)

        if result is not None:
            results.append(result)

except KeyboardInterrupt:
    print("\nStopped by user.")

finally:
    sock.close()


# ============================================================
# SAVE + SUMMARY
# ============================================================

if len(results) == 0:
    print("\nNo results recorded.")
    raise SystemExit

fieldnames = list(results[0].keys())

with open(OUTPUT_CSV, "w", newline="") as csv_file:
    writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(results)

mean_error_in = statistics.mean(r["total_3d_error_in"] for r in results)
max_error_in = max(r["total_3d_error_in"] for r in results)

print("\n============================================================")
print(" VALIDATION COMPLETE")
print("============================================================")

for r in results:
    print(
        f"{r['label']}: "
        f"{r['total_3d_error_in']:.2f} in "
        f"({r['total_3d_error_cm']:.1f} cm)"
    )

print("\nOverall:")
print(f"  Mean 3D error: {mean_error_in:.2f} in "
      f"({mean_error_in * 2.54:.1f} cm)")
print(f"  Worst 3D error: {max_error_in:.2f} in "
      f"({max_error_in * 2.54:.1f} cm)")

print(f"\nSaved detailed results to: {OUTPUT_CSV}")