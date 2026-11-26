"""
BINgo - Stereo Calibration Point Collector
------------------------------------------

Run this on the MacBook / coordinator laptop.

It receives paired YOLO ball detections from Camera 0 and Camera 1,
then records averaged pixel coordinates at known real-world ball positions.

IMPORTANT:
- Keep both laptops fixed throughout collection.
- Coordinates describe the CENTER of the ball.
- Units in this file are inches because the mat was measured in inches.
- Each point records 25 matched camera pairs, then averages them.

Output:
    stereo_calibration_points.csv
"""

import socket
import select
import json
import time
import csv
import statistics
from collections import deque

# ============================================================
# SETTINGS
# ============================================================

PORT = 5005

# Only pair observations that arrive at the MacBook within this time.
MAX_PAIR_GAP_SEC = 0.100

# Number of unique matched observations to average per physical point.
SAMPLES_PER_POINT = 25

# If collection takes longer than this, stop and retry that point.
COLLECTION_TIMEOUT_SEC = 30.0

OUTPUT_CSV = "stereo_calibration_points.csv"

# ============================================================
# REAL-WORLD CALIBRATION POINTS
#
# Coordinate convention:
# X: left -> right across mat
# Y: front -> back / away from laptops
# Z: upward from top surface of mat
#
# ALL VALUES ARE IN INCHES.
# Ball center must be placed at these coordinates.
# ============================================================

CAL_POINTS = [
    # Front row: Y = 3 in
    ("A1",  3.0,  3.0,  4.0),
    ("A2",  3.0,  3.0, 12.0),
    ("A3",  3.0,  3.0, 20.0),
    ("A4",  3.0,  3.0, 28.0),

    ("B1", 13.5,  3.0,  4.0),
    ("B2", 13.5,  3.0, 12.0),
    ("B3", 13.5,  3.0, 20.0),
    ("B4", 13.5,  3.0, 28.0),

    ("C1", 24.0,  3.0,  4.0),
    ("C2", 24.0,  3.0, 12.0),
    ("C3", 24.0,  3.0, 20.0),
    ("C4", 24.0,  3.0, 28.0),

    # Back row: Y = 14 in
    ("D1",  3.0, 14.0,  4.0),
    ("D2",  3.0, 14.0, 12.0),
    ("D3",  3.0, 14.0, 20.0),
    ("D4",  3.0, 14.0, 28.0),

    ("E1", 13.5, 14.0,  4.0),
    ("E2", 13.5, 14.0, 12.0),
    ("E3", 13.5, 14.0, 20.0),
    ("E4", 13.5, 14.0, 28.0),

    ("F1", 24.0, 14.0,  4.0),
    ("F2", 24.0, 14.0, 12.0),
    ("F3", 24.0, 14.0, 20.0),
    ("F4", 24.0, 14.0, 28.0),
]

# ============================================================
# UDP SETUP
# ============================================================

sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
sock.bind(("", PORT))
sock.settimeout(0.10)

# Keep a small history of received messages from each camera.
# This lets us find the closest matching pair instead of comparing
# only the newest message from each camera.
queues = {
    0: deque(maxlen=60),
    1: deque(maxlen=60),
}


def receive_messages():
    """
    Read only the UDP messages that are already available right now.

    Important:
    Do NOT wait forever draining messages, because both YOLO sender
    programs continuously transmit detections.
    """

    messages_read = 0
    MAX_MESSAGES_PER_CALL = 20

    while messages_read < MAX_MESSAGES_PER_CALL:
        # timeout = 0 means: only read if data is available immediately
        readable, _, _ = select.select([sock], [], [], 0)

        if not readable:
            break

        try:
            data, address = sock.recvfrom(4096)
            msg = json.loads(data.decode("utf-8"))

            camera_id = int(msg["camera_id"])

            if camera_id not in [0, 1]:
                continue

            msg["received_at"] = time.time()
            msg["source_ip"] = address[0]

            queues[camera_id].append(msg)
            messages_read += 1

        except json.JSONDecodeError:
            print("Warning: ignored invalid JSON message.")
        except KeyError as error:
            print(f"Warning: message missing field {error}")
        except ValueError:
            print("Warning: invalid camera ID.")

def get_valid_pair(after_time, used_pair_ids):
    """
    Search both message queues and return the closest valid pair.

    A valid pair must:
    - be received after collection started,
    - have a detected ball in both cameras,
    - have valid pixel coordinates,
    - arrive within MAX_PAIR_GAP_SEC,
    - not be a pair already recorded.
    """

    best_pair = None
    best_gap = float("inf")

    for msg0 in queues[0]:
        for msg1 in queues[1]:

            # Ignore messages from before ENTER was pressed.
            if msg0["received_at"] < after_time:
                continue

            if msg1["received_at"] < after_time:
                continue

            # Both cameras must detect the ball.
            if not msg0.get("detected", False):
                continue

            if not msg1.get("detected", False):
                continue

            # Pixel center values must exist.
            if msg0.get("u") is None or msg0.get("v") is None:
                continue

            if msg1.get("u") is None or msg1.get("v") is None:
                continue

            # Do not reuse the same two camera frames.
            pair_id = (
                msg0.get("frame", -1),
                msg1.get("frame", -1),
            )

            if pair_id in used_pair_ids:
                continue

            # Compare arrival times measured by the same MacBook.
            gap_sec = abs(msg0["received_at"] - msg1["received_at"])

            if gap_sec <= MAX_PAIR_GAP_SEC and gap_sec < best_gap:
                best_gap = gap_sec
                best_pair = (msg0, msg1, gap_sec)

    return best_pair

def clear_old_messages():
    """
    Remove old messages from:
    1. the Python camera queues, and
    2. the operating system's UDP receive buffer.

    This ensures each physical calibration point starts with
    fresh detections collected AFTER the user presses Enter.
    """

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

def collect_one_point(label, real_x, real_y, real_z):
    """
    Collect SAMPLES_PER_POINT unique matched pairs and return their averages.
    """

    print("\n" + "=" * 62)
    print(f"POINT {label}")
    print(f"Place BALL CENTER at:")
    print(f"  X = {real_x:.1f} in  (left -> right)")
    print(f"  Y = {real_y:.1f} in  (front -> back / away from laptops)")
    print(f"  Z = {real_z:.1f} in  (height above mat)")
    print("-" * 62)
    input("Hold the ball still, confirm both cameras detect it, then press ENTER to START collection...")

    # Throw away old camera messages from the previous physical point.
    cleared = clear_old_messages()

    # From this exact moment onward, we accept only fresh detections.
    collection_start = time.time()

    samples = []
    used_pair_ids = set()

    print(f"\nCleared {cleared} old UDP messages.")
    print(f"Now collecting {SAMPLES_PER_POINT} FRESH matched samples...")

    while len(samples) < SAMPLES_PER_POINT:
        receive_messages()

        if time.time() - collection_start > COLLECTION_TIMEOUT_SEC:
            print("\nTIMEOUT: Not enough valid pairs were received.")
            print("Make sure both cameras see the ball, then retry this point.")
            return None

        pair = get_valid_pair(collection_start, used_pair_ids)

        if pair is None:
            time.sleep(0.002)  # prevents the loop from using 100% CPU
            continue

        msg0, msg1, gap_sec = pair

        # Prevent reuse of exactly the same two frames.
        pair_id = (
            msg0.get("frame", -1),
            msg1.get("frame", -1),
        )

        if pair_id in used_pair_ids:
            continue

        used_pair_ids.add(pair_id)

        samples.append({
            "u0": float(msg0["u"]),
            "v0": float(msg0["v"]),
            "conf0": float(msg0["confidence"]),
            "u1": float(msg1["u"]),
            "v1": float(msg1["v"]),
            "conf1": float(msg1["confidence"]),
            "gap_ms": gap_sec * 1000.0,
        })

        print(
            f"  Collected {len(samples):2d}/{SAMPLES_PER_POINT} | "
            f"gap={gap_sec * 1000:5.1f} ms"
        )

    print("\nCollection complete.")

    # Average the stable stationary-object measurements.
    result = {
        "label": label,
        "real_x_in": real_x,
        "real_y_in": real_y,
        "real_z_in": real_z,
        "samples": len(samples),

        "cam0_u_mean": statistics.mean(s["u0"] for s in samples),
        "cam0_v_mean": statistics.mean(s["v0"] for s in samples),
        "cam0_u_std": statistics.stdev(s["u0"] for s in samples),
        "cam0_v_std": statistics.stdev(s["v0"] for s in samples),

        "cam1_u_mean": statistics.mean(s["u1"] for s in samples),
        "cam1_v_mean": statistics.mean(s["v1"] for s in samples),
        "cam1_u_std": statistics.stdev(s["u1"] for s in samples),
        "cam1_v_std": statistics.stdev(s["v1"] for s in samples),

        "cam0_conf_mean": statistics.mean(s["conf0"] for s in samples),
        "cam1_conf_mean": statistics.mean(s["conf1"] for s in samples),
        "gap_ms_mean": statistics.mean(s["gap_ms"] for s in samples),
        "gap_ms_max": max(s["gap_ms"] for s in samples),
    }

    print("\nAveraged result:")
    print(
        f"  Camera 0 pixel: ({result['cam0_u_mean']:.1f}, "
        f"{result['cam0_v_mean']:.1f})"
    )
    print(
        f"  Camera 1 pixel: ({result['cam1_u_mean']:.1f}, "
        f"{result['cam1_v_mean']:.1f})"
    )
    print(
        f"  Pixel jitter std: Cam0=({result['cam0_u_std']:.2f}, "
        f"{result['cam0_v_std']:.2f}), "
        f"Cam1=({result['cam1_u_std']:.2f}, "
        f"{result['cam1_v_std']:.2f})"
    )
    print(
        f"  Mean timing gap: {result['gap_ms_mean']:.1f} ms | "
        f"Max: {result['gap_ms_max']:.1f} ms"
    )

    return result


# ============================================================
# MAIN
# ============================================================

print("=" * 62)
print("BINgo Stereo Calibration Point Collector")
print("=" * 62)
print(f"UDP port: {PORT}")
print(f"Samples averaged per point: {SAMPLES_PER_POINT}")
print(f"Maximum timing gap: {MAX_PAIR_GAP_SEC * 1000:.0f} ms")
print(f"Output file: {OUTPUT_CSV}")
print("\nMake sure BOTH detector_sender.py programs are running.")
print("Do not move either laptop during this session.")

input("\nPress ENTER when ready to begin Point A1...")

results = []

try:
    for index, point in enumerate(CAL_POINTS, start=1):
        label, real_x, real_y, real_z = point

        print(f"\n[{index}/{len(CAL_POINTS)}]")

        result = collect_one_point(label, real_x, real_y, real_z)

        # Retry the same point if the collector times out.
        while result is None:
            answer = input("Press ENTER to retry this point, or type 'skip' then ENTER: ")

            if answer.strip().lower() == "skip":
                print(f"Skipping point {label}.")
                break

            result = collect_one_point(label, real_x, real_y, real_z)

        if result is not None:
            results.append(result)

except KeyboardInterrupt:
    print("\n\nStopped early by user.")

finally:
    sock.close()

# ============================================================
# SAVE RESULTS
# ============================================================

if results:
    fieldnames = [
        "label",
        "real_x_in", "real_y_in", "real_z_in",
        "samples",

        "cam0_u_mean", "cam0_v_mean",
        "cam0_u_std", "cam0_v_std",

        "cam1_u_mean", "cam1_v_mean",
        "cam1_u_std", "cam1_v_std",

        "cam0_conf_mean", "cam1_conf_mean",
        "gap_ms_mean", "gap_ms_max",
    ]

    with open(OUTPUT_CSV, "w", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)

    print("\n" + "=" * 62)
    print("CALIBRATION COLLECTION FINISHED")
    print("=" * 62)
    print(f"Saved {len(results)} calibration points to:")
    print(f"  {OUTPUT_CSV}")
    print("Keep the laptops in place until the next validation step.")

else:
    print("\nNo calibration points were saved.")