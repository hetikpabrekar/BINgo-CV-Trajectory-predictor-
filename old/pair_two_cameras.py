"""
BINgo - Two-Camera Pair Logger
--------------------------------
Run this on the MacBook / coordinator laptop.

Receives YOLO detections from Camera 0 and Camera 1 over UDP.
Pairs detections that arrive close together in time and logs them.

Output:
    stereo_matched_pairs.csv

This does NOT calculate 3D position yet.
It creates valid two-camera pixel pairs for the next triangulation stage.
"""

import socket
import json
import time
import csv
from collections import deque

# -------------------------------------------------
# SETTINGS
# -------------------------------------------------
PORT = 5005

# Start with 50 ms. Later, after testing, reduce this
# toward 20-30 ms if both laptops are fast enough.
MAX_PAIR_GAP_SEC = 0.050

# Ignore messages if they are older than this.
STALE_TIMEOUT_SEC = 0.50

OUTPUT_CSV = "stereo_matched_pairs.csv"

# -------------------------------------------------
# UDP SETUP
# -------------------------------------------------
sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
sock.bind(("", PORT))
sock.settimeout(0.05)

# Store a short history of received detections for each camera.
queues = {
    0: deque(maxlen=20),
    1: deque(maxlen=20),
}

last_logged_pair = None
pair_count = 0
rejected_count = 0

# -------------------------------------------------
# CSV SETUP
# -------------------------------------------------
csv_file = open(OUTPUT_CSV, "w", newline="")
writer = csv.writer(csv_file)

writer.writerow([
    "pair_number",
    "receiver_time",
    "camera0_frame",
    "camera0_u",
    "camera0_v",
    "camera0_confidence",
    "camera1_frame",
    "camera1_u",
    "camera1_v",
    "camera1_confidence",
    "arrival_time_difference_ms",
])

print("================================================")
print(" BINgo Two-Camera Pair Logger")
print("================================================")
print(f"Listening on UDP port: {PORT}")
print(f"Maximum accepted timing gap: {MAX_PAIR_GAP_SEC * 1000:.0f} ms")
print(f"Logging matched pairs to: {OUTPUT_CSV}")
print("Press Ctrl+C to stop.")
print("================================================\n")


def find_best_pair():
    """
    Search queued messages and find the closest-in-arrival-time pair.

    We use received_at, which is measured on the SAME MacBook.
    Do not compare sender timestamps yet because Mac and Windows
    clocks may not be synchronized.
    """

    best_pair = None
    best_gap = float("inf")

    for msg0 in queues[0]:
        for msg1 in queues[1]:

            # Must be detected in both cameras
            if not msg0["detected"] or not msg1["detected"]:
                continue

            gap = abs(msg0["received_at"] - msg1["received_at"])

            if gap < best_gap:
                best_gap = gap
                best_pair = (msg0, msg1)

    return best_pair, best_gap


try:
    while True:

        # ---------------------------------------------
        # Receive every available UDP message
        # ---------------------------------------------
        try:
            data, address = sock.recvfrom(4096)
            message = json.loads(data.decode("utf-8"))

            cam_id = int(message["camera_id"])

            if cam_id not in [0, 1]:
                print(f"Ignoring unknown camera_id: {cam_id}")
                continue

            message["received_at"] = time.time()
            message["source_ip"] = address[0]

            queues[cam_id].append(message)

        except socket.timeout:
            pass
        except json.JSONDecodeError:
            print("Received invalid JSON message.")
        except KeyError as e:
            print(f"Message missing required field: {e}")

        # ---------------------------------------------
        # Remove stale old messages
        # ---------------------------------------------
        now = time.time()

        for cam_id in [0, 1]:
            while (
                len(queues[cam_id]) > 0
                and now - queues[cam_id][0]["received_at"] > STALE_TIMEOUT_SEC
            ):
                queues[cam_id].popleft()

        # ---------------------------------------------
        # Find the closest valid pair
        # ---------------------------------------------
        pair, time_gap = find_best_pair()

        # Clear terminal
        print("\033[2J\033[H", end="")

        print("================================================")
        print(" BINgo Two-Camera Pair Logger")
        print("================================================")
        print(f"Accepted pairs logged: {pair_count}")
        print(f"Maximum pair gap:      {MAX_PAIR_GAP_SEC * 1000:.0f} ms")
        print("------------------------------------------------")

        # Show latest status from each camera
        for cam_id in [0, 1]:
            if len(queues[cam_id]) == 0:
                print(f"Camera {cam_id}: waiting for messages")
                continue

            latest = queues[cam_id][-1]
            age_ms = (now - latest["received_at"]) * 1000

            if latest["detected"]:
                print(
                    f"Camera {cam_id}: DETECTED | "
                    f"u={latest['u']}, v={latest['v']} | "
                    f"conf={latest['confidence']:.2f} | "
                    f"age={age_ms:.0f} ms"
                )
            else:
                print(f"Camera {cam_id}: no ball | age={age_ms:.0f} ms")

        print("------------------------------------------------")

        # ---------------------------------------------
        # Log a new valid pair once
        # ---------------------------------------------
        if pair is not None:
            msg0, msg1 = pair
            gap_ms = time_gap * 1000

            # A unique ID prevents writing the same pair repeatedly.
            pair_id = (
                msg0.get("frame", -1),
                msg1.get("frame", -1),
            )

            if time_gap <= MAX_PAIR_GAP_SEC:
                print(f"PAIR: ACCEPTED  | timing gap = {gap_ms:.1f} ms")

                if pair_id != last_logged_pair:
                    pair_count += 1

                    writer.writerow([
                        pair_count,
                        round(now, 6),

                        msg0.get("frame", -1),
                        msg0["u"],
                        msg0["v"],
                        msg0["confidence"],

                        msg1.get("frame", -1),
                        msg1["u"],
                        msg1["v"],
                        msg1["confidence"],

                        round(gap_ms, 2),
                    ])

                    csv_file.flush()
                    last_logged_pair = pair_id

            else:
                rejected_count += 1
                print(
                    f"PAIR: REJECTED  | timing gap = {gap_ms:.1f} ms "
                    f"(must be <= {MAX_PAIR_GAP_SEC * 1000:.0f} ms)"
                )

        else:
            print("PAIR: waiting for both cameras to detect the ball")

        print("------------------------------------------------")
        print(f"Rejected timing checks: {rejected_count}")
        print("Ctrl+C to stop.")

except KeyboardInterrupt:
    print("\nStopping pair logger...")

finally:
    csv_file.close()
    sock.close()

    print(f"\nSaved matched camera pairs to: {OUTPUT_CSV}")
    print(f"Total accepted pairs: {pair_count}")