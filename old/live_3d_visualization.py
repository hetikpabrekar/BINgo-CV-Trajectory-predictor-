"""
BINgo - Live Two-Camera 3D Visualization
-----------------------------------------

Run this on the MacBook.

Required:
    1. detector_sender.py on MacBook, camera_id 0
    2. detector_sender.py on Windows laptop, camera_id 1
    3. This script on MacBook

This script:
    - receives paired YOLO detections over UDP
    - loads the saved pixel -> 3D mapping model
    - displays the estimated ball position in a live 3D plot
    - displays a short motion trail and top-down view

Controls:
    Q = quit
    C = clear trail
"""

import socket
import select
import json
import time
from collections import deque

import numpy as np
import joblib
import matplotlib.pyplot as plt


# ============================================================
# SETTINGS
# ============================================================

PORT = 5005
MODEL_PATH = "bingo_3d_pixel_mapping.joblib"

# Your mat / calibrated volume in inches
MAT_X_MAX = 27.0
MAT_Y_MAX = 17.0
MAT_Z_MAX = 28.0

# Pair only messages that reach the MacBook within this time.
# Fine for a held ball / slow movement proof-of-concept.
MAX_PAIR_GAP_SEC = 0.100

# Keep this many recent estimated points for the blue trail.
TRAIL_LENGTH = 50

# Smooths small jumps in the displayed location.
# Set to 1 if you want completely raw output.
SMOOTHING_WINDOW = 5


# ============================================================
# LOAD MODEL
# ============================================================

try:
    model = joblib.load(MODEL_PATH)
except FileNotFoundError:
    raise SystemExit(
        f"\nERROR: Cannot find {MODEL_PATH}\n"
        "Put this script in the same folder as your saved .joblib model."
    )

print(f"Loaded model: {MODEL_PATH}")


# ============================================================
# UDP SETUP
# ============================================================

sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
sock.bind(("", PORT))

queues = {
    0: deque(maxlen=100),
    1: deque(maxlen=100),
}


def clear_old_messages():
    """Clear old Python queue data and old packets waiting in UDP buffer."""
    queues[0].clear()
    queues[1].clear()

    while True:
        readable, _, _ = select.select([sock], [], [], 0)
        if not readable:
            break

        try:
            sock.recvfrom(4096)
        except BlockingIOError:
            break


def receive_messages():
    """Read currently available UDP packets without blocking."""
    max_messages_per_call = 30
    count = 0

    while count < max_messages_per_call:
        readable, _, _ = select.select([sock], [], [], 0)

        if not readable:
            break

        try:
            data, _ = sock.recvfrom(4096)
            msg = json.loads(data.decode("utf-8"))

            cam_id = int(msg["camera_id"])

            if cam_id not in [0, 1]:
                continue

            msg["received_at"] = time.time()
            queues[cam_id].append(msg)
            count += 1

        except (json.JSONDecodeError, KeyError, ValueError):
            pass


def remove_stale_messages():
    """Discard old packets, so the visualizer stays live."""
    now = time.time()
    max_age_sec = 0.5

    for cam_id in [0, 1]:
        while (
            len(queues[cam_id]) > 0
            and now - queues[cam_id][0]["received_at"] > max_age_sec
        ):
            queues[cam_id].popleft()


def find_and_pop_best_pair():
    """
    Find the closest valid Camera 0 / Camera 1 detection pair.
    Each selected message is removed so it cannot be reused.
    """

    best_msg0 = None
    best_msg1 = None
    best_gap = float("inf")

    for msg0 in queues[0]:
        for msg1 in queues[1]:

            if not msg0.get("detected", False):
                continue
            if not msg1.get("detected", False):
                continue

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

    queues[0].remove(best_msg0)
    queues[1].remove(best_msg1)

    return best_msg0, best_msg1, best_gap


def predict_xyz(msg0, msg1):
    """Convert paired image centers into estimated X, Y, Z in inches."""

    pixel_input = np.array([[
        float(msg0["u"]),
        float(msg0["v"]),
        float(msg1["u"]),
        float(msg1["v"]),
    ]])

    xyz = model.predict(pixel_input)[0]

    return float(xyz[0]), float(xyz[1]), float(xyz[2])


# ============================================================
# MATPLOTLIB FIGURE
# ============================================================

plt.ion()

fig = plt.figure(figsize=(13, 7))
fig.canvas.manager.set_window_title("BINgo Live 3D Ball Position")

ax3d = fig.add_subplot(1, 2, 1, projection="3d")
ax_top = fig.add_subplot(1, 2, 2)

# ---------- 3D plot ----------
ax3d.set_title("BINgo — Live Estimated 3D Ball Position")
ax3d.set_xlabel("X: left → right (in)")
ax3d.set_ylabel("Y: front → back (in)")
ax3d.set_zlabel("Z: height (in)")

ax3d.set_xlim(0, MAT_X_MAX)
ax3d.set_ylim(0, MAT_Y_MAX)
ax3d.set_zlim(0, MAT_Z_MAX)

# Draw mat outline on the floor
mat_x = [0, MAT_X_MAX, MAT_X_MAX, 0, 0]
mat_y = [0, 0, MAT_Y_MAX, MAT_Y_MAX, 0]
mat_z = [0, 0, 0, 0, 0]

ax3d.plot(mat_x, mat_y, mat_z, "k-", linewidth=2, label="Mat boundary")

# Current ball and trail artists
ball_dot, = ax3d.plot([], [], [], "ro", markersize=10, label="Estimated ball")
trail_line, = ax3d.plot([], [], [], "b-", linewidth=2, alpha=0.7, label="Recent path")

info_text = ax3d.text2D(
    0.03,
    0.95,
    "Waiting for both cameras...",
    transform=ax3d.transAxes,
    fontsize=11,
    bbox=dict(facecolor="white", alpha=0.85, edgecolor="gray")
)

ax3d.legend(loc="lower left")

# ---------- Top-down plot ----------
ax_top.set_title("Top View — Estimated Ball Position")
ax_top.set_xlabel("X: left → right (in)")
ax_top.set_ylabel("Y: front → back (in)")

ax_top.set_xlim(0, MAT_X_MAX)
ax_top.set_ylim(0, MAT_Y_MAX)
ax_top.grid(True, alpha=0.3)
ax_top.set_aspect("equal", adjustable="box")

# Mat rectangle
mat_rect_x = [0, MAT_X_MAX, MAT_X_MAX, 0, 0]
mat_rect_y = [0, 0, MAT_Y_MAX, MAT_Y_MAX, 0]
ax_top.plot(mat_rect_x, mat_rect_y, "k-", linewidth=2)

top_dot, = ax_top.plot([], [], "ro", markersize=10, label="Ball")
top_trail, = ax_top.plot([], [], "b-", linewidth=2, alpha=0.7, label="Path")
ax_top.legend(loc="upper right")

plt.tight_layout()
plt.show()


# ============================================================
# LIVE LOOP
# ============================================================

clear_old_messages()

raw_history = deque(maxlen=SMOOTHING_WINDOW)
trail = deque(maxlen=TRAIL_LENGTH)

print("\n===================================================")
print("BINgo Live 3D Visualization Running")
print("===================================================")
print("Hold the ball where both cameras can see it.")
print("Press Q in the plot window to quit.")
print("Press C in the plot window to clear the blue trail.")
print("===================================================\n")

running = True


def on_key(event):
    global running

    if event.key == "q":
        running = False

    elif event.key == "c":
        trail.clear()
        print("Trail cleared.")


fig.canvas.mpl_connect("key_press_event", on_key)

try:
    while running and plt.fignum_exists(fig.number):

        receive_messages()
        remove_stale_messages()

        pair = find_and_pop_best_pair()

        if pair is not None:
            msg0, msg1, gap_sec = pair

            x, y, z = predict_xyz(msg0, msg1)

            # Smooth only for visualization.
            raw_history.append([x, y, z])
            smoothed = np.mean(np.array(raw_history), axis=0)

            x_s, y_s, z_s = smoothed
            trail.append((x_s, y_s, z_s))

            # Update 3D current ball
            ball_dot.set_data([x_s], [y_s])
            ball_dot.set_3d_properties([z_s])

            # Update 3D trail
            if len(trail) > 1:
                tx, ty, tz = zip(*trail)
                trail_line.set_data(tx, ty)
                trail_line.set_3d_properties(tz)

                top_trail.set_data(tx, ty)

            # Update top-view ball
            top_dot.set_data([x_s], [y_s])

            # Coordinates in inches and centimeters
            info_text.set_text(
                "Estimated ball position\n"
                f"X = {x_s:5.2f} in   ({x_s * 2.54:5.1f} cm)\n"
                f"Y = {y_s:5.2f} in   ({y_s * 2.54:5.1f} cm)\n"
                f"Z = {z_s:5.2f} in   ({z_s * 2.54:5.1f} cm)\n"
                f"Camera-pair gap = {gap_sec * 1000:4.1f} ms"
            )

        else:
            info_text.set_text(
                "Waiting for valid detections from both cameras...\n"
                "Make sure the ball is visible in both camera windows."
            )

        fig.canvas.draw_idle()
        fig.canvas.flush_events()
        plt.pause(0.01)

finally:
    sock.close()
    plt.close("all")
    print("Live 3D visualization stopped.")