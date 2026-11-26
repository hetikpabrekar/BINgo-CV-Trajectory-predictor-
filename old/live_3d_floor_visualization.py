"""
BINgo - Live 3D Floor-Frame Visualization
==========================================

FINAL CAMERA CONVENTION — MUST MATCH CALIBRATION:
    Camera 0 = Hetik native Continuity iPhone
               OpenCV index 3

    Camera 1 = second iPhone through LensLink -> OBS Virtual Camera
               OpenCV index 1

Pipeline:
    Two iPhone frames
        -> YOLO ball detection in each frame
        -> stereo triangulation in Camera-0 coordinates
        -> transform Camera-0 -> Camera-1
        -> transform Camera-1 -> ChArUco floor/world frame
        -> live 3D point, top view, height plot, and trail

Controls:
    Q = quit
    C = clear trail

IMPORTANT:
    - Do not move either iPhone after calibration.
    - Do not move the floor ChArUco board after defining world frame.
    - Do not alter OBS crop, transform, mirror, resolution, or FPS.
    - Camera order must remain:
          cam0 = native iPhone
          cam1 = OBS iPhone
"""

import os

# Allows unsupported MPS operations such as torchvision NMS
# to use CPU fallback instead of crashing.
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"

import cv2
import numpy as np
import time
import argparse
from collections import deque

import matplotlib.pyplot as plt
from ultralytics import YOLO


# ============================================================
# SETTINGS
# ============================================================

CALIBRATION_FILE = "stereo_charuco_calibration.npz"
WORLD_FRAME_FILE = "bingo_world_frame_iphone.npz"
MODEL_PATH = "yolov8_model/weights/best.pt"

# ------------------------------------------------------------
# Camera order — MUST be the same order used during calibration
# ------------------------------------------------------------

DEFAULT_CAM0 = 3     # Native Continuity iPhone
DEFAULT_CAM1 = 1     # OBS Virtual Camera / second iPhone

CAMERA0_LABEL = "Cam 0 - Native iPhone"
CAMERA1_LABEL = "Cam 1 - OBS iPhone"

# ------------------------------------------------------------
# Camera settings
# ------------------------------------------------------------

REQ_WIDTH = 1280
REQ_HEIGHT = 720
REQ_FPS = 30

# ------------------------------------------------------------
# YOLO settings
# ------------------------------------------------------------

CONFIDENCE_THRESHOLD = 0.30

# Keep this fast for now.
# Raise to 480 or 640 only if the ball is missed frequently.
YOLO_IMGSZ = 320
YOLO_DEVICE = "mps"

# ------------------------------------------------------------
# Visualization settings
# ------------------------------------------------------------

DISPLAY_SCALE = 0.50

# Plot redraw rate. Lower value = more responsive but more CPU work.
# 0.05 means maximum 20 redraws/sec.
PLOT_REFRESH_SEC = 0.20

# Use 1 for immediate/raw movement.
# Use 3 later if you want a smoother dot.
SMOOTHING_WINDOW = 1

# Number of trail points shown.
TRAIL_LENGTH = 60

# If both-camera tracking disappears for this duration,
# insert a gap so trail segments do not connect across dropout.
LOST_TRACK_TIMEOUT_SEC = 0.35

# Keep red dot visible briefly during a detector dropout.
DOT_HOLD_SEC = 0.25

# ------------------------------------------------------------
# Basic geometric sanity limits
# ------------------------------------------------------------

MAX_DEPTH_M = 10.0

# ------------------------------------------------------------
# Plot bounds in centimeters
# Adjust later if your ball appears outside the visible plot.
# ------------------------------------------------------------

WORLD_X_LIMITS = (-150, 200)
WORLD_Y_LIMITS = (-150, 200)
HEIGHT_LIMITS = (-10, 160)

# ------------------------------------------------------------
# Large floor ChArUco board dimensions
#
# Origin is first internal ChArUco corner.
# Therefore board span = (squares - 1) * square length.
# ------------------------------------------------------------

SQUARES_X = 12
SQUARES_Y = 8
SQUARE_LENGTH_M = 0.044

BOARD_W_CM = (SQUARES_X - 1) * SQUARE_LENGTH_M * 100.0
BOARD_H_CM = (SQUARES_Y - 1) * SQUARE_LENGTH_M * 100.0


# ============================================================
# LOAD STEREO CALIBRATION
# ============================================================

try:
    cal = np.load(CALIBRATION_FILE)
except FileNotFoundError:
    raise SystemExit(
        f"ERROR: Cannot find '{CALIBRATION_FILE}'.\n"
        "Run the stereo ChArUco calibration first."
    )

K0 = cal["K0"]
dist0 = cal["dist0"]

K1 = cal["K1"]
dist1 = cal["dist1"]

# Stereo relationship:
# Point_cam1 = R_10 @ Point_cam0 + T_10
R_10 = cal["R"]
T_10 = cal["T"].reshape(3, 1)

CAL_SIZE = tuple(int(v) for v in cal["image_size"])
baseline_m = float(np.linalg.norm(T_10))


# ============================================================
# LOAD FLOOR / WORLD FRAME
# ============================================================

try:
    world = np.load(WORLD_FRAME_FILE)
except FileNotFoundError:
    raise SystemExit(
        f"ERROR: Cannot find '{WORLD_FRAME_FILE}'.\n"
        "Run define_world_frame.py first."
    )

# Point_cam1 = R_cam1_from_world @ Point_world + t_cam1_from_world
R_cam1_from_world = world["R_cam1_from_world"]
t_cam1_from_world = world["t_cam1_from_world"].reshape(3, 1)

# Point_world = R_world_from_cam1 @ (Point_cam1 - t_cam1_from_world)
R_world_from_cam1 = R_cam1_from_world.T

if "image_size" in world.files:
    world_size = tuple(int(v) for v in world["image_size"])

    if world_size != CAL_SIZE:
        raise SystemExit(
            f"World frame used {world_size}, but stereo calibration uses "
            f"{CAL_SIZE}. Recreate the world frame."
        )


print("\n================================================")
print(" BINgo Live 3D Floor-Frame Visualization")
print("================================================")
print(f"Stereo calibration: {CALIBRATION_FILE}")
print(f"World frame:        {WORLD_FRAME_FILE}")
print(f"Calibration size:   {CAL_SIZE[0]}x{CAL_SIZE[1]}")
print(f"Baseline:           {baseline_m:.3f} m")
print(f"YOLO model:         {MODEL_PATH}")
print(f"YOLO imgsz:         {YOLO_IMGSZ}")
print("================================================\n")


# ============================================================
# CAMERA FUNCTIONS
# ============================================================

def open_camera(index, name):
    """
    Open camera and verify actual delivered frame dimensions.

    cap.set() requests a mode but macOS/OBS may ignore it.
    The actual read frame is the only value that matters.
    """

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
        raise RuntimeError(f"{name}: could not read a frame")

    live_size = (frame.shape[1], frame.shape[0])

    print(
        f"{name}: index={index}, "
        f"actual frame={live_size[0]}x{live_size[1]}"
    )

    if live_size != CAL_SIZE:
        cap.release()
        raise RuntimeError(
            f"{name} delivers {live_size[0]}x{live_size[1]}, "
            f"but calibration uses {CAL_SIZE[0]}x{CAL_SIZE[1]}.\n"
            "Do not use different live resolution than calibration."
        )

    return cap


# ============================================================
# YOLO DETECTION
# ============================================================

def detect_ball_from_result(result):
    """
    Returns the highest-confidence YOLO detection:

        center_x, center_y, confidence, (x1, y1, x2, y2)

    Returns None if YOLO did not detect anything.
    """

    boxes = result.boxes

    if boxes is None or len(boxes) == 0:
        return None

    best = max(boxes, key=lambda box: float(box.conf[0]))

    confidence = float(best.conf[0])

    if confidence < CONFIDENCE_THRESHOLD:
        return None

    x1, y1, x2, y2 = best.xyxy[0].cpu().numpy().tolist()

    center_x = float((x1 + x2) / 2.0)
    center_y = float((y1 + y2) / 2.0)

    return (
        center_x,
        center_y,
        confidence,
        (int(x1), int(y1), int(x2), int(y2))
    )


def draw_detection(frame, detection, camera_name):
    """Draw YOLO box, selected center point, and confidence."""

    if detection is None:
        cv2.putText(
            frame,
            f"{camera_name}: NO BALL",
            (15, 32),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.70,
            (0, 0, 255),
            2
        )
        return

    center_x, center_y, confidence, (x1, y1, x2, y2) = detection

    cv2.rectangle(
        frame,
        (x1, y1),
        (x2, y2),
        (0, 255, 0),
        2
    )

    cv2.circle(
        frame,
        (int(center_x), int(center_y)),
        6,
        (0, 0, 255),
        -1
    )

    cv2.putText(
        frame,
        f"{camera_name}: BALL conf={confidence:.2f}",
        (15, 32),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.60,
        (0, 255, 0),
        2
    )


# ============================================================
# STEREO TRIANGULATION
# ============================================================

def triangulate_ball(det0, det1):
    """
    Triangulate two YOLO box centers.

    Returns:
        X, Y, Z in Camera-0 coordinates, meters.
    """

    pixel0 = np.array(
        [[[det0[0], det0[1]]]],
        dtype=np.float32
    )

    pixel1 = np.array(
        [[[det1[0], det1[1]]]],
        dtype=np.float32
    )

    # Correct lens distortion and map pixels to normalized camera rays.
    normalized0 = cv2.undistortPoints(
        pixel0,
        K0,
        dist0
    ).reshape(2, 1)

    normalized1 = cv2.undistortPoints(
        pixel1,
        K1,
        dist1
    ).reshape(2, 1)

    # Projection matrices for normalized image coordinates.
    P0 = np.hstack((np.eye(3), np.zeros((3, 1))))
    P1 = np.hstack((R_10, T_10))

    homogeneous = cv2.triangulatePoints(
        P0,
        P1,
        normalized0,
        normalized1
    )

    w = float(homogeneous[3, 0])

    if abs(w) < 1e-10:
        raise ValueError("Invalid homogeneous triangulation coordinate.")

    xyz = homogeneous[:3, 0] / w

    if not np.all(np.isfinite(xyz)):
        raise ValueError("Non-finite triangulated point.")

    return (
        float(xyz[0]),
        float(xyz[1]),
        float(xyz[2])
    )


def camera0_to_floor_world_cm(x0, y0, z0):
    """
    Convert Camera-0 point to floor/world coordinates.

    Camera 0 -> Camera 1 -> ChArUco floor/world frame.

    Returns:
        X_floor_cm, Y_floor_cm, height_above_floor_cm

    Native ChArUco Z points into floor, so height = -Z.
    """

    point_cam0 = np.array(
        [[x0], [y0], [z0]],
        dtype=np.float64
    )

    # Convert Camera 0 point into Camera 1 frame.
    point_cam1 = R_10 @ point_cam0 + T_10

    # Convert Camera 1 point into floor/world frame.
    point_world = R_world_from_cam1 @ (
        point_cam1 - t_cam1_from_world
    )

    x_cm = float(point_world[0, 0] * 100.0)
    y_cm = float(point_world[1, 0] * 100.0)

    # Negative sign makes physical upward height positive.
    height_cm = float(-point_world[2, 0] * 100.0)

    return x_cm, y_cm, height_cm


# ============================================================
# PLOT SETUP
# ============================================================

running = True


def setup_plot():
    """Create 3D, top-view, and height-vs-time plots."""

    plt.ion()

    fig = plt.figure(figsize=(15, 7))

    empty_3d = np.empty(0, dtype=float)

    board_x = np.asarray([0, BOARD_W_CM, BOARD_W_CM, 0, 0], dtype=float)
    board_y = np.asarray([0, 0, BOARD_H_CM, BOARD_H_CM, 0], dtype=float)
    board_z = np.zeros(5, dtype=float)

    # --------------------------------------------------------
    # Left: 3D world view
    # --------------------------------------------------------

    ax3d = fig.add_subplot(1, 2, 1, projection="3d")

    ax3d.set_title("BINgo — Live 3D Ball Position")
    ax3d.set_xlabel("Floor X (cm)")
    ax3d.set_ylabel("Floor Y (cm)")
    ax3d.set_zlabel("Height above floor (cm)")

    ax3d.set_xlim(*WORLD_X_LIMITS)
    ax3d.set_ylim(*WORLD_Y_LIMITS)
    ax3d.set_zlim(*HEIGHT_LIMITS)
    ax3d.set_box_aspect((1.0, 1.0, 0.6))

    ax3d.plot(
        board_x,
        board_y,
        board_z,
        color="green",
        linewidth=2
    )

    ball_3d, = ax3d.plot(
        empty_3d,
        empty_3d,
        empty_3d,
        "ro",
        markersize=10
    )

    trail_3d, = ax3d.plot(
        empty_3d,
        empty_3d,
        empty_3d,
        "b-",
        linewidth=2,
        alpha=0.75
    )


    info_text = ax3d.text2D(
        0.03,
        0.95,
        "Waiting for ball in both cameras...",
        transform=ax3d.transAxes,
        fontsize=10,
        va="top",
        bbox=dict(
            facecolor="white",
            alpha=0.85,
            edgecolor="gray"
        )
    )

    # --------------------------------------------------------
    # Top right: floor X-Y view
    # --------------------------------------------------------

    ax_top = fig.add_subplot(2, 2, 2)

    ax_top.set_title("Top View — Floor Position")
    ax_top.set_xlabel("Floor X (cm)")
    ax_top.set_ylabel("Floor Y (cm)")
    ax_top.set_xlim(*WORLD_X_LIMITS)
    ax_top.set_ylim(*WORLD_Y_LIMITS)
    ax_top.set_aspect("equal", adjustable="box")
    ax_top.grid(True, alpha=0.3)

    ax_top.plot(
        board_x,
        board_y,
        color="green",
        linewidth=2
    )

    ball_top, = ax_top.plot(
        [],
        [],
        "ro",
        markersize=9
    )

    trail_top, = ax_top.plot(
        [],
        [],
        "b-",
        linewidth=2,
        alpha=0.75
    )

    # --------------------------------------------------------
    # Bottom right: ball height over time
    # --------------------------------------------------------

    ax_height = fig.add_subplot(2, 2, 4)

    ax_height.set_title("Ball Height vs Time")
    ax_height.set_xlabel("Time since tracking began (s)")
    ax_height.set_ylabel("Height above floor (cm)")
    ax_height.set_ylim(*HEIGHT_LIMITS)
    ax_height.grid(True, alpha=0.3)

    height_line, = ax_height.plot(
        [],
        [],
        "r-",
        linewidth=2
    )

    plt.tight_layout()
    plt.show(block=False)

    return (
        fig,
        ax_height,
        ball_3d,
        trail_3d,
        ball_top,
        trail_top,
        height_line,
        info_text
    )


# ============================================================
# MAIN
# ============================================================

def main():
    global running

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--cam0",
        type=int,
        default=DEFAULT_CAM0,
        help="Camera 0: native Continuity iPhone"
    )

    parser.add_argument(
        "--cam1",
        type=int,
        default=DEFAULT_CAM1,
        help="Camera 1: OBS Virtual Camera iPhone"
    )

    args = parser.parse_args()

    cap0 = None
    cap1 = None

    try:
        print("Loading YOLO model...")
        model = YOLO(MODEL_PATH)

        cap0 = open_camera(args.cam0, CAMERA0_LABEL)
        cap1 = open_camera(args.cam1, CAMERA1_LABEL)

        (
            fig,
            ax_height,
            ball_3d,
            trail_3d,
            ball_top,
            trail_top,
            height_line,
            info_text
        ) = setup_plot()

        # Smoothing history only.
        # No aggressive velocity/outlier filters in this baseline viewer.
        raw_history = deque(maxlen=SMOOTHING_WINDOW)

        # Display trail data.
        trail = deque(maxlen=TRAIL_LENGTH)
        timestamps = deque(maxlen=TRAIL_LENGTH)

        start_time = time.time()
        last_loop_time = start_time
        last_plot_time = 0.0
        last_valid_time = None

        loop_fps = 0.0
        trail_gap_added = False

        def clear_all():
            """Clear visualization history."""

            nonlocal last_valid_time
            nonlocal trail_gap_added

            raw_history.clear()
            trail.clear()
            timestamps.clear()

            last_valid_time = None
            trail_gap_added = False

            empty = np.empty(0, dtype=float)

            ball_3d.set_data_3d((empty, empty, empty))
            trail_3d.set_data_3d((empty, empty, empty))

            ball_top.set_data([], [])
            trail_top.set_data([], [])
            height_line.set_data([], [])

            info_text.set_text("Trail cleared.")

            print("\nTrail cleared.")

        def on_plot_key(event):
            global running

            if event.key == "q":
                running = False

            elif event.key == "c":
                clear_all()

        fig.canvas.mpl_connect(
            "key_press_event",
            on_plot_key
        )

        print("\n================================================")
        print("Live 3D visualization running.")
        print("Q = quit | C = clear trail")
        print("================================================\n")

        while running and plt.fignum_exists(fig.number):

            # Grab both first. This is not true hardware sync,
            # but is better than sequential cap.read() calls.
            ok0 = cap0.grab()
            ok1 = cap1.grab()

            if ok0:
                ok0, frame0 = cap0.retrieve()

            if ok1:
                ok1, frame1 = cap1.retrieve()

            if not ok0 or not ok1:
                print("Could not read one or both camera streams.")
                break

            # Run YOLO as a batch over both camera images.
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

            now = time.time()

            dt = now - last_loop_time
            last_loop_time = now

            if dt > 0:
                loop_fps = 0.9 * loop_fps + 0.1 * (1.0 / dt)

            message_lines = []
            display_color = (0, 165, 255)
            valid_point = False

            if det0 is not None and det1 is not None:
                try:
                    x_cam, y_cam, z_cam = triangulate_ball(det0, det1)

                    if z_cam <= 0 or z_cam > MAX_DEPTH_M:
                        message_lines = [
                            "Triangulation rejected",
                            f"Camera depth = {z_cam:.2f} m"
                        ]
                        display_color = (0, 0, 255)

                    else:
                        # Smooth only for display.
                        raw_history.append([x_cam, y_cam, z_cam])

                        x_s, y_s, z_s = np.mean(
                            np.asarray(raw_history),
                            axis=0
                        )

                        x_floor, y_floor, height = (
                            camera0_to_floor_world_cm(
                                x_s,
                                y_s,
                                z_s
                            )
                        )

                        valid_point = True
                        last_valid_time = now
                        trail_gap_added = False

                        # Update red dot immediately.
                        ball_3d.set_data_3d(
                            np.asarray([x_floor], dtype=float),
                            np.asarray([y_floor], dtype=float),
                            np.asarray([height], dtype=float)
                        )

                        ball_top.set_data(
                            np.asarray([x_floor], dtype=float),
                            np.asarray([y_floor], dtype=float)
                        )

                        # Add a point to displayed trail.
                        trail.append((x_floor, y_floor, height))
                        timestamps.append(now - start_time)

                        if len(trail) > 1:
                            tx, ty, tz = zip(*trail)

                            # Matplotlib 3D on macOS needs NumPy arrays, not tuples.
                            tx = np.asarray(tx, dtype=float)
                            ty = np.asarray(ty, dtype=float)
                            tz = np.asarray(tz, dtype=float)
                            ts = np.asarray(timestamps, dtype=float)

                            trail_3d.set_data_3d((tx, ty, tz))

                            trail_top.set_data(tx, ty)

                            height_line.set_data(ts, tz)

                            if len(timestamps) > 1:
                                ax_height.set_xlim(
                                    max(0, timestamps[0] - 0.5),
                                    timestamps[-1] + 0.5
                                )

                        info_text.set_text(
                            "BALL — FLOOR FRAME\n"
                            f"X = {x_floor:+.1f} cm\n"
                            f"Y = {y_floor:+.1f} cm\n"
                            f"Height = {height:+.1f} cm\n"
                            f"Pipeline FPS = {loop_fps:.1f}"
                        )

                        message_lines = [
                            "BALL — FLOOR FRAME",
                            f"X={x_floor:+.1f} cm | "
                            f"Y={y_floor:+.1f} cm",
                            f"Height={height:+.1f} cm",
                            f"FPS={loop_fps:.1f}"
                        ]

                        display_color = (0, 255, 0)

                        print(
                            f"\rFLOOR XYZ: "
                            f"X={x_floor:+.1f} cm | "
                            f"Y={y_floor:+.1f} cm | "
                            f"H={height:+.1f} cm",
                            end="",
                            flush=True
                        )

                except (
                    cv2.error,
                    ValueError,
                    np.linalg.LinAlgError
                ) as error:

                    message_lines = [
                        "Triangulation error",
                        str(error)[:70]
                    ]

                    display_color = (0, 0, 255)

            else:
                message_lines = [
                    "Waiting for ball in BOTH cameras..."
                ]

            # ------------------------------------------------
            # Basic dropout behavior:
            # - Keep dot briefly.
            # - Break blue trail after sustained loss.
            # ------------------------------------------------

            if not valid_point:
                time_since_valid = (
                    float("inf")
                    if last_valid_time is None
                    else now - last_valid_time
                )

                if time_since_valid > DOT_HOLD_SEC:
                    empty = np.empty(0, dtype=float)

                    ball_3d.set_data_3d((empty, empty, empty))
                    ball_top.set_data(empty, empty)

                if (
                    time_since_valid > LOST_TRACK_TIMEOUT_SEC
                    and trail
                    and not trail_gap_added
                ):
                    # NaN tells Matplotlib to break the blue line.
                    trail.append((np.nan, np.nan, np.nan))
                    timestamps.append(now - start_time)
                    trail_gap_added = True

                    # Do not average newly reacquired ball with old position.
                    raw_history.clear()

                info_text.set_text("\n".join(message_lines))

            # ------------------------------------------------
            # OpenCV camera-grid display
            # ------------------------------------------------

            for frame in (frame0, frame1):
                for i, line in enumerate(message_lines):
                    cv2.putText(
                        frame,
                        line,
                        (15, 65 + i * 26),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.52,
                        display_color,
                        2
                    )

                cv2.putText(
                    frame,
                    f"FPS: {loop_fps:.1f} | Q quit | C clear",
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
                "BINgo — Stereo YOLO Camera Grid",
                camera_grid
            )

            # Redraw plot frequently enough to feel responsive.
            if now - last_plot_time >= PLOT_REFRESH_SEC:
                fig.canvas.draw_idle()
                fig.canvas.flush_events()
                plt.pause(0.001)
                last_plot_time = now

            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):
                running = False

            elif key == ord("c"):
                clear_all()

    finally:
        if cap0 is not None:
            cap0.release()

        if cap1 is not None:
            cap1.release()

        cv2.destroyAllWindows()
        plt.close("all")

        print("\nLive 3D visualization stopped.")


if __name__ == "__main__":
    main()