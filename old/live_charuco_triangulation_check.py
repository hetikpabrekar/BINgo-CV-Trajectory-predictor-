"""
BINgo - Live ChArUco Stereo Triangulation Check

Purpose:
    Validates the saved stereo calibration before using YOLO.

It:
    - opens both cameras
    - checks the live resolution matches the calibration
    - detects the ChArUco board in both feeds
    - finds matching ChArUco corner IDs
    - triangulates the matching corners in 3D
    - compares them to the known board geometry (solvePnP reference)
    - reports average corner spacing vs the true square size

Controls:
    Q = quit

IMPORTANT:
    Do not move either iPhone after calibration.
    Hold the board still: the cameras are not hardware-synced.
"""

import cv2
import numpy as np
import time
import argparse


# ============================================================
# FILE / BOARD SETTINGS
# ============================================================

CALIBRATION_FILE = "stereo_charuco_calibration.npz"

SQUARES_X = 12
SQUARES_Y = 8
SQUARE_LENGTH_M = 0.044
MARKER_LENGTH_M = 0.032

# Must match the capture and calibration scripts.
REQ_WIDTH = 1280
REQ_HEIGHT = 720
REQ_FPS = 30

# Mean 3D error (mm) below which the status turns green.
PASS_MEAN_ERROR_MM = 20

MIN_SHARED = 35
DISPLAY_SIZE = (960, 540)

WIN0 = "BINgo Check - iPhone 1 / Camera 0"
WIN1 = "BINgo Check - iPhone 2 / Camera 1"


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
CAL_SIZE = tuple(int(v) for v in cal["image_size"])

print("\n================================================")
print(" BINgo Live ChArUco Triangulation Check")
print("================================================")
print(f"Loaded: {CALIBRATION_FILE}")
print(f"Calibration image size: {CAL_SIZE[0]}x{CAL_SIZE[1]}")
print(f"Calibrated baseline: {np.linalg.norm(T):.4f} m")
print("================================================\n")


# ============================================================
# CREATE CHARUCO BOARD / DETECTOR
# ============================================================

aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)

board = cv2.aruco.CharucoBoard(
    (SQUARES_X, SQUARES_Y),
    SQUARE_LENGTH_M,
    MARKER_LENGTH_M,
    aruco_dict
)

charuco_detector = cv2.aruco.CharucoDetector(
    board,
    cv2.aruco.CharucoParameters(),
    cv2.aruco.DetectorParameters(),
    cv2.aruco.RefineParameters()
)

# Known 3D coordinates of every ChArUco corner on the board.
board_points = np.asarray(
    board.getChessboardCorners(),
    dtype=np.float32
).reshape(-1, 3)

N_COLS = SQUARES_X - 1   # internal corners per row


def open_camera(index, name):
    cap = cv2.VideoCapture(index, cv2.CAP_AVFOUNDATION)

    if not cap.isOpened():
        raise RuntimeError(f"Could not open {name} at index {index}")

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, REQ_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, REQ_HEIGHT)
    cap.set(cv2.CAP_PROP_FPS, REQ_FPS)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    time.sleep(1)

    # Read a real frame: cap.get() can just echo the requested values.
    ok, frame = cap.read()
    if not ok:
        raise RuntimeError(f"{name}: could not read a frame")

    live_size = (frame.shape[1], frame.shape[0])
    print(f"{name}: index={index}, actual frame={live_size[0]}x{live_size[1]}")

    if live_size != CAL_SIZE:
        cap.release()
        raise RuntimeError(
            f"{name} is delivering {live_size[0]}x{live_size[1]}, but the "
            f"calibration is for {CAL_SIZE[0]}x{CAL_SIZE[1]}. "
            "Results would be wrong."
        )

    return cap


def detect_charuco(frame):
    """
    Returns:
        corners : Nx2 image pixels
        ids     : N ChArUco IDs
    """
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    try:
        corners, ids, marker_corners, marker_ids = (
            charuco_detector.detectBoard(gray)
        )
    except cv2.error:
        return None, None

    if marker_ids is not None and marker_corners is not None:
        try:
            cv2.aruco.drawDetectedMarkers(frame, marker_corners, marker_ids)
        except cv2.error:
            pass

    if corners is None or ids is None:
        return None, None

    corners = np.asarray(corners, dtype=np.float32).reshape(-1, 2)
    ids = np.asarray(ids, dtype=np.int32).reshape(-1)

    n = min(len(corners), len(ids))
    corners = corners[:n]
    ids = ids[:n]

    for point in corners:
        cv2.circle(frame, (int(point[0]), int(point[1])), 4, (0, 255, 0), -1)

    if n < MIN_SHARED:
        return None, None

    return corners, ids


def triangulate_shared_corners(corners0, ids0, corners1, ids1):
    """
    Triangulate matching board corners.
    Output points are in Camera 0 (iPhone 1) coordinates, in meters.
    """
    shared_ids = np.intersect1d(ids0, ids1)

    if len(shared_ids) < MIN_SHARED:
        return None, None

    idx0 = [int(np.where(ids0 == cid)[0][0]) for cid in shared_ids]
    idx1 = [int(np.where(ids1 == cid)[0][0]) for cid in shared_ids]

    points0 = corners0[idx0].reshape(-1, 1, 2)
    points1 = corners1[idx1].reshape(-1, 1, 2)

    # Undistort to normalized image coordinates.
    norm0 = cv2.undistortPoints(points0, K0, dist0).reshape(-1, 2)
    norm1 = cv2.undistortPoints(points1, K1, dist1).reshape(-1, 2)

    P0_normalized = np.hstack((np.eye(3), np.zeros((3, 1))))
    P1_normalized = np.hstack((R, T))

    homogeneous = cv2.triangulatePoints(
        P0_normalized, P1_normalized, norm0.T, norm1.T
    )

    xyz = (homogeneous[:3] / homogeneous[3]).T

    return shared_ids, xyz


def expected_corner_positions_in_camera0(corners0, ids0, shared_ids):
    """
    Use solvePnP to estimate the board pose in Camera 0, then transform the
    known board-corner coordinates into Camera 0 coordinates.
    """
    object_points = board_points[ids0].reshape(-1, 1, 3)
    image_points = corners0.reshape(-1, 1, 2)

    success, rvec, tvec = cv2.solvePnP(
        object_points,
        image_points,
        K0,
        dist0,
        flags=cv2.SOLVEPNP_ITERATIVE
    )

    if not success:
        return None

    R_board, _ = cv2.Rodrigues(rvec)
    expected_board_points = board_points[shared_ids]

    return (R_board @ expected_board_points.T).T + tvec.reshape(1, 3)


def average_corner_spacing_mm(shared_ids, triangulated):
    """Mean distance between adjacent triangulated corners (true = 44 mm)."""
    lookup = {int(i): p for i, p in zip(shared_ids, triangulated)}
    gaps = []

    for cid, p in lookup.items():
        # Horizontal neighbor (skip wrap-around to the next row)
        nid = cid + 1
        if nid in lookup and nid % N_COLS != 0:
            gaps.append(np.linalg.norm(p - lookup[nid]) * 1000)

        # Vertical neighbor
        nid = cid + N_COLS
        if nid in lookup:
            gaps.append(np.linalg.norm(p - lookup[nid]) * 1000)

    return float(np.mean(gaps)) if gaps else float("nan")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cam0", type=int, default=0,
                        help="iPhone 1 OpenCV index")
    parser.add_argument("--cam1", type=int, default=2,
                        help="iPhone 2 OpenCV index")
    args = parser.parse_args()

    cap0 = open_camera(args.cam0, "iPhone 1 / Camera 0")
    try:
        cap1 = open_camera(args.cam1, "iPhone 2 / Camera 1")
    except Exception:
        cap0.release()
        raise

    cv2.namedWindow(WIN0, cv2.WINDOW_NORMAL)
    cv2.namedWindow(WIN1, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WIN0, *DISPLAY_SIZE)
    cv2.resizeWindow(WIN1, *DISPLAY_SIZE)
    cv2.moveWindow(WIN0, 0, 40)
    cv2.moveWindow(WIN1, DISPLAY_SIZE[0] + 10, 40)

    print("\nHold the ChArUco board in the shared camera view.")
    print("Keep the complete board visible and STILL in both feeds.")
    print("Test near, far, left, right, and tilted.")
    print("Press Q in either window to quit.\n")

    try:
        while True:
            # grab both first so the frames are as close in time as possible
            ok0 = cap0.grab()
            ok1 = cap1.grab()
            if ok0:
                ok0, frame0 = cap0.retrieve()
            if ok1:
                ok1, frame1 = cap1.retrieve()

            if not ok0 or not ok1:
                print("Could not read one or both camera streams.")
                break

            corners0, ids0 = detect_charuco(frame0)
            corners1, ids1 = detect_charuco(frame1)

            message = "Waiting for board in both cameras..."
            color = (0, 165, 255)

            if corners0 is not None and corners1 is not None:
                shared_ids, triangulated = triangulate_shared_corners(
                    corners0, ids0, corners1, ids1
                )

                if shared_ids is not None:
                    expected = expected_corner_positions_in_camera0(
                        corners0, ids0, shared_ids
                    )

                    if expected is not None:
                        errors_m = np.linalg.norm(triangulated - expected,
                                                  axis=1)

                        mean_error_mm = np.mean(errors_m) * 1000
                        max_error_mm = np.max(errors_m) * 1000
                        spacing_mm = average_corner_spacing_mm(
                            shared_ids, triangulated
                        )
                        center = np.mean(triangulated, axis=0)

                        message = (
                            f"Shared corners: {len(shared_ids)} | "
                            f"Mean 3D error: {mean_error_mm:.1f} mm | "
                            f"Max: {max_error_mm:.1f} mm\n"
                            f"Avg corner spacing: {spacing_mm:.1f} mm "
                            f"(true {SQUARE_LENGTH_M * 1000:.1f})\n"
                            f"Board center in Cam0 frame: "
                            f"X={center[0]:.2f} m, "
                            f"Y={center[1]:.2f} m, "
                            f"Z={center[2]:.2f} m"
                        )

                        color = ((0, 255, 0)
                                 if mean_error_mm < PASS_MEAN_ERROR_MM
                                 else (0, 165, 255))

            for frame, camera_name in [
                (frame0, "iPhone 1 / Camera 0"),
                (frame1, "iPhone 2 / Camera 1"),
            ]:
                cv2.putText(frame, camera_name, (15, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                            (255, 255, 255), 2)

                for i, line in enumerate(message.split("\n")):
                    cv2.putText(frame, line, (15, 65 + i * 28),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.52, color, 2)

                cv2.putText(frame, "Q = quit", (15, frame.shape[0] - 15),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                            (255, 255, 255), 2)

            cv2.imshow(WIN0, cv2.resize(frame0, DISPLAY_SIZE))
            cv2.imshow(WIN1, cv2.resize(frame1, DISPLAY_SIZE))

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:
        cap0.release()
        cap1.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()