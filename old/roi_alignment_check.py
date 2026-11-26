"""
BINgo - Dual-Camera ROI Alignment Check

Purpose:
    Help position iPhone 1 + iPhone 2 before stereo calibration.

It shows:
    - both live feeds (same display size, so the windows match)
    - ChArUco detection quality in each feed
    - whether the current board pose is safely visible in BOTH cameras
    - a yellow "safe image zone" guide in each camera view
    - the measured (real) FPS and the real stream resolution

IMPORTANT:
    This is a placement/overlap tool, not true metric ROI calculation.
    Exact floor ROI in meters is calculated AFTER stereo calibration.

Controls:
    Q = quit
"""

import cv2
import time
import argparse
import numpy as np


# ============================================================
# PRINTED CHARUCO BOARD SETTINGS
# ============================================================

SQUARES_X = 12
SQUARES_Y = 8

# Use actual physical measurements from the printed page.
SQUARE_LENGTH_M = 0.044
MARKER_LENGTH_M = 0.032

# A 12x8 ChArUco board has (12-1) * (8-1) = 77 internal corners.
TOTAL_CORNERS = (SQUARES_X - 1) * (SQUARES_Y - 1)

# Require at least this many corners in BOTH cameras for a strong shared pose.
# 40 (about half the board) is a reasonable starting point; adjust to taste.
MIN_CORNERS_GOOD = 40

# Safe-zone margin as a fraction of the frame size.
SAFE_MARGIN = 0.12

# Requested capture settings (macOS/AVFoundation may ignore some of these).
REQ_WIDTH = 1280
REQ_HEIGHT = 720
REQ_FPS = 30

# Both preview windows are shown at exactly this size.
DISPLAY_SIZE = (960, 540)

WIN0 = "BINgo ROI Check - iPhone 1"
WIN1 = "BINgo ROI Check - iPhone 2"


def create_detector():
    aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)

    board = cv2.aruco.CharucoBoard(
        (SQUARES_X, SQUARES_Y),
        SQUARE_LENGTH_M,
        MARKER_LENGTH_M,
        aruco_dict
    )

    charuco_params = cv2.aruco.CharucoParameters()
    detector_params = cv2.aruco.DetectorParameters()
    refine_params = cv2.aruco.RefineParameters()

    return cv2.aruco.CharucoDetector(
        board,
        charuco_params,
        detector_params,
        refine_params
    )


def open_camera(index, name):
    cap = cv2.VideoCapture(index, cv2.CAP_AVFOUNDATION)

    if not cap.isOpened():
        raise RuntimeError(f"Could not open {name} at OpenCV index {index}")

    # Keep these settings unchanged through calibration and live tracking.
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, REQ_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, REQ_HEIGHT)
    cap.set(cv2.CAP_PROP_FPS, REQ_FPS)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    time.sleep(1.0)

    # Grab one frame so we report the REAL delivered size,
    # not just what the driver claims.
    ok, frame = cap.read()
    if not ok:
        raise RuntimeError(f"{name}: opened, but could not read a frame")

    h, w = frame.shape[:2]
    fps = cap.get(cv2.CAP_PROP_FPS)

    print(
        f"{name}: index={index}, actual frame={w}x{h}, "
        f"driver-reported FPS={fps:.1f} (not always trustworthy)"
    )

    return cap, (w, h)


def detect_board(frame, detector):
    """
    Detect ChArUco board and draw detections on the frame.

    Returns:
        corner_count, board_bbox
    board_bbox = (xmin, ymin, xmax, ymax), or None.
    """
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    try:
        corners, ids, marker_corners, marker_ids = detector.detectBoard(gray)
    except cv2.error:
        return 0, None

    if marker_ids is not None and marker_corners is not None:
        try:
            cv2.aruco.drawDetectedMarkers(frame, marker_corners, marker_ids)
        except cv2.error:
            pass

    if corners is None or ids is None:
        return 0, None

    corners = np.asarray(corners).reshape(-1, 2)
    ids = np.asarray(ids).reshape(-1)

    valid_count = min(len(corners), len(ids))
    corners = corners[:valid_count]

    if valid_count == 0:
        return 0, None

    for point in corners:
        cv2.circle(frame, (int(point[0]), int(point[1])), 4, (0, 255, 0), -1)

    xmin = int(np.min(corners[:, 0]))
    ymin = int(np.min(corners[:, 1]))
    xmax = int(np.max(corners[:, 0]))
    ymax = int(np.max(corners[:, 1]))

    return valid_count, (xmin, ymin, xmax, ymax)


def board_is_in_safe_image_zone(bbox, frame_width, frame_height):
    """
    Checks whether the board is comfortably away from image edges.

    This is NOT the physical stereo ROI. It only prevents weak calibration
    images where the board is cropped or too close to the image edge.
    """
    if bbox is None:
        return False

    xmin, ymin, xmax, ymax = bbox

    margin_x = int(frame_width * SAFE_MARGIN)
    margin_y = int(frame_height * SAFE_MARGIN)

    return (
        xmin > margin_x
        and xmax < frame_width - margin_x
        and ymin > margin_y
        and ymax < frame_height - margin_y
    )


def draw_safe_zone(frame):
    """Draw a yellow safe-zone rectangle for calibration-board placement."""
    h, w = frame.shape[:2]

    margin_x = int(w * SAFE_MARGIN)
    margin_y = int(h * SAFE_MARGIN)

    cv2.rectangle(
        frame,
        (margin_x, margin_y),
        (w - margin_x, h - margin_y),
        (0, 255, 255),
        2
    )

    cv2.putText(
        frame,
        "Yellow box = safe board zone",
        (margin_x, max(margin_y - 10, 20)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (0, 255, 255),
        2
    )


def add_status(frame, name, corners, safe_zone, shared_valid, loop_fps):
    """Draw live status text."""

    if corners >= MIN_CORNERS_GOOD and safe_zone:
        local_status = "GOOD"
        local_color = (0, 255, 0)
    elif corners > 0:
        local_status = "BOARD PARTIAL / TOO CLOSE TO EDGE"
        local_color = (0, 165, 255)
    else:
        local_status = "NO BOARD"
        local_color = (0, 0, 255)

    if shared_valid:
        shared_status = "SHARED STEREO POSE: VALID"
        shared_color = (0, 255, 0)
    else:
        shared_status = "SHARED STEREO POSE: NOT READY"
        shared_color = (0, 165, 255)

    h, w = frame.shape[:2]

    cv2.putText(frame, f"{name}  ({w}x{h}, {loop_fps:.0f} FPS)",
                (15, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.75,
                (255, 255, 255), 2)

    cv2.putText(frame,
                f"ChArUco corners: {corners}/{TOTAL_CORNERS} "
                f"(need {MIN_CORNERS_GOOD}) | {local_status}",
                (15, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.55, local_color, 2)

    cv2.putText(frame, shared_status,
                (15, 92), cv2.FONT_HERSHEY_SIMPLEX, 0.55, shared_color, 2)

    cv2.putText(frame, "Move board through desired ROI. Q = quit.",
                (15, h - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.50,
                (255, 255, 255), 2)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cam0", type=int, default=0,
                        help="iPhone 1 OpenCV index")
    parser.add_argument("--cam1", type=int, default=2,
                        help="iPhone 2 OpenCV index")
    args = parser.parse_args()

    detector = create_detector()

    print("\n================================================")
    print(" BINgo Camera ROI Alignment Check")
    print("================================================")
    print("Move the ChArUco board through the proposed ROI.")
    print("A pose is good only when BOTH feeds say:")
    print(f"  ChArUco corners >= {MIN_CORNERS_GOOD} (of {TOTAL_CORNERS})")
    print("  SHARED STEREO POSE: VALID")
    print("================================================\n")

    cap0, size0 = open_camera(args.cam0, "iPhone 1")
    cap1, size1 = open_camera(args.cam1, "iPhone 2")

    if size0 != size1:
        print(
            f"\nWARNING: the cameras deliver different resolutions "
            f"({size0[0]}x{size0[1]} vs {size1[0]}x{size1[1]}).\n"
            "Stereo calibration needs identical resolution on both. "
            "Set them to match in OBS / the iPhone camera app.\n"
        )

    # Create, name and size the windows ONCE, using the same names as imshow.
    cv2.namedWindow(WIN0, cv2.WINDOW_NORMAL)
    cv2.namedWindow(WIN1, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WIN0, *DISPLAY_SIZE)
    cv2.resizeWindow(WIN1, *DISPLAY_SIZE)
    cv2.moveWindow(WIN0, 0, 40)
    cv2.moveWindow(WIN1, DISPLAY_SIZE[0] + 10, 40)

    # Measured FPS
    t_start = time.time()
    frame_count = 0
    loop_fps = 0.0
    warned_fps = False

    try:
        while True:
            # grab() both first, then retrieve(): keeps the two frames
            # closer in time than two back-to-back read() calls.
            ok0 = cap0.grab()
            ok1 = cap1.grab()
            if ok0:
                ok0, frame0 = cap0.retrieve()
            if ok1:
                ok1, frame1 = cap1.retrieve()

            if not ok0 or not ok1:
                print("Could not read one or both cameras.")
                break

            h0, w0 = frame0.shape[:2]
            h1, w1 = frame1.shape[:2]

            # Detect on the clean native-resolution frame, then draw overlays.
            corners0, bbox0 = detect_board(frame0, detector)
            corners1, bbox1 = detect_board(frame1, detector)

            draw_safe_zone(frame0)
            draw_safe_zone(frame1)

            safe0 = board_is_in_safe_image_zone(bbox0, w0, h0)
            safe1 = board_is_in_safe_image_zone(bbox1, w1, h1)

            shared_valid = (
                corners0 >= MIN_CORNERS_GOOD
                and corners1 >= MIN_CORNERS_GOOD
                and safe0
                and safe1
            )

            # FPS measurement (updated every second)
            frame_count += 1
            elapsed = time.time() - t_start
            if elapsed >= 1.0:
                loop_fps = frame_count / elapsed
                frame_count = 0
                t_start = time.time()
                if loop_fps > REQ_FPS * 1.5 and not warned_fps:
                    print(
                        f"NOTE: measured ~{loop_fps:.0f} FPS, above the "
                        f"{REQ_FPS} FPS you want. The source is delivering "
                        "that rate; fix it in OBS (Settings > Video, the "
                        "source's Properties, then restart Virtual Camera)."
                    )
                    warned_fps = True

            add_status(frame0, "iPhone 1 / Camera 0",
                       corners0, safe0, shared_valid, loop_fps)
            add_status(frame1, "iPhone 2 / Camera 1",
                       corners1, safe1, shared_valid, loop_fps)

            # Resize ONLY the display copies so both windows look identical.
            view0 = cv2.resize(frame0, DISPLAY_SIZE)
            view1 = cv2.resize(frame1, DISPLAY_SIZE)

            cv2.imshow(WIN0, view0)
            cv2.imshow(WIN1, view1)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:
        cap0.release()
        cap1.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()