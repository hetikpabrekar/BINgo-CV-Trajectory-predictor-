"""
BINgo - Dual Camera + ChArUco Check

Purpose:
- Open both camera streams
- Measure the REAL delivered resolution and FPS of each camera
- Detect the printed ChArUco board in each stream

Controls:
    Q = quit

Usage:
    python check.py --list              # find working camera indices
    python check.py --cam0 0 --cam1 2

Requires OpenCV >= 4.7 (CharucoDetector API).
"""

import cv2
import time
import argparse


# ============================================================
# PRINTED BOARD SETTINGS (same as the ROI script)
# ============================================================

SQUARES_X = 12
SQUARES_Y = 8
SQUARE_LENGTH_M = 0.044
MARKER_LENGTH_M = 0.032

TOTAL_CORNERS = (SQUARES_X - 1) * (SQUARES_Y - 1)   # 77
MIN_CORNERS_GOOD = 40

# Keep identical to the ROI script and to calibration.
REQ_WIDTH = 1280
REQ_HEIGHT = 720
REQ_FPS = 30

DISPLAY_SIZE = (800, 450)   # per-camera size in the combined preview


def create_detector():
    aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    board = cv2.aruco.CharucoBoard(
        (SQUARES_X, SQUARES_Y),
        SQUARE_LENGTH_M,
        MARKER_LENGTH_M,
        aruco_dict
    )
    return cv2.aruco.CharucoDetector(
        board,
        cv2.aruco.CharucoParameters(),
        cv2.aruco.DetectorParameters(),
        cv2.aruco.RefineParameters()
    )


def list_cameras(max_index=6):
    """Probe indices and print what each one actually delivers."""
    print("Probing camera indices...")
    for i in range(max_index):
        cap = cv2.VideoCapture(i, cv2.CAP_AVFOUNDATION)
        if cap.isOpened():
            time.sleep(0.5)
            ok, frame = cap.read()
            if ok:
                h, w = frame.shape[:2]
                print(f"  index {i}: OK, {w}x{h}")
            else:
                print(f"  index {i}: opened but no frame")
        cap.release()


def open_camera(index, name):
    cap = cv2.VideoCapture(index, cv2.CAP_AVFOUNDATION)

    if not cap.isOpened():
        print(f"Could not open {name} at index {index}.")
        return None, None

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, REQ_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, REQ_HEIGHT)
    cap.set(cv2.CAP_PROP_FPS, REQ_FPS)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    time.sleep(1.0)

    # Read a real frame: this is the actual delivered size.
    ok, frame = cap.read()
    if not ok:
        print(f"{name}: opened but could not read a frame.")
        cap.release()
        return None, None

    h, w = frame.shape[:2]
    print(f"{name}: index={index}, actual frame={w}x{h}")
    return cap, (w, h)


def measure_camera_fps(cap, name, seconds=3.0):
    """
    Measure real delivered FPS with NO detection running.
    Frames arrive at the source's rate, so this shows what the
    camera / OBS Virtual Camera is really sending.
    """
    for _ in range(5):          # discard warm-up frames
        cap.read()

    count = 0
    start = time.time()
    while time.time() - start < seconds:
        ok, _ = cap.read()
        if ok:
            count += 1

    fps = count / (time.time() - start)
    print(f"{name}: measured delivered FPS = {fps:.1f}")
    return fps


def draw_charuco_detection(frame, detector):
    """Detect and draw ArUco markers + ChArUco corners."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    marker_count = 0
    charuco_count = 0

    try:
        charuco_corners, charuco_ids, marker_corners, marker_ids = (
            detector.detectBoard(gray)
        )

        if marker_ids is not None and len(marker_ids) > 0:
            marker_count = len(marker_ids)
            cv2.aruco.drawDetectedMarkers(frame, marker_corners, marker_ids)

        if charuco_ids is not None and len(charuco_ids) > 0:
            charuco_count = len(charuco_ids)
            cv2.aruco.drawDetectedCornersCharuco(
                frame, charuco_corners, charuco_ids, (0, 255, 0)
            )

    except cv2.error:
        pass    # no board in view; don't spam the console every frame

    return marker_count, charuco_count


def label(img, name, size, markers, corners, loop_fps):
    """Draw status text AFTER resizing so it is readable."""
    color = (0, 255, 0) if corners >= MIN_CORNERS_GOOD else (0, 165, 255)

    cv2.putText(img, f"{name}  ({size[0]}x{size[1]})",
                (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                (255, 255, 255), 2)
    cv2.putText(img, f"markers: {markers} | corners: {corners}/{TOTAL_CORNERS}"
                     f" (need {MIN_CORNERS_GOOD})",
                (12, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    cv2.putText(img, f"Loop FPS (both cams + detection): {loop_fps:.1f}",
                (12, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                (255, 255, 255), 1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cam0", type=int, default=0,
                        help="iPhone 1 OpenCV index")
    parser.add_argument("--cam1", type=int, default=2,
                        help="iPhone 2 OpenCV index")
    parser.add_argument("--list", action="store_true",
                        help="probe camera indices and exit")
    args = parser.parse_args()

    if args.list:
        list_cameras()
        return

    detector = create_detector()

    print("\n==============================================")
    print(" BINgo Dual Camera + ChArUco Check")
    print("==============================================")
    print(f"Board: {SQUARES_X} x {SQUARES_Y} squares "
          f"({TOTAL_CORNERS} internal corners)")
    print(f"Square: {SQUARE_LENGTH_M * 100:.1f} cm | "
          f"Marker: {MARKER_LENGTH_M * 100:.1f} cm")
    print("==============================================\n")

    cap0, size0 = open_camera(args.cam0, "iPhone 1")
    cap1, size1 = open_camera(args.cam1, "iPhone 2")

    if cap0 is None or cap1 is None:
        if cap0 is not None:
            cap0.release()
        if cap1 is not None:
            cap1.release()
        raise SystemExit(
            "\nCould not open both cameras. "
            "Run with --list to find working indices."
        )

    if size0 != size1:
        print(f"\nWARNING: resolutions differ ({size0} vs {size1}). "
              "Stereo calibration needs identical resolution.\n")

    # Real delivered FPS, measured without detection load.
    fps_a = measure_camera_fps(cap0, "iPhone 1")
    fps_b = measure_camera_fps(cap1, "iPhone 2")
    if max(fps_a, fps_b) > REQ_FPS * 1.5:
        print(f"\nNOTE: a source delivers well above {REQ_FPS} FPS. "
              "OpenCV can't change this on macOS; fix it in OBS "
              "(Settings > Video FPS, the source's Properties > Custom "
              "frame rate, then restart the Virtual Camera).\n")

    print("\nShow the printed ChArUco board to both cameras.")
    print("Press Q in the preview window to quit.\n")

    loop_fps = 0.0
    last = time.time()

    try:
        while True:
            ok0 = cap0.grab()
            ok1 = cap1.grab()
            if ok0:
                ok0, frame0 = cap0.retrieve()
            if ok1:
                ok1, frame1 = cap1.retrieve()

            if not ok0 or not ok1:
                print("Could not read one or both camera frames.")
                break

            now = time.time()
            dt = now - last
            last = now
            if dt > 0:
                # Smoothed so the number doesn't jitter.
                loop_fps = 0.9 * loop_fps + 0.1 * (1.0 / dt)

            m0, c0 = draw_charuco_detection(frame0, detector)
            m1, c1 = draw_charuco_detection(frame1, detector)

            small0 = cv2.resize(frame0, DISPLAY_SIZE)
            small1 = cv2.resize(frame1, DISPLAY_SIZE)

            label(small0, "iPhone 1", size0, m0, c0, loop_fps)
            label(small1, "iPhone 2", size1, m1, c1, loop_fps)

            cv2.imshow("BINgo - Dual iPhone Preview",
                       cv2.hconcat([small0, small1]))

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:
        cap0.release()
        cap1.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()