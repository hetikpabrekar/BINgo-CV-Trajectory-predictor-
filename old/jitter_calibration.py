import cv2
import numpy as np
import matplotlib.pyplot as plt
from collections import deque
from ultralytics import YOLO

# ============================================================
# SETTINGS
# ============================================================

MODEL_PATH = "yolov8_model/weights/best.pt"
CONF_THRESHOLD = 0.45

CAMERA_INDEX = 0

# Number of detections used for smoothing
SMOOTH_N = 5

# ------------------------------------------------------------
# 3 x 2 CALIBRATION GRID
#
# X = left/right
# Y = distance away from camera
#
# Units = meters
# ------------------------------------------------------------

CAL_POINTS = [
    (0.0, 0.0),
    (0.5, 0.0),

    (0.0, 0.5),
    (0.5, 0.5),

    (0.0, 1.0),
    (0.5, 1.0),
]

# ============================================================
# LOAD MODEL
# ============================================================

model = YOLO(MODEL_PATH)

cap = cv2.VideoCapture(CAMERA_INDEX)

if not cap.isOpened():
    print("ERROR: Could not open camera.")
    exit()

# ============================================================
# STATE
# ============================================================

mode = "normal"

raw_positions = []
smooth_positions = []

smooth_buffer = deque(maxlen=SMOOTH_N)

# Calibration data
cal_pixel_points = []
cal_real_points = []

cal_index = 0
homography = None

# ============================================================
# MATPLOTLIB SETUP
# ============================================================

plt.ion()

fig = plt.figure(figsize=(8, 6))
ax = fig.add_subplot(111)

ax.set_title("BINgo 2D Floor Position")
ax.set_xlabel("X position (m)")
ax.set_ylabel("Y position (m)")

ax.set_xlim(-0.2, 0.8)
ax.set_ylim(-0.2, 1.2)

ax.grid(True)

estimated_plot, = ax.plot(
    [],
    [],
    "bo-",
    label="Estimated position"
)

calibration_plot, = ax.plot(
    [],
    [],
    "rx",
    markersize=10,
    markeredgewidth=2,
    label="Calibration points"
)

ax.legend()

# ============================================================
# FUNCTIONS
# ============================================================

def detect_object(frame):

    results = model(
        frame,
        conf=CONF_THRESHOLD,
        verbose=False
    )

    best_detection = None
    best_conf = 0

    for result in results:

        if result.boxes is None:
            continue

        for box in result.boxes:

            conf = float(box.conf[0])

            if conf > best_conf:

                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()

                cx = (x1 + x2) / 2
                cy = (y1 + y2) / 2

                best_detection = (cx, cy, conf)
                best_conf = conf

    return best_detection


def pixel_to_world(pixel_point):

    global homography

    if homography is None:
        return None

    point = np.array(
        [[pixel_point]],
        dtype=np.float32
    )

    world_point = cv2.perspectiveTransform(
        point,
        homography
    )

    X = world_point[0][0][0]
    Y = world_point[0][0][1]

    return X, Y


def update_plot(X, Y):

    if X is None or Y is None:
        return

    estimated_plot.set_data([X], [Y])

    ax.set_title(
        f"BINgo 2D Position   X = {X:.3f} m   Y = {Y:.3f} m"
    )

    fig.canvas.draw()
    fig.canvas.flush_events()


# ============================================================
# MAIN LOOP
# ============================================================

print("\n============================================")
print(" BINgo JITTER + 2D CALIBRATION")
print("============================================")

print("\nControls:")
print("J = Jitter test")
print("C = Calibration mode")
print("SPACE = Record calibration point")
print("H = Calculate homography")
print("V = Validation / live 2D position")
print("R = Reset calibration")
print("Q = Quit")

print("\nCalibration points:")

for i, point in enumerate(CAL_POINTS):
    print(f"{i+1}: X={point[0]:.1f} m, Y={point[1]:.1f} m")


while True:

    ret, frame = cap.read()

    if not ret:
        print("Camera frame failed.")
        break

    # --------------------------------------------------------
    # Flip image horizontally
    # --------------------------------------------------------

    frame = cv2.flip(frame, 1)

    # --------------------------------------------------------
    # Detection
    # --------------------------------------------------------

    detection = detect_object(frame)

    if detection is not None:

        cx, cy, conf = detection

        # Draw detection
        cv2.circle(
            frame,
            (int(cx), int(cy)),
            6,
            (0, 255, 0),
            -1
        )

        cv2.putText(
            frame,
            f"Conf: {conf:.2f}",
            (int(cx) + 10, int(cy)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2
        )

        # ----------------------------------------------------
        # SMOOTHING
        # ----------------------------------------------------

        smooth_buffer.append((cx, cy))

        smooth_x = np.mean(
            [p[0] for p in smooth_buffer]
        )

        smooth_y = np.mean(
            [p[1] for p in smooth_buffer]
        )

        raw_positions.append((cx, cy))
        smooth_positions.append(
            (smooth_x, smooth_y)
        )

        # ----------------------------------------------------
        # CALIBRATION MODE
        # ----------------------------------------------------

        if mode == "calibration":

            if cal_index < len(CAL_POINTS):

                X_real, Y_real = CAL_POINTS[cal_index]

                cv2.putText(
                    frame,
                    f"POINT {cal_index + 1}/{len(CAL_POINTS)}",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 255, 255),
                    2
                )

                cv2.putText(
                    frame,
                    f"Place object at X={X_real:.1f}, Y={Y_real:.1f}",
                    (20, 75),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (0, 255, 255),
                    2
                )

                cv2.putText(
                    frame,
                    "Press SPACE when ready",
                    (20, 110),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (0, 255, 255),
                    2
                )

            else:

                cv2.putText(
                    frame,
                    "All calibration points collected!",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 255, 0),
                    2
                )

                cv2.putText(
                    frame,
                    "Press H to calculate homography",
                    (20, 80),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 255),
                    2
                )

    # --------------------------------------------------------
    # LIVE VALIDATION MODE
    # --------------------------------------------------------

    if mode == "validation":

        if homography is not None and detection is not None:

            result = pixel_to_world(
                (smooth_x, smooth_y)
            )

            if result is not None:

                X_est, Y_est = result

                update_plot(
                    X_est,
                    Y_est
                )

                cv2.putText(
                    frame,
                    f"Estimated X = {X_est:.3f} m",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255, 255, 0),
                    2
                )

                cv2.putText(
                    frame,
                    f"Estimated Y = {Y_est:.3f} m",
                    (20, 75),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255, 255, 0),
                    2
                )

        cv2.putText(
            frame,
            "VALIDATION MODE",
            (20, 115),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

    # --------------------------------------------------------
    # GENERAL MODE DISPLAY
    # --------------------------------------------------------

    cv2.putText(
        frame,
        f"MODE: {mode.upper()}",
        (20, frame.shape[0] - 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2
    )

    # --------------------------------------------------------
    # SHOW CAMERA
    # --------------------------------------------------------

    cv2.imshow(
        "BINgo Camera",
        frame
    )

    key = cv2.waitKey(1) & 0xFF

    # ========================================================
    # KEYBOARD CONTROLS
    # ========================================================

    # --------------------------------------------------------
    # JITTER MODE
    # --------------------------------------------------------

    if key == ord("j"):

        mode = "jitter"

        raw_positions = []
        smooth_positions = []

        smooth_buffer.clear()

        print("\nJITTER MODE")

    # --------------------------------------------------------
    # CALIBRATION MODE
    # --------------------------------------------------------

    elif key == ord("c"):

        mode = "calibration"

        cal_pixel_points = []
        cal_real_points = []

        cal_index = 0

        homography = None

        print("\n============================================")
        print("CALIBRATION MODE")
        print("============================================")

        print(
            f"Place object at X={CAL_POINTS[0][0]}, "
            f"Y={CAL_POINTS[0][1]}"
        )

    # --------------------------------------------------------
    # SPACE = RECORD CALIBRATION POINT
    # --------------------------------------------------------

    elif key == 32:

        if mode == "calibration":

            if detection is None:

                print(
                    "\nNo object detected. "
                    "Cannot record this point."
                )

            elif cal_index < len(CAL_POINTS):

                # Use smoothed position
                pixel_x = smooth_x
                pixel_y = smooth_y

                X_real, Y_real = CAL_POINTS[cal_index]

                cal_pixel_points.append(
                    [pixel_x, pixel_y]
                )

                cal_real_points.append(
                    [X_real, Y_real]
                )

                print("\n--------------------------------------------")
                print(
                    f"Recorded point {cal_index + 1}"
                )

                print(
                    f"Real position: "
                    f"({X_real:.3f}, {Y_real:.3f}) m"
                )

                print(
                    f"Pixel position: "
                    f"({pixel_x:.1f}, {pixel_y:.1f})"
                )

                cal_index += 1

                if cal_index < len(CAL_POINTS):

                    print(
                        f"\nMove object to:"
                    )

                    print(
                        f"X={CAL_POINTS[cal_index][0]}, "
                        f"Y={CAL_POINTS[cal_index][1]}"
                    )

                else:

                    print(
                        "\nALL CALIBRATION POINTS COLLECTED."
                    )

                    print(
                        "Press H to calculate homography."
                    )

    # --------------------------------------------------------
    # H = HOMOGRAPHY
    # --------------------------------------------------------

    elif key == ord("h"):

        if len(cal_pixel_points) < 4:

            print(
                "\nERROR: Need at least 4 calibration points."
            )

        else:

            src = np.array(
                cal_pixel_points,
                dtype=np.float32
            )

            dst = np.array(
                cal_real_points,
                dtype=np.float32
            )

            homography, mask = cv2.findHomography(
                src,
                dst,
                cv2.RANSAC
            )

            print("\n============================================")
            print("HOMOGRAPHY CALCULATED")
            print("============================================")

            print("\nPixel points:")

            for p in cal_pixel_points:
                print(
                    f"({p[0]:.1f}, {p[1]:.1f})"
                )

            print("\nReal-world points:")

            for p in cal_real_points:
                print(
                    f"({p[0]:.3f}, {p[1]:.3f}) m"
                )

            print("\nHomography matrix:")

            print(homography)

            print(
                "\nPress V to start live 2D validation."
            )

    # --------------------------------------------------------
    # V = VALIDATION
    # --------------------------------------------------------

    elif key == ord("v"):

        if homography is None:

            print(
                "\nERROR: Calculate homography first with H."
            )

        else:

            mode = "validation"

            print("\n============================================")
            print("LIVE 2D VALIDATION")
            print("============================================")

            print(
                "Move the object around the calibrated floor."
            )

            print(
                "The matplotlib plot should follow it."
            )

    # --------------------------------------------------------
    # R = RESET
    # --------------------------------------------------------

    elif key == ord("r"):

        cal_pixel_points = []
        cal_real_points = []

        cal_index = 0

        homography = None

        mode = "normal"

        print("\nCalibration RESET.")

    # --------------------------------------------------------
    # Q = QUIT
    # --------------------------------------------------------

    elif key == ord("q"):

        break


# ============================================================
# CLEANUP
# ============================================================

cap.release()
cv2.destroyAllWindows()

plt.ioff()
plt.show()

print("\nProgram finished.")