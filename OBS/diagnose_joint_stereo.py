
import os
import re
import glob
import cv2
import numpy as np

# ============================================================
# SETTINGS
# ============================================================

IMAGE_DIR = "stereo_calibration_images"
CALIBRATION_FILE = "stereo_charuco_calibration.npz"

SQUARES_X = 12
SQUARES_Y = 8
SQUARE_LENGTH_M = 0.044
MARKER_LENGTH_M = 0.032

MIN_CORNERS = 35
MIN_SHARED_CORNERS = 30

# ============================================================
# LOAD BOARD
# ============================================================

aruco_dict = cv2.aruco.getPredefinedDictionary(
    cv2.aruco.DICT_4X4_50
)

board = cv2.aruco.CharucoBoard(
    (SQUARES_X, SQUARES_Y),
    SQUARE_LENGTH_M,
    MARKER_LENGTH_M,
    aruco_dict
)

detector = cv2.aruco.CharucoDetector(board)

board_corners = np.asarray(
    board.getChessboardCorners(),
    dtype=np.float32
).reshape(-1, 3)

# ============================================================
# HELPERS
# ============================================================

def frame_index(path):
    match = re.search(r"_(\d+)\.png$", os.path.basename(path))
    return int(match.group(1)) if match else -1


def detect_corners(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    try:
        corners, ids, _, _ = detector.detectBoard(gray)
    except cv2.error:
        return None, None

    if corners is None or ids is None:
        return None, None

    corners = np.asarray(corners, dtype=np.float32).reshape(-1, 2)
    ids = np.asarray(ids, dtype=np.int32).reshape(-1)

    n = min(len(corners), len(ids))
    corners = corners[:n]
    ids = ids[:n]

    if n < MIN_CORNERS:
        return None, None

    return corners, ids


def project_points(obj, rvec, tvec, K, dist):
    projected, _ = cv2.projectPoints(
        obj, rvec, tvec, K, dist
    )
    return projected.reshape(-1, 2)


# ============================================================
# LOAD CALIBRATION
# ============================================================

if not os.path.exists(CALIBRATION_FILE):
    raise SystemExit("Calibration file not found.")

cal = np.load(CALIBRATION_FILE)

K0 = cal["K0"]
d0 = cal["dist0"]
K1 = cal["K1"]
d1 = cal["dist1"]
R = cal["R"]
T = cal["T"].reshape(3, 1)

print("=" * 65)
print(" BINgo Joint Stereo Reprojection Diagnostic")
print("=" * 65)

# ============================================================
# FIND PAIRS
# ============================================================

cam0_paths = {
    frame_index(p): p
    for p in glob.glob(os.path.join(IMAGE_DIR, "cam0_*.png"))
}

cam1_paths = {
    frame_index(p): p
    for p in glob.glob(os.path.join(IMAGE_DIR, "cam1_*.png"))
}

indices = sorted(set(cam0_paths) & set(cam1_paths))

print(f"Found {len(indices)} image pairs.\n")

# ============================================================
# PROCESS PAIRS
# ============================================================

results = []

for index in indices:

    im0 = cv2.imread(cam0_paths[index])
    im1 = cv2.imread(cam1_paths[index])

    if im0 is None or im1 is None:
        continue

    corners0, ids0 = detect_corners(im0)
    corners1, ids1 = detect_corners(im1)

    if ids0 is None or ids1 is None:
        continue

    shared = np.intersect1d(ids0, ids1)

    if len(shared) < MIN_SHARED_CORNERS:
        continue

    idx0 = [int(np.where(ids0 == i)[0][0]) for i in shared]
    idx1 = [int(np.where(ids1 == i)[0][0]) for i in shared]

    img0 = corners0[idx0]
    img1 = corners1[idx1]

    obj = board_corners[shared]

    # --------------------------------------------------------
    # Estimate a single board pose jointly from both cameras.
    #
    # Camera 0 pose = rvec, tvec
    # Camera 1 pose = R * pose0 + T
    # --------------------------------------------------------

    def residual(params):

        rvec = params[:3].reshape(3, 1)
        tvec = params[3:6].reshape(3, 1)

        R_board0, _ = cv2.Rodrigues(rvec)

        R_board1 = R @ R_board0
        t_board1 = R @ tvec + T

        rvec1, _ = cv2.Rodrigues(R_board1)

        pred0 = project_points(
            obj, rvec, tvec, K0, d0
        )

        pred1 = project_points(
            obj, rvec1, t_board1, K1, d1
        )

        err0 = (pred0 - img0).reshape(-1)
        err1 = (pred1 - img1).reshape(-1)

        return np.concatenate((err0, err1))

    # Initial pose from camera 0
    success, rvec_init, tvec_init = cv2.solvePnP(
        obj.reshape(-1, 1, 3),
        img0.reshape(-1, 1, 2),
        K0,
        d0
    )

    if not success:
        continue

    # Nonlinear least-squares refinement
    from scipy.optimize import least_squares

    initial = np.concatenate((
        rvec_init.reshape(3),
        tvec_init.reshape(3)
    ))

    optimization = least_squares(
        residual,
        initial,
        method="lm"
    )

    final_errors = residual(optimization.x)

    # Each point contributes x and y residuals.
    # RMS is calculated over all pixel-coordinate residuals.
    joint_rms = float(
        np.sqrt(np.mean(final_errors ** 2))
    )

    # Separate camera errors after joint pose optimization
    n = len(img0)

    err0 = final_errors[:2*n]
    err1 = final_errors[2*n:]

    rms0 = float(np.sqrt(np.mean(err0 ** 2)))
    rms1 = float(np.sqrt(np.mean(err1 ** 2)))

    results.append({
        "index": index,
        "corners": len(shared),
        "cam0": rms0,
        "cam1": rms1,
        "joint": joint_rms
    })

    print(
        f"Pair {index:03d} | "
        f"Corners: {len(shared):2d} | "
        f"Cam0: {rms0:.3f} px | "
        f"Cam1: {rms1:.3f} px | "
        f"Joint: {joint_rms:.3f} px"
    )

# ============================================================
# SUMMARY
# ============================================================

if not results:
    raise SystemExit("No valid pairs analyzed.")

print("\n" + "=" * 65)
print(" SUMMARY")
print("=" * 65)

print(f"Pairs analyzed: {len(results)}")

print(
    "Average joint RMS: "
    f"{np.mean([r['joint'] for r in results]):.4f} px"
)

print("\nWorst pairs:")

for r in sorted(
    results,
    key=lambda x: x["joint"],
    reverse=True
)[:10]:

    print(
        f"Pair {r['index']:03d} | "
        f"Joint: {r['joint']:.3f} px | "
        f"Cam0: {r['cam0']:.3f} px | "
        f"Cam1: {r['cam1']:.3f} px"
    )

print("\nDiagnostic complete. Calibration unchanged.")
print("=" * 65)
