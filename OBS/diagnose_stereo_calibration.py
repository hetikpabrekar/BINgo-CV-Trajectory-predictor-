
"""
BINgo - Stereo Calibration Reprojection Error Diagnostic

Reads:
    stereo_calibration_images/
    stereo_charuco_calibration.npz

Reports:
    - Per-image reprojection error for iPhone 1
    - Per-image reprojection error for iPhone 2
    - Per-pair stereo reprojection error
    - Worst image pairs, ranked by error

Does NOT modify the calibration file.
"""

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

MIN_CORNERS_PER_IMAGE = 35


# ============================================================
# CHARUCO DETECTION SETUP
# ============================================================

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

charuco_detector = cv2.aruco.CharucoDetector(
    board,
    charuco_params,
    detector_params,
    refine_params
)

board_corners = np.asarray(
    board.getChessboardCorners(),
    dtype=np.float32
).reshape(-1, 3)


def frame_index(path):
    match = re.search(r"_(\d+)\.png$", os.path.basename(path))
    return int(match.group(1)) if match else -1


def detect_charuco_corners(image):

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    try:
        corners, ids, _, _ = charuco_detector.detectBoard(gray)
    except cv2.error:
        return None, None

    if corners is None or ids is None:
        return None, None

    corners = np.asarray(corners, dtype=np.float32).reshape(-1, 2)
    ids = np.asarray(ids, dtype=np.int32).reshape(-1)

    valid_count = min(len(corners), len(ids))

    corners = corners[:valid_count]
    ids = ids[:valid_count]

    if valid_count < MIN_CORNERS_PER_IMAGE:
        return None, None

    return corners, ids


def calculate_reprojection_error(object_points, image_points,
                                 K, dist, rvec, tvec):

    projected, _ = cv2.projectPoints(
        object_points,
        rvec,
        tvec,
        K,
        dist
    )

    projected = projected.reshape(-1, 2)
    image_points = np.asarray(image_points).reshape(-1, 2)

    errors = np.linalg.norm(
        image_points - projected,
        axis=1
    )

    return float(np.sqrt(np.mean(errors ** 2)))

def solve_board_pose(object_points, image_points, K, dist):

    success, rvec, tvec = cv2.solvePnP(
        object_points,
        image_points,
        K,
        dist,
        flags=cv2.SOLVEPNP_ITERATIVE
    )

    if not success:
        return None, None

    return rvec, tvec


# ============================================================
# LOAD CALIBRATION
# ============================================================

if not os.path.exists(CALIBRATION_FILE):
    raise SystemExit(
        f"Calibration file not found: {CALIBRATION_FILE}"
    )

cal = np.load(CALIBRATION_FILE)

K0 = cal["K0"]
dist0 = cal["dist0"]

K1 = cal["K1"]
dist1 = cal["dist1"]

R = cal["R"]
T = cal["T"]

print("============================================================")
print(" BINgo Stereo Reprojection Error Diagnostic")
print("============================================================")
print("Loaded existing calibration successfully.")
print(f"Camera baseline: {np.linalg.norm(T):.4f} m")


# ============================================================
# FIND IMAGE PAIRS
# ============================================================

cam0_paths = {
    frame_index(path): path
    for path in glob.glob(os.path.join(IMAGE_DIR, "cam0_*.png"))
}

cam1_paths = {
    frame_index(path): path
    for path in glob.glob(os.path.join(IMAGE_DIR, "cam1_*.png"))
}

common_indices = sorted(
    set(cam0_paths.keys()) & set(cam1_paths.keys())
)

if not common_indices:
    raise SystemExit("No matching calibration image pairs found.")

print(f"Found {len(common_indices)} matching image pairs.\n")


# ============================================================
# PROCESS EACH PAIR
# ============================================================

results = []

for index in common_indices:

    image0 = cv2.imread(cam0_paths[index])
    image1 = cv2.imread(cam1_paths[index])

    if image0 is None or image1 is None:
        print(f"Pair {index:03d}: Could not read images.")
        continue

    if image0.shape[:2] != image1.shape[:2]:
        print(f"Pair {index:03d}: Image sizes differ.")
        continue

    corners0, ids0 = detect_charuco_corners(image0)
    corners1, ids1 = detect_charuco_corners(image1)

    if ids0 is None or ids1 is None:
        print(f"Pair {index:03d}: Insufficient corners.")
        continue

    # Match the same physical ChArUco corners in both images.
    shared_ids = np.intersect1d(ids0, ids1)

    if len(shared_ids) < 30:
        print(f"Pair {index:03d}: Only {len(shared_ids)} shared corners.")
        continue

    indices0 = [
        int(np.where(ids0 == corner_id)[0][0])
        for corner_id in shared_ids
    ]

    indices1 = [
        int(np.where(ids1 == corner_id)[0][0])
        for corner_id in shared_ids
    ]

    image_points0 = corners0[indices0].astype(np.float32)
    image_points1 = corners1[indices1].astype(np.float32)

    object_points = board_corners[shared_ids].astype(np.float32)

    obj = object_points.reshape(-1, 1, 3)
    img0 = image_points0.reshape(-1, 1, 2)
    img1 = image_points1.reshape(-1, 1, 2)

    # --------------------------------------------------------
    # Independent camera reprojection errors
    # --------------------------------------------------------

    rvec0, tvec0 = solve_board_pose(obj, img0, K0, dist0)
    rvec1, tvec1 = solve_board_pose(obj, img1, K1, dist1)

    if rvec0 is None or rvec1 is None:
        print(f"Pair {index:03d}: Could not estimate board pose.")
        continue

    error0 = calculate_reprojection_error(
        obj, img0, K0, dist0, rvec0, tvec0
    )

    error1 = calculate_reprojection_error(
        obj, img1, K1, dist1, rvec1, tvec1
    )

    # --------------------------------------------------------
    # Stereo reprojection error
    #
    # Estimate board pose from camera 0, then transform
    # that pose into camera 1 using calibrated R and T.
    # --------------------------------------------------------

    R_board0, _ = cv2.Rodrigues(rvec0)

    R_board1 = R @ R_board0
    t_board1 = R @ tvec0 + T

    rvec_board1, _ = cv2.Rodrigues(R_board1)

    stereo_error1 = calculate_reprojection_error(
        obj, img1, K1, dist1, rvec_board1, t_board1
    )

    # Camera 0 error + camera 1 error using camera 0's pose
    stereo_error = float(
        np.sqrt((error0 ** 2 + stereo_error1 ** 2) / 2.0)
    )

    results.append({
        "index": index,
        "corners": len(shared_ids),
        "cam0": error0,
        "cam1": error1,
        "stereo": stereo_error
    })

    print(
        f"Pair {index:03d} | "
        f"Shared: {len(shared_ids):2d} | "
        f"Cam0: {error0:.3f} px | "
        f"Cam1: {error1:.3f} px | "
        f"Stereo: {stereo_error:.3f} px"
    )


# ============================================================
# SUMMARY
# ============================================================

if not results:
    raise SystemExit("No valid pairs available for diagnostic.")

print("\n============================================================")
print(" SUMMARY")
print("============================================================")

print(f"Pairs analyzed: {len(results)}")

print(
    "Average iPhone 1 error: "
    f"{np.mean([r['cam0'] for r in results]):.4f} px"
)

print(
    "Average iPhone 2 error: "
    f"{np.mean([r['cam1'] for r in results]):.4f} px"
)

print(
    "Average stereo error:   "
    f"{np.mean([r['stereo'] for r in results]):.4f} px"
)

print("\n============================================================")
print(" WORST PAIRS (RANKED BY STEREO ERROR)")
print("============================================================")

ranked = sorted(
    results,
    key=lambda x: x["stereo"],
    reverse=True
)

for r in ranked[:10]:

    print(
        f"Pair {r['index']:03d} | "
        f"Stereo: {r['stereo']:.3f} px | "
        f"Cam0: {r['cam0']:.3f} px | "
        f"Cam1: {r['cam1']:.3f} px | "
        f"Corners: {r['corners']}"
    )

print("============================================================")
print("Diagnostic complete. Original calibration remains unchanged.")
print("============================================================")
