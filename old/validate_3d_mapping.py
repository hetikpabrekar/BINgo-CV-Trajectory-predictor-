"""
BINgo - Validate Two-Camera 3D Mapping

Uses the collected calibration points to learn an empirical mapping:

    [cam0_u, cam0_v, cam1_u, cam1_v] -> [X, Y, Z]

Then performs a hold-out validation:
- trains using 18 measured positions
- tests using 6 positions the model did not see during training

Units:
- Input real positions in the CSV are inches.
- Results are printed in inches and centimeters.
"""

import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error
import joblib

CSV_PATH = "stereo_calibration_points.csv"
MODEL_OUTPUT = "bingo_3d_pixel_mapping.joblib"

# ------------------------------------------------------------
# Load collected data
# ------------------------------------------------------------
df = pd.read_csv(CSV_PATH)

required_columns = [
    "label",
    "real_x_in", "real_y_in", "real_z_in",
    "cam0_u_mean", "cam0_v_mean",
    "cam1_u_mean", "cam1_v_mean",
]

missing = [col for col in required_columns if col not in df.columns]

if missing:
    raise SystemExit(f"CSV is missing required columns: {missing}")

print("\n==============================================")
print(" BINgo Two-Camera 3D Mapping Validation")
print("==============================================")
print(f"Loaded calibration points: {len(df)}")

if len(df) < 12:
    raise SystemExit("Need at least 12 calibration points.")

# Pixel values from the two cameras
X_pixels = df[
    [
        "cam0_u_mean",
        "cam0_v_mean",
        "cam1_u_mean",
        "cam1_v_mean",
    ]
].to_numpy(dtype=float)

# Real measured ball-center locations, in inches
Y_real = df[
    [
        "real_x_in",
        "real_y_in",
        "real_z_in",
    ]
].to_numpy(dtype=float)

labels = df["label"].to_numpy()

# ------------------------------------------------------------
# Split points: train on 75%, validate on remaining 25%.
#
# random_state=42 means the same six test points are selected
# every run, allowing fair comparison if we improve the model.
# ------------------------------------------------------------
X_train, X_test, Y_train, Y_test, labels_train, labels_test = train_test_split(
    X_pixels,
    Y_real,
    labels,
    test_size=0.25,
    random_state=42
)

# ------------------------------------------------------------
# Model:
# PolynomialFeatures captures non-linear/projective behavior.
# Ridge prevents the small dataset from fitting wildly.
# ------------------------------------------------------------
model = Pipeline([
    ("poly", PolynomialFeatures(degree=2, include_bias=False)),
    ("scale", StandardScaler()),
    ("ridge", Ridge(alpha=1.0)),
])

model.fit(X_train, Y_train)

# Predict positions that were NOT used to train the model
predicted = model.predict(X_test)

# ------------------------------------------------------------
# Print each held-out test point
# ------------------------------------------------------------
print("\nHeld-out validation points")
print("(These points were NOT used when fitting the model.)")
print("-" * 105)

errors = []

for label, actual, estimate in zip(labels_test, Y_test, predicted):
    error_xyz = estimate - actual
    total_error_in = float(np.linalg.norm(error_xyz))
    total_error_cm = total_error_in * 2.54

    errors.append(total_error_in)

    print(
        f"{label:>3} | "
        f"actual = ({actual[0]:6.2f}, {actual[1]:6.2f}, {actual[2]:6.2f}) in | "
        f"estimated = ({estimate[0]:6.2f}, {estimate[1]:6.2f}, {estimate[2]:6.2f}) in | "
        f"error = ({error_xyz[0]:+5.2f}, {error_xyz[1]:+5.2f}, {error_xyz[2]:+5.2f}) in | "
        f"3D total = {total_error_in:5.2f} in ({total_error_cm:5.1f} cm)"
    )

# Overall errors
mae_xyz = mean_absolute_error(Y_test, predicted, multioutput="raw_values")
mean_3d_error_in = float(np.mean(errors))
max_3d_error_in = float(np.max(errors))

print("-" * 105)
print("\nSummary")
print(f"Mean absolute X error: {mae_xyz[0]:.2f} in ({mae_xyz[0] * 2.54:.1f} cm)")
print(f"Mean absolute Y error: {mae_xyz[1]:.2f} in ({mae_xyz[1] * 2.54:.1f} cm)")
print(f"Mean absolute Z error: {mae_xyz[2]:.2f} in ({mae_xyz[2] * 2.54:.1f} cm)")
print()
print(f"Mean 3D-position error: {mean_3d_error_in:.2f} in "
      f"({mean_3d_error_in * 2.54:.1f} cm)")
print(f"Maximum 3D-position error: {max_3d_error_in:.2f} in "
      f"({max_3d_error_in * 2.54:.1f} cm)")

# ------------------------------------------------------------
# Fit one final model using ALL 24 points and save it.
#
# Do this only after validation so the held-out results above
# remain an honest check.
# ------------------------------------------------------------
final_model = Pipeline([
    ("poly", PolynomialFeatures(degree=2, include_bias=False)),
    ("scale", StandardScaler()),
    ("ridge", Ridge(alpha=1.0)),
])

final_model.fit(X_pixels, Y_real)

joblib.dump(final_model, MODEL_OUTPUT)

print("\nSaved final all-points model to:")
print(f"  {MODEL_OUTPUT}")

print("\nInterpretation:")
print("  < 2 in / 5 cm mean 3D error: very good early prototype result")
print("  2-4 in / 5-10 cm: usable for slow-motion proof of concept")
print("  > 4 in / 10 cm: improve calibration coverage / camera geometry")