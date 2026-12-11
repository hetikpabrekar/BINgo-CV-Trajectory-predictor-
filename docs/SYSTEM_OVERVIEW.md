# BINgo system overview

## 1. Purpose

BINgo estimates the three-dimensional motion of a thrown ball from two camera views and predicts where the ball will contact the floor. The pipeline is built around a calibrated stereo measurement system. Object detection supplies image coordinates; stereo geometry converts paired image coordinates into metric 3D measurements; a temporal estimator produces a smoother position/velocity state; and a forward model predicts the landing point.

The design deliberately separates camera acquisition, calibration, reconstruction, tracking, and evaluation so that each stage can be checked before downstream results are trusted.

## 2. End-to-end data flow

1. Two phone cameras provide overlapping views of the throwing region.
2. OBS presents the views on a side-by-side virtual-camera canvas.
3. `SplitCamera` reads the canvas and splits it into left and right images.
4. The detector returns candidate ball bounding boxes in each image.
5. Candidate pairs are scored using stereo reprojection consistency.
6. The selected pair is triangulated using the stereo calibration.
7. A world-frame transform expresses the reconstructed point in floor coordinates.
8. `Tracker` segments throws and updates a six-dimensional Kalman state.
9. The current state is propagated to estimate the future floor-contact point.
10. The live application records frame-level values to a CSV file for offline evaluation.

## 3. Camera and image conventions

The OBS canvas is expected to contain two 16:9 images side by side, giving a 32:9 overall aspect ratio. The split-camera implementation checks the aspect ratio and reads the delivered image dimensions. It intentionally avoids forcing a capture width or height because changing the virtual-camera format can make the image dimensions inconsistent with the saved calibration.

Each half-image must match the image size used during calibration. A mismatch is treated as a setup error rather than silently resizing the image.

The shared camera module uses OpenCV camera coordinates:

- (x): right;
- (y): down;
- (z): forward.

The stereo transform is represented by

$$
\mathbf{p}_{c1} = R\mathbf{p}_{c0} + T,
$$

where $R$ and $T$ map coordinates from camera 0 to camera 1.

## 4. Stereo reconstruction

The calibration artifact stores the two camera intrinsic matrices and distortion coefficients, plus the relative stereo rotation and translation. Image points are undistorted before triangulation. The implementation constructs normalized projection matrices, triangulates homogeneous points, and converts them back to Euclidean 3D coordinates.

After reconstruction, the code reprojects the 3D point into both camera images and reports the larger of the two reprojection errors. This provides a geometric consistency measure for a candidate pair; it does not by itself guarantee that the detected object is the ball.

The stereo baseline is the magnitude of the translation vector (T).

## 5. Floor/world frame

The world frame is aligned to the floor ChArUco board. The project convention is:

- (X) and (Y): axes along the floor;
- (H): height above the floor;
- position units: metres;
- gravity: acts in the negative (H) direction.

The world-frame artifact stores the transform needed to convert camera-0 coordinates into the floor-aligned frame. The sign convention is important: the shared calibration module documents the board normal as pointing into the floor, so height above the floor is the negative of the corresponding world (Z) coordinate.

The world frame is used consistently by the tracker, visualizer, and landing predictor.

## 6. Detection and stereo association

The live tracker obtains up to a small number of high-confidence YOLO candidates from each view. It forms left/right candidate combinations and selects the pair with the smallest stereo reprojection error.

This geometric selection helps reject inconsistent detections, but it is not a learned stereo matcher. If several objects produce plausible geometric pairs, or if the ball is occluded in one view, an incorrect pair may still be selected. Detection confidence and reprojection error should therefore be considered together when diagnosing failures.

## 7. State estimation

The tracking state is

$$
\mathbf{x} =
[X,\;Y,\;H,\;v_X,\;v_Y,\;v_H]^T.
$$

The filter predicts position and velocity between measurements using a constant-velocity transition matrix and a known gravity acceleration input. Process uncertainty is parameterized through an acceleration-noise scale. A 3D position measurement updates the state through the measurement model.

A frame-clock helper fits a local linear relationship between frame sequence and read time to reduce short-term timestamp jitter. Large timing discontinuities invalidate the fit and cause it to restart from the raw timestamp.

## 8. Trajectory and landing prediction

The predictor integrates the estimated position and velocity forward in time. Gravity acts vertically downward. An optional quadratic-drag term opposes the velocity and is parameterized by (k), with units of inverse metres in the implementation.

The integration uses a midpoint (second-order Runge–Kutta) step. The predicted landing is the horizontal location at which the descending ball centre reaches the ball-radius height above the floor. The predictor can also estimate a crossing point at a specified catch height.

The drag-free case ((k=0)) is a ballistic model. A nonzero drag parameter should be selected using logged experimental data, not assumed to be universally correct.

## 9. Evaluation

The evaluation script compares predictions at selected lead times before landing. It supports two sources of landing truth:

- **Tape-measured landing coordinates:** independently measured floor coordinates supplied in a CSV file.
- **Hindsight estimate:** an estimate extrapolated from the final accepted measurements of the same throw.

The second option is useful for internal diagnostics but is not independent ground truth. Any reported validation result should state which source was used, how many throws were included, and how many predictions were available at each lead time.

## 10. Key implementation files

- `bingo_split_common.py`: camera splitting, calibration loading, triangulation, and world-frame helpers.
- `bingo_tracking.py`: frame clock, Kalman filter, ballistic least-squares fit, landing integration, and tracker logic.
- `live_tracker_split.py`: live acquisition, detection, stereo candidate selection, visualization, and logging.
- `evaluate_throws.py`: offline landing-error analysis and drag sweep.
- `RUN_SHEET.md`: operational sequence and acceptance checks.

## 11. Practical failure dependencies

The run sequence is intentionally ordered. A later stage cannot compensate for a failure in an earlier stage:

- Incorrect image dimensions invalidate the camera calibration.
- Poor stereo calibration degrades triangulation.
- An incorrect floor transform introduces systematic scale, rotation, tilt, or sign errors.
- Timing drift causes the two images to represent different physical instants.
- Detection/association errors corrupt the 3D measurement stream.
- A poor state estimate or inappropriate flight model degrades landing prediction.

For this reason, the run sheet asks the operator to stop at the first failed acceptance check rather than continuing and interpreting downstream outputs.
