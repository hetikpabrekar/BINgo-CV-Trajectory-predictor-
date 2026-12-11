# BINgo — Stereo Vision Ball Tracking and 3D Trajectory Prediction

BINgo is a real-time computer-vision system that estimates the three-dimensional flight of a thrown ball and predicts its landing location. It combines two camera views with timing-offset estimation, stereo geometry, object detection, state estimation, and forward trajectory simulation in a single measurement pipeline.

The project was developed as an engineering system rather than a standalone detector: camera timing and calibration are treated as part of the measurement model, reconstructed positions are filtered over time, and predicted landings can be evaluated against measured outcomes.

> **Project status:** Research / prototype implementation. Follow the run sheet in [RUN_SHEET.md](RUN_SHEET.md) and verify the acceptance checks on the physical setup before relying on predictions.

## Demo

<p align="center">
  <img src="bingo-catching-simulation.gif" width="850" alt="BINgo end-to-end catching simulation showing stereo camera views and the 3D tracking visualization">
</p>

<p align="center">
  <em>End-to-end catching simulation with stereo camera views and 3D tracking visualization.</em>
</p>

## What the system does

1. Acquires two phone-camera views through an OBS side-by-side virtual-camera feed.
2. Calibrates each camera and their relative stereo pose using ChArUco targets.
3. Defines a metric floor/world coordinate frame.
4. Detects the ball in both images with a YOLOv8-based detector.
5. Associates left/right detections and triangulates them into 3D coordinates.
6. Estimates 3D position and velocity with a six-state Kalman filter.
7. Propagates the estimated state under gravity and optional quadratic drag to predict the landing point.
8. Logs throws and evaluates predictions against tape-measured landing locations or a clearly labelled hindsight estimate.

## System architecture

```text
Phone camera 0 ─┐
                ├─> OBS side-by-side feed ─> split into left/right images
Phone camera 1 ─┘                                  │
                                                   v
                                      YOLO ball detections (2 views)
                                                   │
                                      stereo correspondence / gating
                                                   │
                                      calibrated stereo triangulation
                                                   │
                                      3D position in floor coordinates
                                                   │
                                      6-state Kalman state estimator
                                                   │
                                      gravity + optional drag propagation
                                                   │
                                      predicted landing + throw CSV log
                                                   │
                                      evaluation against measured landings
```

## Engineering components

| Component | Role |
|---|---|
| Stereo camera acquisition | Reads the OBS Virtual Camera feed and splits the 32:9 canvas into two phone images. |
| ChArUco calibration | Estimates camera intrinsics and the relative pose between cameras. |
| World-frame calibration | Transforms reconstructed points into a floor-aligned metric coordinate frame. |
| YOLO detector | Produces candidate ball detections in each camera image. |
| Stereo reconstruction | Uses calibrated projection geometry to recover 3D position in metres. |
| Kalman filter | Estimates position and velocity while accounting for measurement and acceleration uncertainty. |
| Trajectory propagation | Integrates gravity with optional quadratic aerodynamic drag. |
| Evaluation | Compares predicted horizontal landing coordinates with measured or hindsight-derived landing locations. |

For the detailed coordinate conventions and data flow, see [docs/SYSTEM_OVERVIEW.md](docs/SYSTEM_OVERVIEW.md). The estimator, gating, and trajectory equations are documented in [docs/ALGORITHMS.md](docs/ALGORITHMS.md). Third-party detector provenance and licensing notes are in [docs/THIRD_PARTY_MODELS.md](docs/THIRD_PARTY_MODELS.md), and the distinction between maintained code and historical artifacts is in [docs/ARCHIVE_GUIDE.md](docs/ARCHIVE_GUIDE.md).

## Repository guide

| Path | Purpose |
|---|---|
| `bingo_split_common.py` | Shared camera, calibration, world-frame, and triangulation utilities. |
| `bingo_tracking.py` | Tracking core: frame clock, six-state Kalman filter, trajectory prediction, and throw logic. |
| `live_tracker_split.py` | Live OBS/YOLO/stereo tracking application and CSV logging. |
| `evaluate_throws.py` | Offline throw evaluation and optional drag-parameter sweep. |
| `check_split_camera.py` | Checks the split camera feed. |
| `capture_split_charuco.py` | Captures stereo ChArUco calibration image pairs. |
| `calibrate_split_charuco.py` | Estimates stereo calibration from captured pairs. |
| `define_world_frame_split.py` | Establishes the floor/world coordinate frame. |
| `check_known_points_split.py` | Checks reconstructed coordinates against known floor points. |
| `check_timing_split.py` | Timing-offset and throughput diagnostics. |
| `adjust_world_frame.py`, `diagnose_calibration.py` | World-frame adjustment and calibration diagnostics. |
| `RUN_SHEET.md` | Ordered physical setup, calibration, validation, and run procedure. |
| `stereo_charuco_calibration_split.npz` | Saved stereo calibration artifact. |
| `bingo_world_frame_split.npz` | Saved world-frame artifact. |
| External YOLO checkpoint | Supplied separately by the user with `--model`; model weights and third-party training artifacts are not distributed in this repository. |

The `.npz` files are setup-specific calibration artifacts. Recreate or verify them whenever the camera geometry, image resolution, focus, or physical setup changes. The world-frame artifact stores a fingerprint of the stereo calibration and is rejected if loaded with a different calibration, even when the image resolution is unchanged. Re-run `define_world_frame_split.py` after changing the stereo calibration.

## Camera timing limitation

The tracker estimates a timing offset between the two camera views, uses the midpoint of their capture times for the state update, and increases measurement uncertainty according to the residual timing uncertainty and estimated ball speed. It does **not** motion-compensate each image detection to a common instant before triangulation. A moving ball can therefore still produce a biased stereo point when the two views are captured at different times. Treat the timing model as an uncertainty mitigation, not complete asynchronous-camera compensation.

## Hardware and software

### Hardware

- Two phone cameras mounted with a fixed, overlapping view of the flight volume.
- OBS Studio configured to present the two camera views side by side.
- A computer capable of running OpenCV and the selected YOLO inference device.
- A ChArUco calibration target and tape-measured floor reference points.

The camera positions and imaging settings must remain fixed after calibration. The original run procedure records a focus setting of 0.74 and locked exposure; treat these as setup notes, not universal camera settings.

### Software

The code uses Python and the following main libraries:

- Python 3
- OpenCV (including the ArUco/ChArUco functionality)
- NumPy
- Ultralytics YOLO
- SciPy
- Matplotlib

Install the dependencies in your Python environment. The original run sheet specifies:

```bash
python3 -m pip install -r requirements.txt
```

If OpenCV or NumPy are not already available in the environment, install compatible builds as well. On macOS, the live camera code uses OpenCV's AVFoundation capture backend. The `--device mps` option is intended for supported Apple Silicon systems; use a device option supported by your own PyTorch installation.

## Run the regression tests

The tracking core includes numerical checks for ballistic landing prediction, catch-height crossing, drag response, gravity propagation, and Kalman covariance stability.

```bash
python3 -m unittest discover -s tests -v
```

GitHub Actions runs the same test suite on pushes to the project branches and on pull requests targeting `main`.

## Setup and execution

Run commands from the repository root. Keep the scripts and their expected calibration/model paths in place.

### 1. Check the OBS camera feed

```bash
python3 check_split_camera.py --cam 1
```

The OBS canvas is expected to contain two 16:9 views side by side (32:9 overall). The split camera code reads the delivered resolution rather than forcing a new one, then checks that each half matches the calibration image size.

### 2. Capture stereo calibration pairs

```bash
python3 capture_split_charuco.py --cam 1 --out calib_v2
```

Capture approximately 60–80 useful synchronized image pairs, following the prompts in the calibration script.

### 3. Calibrate the stereo cameras

```bash
python3 calibrate_split_charuco.py --dir calib_v2 --out stereo_charuco_calibration_split.npz
```

Review the script's reported calibration and held-out reprojection diagnostics. The run sheet uses approximately 1 pixel held-out error as a target.

### 4. Define the floor/world frame

```bash
python3 define_world_frame_split.py --cam 1
```

Follow the prompts to align the coordinate frame with the floor and save the world-frame calibration.

### 5. Validate known floor points

```bash
python3 check_known_points_split.py --cam 1 --points "x,y; x,y; x,y"
```

Replace the example values with 6–10 tape-measured floor points in centimetres. Review the RMS error and any scale, rotation, tilt, or sign warnings.

### 6. Check timing and throughput

```bash
python3 check_timing_split.py flash --cam 1
python3 check_timing_split.py speed --cam 1 --device mps
```

The flash test checks whether the inter-camera timing offset is stable. The speed test reports processed throughput and latency.

### 7. Run live tracking

```bash
python3 live_tracker_split.py --cam 1 --model /path/to/ball_detector.pt --device mps
```

The live application displays detections and filtered positions in the two camera views, a top-down view, and predicted landing/catch markers. Press **Q** to quit and save, or **R** to reset the tracker.

The tracker requires these setup files:

- `stereo_charuco_calibration_split.npz`
- `bingo_world_frame_split.npz`
- A locally available YOLO checkpoint supplied explicitly with `--model`.

The repository does not include detector weights. Obtain a checkpoint from a source whose usage and redistribution terms you have verified.

The timing-offset file is optional but recommended when available. Check the script's `--help` output for supported options, including an alternate model path.

### 8. Evaluate logged throws

```bash
python3 evaluate_throws.py track_log.csv --sweep-drag
```

For independent landing ground truth, provide a CSV with columns `throw_id,x_cm,y_cm`:

```bash
python3 evaluate_throws.py track_log.csv --landings landings.csv --sweep-drag
```

The evaluator can also estimate a landing point in hindsight from the final measured flight points. That is a useful diagnostic, but it is not independent ground truth. Prefer tape-measured landing coordinates when reporting validation error.

For the complete acceptance criteria and the order in which checks must be performed, follow [RUN_SHEET.md](RUN_SHEET.md).

## Coordinate system and estimation model

The project uses a floor-aligned world frame with position

$$
\mathbf{p} = [X,\;Y,\;H]^T
$$

where $X$ and $Y$ lie along the floor and $H$ is height above the floor. Distances are represented in metres. The tracking state is

$$
\mathbf{x} = [X,\;Y,\;H,\;v_X,\;v_Y,\;v_H]^T.
$$

The filter uses a constant-velocity state transition with gravity as a known acceleration input. The trajectory predictor separately integrates the state forward until the ball centre reaches the configured ball radius above the floor. With drag disabled, the motion is ballistic; with drag enabled, the implementation uses a quadratic velocity-dependent term.

These are engineering models. Their usefulness depends on calibration quality, synchronization, detection quality, the validity of the drag approximation, and the throw data used to tune parameters.

## Validation and reporting

Do not treat the targets in the run sheet as measured project results. They are acceptance criteria for a repeatable experiment.

When publishing results, report at least:

- calibration image resolution and held-out reprojection error;
- known-point reconstruction RMS error;
- measured camera timing offset and its variability;
- processed frame rate and latency;
- number of throws evaluated;
- whether landing truth is tape-measured or hindsight-estimated;
- landing error as a function of prediction lead time;
- drag parameter and the data used to select it.

No accuracy, latency, or frame-rate claim is made here without a corresponding experimental record.

## Third-party model and attribution

The live tracker accepts a YOLO checkpoint through the required `--model` argument. No detector weights or copied training/validation images are distributed in this repository. Earlier project notes associated the detector/data lineage with the **flatypus Trash** project and its Roboflow dataset, but the exact checkpoint identity and redistribution terms were not independently verified.

See [docs/THIRD_PARTY_MODELS.md](docs/THIRD_PARTY_MODELS.md) for attribution, provenance limits, and licensing notes. BINgo's engineering contribution is the stereo acquisition/calibration, 3D reconstruction, state estimation, trajectory prediction, and experimental evaluation pipeline; this repository does not claim authorship of the upstream detector or dataset.

## Limitations

- The system depends on a fixed, calibrated stereo-camera geometry and matching image resolution.
- Timing mismatch or drift between views degrades stereo reconstruction.
- Detection errors, occlusion, motion blur, and incorrect left/right association can corrupt 3D measurements.
- The six-state filter and quadratic-drag model are approximations of real flight dynamics.
- Hindsight-derived landing estimates are not independent validation measurements.
- Results from one camera arrangement and ball type should not be generalized without further experiments.

## Reproducibility

Keep a record of the camera positions, image settings, calibration outputs, timing diagnostics, detector checkpoint hash, drag parameter, and measured landing data for every experiment. Avoid committing private camera recordings or large raw datasets unless there is a clear reproducibility and licensing reason.

## Acknowledgements

- [flatypus — Trash](https://devpost.com/software/trash) and the associated [Roboflow Trash dataset](https://universe.roboflow.com/flatypus/trash-7kbr4) for the upstream project/model lineage being investigated.
- [Ultralytics](https://github.com/ultralytics/ultralytics) for the YOLO framework.

See the third-party model notes before redistributing weights or presenting the detector as original work.
