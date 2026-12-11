# Experimental validation and reporting

## Purpose

The validation workflow separates the quality of the measurement pipeline from the quality of the final landing prediction. A plausible landing point does not, by itself, prove that the camera calibration, synchronization, or state estimate is accurate.

The project run sheet defines operational acceptance targets. Those targets are not measured results and must not be reported as achieved unless an experiment produced supporting records.

## Validation layers

### 1. Stereo image geometry

Capture ChArUco image pairs with the final camera positions and image settings. Estimate stereo calibration, then inspect the held-out reprojection error reported by the calibration script.

Record:

- image dimensions for each camera;
- number of calibration pairs captured and accepted;
- calibration/reprojection diagnostics;
- date and physical camera configuration;
- whether the calibration was repeated after any setup change.

The run sheet uses a held-out reprojection error of approximately 1 pixel as a target.

### 2. Floor-frame reconstruction

Use tape-measured points on the floor as known references. Compare the reconstructed coordinates against the known coordinates after the world-frame transform.

Record the RMS error and inspect systematic patterns. A low average error can still hide a consistent scale, rotation, tilt, or axis-sign problem.

The run sheet uses 6–10 known points and an RMS target of 5 cm or less.

### 3. Camera synchronization

Run the flash-based timing diagnostic. Record the estimated inter-camera offset, its standard deviation, the drift verdict, and any duplicate-frame estimate.

A stable nonzero offset may be compensable; an offset that changes over time is more problematic because the two views no longer correspond to a consistent instant.

### 4. Runtime performance

Run the speed diagnostic using the same device and model configuration intended for live operation.

Report both processed frame rate and latency. Frame rate alone does not characterize end-to-end responsiveness.

The run sheet uses 25 processed frames per second as an operational target for its specified setup. This is a target, not a universal performance guarantee.

### 5. Landing prediction

Collect throws using the final calibrated setup. For each throw, retain the frame-level tracker log and measure the actual landing coordinate independently on the floor.

The evaluator reports horizontal landing error at selected lead times before landing. For a predicted point ((x_p,y_p)) and measured landing point ((x_g,y_g)), the horizontal error is

$$
e = \sqrt{(x_p-x_g)^2+(y_p-y_g)^2}.
$$

Report errors in centimetres and state the lead time used. Include the number of throws contributing to each statistic; predictions may not exist at every requested lead time.

Prefer the `--landings` CSV option with tape-measured ground truth. If the evaluator uses a hindsight estimate from the final accepted trajectory samples, label it explicitly as a proxy rather than independent ground truth.

## Recommended experiment table

Use one row per experiment/configuration and retain the raw logs.

| Field | Description |
|---|---|
| Experiment ID | Unique run identifier |
| Date / setup | Date, camera positions, image resolution, ball type |
| Calibration | Calibration pair count and held-out reprojection error |
| Known-point RMS | Floor-frame reconstruction RMS |
| Timing | Inter-camera offset, standard deviation, drift verdict |
| Runtime | Device, processed FPS, latency |
| Detector | Checkpoint path and SHA-256 hash |
| Drag parameter | Value of (k) used by the live predictor |
| Throws | Number collected and number successfully evaluated |
| Ground truth | Tape-measured or hindsight-estimated |
| Landing error | Median, mean, 90th percentile, and sample count at each lead time |

## Reporting cautions

- Do not combine tape-measured and hindsight-estimated landing truth into one statistic without clearly separating them.
- Do not report a median without its sample count.
- Do not select a drag parameter and evaluate it on the same small set of throws without noting that this is a tuning result, not an independent test.
- Keep the calibration and camera configuration fixed throughout a comparison.
- If phones move, image resolution changes, or focus changes, recalibrate as directed by the run sheet.
- Preserve failed runs and diagnostic output when investigating system limitations; do not silently discard them from a reported result.
