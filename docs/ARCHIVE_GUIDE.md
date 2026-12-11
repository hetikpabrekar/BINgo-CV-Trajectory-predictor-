# Repository archive and generated-artifact guide

This guide separates the current BINgo workflow from historical experiments and generated outputs. The archived folders are retained for traceability; they are not part of the normal run sequence in the root README and RUN_SHEET.

## Current workflow

The active workflow is implemented by the root-level scripts:

- capture_split_charuco.py and calibrate_split_charuco.py — stereo calibration capture and calibration;
- define_world_frame_split.py and adjust_world_frame.py — floor/world-frame definition and adjustment;
- check_split_camera.py and check_timing_split.py — camera and synchronization diagnostics;
- live_tracker_split.py — live stereo detection, tracking, and trajectory visualization;
- evaluate_throws.py — offline throw and landing evaluation;
- bingo_split_common.py and bingo_tracking.py — shared geometry, tracking, and prediction implementation.

Run these from the repository root and follow the acceptance sequence in RUN_SHEET.md.

## Retained historical folders

| Path | Contents | Recommendation |
|---|---|---|
| old/ | Earlier camera pipelines, calibration/validation tools, CSV logs, old visualizers, sample videos, and historical project notes | Retain as a historical archive. Do not import these modules into the current pipeline without porting and testing them. |
| .deprecated/ | Early single-camera prototypes, image-processing experiments, and sample media | Retain temporarily as development history; candidates for removal after confirming no presentation/demo value. |
| OBS/ | Camera identification, OBS capture tests, and earlier calibration diagnostics | Retain as optional troubleshooting utilities. Some scripts use platform-specific camera backends and hard-coded assumptions; verify before running. |
| runs/detect/ | README describing locally generated YOLO inference outputs | Personal test images and video were removed from the rewritten branch histories. New inference output is ignored and should remain local unless a reviewed, non-sensitive example is deliberately added elsewhere. |
| yolov8_model/ | Active default checkpoint plus training configuration, CSV log, plots, and training/validation samples | Preserve until checkpoint provenance, redistribution rights, and useful portfolio figures are resolved. |
| yolov8_model_v2/ | Second checkpoint and a longer training run's configuration, CSV log, plots, and samples | Preserve until its role and provenance are verified. It is not the live tracker's default model path. |

## Model-run record

The historical old/README.md reports a 47-epoch first run and a 300-epoch second run. The saved CSVs show 97 logged epochs (0–96) for yolov8_model and 300 logged epochs (0–299) for yolov8_model_v2. Their first 97 rows are identical. The YAML configurations specify the same model, dataset path, seed, and most training parameters, with different early-stopping patience values. See THIRD_PARTY_MODELS.md for provenance caveats.

Do not present these training metrics as BINgo's ball-detection performance. They describe the detector's saved YOLO validation run, not stereo reconstruction, trajectory, or landing accuracy.

## Cleanup policy

1. Keep active source files and required calibration artifacts in their current locations until the run sheet and imports have been tested after any move.
2. Do not delete checkpoints or training records until their provenance and licensing have been resolved.
3. Do not delete archived CSVs, calibration records, or videos until their scientific/demo value has been reviewed.
4. Treat inference outputs as generated files. A selected, reviewed sample can later be copied into a dedicated documentation-assets folder; bulk output directories should not become part of the source workflow.
5. Keep credentials out of the repository. Use environment variables or a local, untracked .env file for secrets.

The purpose of this archive structure is transparency: the root workflow is the maintained implementation, while the archived folders preserve the project's development history without implying that every old script is supported.
