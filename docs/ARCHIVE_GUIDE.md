# Repository archive and generated-artifact guide

This guide separates the maintained BINgo workflow from generated outputs and optional troubleshooting utilities. Experimental scripts and unverified third-party model artifacts that were not part of the maintained workflow have been removed from the current repository tree.

## Current workflow

The active workflow is implemented by the root-level scripts:

- capture_split_charuco.py and calibrate_split_charuco.py — stereo calibration capture and calibration;
- define_world_frame_split.py and adjust_world_frame.py — floor/world-frame definition and adjustment;
- check_split_camera.py and check_timing_split.py — camera and synchronization diagnostics;
- live_tracker_split.py — live stereo detection, tracking, and trajectory visualization;
- evaluate_throws.py — offline throw and landing evaluation;
- bingo_split_common.py and bingo_tracking.py — shared geometry, tracking, and prediction implementation.

Run these from the repository root and follow the acceptance sequence in RUN_SHEET.md.

## Repository contents and exclusions

| Path | Status | Notes |
|---|---|---|
| `old/` | Removed | Superseded experimental scripts, sample videos, calibration artifacts, and historical logs were removed from the current branch. |
| `yolov8_model/` | Removed | Included unverified third-party detector weights and training/validation samples; not part of the public project. |
| `yolov8_model_v2/` | Removed | Unused second training run and its artifacts; not part of the public project. |
| `.deprecated/` | Retained temporarily | Earlier prototypes remain isolated from the maintained workflow and may be reviewed for a later cleanup. |
| `OBS/` | Retained | Optional camera identification, OBS capture tests, and earlier calibration diagnostics. Verify platform-specific assumptions before running. |
| `runs/detect/` | Generated output excluded | Personal test media was removed from rewritten branch histories. New inference output is ignored and should remain local unless a reviewed, non-sensitive example is deliberately added elsewhere. |

## Detector checkpoint policy

The live tracker requires a checkpoint path through its `--model` argument. No YOLO weights or training/validation images are distributed here. Supply a checkpoint only when you have verified its source and the terms that apply to your intended use.

The earlier model-run artifacts were removed because their provenance and redistribution rights were not sufficiently established, and the second run was not used by the live tracker. Do not describe those artifacts as BINgo-trained results or use their former training metrics as evidence of BINgo ball-detection performance.

## Cleanup policy

1. Keep active source files and required calibration artifacts in their current locations until the run sheet and imports have been tested after any move.
2. Keep detector checkpoints and datasets outside the repository unless their provenance and redistribution rights are verified.
3. Treat inference outputs as generated files. A selected, reviewed sample can later be copied into a dedicated documentation-assets folder; bulk output directories should not become part of the source workflow.
4. Keep credentials out of the repository. Use environment variables or a local, untracked .env file for secrets.

The purpose of this structure is to make the maintained implementation clear without presenting abandoned experiments or unverified third-party artifacts as supported project components.
