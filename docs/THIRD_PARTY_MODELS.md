# Third-party model provenance and licensing

## Detector interface

The live tracker uses a YOLO detector, but this repository does not distribute detector weights. A checkpoint must be supplied explicitly with the required `--model` argument:

```bash
python3 live_tracker_split.py --model /path/to/authorized/ball_detector.pt
```

The checkpoint is an external dependency. Verify its source and the terms that apply to your intended use before obtaining or redistributing it.

## Previously investigated upstream lineage

Earlier project documentation and the project's development notes associated the detector/data lineage with the flatypus **Trash** project and its Roboflow dataset. The exact identity of the checkpoint previously present in this repository was not independently matched to a public upstream release.

References for provenance research:

- [flatypus — Trash (project page)](https://devpost.com/software/trash)
- [flatypus — Trash dataset on Roboflow Universe](https://universe.roboflow.com/flatypus/trash-7kbr4/dataset/3)
- [Ultralytics YOLO](https://github.com/ultralytics/ultralytics)

The Roboflow dataset page displays an MIT license for the dataset. That license must not be assumed to automatically cover a separately distributed trained checkpoint, its model architecture, or the Ultralytics software used to run it.

## Repository cleanup

The former `yolov8_model/` and `yolov8_model_v2/` directories have been removed from the current repository tree. They contained detector checkpoints and training/validation artifacts whose precise provenance and redistribution terms had not been established. The second directory was not used by the live tracker.

No training images from those directories are intentionally included in the current repository. The removed artifacts should not be presented as BINgo-owned training data or as evidence of BINgo detector performance.

## BINgo-specific engineering work

The detector is one component of the system. The BINgo repository's project-specific engineering work includes:

- acquisition of two camera views through an OBS split-feed workflow;
- ChArUco-based stereo calibration and floor/world-frame definition;
- geometric association of detections across views;
- stereo triangulation into metric 3D coordinates;
- six-state position/velocity estimation with a Kalman filter;
- gravity-based and optional quadratic-drag trajectory propagation;
- predicted landing-point visualization and throw logging;
- offline comparison of predicted landing points with measured or hindsight-estimated outcomes.

These contributions should be described separately from any upstream model and dataset.

## Licensing checklist before using an external checkpoint

Before using or redistributing model weights:

1. Verify the source and usage/redistribution terms for the exact checkpoint file.
2. Review the license and terms for the dataset used to train the model, where known.
3. Review the applicable Ultralytics YOLO licensing terms for the way the software is used and distributed.
4. Preserve required notices and attribution.
5. If the checkpoint's terms are unclear, do not include the binary in a public release. Obtain an authorized alternative or keep the checkpoint local.

This document records provenance research, not legal advice. A dataset's displayed license alone is not sufficient evidence that every related artifact can be redistributed under the same license.
