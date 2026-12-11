# Third-party model provenance and licensing

## Detector currently used by BINgo

The live tracker loads this checkpoint by default:

```text
yolov8_model/weights/best.pt
```

The checkpoint is used as an object detector within BINgo's two-view tracking pipeline. BINgo does not claim to have created the upstream detector or its training dataset.

## Upstream project and dataset references

The repository's historical `old/README.md` identifies the model source as the flatypus **Trash** project and links to the Roboflow dataset. The project page also describes a two-camera trash-tracking system using a YOLOv8 detector trained on a large labelled image set.

References:

- [flatypus — Trash (project page)](https://devpost.com/software/trash)
- [flatypus — Trash dataset on Roboflow Universe](https://universe.roboflow.com/flatypus/trash-7kbr4/dataset/3)
- [Ultralytics YOLO](https://github.com/ultralytics/ultralytics)

The Roboflow dataset page identifies the dataset as an object-detection dataset and displays an MIT license for that dataset. That dataset license must not be assumed to automatically cover a separately distributed trained checkpoint, its model architecture, or the Ultralytics software used to run it.

## Provenance limitation

The repository contains more than one model directory and more than one checkpoint. The live tracker currently points to `yolov8_model/weights/best.pt`. The checkpoint files have distinct hashes, and the exact binary identity of the active checkpoint has not been independently matched to a public upstream release.

Accordingly, the defensible statement is:

> The detector is an externally sourced YOLOv8 checkpoint associated by the project's historical notes with the flatypus Trash project and its Roboflow dataset. The exact checkpoint binary and its redistribution terms remain to be verified.

Do not describe the checkpoint as BINgo-trained or BINgo-original unless training records establish that claim. Do not claim an exact upstream checkpoint match without comparing the binary or a published checksum.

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

These contributions should be described separately from the upstream model and dataset.

## Licensing checklist before redistribution

Before publishing or redistributing model weights:

1. Verify the source and redistribution terms for the exact checkpoint file.
2. Review the license and terms for the dataset used to train the upstream model.
3. Review the applicable Ultralytics YOLOv8 licensing terms for the way the software is used and distributed.
4. Preserve required notices and attribution.
5. If the checkpoint's redistribution rights are unclear, do not include the binary in a public release. Instead, document the expected path and provide instructions for obtaining it from an authorized source.

This document records provenance research, not legal advice. The dataset's displayed license alone is not sufficient evidence that every related artifact can be redistributed under the same license.
