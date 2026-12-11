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

## What the repository's training artifacts show

There are two YOLO run directories:

- `yolov8_model/`
- `yolov8_model_v2/`

Each contains a `best.pt` and `last.pt` checkpoint, an `args.yaml` run configuration, a `results.csv`, and training/validation plots. The historical `old/README.md` describes the first model as a 47-epoch run and the second as a 300-epoch run on a 14,256-image dataset. The checked-in CSV logs do not agree with the first figure: `yolov8_model/results.csv` contains epochs 0–96 (97 logged epochs), while `yolov8_model_v2/results.csv` contains epochs 0–299 (300 logged epochs). The two CSV files have identical rows for epochs 0–96, and the run configurations differ in early-stopping patience (50 versus 200). This is consistent with deterministic runs from the same starting configuration using different patience settings, but the files alone do not prove the exact training workflow or checkpoint lineage.

These files establish that training-run artifacts are present in the repository. They do not, by themselves, establish whether those artifacts were copied from the flatypus project, recreated locally, or produced by another contributor. The live tracker uses `yolov8_model/weights/best.pt`; `yolov8_model_v2` is not the default live checkpoint.

## Provenance limitation

The exact binary identity of the active checkpoint has not been independently matched to a public upstream release. The checkpoint files in the two model directories have distinct hashes, so they should not be treated as interchangeable.

Accordingly, the defensible statement is:

> The detector and dataset lineage are associated by the historical project documentation with the flatypus Trash project and its Roboflow dataset. The repository also contains two YOLOv8 training-run artifact sets. The precise origin of each checkpoint binary and its redistribution terms remain to be verified.

Do not describe the active checkpoint as a direct upstream download or as a BINgo-trained model until its binary provenance is established. Do not claim an exact upstream checkpoint match without comparing the binary or a published checksum.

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
