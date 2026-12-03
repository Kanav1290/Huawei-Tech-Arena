# Automatic extraction of pinna landmarks from 3D head scans

Team ARK-X's solution to the pinna-landmark track of the **2026 Huawei Munich Tech Arena**, awarded **Second Prize**.

Given a 3D head-and-torso mesh, the system returns 85 anatomical landmarks on each ear, on four contours: outer helix (25 points), concha (30), inner helix (20) and superior antihelix (10). Accuracy is the mean Euclidean distance (MED) between predicted and annotated landmarks.

| Evaluation | MED |
| --- | --- |
| Organisers' hidden test set, best submission | **1.036 mm** |
| Single refiner, 5-fold cross-validation over 185 subjects, final recipe | 1.055 mm |

## How it works

```
head mesh ─► features ─► stage 1: PointNet++ ─► box ─► stage 2: PTv3 refiner ensemble ─► anchor re-spacing ─► 85 landmarks per ear
             normals,     coarse landmarks       +10 mm   every vertex in the box votes      points between anchors
             curvature    on a fixed region                with a weight and a 3D offset     spaced evenly by arc length
```

1. **Features.** Every vertex gets its normal and a curvature value from its 2 mm neighbourhood. Right ears are mirrored so both ears look like a left ear.
2. **Stage 1, localisation.** A PointNet++ reads 8,192 points from a fixed region beside the head and predicts rough landmarks (about 1.4 mm). Their bounding box, padded by 10 mm, becomes the stage-2 crop.
3. **Stage 2, refinement.** A Point Transformer V3 reads every mesh vertex in the crop (up to 20,480 per pass). For each landmark, every point outputs a weight and a 3D offset; the landmark is the weighted mean of point plus offset, so it can fall between vertices.
4. **Ensemble.** Several refiners, eight passes each, with random point subsets and small rotations, averaged.
5. **Re-spacing.** The annotation protocol fixes 14 anchors and spaces the other landmarks evenly between them. Predicted anchors are kept; the points between them are re-spaced along the predicted curve.

Two training ideas account for most of the accuracy:

- **Self-supervised pre-training** of the PTv3 backbone on 24,000 unlabelled patches cut from the training scans (point contrast plus masked normal and curvature prediction).
- **Self-training** on 156 public head scans with no annotations (HUTUBS, and SONICOM subjects P0309 onwards), labelled by the ensemble and used as extra training data.

The full method, the ablations and what was tried and rejected are in [TECHNICAL_REPORT.md](TECHNICAL_REPORT.md).

## Repository layout

```
src/                 inference package: src.estimator.LandmarkExtractor
  estimator.py       entry point
  Pointcept/         trimmed copy of Pointcept (MIT), Point Transformer V3 only
  weights/           model checkpoints go here (not included, see below)
training/            preprocessing, pre-training, training, pseudo-labelling, evaluation, packaging
TECHNICAL_REPORT.md  method, experiments and references
requirements.txt     dependencies for inference
```

## Inference

```bash
pip install -r requirements.txt     # pick the spconv build that matches your CUDA version
```

```python
import trimesh
from src.estimator import LandmarkExtractor

extractor = LandmarkExtractor()                  # finds the weights under src/weights/
left, right = extractor.extract(trimesh.load("head.ply", process=False))
# left, right: (85, 3) arrays in millimetres, in the mesh's coordinate frame
```

A CUDA GPU is required (sparse convolutions). Two optional compiled packages, `pointnet2_ops` and `torch-scatter`, are used when available; otherwise pure-PyTorch fallbacks in `src/` give the same results. One subject takes about 7 s on one GPU with eight refiners.

**Weights.** Checkpoints are not stored in this repository. The extractor expects:

```
src/weights/stage1/{best_model.pt, config.json}
src/weights/refiner_00/{best_model.pt, config.json}
src/weights/refiner_01/...                      any number of refiners, all averaged
```

## Training

The challenge data is not included: it was provided by the organisers under their terms. The training scripts expect this layout, set with the `HUAWEI_DIR` environment variable (default `~/Huawei`):

```
$HUAWEI_DIR/Data/mesh/P0001.ply
$HUAWEI_DIR/Data/landmarks/P0001_left_ear_landmarks.csv
$HUAWEI_DIR/Pointcept/            a Pointcept checkout (the trimmed copy in src/Pointcept also works)
$HUAWEI_DIR/runs_cascade/         training runs are written here
```

Run from `training/`. The `.sh` files are SLURM job scripts for a GPU cluster and show the exact settings used.

| Step | Script | Notes |
| --- | --- | --- |
| 1. Stage-2 training crops | `preprocess_refine.py` | every vertex near each ear |
| 2. Pre-training patches | `preprocess_patches.py` | 50 mm cubes from all scans |
| 3. Self-supervised pre-training | `pretrain_ssl.py --epochs 50` | about a day on one GPU |
| 4. Stage 1 | `train_stage1.py --mode all` | PointNet++ localiser |
| 5. Refiners | `train_refine.py --pretrained <ssl_backbone.pt> --epochs 450 --patience 100 --drop_path 0.3 --no_local_refine` | `--mode cv --fold k` for cross-validation (`train_cv.sh` submits all five), `--mode all` for final models |
| 6. Evaluation | `evaluate_cascade.py`, `eval_cv_anchor.sh` | per-stage metrics; re-spacing on out-of-fold predictions |
| 7. External heads | `preprocess_external.py --check`, `align_sonicom.py` | frame check; registration of raw SONICOM scans |
| 8. Pseudo-labels | `pseudo_label.py` | labels external heads with an ensemble |
| 9. Self-training | step 5 with `--extra_subjects <list>` | external heads go into training only, never validation |
| 10. Package | `package_submission.py`, `check_package_minimal.py` | builds and verifies the deployable package |

Every design decision was made on 5-fold cross-validation over 185 subjects; 15 subjects were held out and never used for training or selection.

## Data and licences

- **Challenge data:** provided by the competition organisers; not redistributed here.
- **HUTUBS** (TU Berlin, CC BY 4.0): https://depositonce.tu-berlin.de/items/dc2a3076-a291-417e-97f0-7697e332c960
- **SONICOM** (Imperial College London, MIT): https://www.sonicom.eu/tools-and-resources/hrtf-dataset/. The challenge scans are drawn from SONICOM subjects P0001 to P0308, so that whole range was excluded; only P0309 onwards was used.
- Third-party code is listed in [THIRD_PARTY.md](THIRD_PARTY.md).

## Team

Arnav Gupta, Kanav Gupta, Xiao Ma, Rodrigo Watanabe
