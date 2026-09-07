# PointNet++ + PTv3 + U-Net Pinna Landmark Ensemble

## Status

The repository contains a complete three-model, label-free integration path:

```text
raw PLY mesh
  |-- PointNet++ --> 85 XYZ landmarks per ear --|
  |-- PTv3 -------> 85 XYZ landmarks per ear --|--> keyed convex fusion --> XYZ
  |-- 2.5D U-Net -> 85 XZ landmarks per ear ----|
```

For each landmark, the final coordinates are:

```text
X = w_pn_x * pointnet_x + w_pt_x * ptv3_x + w_u_x * unet_x
Y = w_pn_y * pointnet_y + w_pt_y * ptv3_y
Z = w_pn_z * pointnet_z + w_pt_z * ptv3_z + w_u_z * unet_z
```

Weights are non-negative and sum to one independently for each axis. They may
be global or contour-specific. A model may receive zero weight when it does
not help validation performance. Ground truth is used only by the separate
validation tuner and is never read during deployment.

The software and numerical evaluation paths are complete. An archived run
using frozen global weights achieved `1.260417 mm` mean 3D test error across
15 held-out subjects, compared with `1.323162 mm` for PointNet++ and
`1.403490 mm` for PTv3. This is a `4.74%` improvement over the best individual
model on that split.

The archived predictions were generated before the final fixed-order PTv3
inference change. Disabling all PTv3 serialization and pooling shuffle flags
reduced repeated one-mesh cross-process variation to `0.000802 mm` mean 3D
displacement, but full-dataset regeneration and fusion retuning remain
pending. Treat `1.260417 mm` as the original benchmark rather than the final
fixed-order reproducibility result.

## Repository And External Artifacts

The repository contains:

- Full 200-subject U-Net predictions:
  `artifacts/ensemble_inputs/unet_xz_predictions.csv`
- PointNet++ label-free adapter:
  `pipeline/inference.py` and `pipeline/infer_dataset.py`
- PTv3 label-free adapter:
  `ptv3_finetune_pipeline/inference.py` and
  `ptv3_finetune_pipeline/infer_dataset.py`
- Three-model tuning and deployment:
  `pipeline_2d/ensemble_three.py`
- One-command three-model inference:
  `pipeline_2d/infer_ensemble.py`
- Validation-only label attachment:
  `pipeline_2d/attach_ground_truth.py`

The following trained and generated artifacts are deliberately not committed
to Git and must be restored from the checksum-verified experiment archive:

```text
checkpoints/best_model.pt
checkpoints/split.json
checkpoints_2d/best_model.pt
checkpoints_ptv3/latest/ptv3_best_model.pt
checkpoints_ptv3/latest/ptv3_config.json
checkpoints_ptv3/latest/split.json
artifacts/ensemble_weights/pointnet_ptv3_unet_global_frozen.json
```

The external archive also preserves model prediction CSVs, validation-only
labelled CSVs, environment exports, logs, source snapshots, metrics, and
SHA-256 checksums. Repository metadata is recorded in
`artifacts/ensemble_inputs/manifest.json`.

## Coordinate And Row Contract

Every source prediction is keyed by:

```text
(subject_id, side, landmark_index)
```

Each included ear must contain every integer index from 0 through 84 exactly:

| Contour | Landmark indices |
| --- | --- |
| `outer_helix` | 0-24 |
| `concha` | 25-54 |
| `inner_helix` | 55-74 |
| `sup_antihelix` | 75-84 |

All coordinates are millimetres in the original mesh frame. PointNet++ and
PTv3 temporarily reflect right-ear Y into the positive-Y canonical frame, then
the new inference adapters restore the sign before export. U-Net predicts only
X and Z, which are unchanged by this reflection.

Do not use the archived `raw_predictions.csv` as the final PointNet++
deployment input: its right-ear Y remains in the old reflected evaluation
frame. Generate a fresh CSV using `pipeline.infer_dataset`.

The fusion CLI aligns semantic keys rather than row order. It stops on missing
keys, incomplete ears, invalid contours, non-finite coordinates, invalid
confidence, weights outside `[0, 1]`, or per-axis weights that do not sum to
one.

## 1. Generate U-Net X/Z

This stage runs locally on Apple MPS or on a cloud GPU and needs meshes only:

```bash
python -m pipeline_2d.infer_dataset \
  --checkpoint /path/to/checkpoints_2d/best_model.pt \
  --mesh-dir /path/to/mesh \
  --output artifacts/ensemble_inputs/unet_xz_predictions.csv \
  --device mps
```

The checked-in output already contains 34,000 rows: 200 subjects, two ears,
and 85 landmarks per ear.

## 2. Generate PointNet++ XYZ

Run PointNet++ on a Linux CUDA machine with a compatible `pointnet2_ops`
extension and Open3D:

```bash
python -m pipeline.infer_dataset \
  --checkpoint /path/to/checkpoints/best_model.pt \
  --mesh-dir /path/to/mesh \
  --output artifacts/ensemble_inputs/pointnet_predictions.csv \
  --device cuda
```

The adapter loads meshes without landmarks, reproduces the original fixed
crop and seven-channel representation, and restores right-ear Y before writing
the keyed CSV.

## 3. Generate PTv3 XYZ

Run PTv3 on Linux CUDA with Pointcept, `spconv`, Open3D, and
`pointnet2_ops` installed:

```bash
python -m ptv3_finetune_pipeline.infer_dataset \
  --checkpoint /path/to/checkpoints_ptv3/latest/ptv3_best_model.pt \
  --mesh-dir /path/to/mesh \
  --output artifacts/ensemble_inputs/ptv3_predictions.csv \
  --device cuda
```

Both 3D adapters use vertex XYZ, normals, 2 mm curvature, the fixed ear crop
with 5 mm padding, a seeded 32,768-point pre-sample, point-cloud normalization,
and CUDA farthest-point sampling to each checkpoint's `n_sample` value. PTv3
inference disables serialization-order shuffling on the backbone and every
pooling layer while leaving the training augmentation unchanged.

## 4. Confirm A Common Split

Fusion weights are valid only when validation subjects were unseen by all
three models. PointNet++ and U-Net already share a split. Confirm that the PTv3
split is identical before tuning:

```bash
python -c '
import json
a = json.load(open("/path/to/checkpoints/split.json"))
b = json.load(open("/path/to/checkpoints_ptv3/latest/split.json"))
for name in ("train", "val", "test"):
    print(name, set(a[name]) == set(b[name]), len(a[name]), len(b[name]))
'
```

All comparisons should print `True`. If they do not, subjects used to train
either model must not be used to tune the ensemble. Retraining with one shared
split is the cleanest resolution.

## 5. Prepare Validation Predictions

Attach labels to validation rows only. This adapter is deliberately separate
from inference and must not be used in deployment:

```bash
python -m pipeline_2d.attach_ground_truth \
  --predictions artifacts/ensemble_inputs/pointnet_predictions.csv \
  --landmark-dir /path/to/landmarks \
  --split-file /path/to/checkpoints_ptv3/latest/split.json \
  --split val \
  --output artifacts/ensemble_tuning/pointnet_val_labelled.csv

python -m pipeline_2d.attach_ground_truth \
  --predictions artifacts/ensemble_inputs/ptv3_predictions.csv \
  --landmark-dir /path/to/landmarks \
  --split-file /path/to/checkpoints_ptv3/latest/split.json \
  --split val \
  --output artifacts/ensemble_tuning/ptv3_val_labelled.csv

python -m pipeline_2d.attach_ground_truth \
  --predictions artifacts/ensemble_inputs/unet_xz_predictions.csv \
  --landmark-dir /path/to/landmarks \
  --split-file /path/to/checkpoints_ptv3/latest/split.json \
  --split val \
  --output artifacts/ensemble_tuning/unet_val_labelled.csv
```

## 6. Tune Three-Model Weights

```bash
python -m pipeline_2d.ensemble_three tune \
  --pointnet artifacts/ensemble_tuning/pointnet_val_labelled.csv \
  --ptv3 artifacts/ensemble_tuning/ptv3_val_labelled.csv \
  --unet artifacts/ensemble_tuning/unet_val_labelled.csv \
  --step 0.05 \
  --output artifacts/ensemble_weights/pointnet_ptv3_unet.json
```

The tuner evaluates global and contour-specific convex weights using a
multistart discrete block-coordinate search. It reports the individual 3D
baselines and two U-Net replacement baselines, then records the lower-error
validation mode as `recommended_mode`. Freeze this JSON before examining test
performance.

## 7. Produce The Label-Free Ensemble

```bash
python -m pipeline_2d.ensemble_three apply \
  --pointnet artifacts/ensemble_inputs/pointnet_predictions.csv \
  --ptv3 artifacts/ensemble_inputs/ptv3_predictions.csv \
  --unet artifacts/ensemble_inputs/unet_xz_predictions.csv \
  --weights /path/to/pointnet_ptv3_unet_global_frozen.json \
  --output artifacts/ensemble_outputs/pointnet_ptv3_unet_landmarks.csv
```

The final CSV contains fused XYZ, every source coordinate, selected weights,
model identities, and confidences for traceability. It has no `gt_*` columns.

## 8. Run Everything With One Command

On a CUDA host, the deployment wrapper generates all three model inputs and
applies frozen weights. PointNet++ and U-Net may share an environment, while
PTv3 can use its separate dependency environment:

```bash
python -m pipeline_2d.infer_ensemble \
  --mesh-dir /path/to/mesh \
  --pointnet-checkpoint /path/to/checkpoints/best_model.pt \
  --ptv3-checkpoint /path/to/checkpoints_ptv3/latest/ptv3_best_model.pt \
  --unet-checkpoint /path/to/checkpoints_2d/best_model.pt \
  --weights /path/to/pointnet_ptv3_unet_global_frozen.json \
  --pointnet-python /path/to/pinna/bin/python \
  --ptv3-python /path/to/pinna_ptv3/bin/python \
  --unet-python /path/to/pinna/bin/python \
  --output artifacts/deployment/pointnet_ptv3_unet_predictions.csv \
  --dry-run
```

Review the printed plan, then remove `--dry-run` to launch inference. The
wrapper retains intermediate model outputs, writes a JSON run summary, and
only replaces the final output after validating every expected semantic key
and confirming that no ground-truth fields are present.

## Performance-Sensitive Decisions

1. Keep both 3D preprocessing paths identical to their training
   representation. Crop, curvature, normals, sampling, or normalization drift
   can reduce performance.
2. Restore right-ear Y before tuning or deployment. Error magnitudes may look
   valid with reflected coordinates even though the submitted coordinates are
   wrong.
3. Allow zero weights. A three-model system should not force a weak model to
   contribute merely to call itself an ensemble.
4. Prefer global weights unless contour-specific weights produce a meaningful,
   repeatable validation gain. Fifteen validation subjects give limited
   evidence for many contour-specific parameters.
5. Confidence is exported for diagnostics but is not used as a gate because
   the three models' confidence scales are not calibrated against one another.
6. Do not apply the old B-spline smoothing. It worsened the archived baseline
   from `1.359 mm` to `2.264 mm`.
7. Keep PTv3 inference shuffling disabled recursively. Fixed input ordering
   removes the large stochastic component, although sparse CUDA operations may
   still differ by a few thousandths of a millimetre between processes.

## Two-Model Fallbacks

The earlier `pipeline_2d.ensemble` CLI remains available for either
PointNet++/U-Net or PTv3/U-Net. It is useful if PTv3 is unavailable or if
three-model validation assigns one 3D model zero weight throughout.

## Verification

Run the lightweight tests locally:

```bash
python -m unittest discover -s pipeline/tests -p 'test_*.py' -v
python -m unittest discover -s pipeline_2d/tests -p 'test_*.py' -v
python -m unittest discover -s ptv3_finetune_pipeline/tests -p 'test_*.py' -v
```

PointNet++ and PTv3 unit tests use fake models and avoid CUDA imports. Real
checkpoint inference for both 3D models requires Linux CUDA.

The 53 lightweight tests comprise 5 PointNet++ tests, 41 U-Net/ensemble tests,
and 7 PTv3 tests. A real one-mesh wrapper smoke run produced all 170 expected
landmarks without reading ground truth.

The archived frozen ensemble processed all 2,550 held-out test landmarks and
achieved `1.260417 mm`, improving on PointNet++ by `0.062746 mm` (`4.74%`) and
on PTv3 by `0.143074 mm` (`10.19%`). It beat PointNet++ on 11 of 15 test
subjects. The subject-bootstrap 95% interval versus PointNet++ was
`[-0.003708, 0.117068] mm`, so the improvement is promising but not
statistically conclusive. Regenerate PTv3 predictions with the fixed-order
inference path and retune only on validation data before reporting a final
reproducibility benchmark.
