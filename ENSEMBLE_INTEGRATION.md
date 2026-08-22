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

The software path is complete. A numerical three-model result cannot yet be
reported because this checkout does not contain a pinna-finetuned PTv3
checkpoint. The S3DIS checkpoint under Pointcept is generic pretraining and
does not contain the trained 85-landmark heads.

## Artifact Inventory

- External PointNet++ checkpoint, epoch 195, saved validation MED `1.329 mm`
  (not committed to Git):
  `artifacts/hybrid_pointnet_unet_run_2026-07-23/checkpoints/best_model.pt`
- External U-Net checkpoint, epoch 38 (not committed to Git):
  `artifacts/hybrid_pointnet_unet_run_2026-07-23/checkpoints_2d/best_model.pt`
- Included shared PointNet++/U-Net split:
  `artifacts/hybrid_pointnet_unet_run_2026-07-23/checkpoints/split.json`
- Included full 200-subject U-Net predictions:
  `artifacts/ensemble_inputs/unet_xz_predictions.csv`
- PointNet++ label-free adapter:
  `pipeline/inference.py` and `pipeline/infer_dataset.py`
- PTv3 label-free adapter:
  `ptv3_finetune_pipeline/inference.py` and
  `ptv3_finetune_pipeline/infer_dataset.py`
- Three-model tuning and deployment:
  `pipeline_2d/ensemble_three.py`
- Validation-only label attachment:
  `pipeline_2d/attach_ground_truth.py`

Still required for a real three-model result:

1. A pinna-finetuned PTv3 `best_model.pt` produced with
   `backbone=ptv3_finetune`.
2. Its matching `split.json`.
3. Fresh full-dataset PointNet++ and PTv3 label-free prediction CSVs.
4. Three-model weights tuned on a validation split unseen by all three models.

Checkpoint hashes are recorded in
`artifacts/ensemble_inputs/manifest.json`. Obtain the external model files
from the team artifact store and place them at the paths above before running
model inference.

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
  --checkpoint artifacts/hybrid_pointnet_unet_run_2026-07-23/checkpoints_2d/best_model.pt \
  --mesh-dir 2026_Munich_Tech_Arena_Datas/mesh \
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
  --checkpoint artifacts/hybrid_pointnet_unet_run_2026-07-23/checkpoints/best_model.pt \
  --mesh-dir 2026_Munich_Tech_Arena_Datas/mesh \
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
  --checkpoint artifacts/ptv3_pinna_run/best_model.pt \
  --mesh-dir 2026_Munich_Tech_Arena_Datas/mesh \
  --output artifacts/ensemble_inputs/ptv3_predictions.csv \
  --device cuda
```

Both 3D adapters use vertex XYZ, normals, 2 mm curvature, the fixed ear crop
with 5 mm padding, a deterministic 32,768-point pre-sample, point-cloud
normalization, and CUDA farthest-point sampling to each checkpoint's
`n_sample` value.

## 4. Confirm A Common Split

Fusion weights are valid only when validation subjects were unseen by all
three models. PointNet++ and U-Net already share a split. Confirm that the PTv3
split is identical before tuning:

```bash
python -c '
import json
a = json.load(open("artifacts/hybrid_pointnet_unet_run_2026-07-23/checkpoints/split.json"))
b = json.load(open("artifacts/ptv3_pinna_run/split.json"))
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
  --landmark-dir 2026_Munich_Tech_Arena_Datas/landmarks \
  --split-file artifacts/ptv3_pinna_run/split.json \
  --split val \
  --output artifacts/ensemble_tuning/pointnet_val_labelled.csv

python -m pipeline_2d.attach_ground_truth \
  --predictions artifacts/ensemble_inputs/ptv3_predictions.csv \
  --landmark-dir 2026_Munich_Tech_Arena_Datas/landmarks \
  --split-file artifacts/ptv3_pinna_run/split.json \
  --split val \
  --output artifacts/ensemble_tuning/ptv3_val_labelled.csv

python -m pipeline_2d.attach_ground_truth \
  --predictions artifacts/ensemble_inputs/unet_xz_predictions.csv \
  --landmark-dir 2026_Munich_Tech_Arena_Datas/landmarks \
  --split-file artifacts/ptv3_pinna_run/split.json \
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
  --weights artifacts/ensemble_weights/pointnet_ptv3_unet.json \
  --output artifacts/ensemble_outputs/pointnet_ptv3_unet_landmarks.csv
```

The final CSV contains fused XYZ, every source coordinate, selected weights,
model identities, and confidences for traceability. It has no `gt_*` columns.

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

For an integration-only smoke check, the archived PointNet++ stream was used
for both 3D inputs because the real PTv3 task checkpoint is absent. Tuning and
deployment processed all 2,550 held-out landmarks, the output contained no
ground-truth columns, and coordinates matched the archived PointNet++/U-Net
fusion within `1.5e-14 mm`. This validates plumbing only; it is not a PTv3
performance result.
