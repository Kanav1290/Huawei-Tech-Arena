# 2.5D X/Z Landmark Pipeline

This pipeline predicts the physical X and Z coordinates of all 85 pinna
landmarks from a canonical side-view depth image. It is designed to complement
3D landmark models: validation selects how much of the U-Net X/Z estimate and
each 3D estimate to use, while Y comes from the 3D models.

## Model and representation

- Input: `(2, 352, 256)` normalized depth and valid-pixel mask.
- Canonicalization: right-ear Y is reflected; X and Z remain in the original
  physical coordinate system.
- Crop provenance: the canonical bounds can be derived from the 170 training
  subjects with a 10 mm margin. Those bounds also contain every validation and
  test landmark; no held-out landmarks are needed to fit the representation.
- Network: coordinate-aware residual U-Net with GroupNorm, squeeze-excitation,
  full-resolution 85-channel heatmaps, and quarter-resolution deep supervision.
- Loss: focal Gaussian heatmap loss, differentiable coordinate loss, and
  contour-delta regularization.
- Decode: heatmap argmax with quarter-pixel refinement.
- Selection metric: mean 2D Euclidean X/Z error in millimetres on validation.

The default width of 32 is intentional. The dataset has only 340 training ears,
so a much larger image backbone raises overfitting and runtime risk. Width is a
CLI/checkpoint setting and can be increased after the first reproducible run.

## Interchange format

`xz_predictions.csv` contains one row per landmark, keyed by:

```text
subject_id, side, landmark_index
```

The deployment fields are `pred_x_mm` and `pred_z_mm`; pixel predictions and
confidence are included for diagnostics. Labelled evaluation exports also add
`gt_x_mm` and `gt_z_mm`. A 3D source additionally supplies `pred_y_mm`. Fusion
aligns semantic keys rather than relying on row order.

The legacy two-source fallback uses:

```text
fused = alpha * prediction_2d + (1 - alpha) * prediction_3d
```

The full three-model path instead learns convex PointNet++/PTv3/U-Net weights
for X/Z and PointNet++/PTv3 weights for Y. All weights are tuned only on
validation, then frozen before test or deployment.

## Label-free inference

Predict from a directory of meshes without landmark files:

```bash
python -m pipeline_2d.infer_dataset \
  --checkpoint artifacts/hybrid_pointnet_unet_run_2026-07-23/checkpoints_2d/best_model.pt \
  --mesh-dir 2026_Munich_Tech_Arena_Datas/mesh \
  --output artifacts/ensemble_inputs/unet_xz_predictions.csv \
  --device mps
```

Supported devices are CPU, Apple MPS, and CUDA. The checkpoint embeds the
projection contract, so inference uses the same crop, image dimensions, and
channel representation as training.

The prediction-only CSV has no `gt_*` columns. Input files are sorted by
subject ID and both ears are exported in left/right order.

## One-command three-model inference

`infer_ensemble.py` runs PointNet++, PTv3, U-Net, and frozen fusion from one
mesh directory. Each model can use a separate Python environment. The wrapper
retains the three intermediate prediction CSVs, validates their landmark keys,
rejects ground-truth fields, and publishes the final CSV atomically.

Inspect the execution plan without running inference:

```bash
python -m pipeline_2d.infer_ensemble \
  --mesh-dir /path/to/mesh \
  --pointnet-checkpoint /path/to/pointnet_best_model.pt \
  --ptv3-checkpoint /path/to/ptv3_best_model.pt \
  --unet-checkpoint /path/to/unet_best_model.pt \
  --weights /path/to/pointnet_ptv3_unet_global_frozen.json \
  --pointnet-python /path/to/pinna/bin/python \
  --ptv3-python /path/to/pinna_ptv3/bin/python \
  --unet-python /path/to/pinna/bin/python \
  --output artifacts/deployment/ensemble_predictions.csv \
  --dry-run
```

Remove `--dry-run` after reviewing the execution plan. By default, intermediate
files are stored in `ensemble_predictions_inputs/`, while execution metadata is
written to `ensemble_predictions_summary.json`.

## Ensemble integration

`ensemble_three.py` combines this model with keyed PointNet++ and PTv3 XYZ
predictions. Validation tunes non-negative per-axis weights that sum to one;
U-Net contributes X/Z while the two 3D models jointly provide Y.

```bash
python -m pipeline_2d.ensemble_three apply \
  --pointnet artifacts/ensemble_inputs/pointnet_predictions.csv \
  --ptv3 artifacts/ensemble_inputs/ptv3_predictions.csv \
  --unet artifacts/ensemble_inputs/unet_xz_predictions.csv \
  --weights /path/to/pointnet_ptv3_unet_global_frozen.json \
  --output artifacts/ensemble_outputs/pointnet_ptv3_unet_landmarks.csv
```

The older `ensemble.py` two-source path remains available as a fallback.

For the complete checkpoint, validation-tuning, and coordinate-frame contract,
see `ENSEMBLE_INTEGRATION.md` in the repository root.

The Slurm shell files remain as historical training scripts from the original
CSF3 run. They are not required for local inference or CSV-level fusion.
