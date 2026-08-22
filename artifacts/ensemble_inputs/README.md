# Ensemble Inputs

## Available

`unet_xz_predictions.csv` is a label-free full-dataset export from the trained
2.5D residual U-Net.

- Subjects: 200
- Ears: 400
- Landmarks: 34,000
- Rows per ear: 85
- Coordinate frame: original mesh X/Z in millimetres
- Ground-truth columns: none
- SHA-256:
  `227dadd6a2adccc1bed8391e30cdd75ceacdcd54061c932e8565321718ade29f`

Its checkpoint is an external artifact expected at:

`../hybrid_pointnet_unet_run_2026-07-23/checkpoints_2d/best_model.pt`

Checkpoint SHA-256:
`cfc6a16b2402c629f23784795c4f8671fd561a875c09f215384639bf73597b95`

## PointNet++

The trained PointNet++ checkpoint is an external artifact expected at:

`../hybrid_pointnet_unet_run_2026-07-23/checkpoints/best_model.pt`

Checkpoint SHA-256:
`4976b6cb1a692c686e4cdfaeb41f210503262db978c2fc4f7ed88e8a9921abb2`

Generate `pointnet_predictions.csv` with `python -m pipeline.infer_dataset` on
a Linux CUDA machine. A fresh export is required so right-ear Y is restored to
the original mesh frame.

Neither checkpoint is committed to Git. Verify downloaded files using the
SHA-256 values above before inference.

## PTv3 Missing Artifact

`ptv3_predictions.csv` cannot be generated until a pinna-finetuned PTv3
checkpoint is available. The generic S3DIS model bundled under Pointcept is not
a substitute because it lacks the trained pinna landmark heads.

Once generated, PTv3 rows must contain `pred_x_mm`, `pred_y_mm`, and
`pred_z_mm` under the same `(subject_id, side, landmark_index)` keys as the
U-Net file. See the root `ENSEMBLE_INTEGRATION.md` for the command.
