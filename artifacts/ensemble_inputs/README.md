# Ensemble Inputs

This directory defines the label-free prediction inputs consumed by the
PointNet++ + PTv3 + residual U-Net ensemble. Every file uses the semantic key
`(subject_id, side, landmark_index)`, contains 85 landmarks per ear, and stores
coordinates in millimetres in the original mesh frame.

## Committed Input

`unet_xz_predictions.csv` is the full-dataset export from the trained 2.5D
residual U-Net:

- Subjects: 200
- Ears: 400
- Landmarks: 34,000
- Predicted coordinates: X and Z
- Ground-truth columns: none
- SHA-256:
  `227dadd6a2adccc1bed8391e30cdd75ceacdcd54061c932e8565321718ade29f`

## External Experiment Archive

Checkpoints, PointNet++ and PTv3 prediction CSVs, frozen weights, labelled
validation files, test metrics, logs, source snapshots, and environment exports
are intentionally not committed to Git. They are preserved in the external,
checksum-verified archive named `three_model_ensemble_run_2026-09-06`.

Important archived identities:

| Artifact | SHA-256 |
| --- | --- |
| PointNet++ checkpoint | `4976b6cb1a692c686e4cdfaeb41f210503262db978c2fc4f7ed88e8a9921abb2` |
| PTv3 checkpoint | `9b6f3586ce0e0db5d74a05d843dc23950a9950224c868fa56a37bdbe78b43bd2` |
| U-Net checkpoint | `cfc6a16b2402c629f23784795c4f8671fd561a875c09f215384639bf73597b95` |
| Shared split | `b86addec4dae96b6aacb57af24058573f61db50c58beb0373fdc1475aefa1982` |
| PointNet++ predictions | `1315939ddeac4da9de1a4e577cf85f429c4246e1c118b8d1cc60c2717d817c59` |
| PTv3 predictions | `8a9c08bf64979dc7809d9795c10d84ad662dfb0be402169c2f0e9a3e24e361ee` |
| Frozen global weights | `2bfa898d5556f4380a78178f60e645c463d0eb7fb435a7a7db8e71bea0b64742` |

The archived PointNet++ and PTv3 CSVs each contain 34,000 label-free rows.
Both restore right-ear Y to the original mesh frame before export. Do not use
the older PointNet++ `raw_predictions.csv`, whose right-ear Y remains in the
reflected evaluation frame.

## Archived Benchmark

Frozen global fusion achieved `1.260417 mm` mean 3D error on 15 held-out test
subjects. PointNet++ achieved `1.323162 mm` and PTv3 achieved `1.403490 mm` on
the same keys, giving the ensemble a `4.74%` improvement over the best
individual model.

These archived predictions predate the final PTv3 fixed-order inference
change. The current adapter disables serialization and pooling shuffle flags,
reducing repeated one-mesh cross-process variation to `0.000802 mm` mean 3D
displacement. Full-dataset PTv3 regeneration and fusion retuning are still
pending, so preserve the archived files and report the score as the original
benchmark rather than a final fixed-order result.

## Regeneration

Use `pipeline.infer_dataset`, `ptv3_finetune_pipeline.infer_dataset`, and
`pipeline_2d.infer_dataset` to regenerate individual streams. Use
`pipeline_2d.infer_ensemble` to run all three models and frozen fusion from one
mesh directory. See `../../ENSEMBLE_INTEGRATION.md` for complete commands,
dependency requirements, validation-only tuning, and deployment safeguards.

Machine-readable paths, hashes, status, and benchmark provenance are recorded
in `manifest.json`.
