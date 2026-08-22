# PointNet++ Pinna Landmark Pipeline

The original files in this directory train and evaluate the PointNet++
baseline. The deployment additions provide label-free inference from raw PLY
meshes:

- `inference.py`: lazy checkpoint loading, model prediction, physical-coordinate
  restoration, and right-ear Y restoration.
- `infer_dataset.py`: sorted, atomic batch export to the common keyed 3D CSV.

Run the trained model on a Linux CUDA machine from the repository root:

```bash
python -m pipeline.infer_dataset \
  --checkpoint artifacts/hybrid_pointnet_unet_run_2026-07-23/checkpoints/best_model.pt \
  --mesh-dir 2026_Munich_Tech_Arena_Datas/mesh \
  --output artifacts/ensemble_inputs/pointnet_predictions.csv \
  --device cuda
```

This requires Open3D and a `pointnet2_ops` extension compiled for the machine's
PyTorch and CUDA versions. It does not load landmark files.

Do not use the evaluator's historical `raw_predictions.csv` as a deployment
file because its right-ear Y values remain in the reflected canonical frame.
The new command restores them to the original mesh frame.

See `ENSEMBLE_INTEGRATION.md` for the full PointNet++ + PTv3 + U-Net workflow.
