# Pinna PTv3 Pipeline

This directory contains the PTv3 training pipeline plus a new
label-free deployment adapter.

## Deployment Modules

- `preprocessing.py`: builds the same seven-channel ear point representation
  as training without loading landmarks.
- `inference.py`: restores a compatible checkpoint, performs model inference,
  converts normalized coordinates to millimetres, and restores right-ear Y.
- `prediction_io.py`: emits one keyed row per 3D landmark.
- `infer_dataset.py`: processes a directory of meshes into one atomic CSV.

Run from the repository root on Linux CUDA:

```bash
python -m ptv3_finetune_pipeline.infer_dataset \
  --checkpoint /path/to/pinna_ptv3/best_model.pt \
  --mesh-dir /path/to/mesh \
  --output artifacts/ensemble_inputs/ptv3_predictions.csv \
  --device cuda
```

The checkpoint must come from `train.py` with
`backbone=ptv3_finetune`. It must contain `model_state` and the saved `args`
dictionary. The generic S3DIS Pointcept checkpoint is suitable as pretraining
input during training, but it is not a finished pinna-landmark checkpoint.

`environment.yml` records environment provenance from the teammate's system.
Recreate the environment on a Linux CUDA machine and build `pointnet2_ops`
for that machine's PyTorch/CUDA combination. Third-party source trees are not
vendored; the repository root README records the tested commits.

Unit tests avoid heavy Pointcept imports:

```bash
python -m unittest discover \
  -s ptv3_finetune_pipeline/tests \
  -p 'test_*.py' \
  -v
```

See `ENSEMBLE_INTEGRATION.md` at the repository root for validation tuning and
deployment fusion.
