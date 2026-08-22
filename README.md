# Huawei Pinna Landmark Ensemble

This branch packages a label-free, keyed three-model ensemble for automatic
pinna landmark extraction:

- PointNet++ predicts 85 XYZ landmarks per ear.
- PTv3 predicts 85 XYZ landmarks per ear.
- A 2.5D residual U-Net predicts 85 XZ landmarks per ear.
- Validation-only tuning learns non-negative, per-axis fusion weights.

Start with [ENSEMBLE_INTEGRATION.md](ENSEMBLE_INTEGRATION.md) for the complete
data contract, inference commands, tuning procedure, and current limitations.

## Current Status

- PointNet++, U-Net, PTv3 adapters, and three-model fusion are implemented.
- All 45 lightweight unit tests pass without loading CUDA models.
- The shared PointNet++/U-Net split and full label-free U-Net predictions are
  included.
- Trained PointNet++ and U-Net checkpoints are external artifacts and are
  identified by SHA-256 checksums in
  `artifacts/ensemble_inputs/manifest.json`.
- A pinna-finetuned PTv3 checkpoint is still required for a genuine
  three-model evaluation.

## Verification

From the repository root:

~~~bash
python -m unittest discover -s pipeline/tests -p 'test_*.py' -v
python -m unittest discover -s pipeline_2d/tests -p 'test_*.py' -v
python -m unittest discover -s ptv3_finetune_pipeline/tests -p 'test_*.py' -v
~~~

Real PointNet++ and PTv3 inference requires Linux, CUDA, and extensions built
for the selected PyTorch/CUDA combination. The third-party source trees are
not vendored. The tested revisions were:

- Pointcept: `2b97e6e77a5ad731778f268ccea28ed684367b3f`
- Pointnet2_PyTorch: `b5ceb6d9ca0467ea34beb81023f96ee82228f626`
