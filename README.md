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

- Label-free PointNet++, PTv3, and U-Net inference adapters are implemented.
- A one-command wrapper runs all three models and applies frozen fusion weights.
- All 53 lightweight unit tests pass.
- An archived experiment achieved `1.260417 mm` mean test error, improving on
  PointNet++ (`1.323162 mm`) by `4.74%`.
- Checkpoints, generated predictions, and the experiment archive are external
  artifacts and are not committed to Git.
- PTv3 inference now reconstructs the training configuration and disables
  serialization-order shuffling during inference.
- Full-dataset PTv3 regeneration and fusion retuning with the fixed-order
  inference path remain pending. The archived score should therefore be
  described as the original benchmark, not the final reproducibility result.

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
