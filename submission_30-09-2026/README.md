# Pinna landmark extraction — submission

Team submission for the 2026 Munich Tech Arena, "Automatic Extraction of
Anatomical Landmarks of Pinna Shape". Given a head-and-torso mesh, the
system returns the 85 landmarks of the left and the right pinna.

```
from src.estimator import LandmarkExtractor
extractor = LandmarkExtractor()          # default arguments, weights are found automatically
left, right = extractor.extract(mesh)    # trimesh.Trimesh in, two (85, 3) float arrays out, mm
```

## What is in the zip

| Path | Content |
| --- | --- |
| `src/estimator.py` | the `LandmarkExtractor` entry point |
| `src/*.py` | the inference code it uses (feature computation, stage 1, stage 2, ensembling) |
| `src/weights/` | trained checkpoints: `stage1/` and `refiner_00 … refiner_15/` |
| `src/Pointcept/` | Point Transformer V3 source (Pointcept, MIT licence), used by the refiners |
| `training/` | everything needed to reproduce the models: preprocessing, pretraining, training, evaluation |
| `requirements.txt` | Python dependencies for the evaluation machine |
| `TECHNICAL_REPORT.md` | the methodology document |

## How it works, in one paragraph

Two stages. **Stage 1** is a PointNet++ that looks at a fixed box beside the
head (8,192 points) and produces a rough set of landmarks, about 1.4 mm off.
Its only job is to say where the ear is: a tight box is drawn around its
landmarks with 6 mm of slack. **Stage 2** reads *every* mesh vertex inside
that box (about 24,000 points at the native 0.5 mm spacing) with a Point
Transformer V3 backbone. For each landmark every point casts a vote with a
weight and a 3D offset ("the landmark is this far from me, in this
direction"), and the landmark is the weighted average of the votes, so it
can sit between vertices. The backbone was pretrained with a
self-supervised objective on unlabelled patches cut from the training
scans, then fine-tuned on the landmarks. The refiners were trained on the
200 challenge subjects **plus 156 external heads with pseudo-labels**
(public HUTUBS and SONICOM scans, no annotations of their own, labelled by
our previous ensemble and used for training only; see the technical
report, Section 3.3). Several refiners are averaged, each run eight times
on random point subsets with small rotations, with the crop box extended
10 mm beyond the stage-1 landmarks. Finally the landmarks between each
contour's anchor points are re-spaced at equal distances along the
predicted curve, which is how the annotations are defined. Right ears are
mirrored into the left-ear frame at the start and mirrored back at the end.

## Environment

A CUDA GPU is required. The refiner uses `spconv` (sparse convolution) and
`torch-scatter`, both available as pip wheels for common CUDA versions;
pick the `spconv` build that matches the machine's CUDA (see
`requirements.txt`). Stage 1 uses `pointnet2_ops` when it is installed and
falls back to a pure-PyTorch implementation (`src/pn2_torch.py`) when it is
not, so no compiled extension is strictly required for stage 1.

Runtime is about 11 s per subject (both ears, 16 refiners with TTA) on one
GPU; memory below 8 GB.

## Reproducing the models

All scripts are in `training/` and are meant to be copied to a directory
that also holds `Data/mesh` and `Data/landmarks`. In order:

1. `preprocess_refine.py` — stores every vertex around each ear (stage-2 data)
2. `preprocess_patches.py` — cuts unlabelled patches from all scans (pretraining data)
3. `pretrain_ssl.py` — self-supervised pretraining of the PTv3 backbone
4. `train_stage1.py` — the PointNet++ localiser
5. `train_refine.py --pretrained <ssl_backbone.pt> --epochs 450 --patience 100` — the refiners; `--mode cv --fold k` for cross-validation, `--mode all` for the final models
6. `evaluate_cascade.py` — full pipeline evaluation with per-stage metrics
7. External heads for self-training: `preprocess_external.py --check` (frame / resolution check), `align_sonicom.py` (raw SONICOM scans → head frame), `pseudo_label.py` (label them with an ensemble); then step 5 again with `--extra_subjects ../Data/pseudo_HS.txt`
8. `package_submission.py` — builds this zip; `check_package_minimal.py` verifies it with only the packages in `requirements.txt`

SLURM job scripts (`*.sh`) show the exact settings used. `training/README.md`
has the details.

## Results on our held-out split (15 subjects never used for training or selection)

| Model | Mean landmark error |
| --- | --- |
| Best single model before this work (PTv3 on a downsampled crop) | 1.383 mm |
| Cascade, one refiner | 1.288 mm |
| Cascade, ten refiners averaged, rotation TTA | 1.207 mm |
| + anchor re-spacing post-process (draft submission, 24 Sep) | 1.179 mm |
| Five refiners trained with pseudo-labelled external heads, margin 10 mm | 1.158 mm |
| Final ensemble as shipped (see `manifest.json`) | see `CHECK_RESULT.txt` |

Update 30 Sep: the inner-helix tail rule of the landmark definition (points
65-74 re-spaced at the 55-64 step along the predicted tail curve,
`anchor_resample.apply(..., tail=True)`) is now enabled in `estimator.py`.
It had been switched off after a noisy 15-subject test; re-measured on all
370 out-of-fold ears of the five fold refiners it improves the mean error
from 1.0624 to 1.0572 mm (58% of ears better, subject-bootstrap P(gain) 0.95),
and by 0.002 mm on the test split with the full ensemble. On the same ground
truth the tail step equals the 55-64 step to 0.1% (median ratio 0.999), i.e.
the rule is the annotation definition. The re-spacing spline is also sampled
at 4000 points with linear interpolation instead of nearest-of-400, removing
up to 0.04 mm of along-curve rounding (together: 1.0624 -> 1.0565 mm
out-of-fold, 0.7063 -> 0.7026 on the test split). No other change.

Single-refiner error by 5-fold cross-validation over the 185 remaining
subjects: 1.272 mm (base recipe) → 1.241 (longer schedule) → 1.216 (pretraining)
→ 1.195 (pretraining on more patches) → 1.134 (self-training, round 1)
→ **1.080** (self-training, round 2).

## External data and third-party components

Two public head-scan datasets were used **without annotations**, for
self-training only (pseudo-labels produced by our own models):
[HUTUBS](https://depositonce.tu-berlin.de/items/dc2a3076-a291-417e-97f0-7697e332c960)
(TU Berlin, CC BY 4.0, 58 heads) and
[SONICOM](https://www.sonicom.eu/tools-and-resources/hrtf-dataset/)
(Imperial College London, MIT, subjects P0309–P0434 only, 98 heads; the
range P0001–P0308 that the challenge data comes from was excluded on
purpose). Self-supervised pretraining used only the challenge's own
training scans. Third-party code:
[Pointcept](https://github.com/Pointcept/Pointcept) /
[Point Transformer V3](https://arxiv.org/abs/2312.10035) (MIT),
[PointNet++](https://arxiv.org/abs/1706.02413) modules from
[Pointnet2_PyTorch](https://github.com/erikwijmans/Pointnet2_PyTorch) (MIT),
[spconv](https://github.com/traveller59/spconv),
[Open3D](https://github.com/isl-org/Open3D),
[trimesh](https://github.com/mikedh/trimesh),
[PyTorch](https://pytorch.org),
[timm](https://github.com/huggingface/pytorch-image-models).
Full citations are in `TECHNICAL_REPORT.md`.
