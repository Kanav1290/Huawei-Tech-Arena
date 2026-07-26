# Pinna Landmark Extraction — Report Draft

> **Format.** This follows the Huawei proposal template used by the 23 July
> draft: Basic Information, Core Idea and Innovation, Technical Solution
> (System Architecture, Implementation Plan), Risks and Challenges, Other Notes
> or Questions, References. Keep those headings. The deliverable is a Word
> document, not a research paper — this markdown is a working draft to paste in.
>
> **Numbers.** Every figure below is traceable to a logged run; see
> [RESULTS.md](RESULTS.md). Anything unmeasured is marked `TBD`. Do not fill a
> TBD with a plausible value — that is precisely how the previous draft's
> results table came to contain figures that no run produced.
>
> Delete this box before submitting.

## Basic Information

| Item | Details |
| --- | --- |
| Team Name | **TBD** |
| Contact Email | **TBD** |

## Core Idea and Innovation

The four pinna contours have genuinely different geometric character: the outer
helix is a long thin ridge, the concha a smooth bowl, the superior antihelix a
short junction between structures. A single point-cloud backbone is therefore
unlikely to be uniformly best across all of them, and our measurements confirm
it is not.

We train two structurally different backbones on identical inputs and combine
them per contour. A PointNet++ encoder–decoder aggregates features by
max-pooling within local radius balls, which captures local surface shape well.
A Point Transformer V3 style backbone instead applies windowed self-attention
over a Morton-serialised point sequence, so points can attend across an entire
window rather than only to an immediate neighbourhood — better suited to
structures whose two sides must be related, such as the helix ridge.

Measured per contour on the held-out test ears, they win different contours:

| Contour | PointNet++ | PTv3 | Better |
| --- | --- | --- | --- |
| outer_helix | 1.595 mm | 1.657 mm | PointNet++ |
| concha | 1.083 mm | 1.126 mm | PointNet++ |
| inner_helix | 1.645 mm | 1.684 mm | PointNet++ |
| sup_antihelix | 1.427 mm | **1.260 mm** | PTv3 |

Selecting the better backbone per contour, weighted by contour size, already
yields **1.387 mm** against 1.406 mm for the best single model. Our fusion stage
generalises this into a learned convex blend per contour and axis, fitted on
validation and frozen before test is read.

| Method | Evaluation quantity | Mean error |
| --- | --- | --- |
| PointNet++ (MSG), 1.84M params | Test XYZ, 2550 landmarks | 1.406 mm |
| PTv3, 8.99M params | Test XYZ, 2550 landmarks | 1.429 mm |
| PointNet++ with KAN heads | Test XYZ, 2550 landmarks | 1.523 mm |
| Per-contour fusion | Test XYZ, 2550 landmarks | `TBD` |

Error distribution for the best single model (PointNet++): 46.9% of landmarks
within 1 mm, 79.5% within 2 mm, 91.5% within 3 mm, 98.2% within 5 mm.

## Technical Solution

### System Architecture

Both backbones consume the same cropped, canonicalised point cloud and emit the
same output contract — four per-contour heatmaps over the input points, decoded
to coordinates by soft-argmax — so they are directly comparable and directly
fusible. A validation-fitted, frozen fusion rule combines them per contour and
axis.

*Figure 1. Shared preprocessing feeding the PointNet++ and PTv3 branches, with
validation-only per-contour fusion.* **TBD — diagram still to be drawn.**

### Implementation Plan

**1. Preprocessing (shared contract).** Right ears are reflected through the Y
axis into the left ear's half-space so a single model serves both; predictions
are reflected back afterwards. A fixed anatomical bounding box with a 5 mm pad
isolates the ear. Per point we compute the surface normal and curvature, the
latter as surface variation — the smallest eigenvalue of the local covariance
over the sum of eigenvalues — within a 2 mm neighbourhood. 32,768 points are
retained per ear, farthest-point sampled to 8,192 at training time, then
normalised to the unit sphere.

Curvature is computed on a region 5 mm wider than the final crop. Because the
neighbourhood radius is 2 mm, every retained point still sees its complete
neighbourhood, so the values are identical to whole-head computation at a small
fraction of the cost.

**2. The 3D branches.** PointNet++ (MSG) uses three multi-scale set-abstraction
levels (2048/512/128 centroids) and three feature-propagation levels, 1.84M
parameters. PTv3 orders points along a Morton (Z-order) curve and applies three
encoder stages of windowed self-attention with shifted windows between blocks,
pooling 4× per stage, with an inverse-distance-weighted feature-propagation
decoder; 8.99M parameters, implemented in pure PyTorch with no compiled
extensions.

**3. Losses.** Three terms, identical for both backbones: a coordinate loss
(mean Euclidean distance, matching the evaluation metric directly); a contour
smoothness term (norm of the second difference along each contour, penalising
zig-zag in what should be a smooth curve); and Adaptive Wing loss on Gaussian
target heatmaps (σ = 0.05 in unit-sphere units, ≈3 mm). The last matters
because with roughly 8,000 background points per landmark, plain MSE collapses
to predicting near-zero everywhere; Adaptive Wing upweights the foreground and
is logarithmic near the landmark but linear for large errors. Weights are 1.0,
0.05 and 0.1 respectively.

**4. Model selection without test contamination.** Subject-level split of
170/15/15 subjects (340/30/30 ears), so both ears of a subject always fall in
the same partition and no subject leaks between train and test. Checkpoints are
selected on validation MED only.

**5. Fusion.** For each contour and each axis independently, a convex
combination of the backbones is grid-searched on the **validation** split in
0.05 steps and then frozen. Test is read exactly once, with frozen weights.
Splitting per axis as well as per contour reflects that the backbones differ
most in how they resolve depth versus in-plane position; constraining the
weights to the simplex keeps them interpretable and prevents any model
receiving a negative weight.

**6. Submission.** `LandmarkExtractor.extract()` receives an in-memory mesh and
returns two (85, 3) arrays. It reuses the preprocessing functions directly
rather than reimplementing them, so inference cannot drift from training; this
is verified by confirming it recovers the same centroid and scale as the stored
training tensors for the same subject.

### Validated design decisions

Two approaches were tested and rejected. Both are reported because they cost
real effort and constrain the final design.

* **B-spline contour smoothing degrades accuracy.** Fitting a smoothing spline
  through each predicted contour moved PTv3 from 1.429 mm to 2.232 mm, with the
  outer helix worst affected (1.657 → 2.821 mm). The predicted contours are
  already smoother than the true anatomy, so the spline pulls points off the
  ridge. Disabled throughout.
* **KAN prediction heads did not help.** Replacing the convolutional heads with
  Kolmogorov–Arnold layers gave 1.523 mm against 1.406 mm for the same backbone
  with standard heads.

## Risks and Challenges

* **Fixed crop bounds may not cover an unseen head.** The bounds were fitted on
  the released population. Validated across all 400 training ears: no ear
  triggers the fallback and no ground-truth landmark lies outside the box, with
  the tightest ear retaining 9.99 mm of clearance (median 16.3 mm). Mitigation:
  the extractor warns and falls back to the wider half-head region rather than
  failing, so one atypical subject cannot void a submission run.
* **Limited data.** Only 340 training ears. Mitigation: geometric augmentation
  (rotation, anisotropic scaling, translation, point dropout and occlusion),
  validation-based checkpointing, and early stopping.
* **Dependency risk on the evaluation server.** PointNet++ requires the
  `pointnet2_ops` CUDA extension to compile on the grader. Mitigation: the PTv3
  branch requires no compiled extensions, and the inference path depends only
  on numpy, scipy, torch and trimesh, so a submission can avoid the build
  entirely at near-identical accuracy.
* **Reproducibility.** Results must be regenerable from the repository rather
  than from notebook sessions. Mitigation: the split is written to disk at
  training time and re-read at evaluation, and predictions are archived per
  model and split.

## Other Notes or Questions

Assumptions: hidden inputs retain the released millimetre scale, the stated
coordinate convention (Y along the interaural axis), and the 85-landmark
ordering.

**Outstanding before submission.** The checkpoints behind the results above
currently exist only on Colab, Kaggle and the university cluster, and must be
committed before these numbers can be regenerated from the repository. The
fusion figure is `TBD` until that happens.

## References

1. C. R. Qi et al., "PointNet++: Deep Hierarchical Feature Learning on Point
   Sets in a Metric Space," NeurIPS 2017.
2. X. Wu et al., "Point Transformer V3: Simpler, Faster, Stronger," CVPR 2024.
3. X. Wang et al., "Adaptive Wing Loss for Robust Face Alignment via Heatmap
   Regression," ICCV 2019.
4. Z. Liu et al., "Swin Transformer: Hierarchical Vision Transformer using
   Shifted Windows," ICCV 2021.
5. Z. Liu et al., "KAN: Kolmogorov–Arnold Networks," 2024.

> **TBD** — confirm and add arXiv:2312.10035, shared in the team chat on
> 26 June; I could not extract its title to cite it accurately.
