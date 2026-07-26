# Pinna Landmark Extraction — Report Draft

> **Status.** Every number below is traceable to a logged run; see
> [RESULTS.md](RESULTS.md) for where each came from. Anything not yet measured
> is marked `TBD` rather than estimated. Do not fill a TBD with a plausible
> number — the previous draft did that and the figures could not be reproduced.
>
> **Before submitting:** fill in team name and contact email, replace the TBDs,
> and delete this box.

## Basic Information

| Item | Details |
| --- | --- |
| Team Name | **TBD** |
| Contact Email | **TBD** |

## Core Idea and Innovation

Pinna landmarks are hard to localise because the four contours have genuinely
different geometric character: the outer helix is a long ridge, the concha a
smooth bowl, the superior antihelix a short junction. No single point-cloud
backbone is uniformly best at all of them.

We train two structurally different backbones on identical inputs and combine
them per contour. A PointNet++ encoder-decoder aggregates features by
max-pooling within local radius balls; a Point Transformer V3 style backbone
instead applies windowed self-attention over a Morton-serialised point
sequence, so points can attend across a whole window rather than only to a
local neighbourhood.

Measured per contour, they win different ones:

| Contour | PointNet++ | PTv3 | Better |
| --- | --- | --- | --- |
| outer_helix | 1.595 | 1.657 | PointNet++ |
| concha | 1.083 | 1.126 | PointNet++ |
| inner_helix | 1.645 | 1.684 | PointNet++ |
| sup_antihelix | 1.427 | **1.260** | PTv3 |

Selecting the better model per contour and weighting by contour size already
gives **1.387 mm** against 1.406 mm for the best single model. Our fusion stage
generalises this: it learns a convex blend weight per (contour, axis) on the
validation split, freezes it, and applies it once to test.

## Technical Solution

### 1. Preprocessing

Both branches share one cropping contract, so the backbones are never compared
across different inputs.

* **Canonicalisation.** Meshes are supplied aligned to the interaural axis.
  Right ears are reflected through the Y axis into the left ear's half-space,
  so a single model serves both; predictions are reflected back afterwards.
* **Crop.** A fixed anatomical bounding box with a 5 mm pad. Validated across
  all 400 training ears: no ear falls back, and no ground-truth landmark lies
  outside the box, with the tightest ear retaining 9.99 mm of clearance
  (median 16.3 mm).
* **Features.** Per point: position, surface normal, and curvature measured as
  surface variation (smallest eigenvalue of the local covariance over their
  sum) within a 2 mm neighbourhood — 7 channels, of which 4 are fed as
  features alongside XYZ.
* **Sampling.** 32,768 points retained per ear, farthest-point sampled to 8,192
  at training time, then normalised to the unit sphere.

Curvature is computed on a region 5 mm wider than the final crop. Since the
neighbourhood radius is 2 mm, every retained point still sees its complete
neighbourhood, making the result identical to whole-head computation at a
fraction of the cost.

### 2. Backbones

Both emit four per-contour heatmaps over the input points and recover
coordinates by soft-argmax, so the output contract is identical.

* **PointNet++ (MSG), 1.84M parameters.** Three multi-scale set-abstraction
  levels (2048/512/128 centroids) and three feature-propagation levels.
* **PTv3, 8.99M parameters.** Points are ordered along a Morton (Z-order)
  curve; each of three encoder stages applies windowed self-attention with
  shifted windows between blocks, pooling 4x per stage. The decoder is
  inverse-distance feature propagation with skip connections. Implemented in
  pure PyTorch with no compiled extensions.

### 3. Losses

Three terms, identical for both backbones:

* **Coordinate loss** — mean Euclidean distance between predicted and true
  landmarks, matching the evaluation metric directly.
* **Contour smoothness** — the norm of the second difference along each
  contour, penalising zig-zag in what should be a smooth curve.
* **Heatmap supervision** — Adaptive Wing loss against Gaussian targets
  (sigma 0.05 in unit-sphere units, roughly 3 mm). With ~8,000 background
  points per landmark, plain MSE collapses to predicting zero everywhere;
  Adaptive Wing upweights the foreground and is logarithmic near the landmark
  but linear for large errors.

Weights: 1.0 coordinate, 0.05 smoothness, 0.1 heatmap.

### 4. Per-contour fusion

For each contour and each axis independently, we grid-search a convex
combination of the backbones' predictions on the **validation** split in 0.05
steps, then freeze it. Test is read exactly once with frozen weights.

Splitting per axis as well as per contour reflects that the backbones differ
most in how they resolve depth versus in-plane position. Constraining weights
to the simplex keeps them interpretable and prevents any model receiving a
negative weight.

### 5. Submission

`LandmarkExtractor.extract()` receives an in-memory mesh and returns two
(85, 3) arrays. It reuses the preprocessing functions directly rather than
reimplementing them, so inference cannot drift from training; this is verified
by checking it recovers the same centroid and scale as the stored training
tensors for the same subject. The inference path depends only on numpy, scipy,
torch and trimesh. Choosing the PTv3 backbone additionally removes any need for
compiled CUDA extensions on the evaluation server.

## Experimental Results

Subject-level split of 170/15/15 subjects (340/30/30 ears), so both ears of a
subject always land in the same split and no subject leaks between train and
test. Metric is mean 3D Euclidean distance over 2,550 test landmarks.

| Method | Params | Test MED | Val MED | Epoch |
| --- | --- | --- | --- | --- |
| PointNet++ (MSG) | 1.84M | **1.406 mm** | 1.382 | 50 |
| PTv3 | 8.99M | 1.429 mm | 1.301 | 124 |
| PointNet++ with KAN heads | — | 1.523 mm | 1.360 | 76 |
| Per-contour fusion | — | `TBD` | — | — |

Per-contour selection bounds the fusion result at 1.387 mm; the fitted blend is
expected to improve on that, but the figure is not yet measured and must be
filled from an actual run before submission.

Error distribution for PTv3: 45.1% of landmarks within 1 mm, 77.1% within 2 mm,
92.3% within 3 mm, 98.3% within 5 mm. For PointNet++: 46.9%, 79.5%, 91.5% and
98.2% respectively.

### Negative results

We report these because they cost effort and constrain the design:

* **B-spline contour smoothing hurts.** Fitting a smoothing spline through each
  predicted contour degraded PTv3 from 1.429 mm to 2.232 mm, with the outer
  helix worst affected (1.657 → 2.821 mm). The predicted contours are already
  smoother than the true anatomy, so the spline pulls points off the ridge.
  Disabled everywhere.
* **KAN prediction heads did not help.** Replacing the convolutional heads with
  Kolmogorov-Arnold layers gave 1.523 mm against 1.406 mm for the same backbone
  with standard heads.

## Reproducibility

Preprocessing, training, evaluation and fusion all run from the repository:

```bash
make preprocess
python3 src/train.py --backbone ptv3 --epochs 200 --batch_size 4
python3 src/evaluate.py --tag ptv3 --split val
python3 src/evaluate.py --tag ptv3 --split test
make fuse TAGS="pointnet2 ptv3"
```

The split is written to `checkpoints/split.json` at training time and re-read by
evaluation, so every reported number refers to the same held-out subjects.

> **Outstanding.** The checkpoints behind the numbers above currently exist only
> on Colab, Kaggle and the university cluster. They must be committed before the
> results in this report can be regenerated from the repository.
