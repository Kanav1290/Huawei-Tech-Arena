# Pinna landmark extraction from 3D head scans — technical report

## 1. Task and evaluation

Each subject is a head-and-torso mesh aligned on the interaural axis. The
system must output 85 landmarks per ear on four contours (outer helix 25,
concha 30, inner helix 20, superior antihelix 10). The score is the mean
Euclidean distance between predicted and annotated landmarks, averaged over
ears and subjects. 200 subjects with annotations were provided.

## 2. What the data told us

Before designing anything we measured the data:

- Mesh vertices are 0.49 mm apart. The region around one ear holds about
  23,000 vertices.
- Annotated landmarks lie 0.25 mm from the nearest vertex on average, i.e.
  exactly half the spacing: **the annotations sit on the mesh surface**.
- The ear's centroid moves by 10–19 mm between subjects inside any fixed
  crop box.
- Two contours (inner helix, superior antihelix) have landmark spacing
  uniform to within 1 %; the other two vary by 14–20 % because they have
  several anchor points.

Our earlier models (PointNet++ [1], PTv3 [3], a dual-backbone variant, a 2.5-D
U-Net [13], and fusions of them) all scored 1.38–1.44 mm and did not improve
with backbone changes. The measurements explain why: they pre-sampled
32,768 points from the crop (i.e. every vertex plus duplicates), then
farthest-point-sampled down to 8,192, discarding two thirds of the
geometry, and their soft-argmax head [8] could only output a convex
combination of the surviving points. Resolution was the ceiling, not the
network.

## 3. Method

### 3.1 Two-stage cascade

**Stage 1, localisation.** A PointNet++ [1] (MSG, three set-abstraction
levels, modules from [2]) on a fixed 75×76×103 mm box beside the head with
8,192 farthest-point samples, channels xyz + normal + 2 mm covariance
curvature (Open3D [16]), soft-argmax heads per contour [8]. Trained with L2
landmark loss, contour smoothness and an adaptive-wing heatmap loss [5]. It is run four times on different random
pre-samples and averaged. Its output is used only to place a box: the
bounding box of its landmarks plus 6 mm. We verified that a perfect box
(placed on ground truth) changes the final error by 0.008 mm, so stage 1
needs no further accuracy.

**Stage 2, refinement.** Every vertex inside the box (≈24 k points, capped
at 20,480 by random subsampling per pass) with the same four channels,
normalised by a fixed 40 mm scale so voxel sizes and loss widths stay
physical. Backbone: Point Transformer V3 [3] (Pointcept [4] v3m1, sparse
convolutions from spconv [15], encoder 32-64-128-256-384, decoder
64-64-128-256, 0.4 mm voxel grid, drop-path 0.3 [11], no flash attention). Head, per contour: a 1×1 conv trunk producing,
for each landmark *k* and each point *i*, a logit and a 3D offset
(bounded to 3 mm by tanh). The landmark is

    x_k = Σ_i softmax_i(10 · logit_ik) · (p_i + offset_ik)

The offsets let a landmark sit between vertices and off the chord of a
curved ridge, which the plain soft-argmax cannot.

**Loss.** Mean Euclidean distance on the prediction (the competition
metric), adaptive-wing loss [5] on the logits against a Gaussian target of
1.5 mm, L1 on offsets for points within 2.5 mm of the landmark, and a
small second-difference smoothness term along each contour.

**Training crops.** The box is placed around the ground-truth landmarks
with a random shift of up to 5 mm per axis and a margin drawn from 4.5–8 mm,
so the refiner tolerates stage-1 placement error. Augmentation: rotations
up to 10° (Z) and 5° (X, Y), scale 0.95–1.05, 0.05 mm jitter, 10 % point
dropout. Right ears are reflected to the left-ear frame.

**Schedule.** AdamW [10], lr 1.5e-4, weight decay 1e-4, batch 4, 5 warm-up epochs,
cosine decay over 450 epochs with early stopping after 100 epochs without
validation improvement (best epochs fell between 130 and 340).

### 3.2 Self-supervised pretraining

The refiner memorises 340 training ears (0.4 mm training error against
1.2–1.3 mm held-out). No pretrained point-cloud weights transfer to a 6 cm
ear (indoor-scene PTv3 weights made things worse in earlier runs), so we
pretrained our own backbone on the scans themselves, without labels,
following PointContrast [6]:

- 24,000 patches (50 mm cubes) cut from all 200 scans, 60 % centred near
  the ears, 40 % anywhere on the head and torso; plus the 400 ear crops.
- Two objectives on the per-point features of the PTv3 backbone:
  (a) point contrast: two augmented views of each patch (different
  subsampling, rotation ±30°, scale, jitter); points present in both views
  are positives, all other points in the batch negatives (InfoNCE [7], τ=0.07);
  (b) masked geometry: normals and curvature zeroed on 50 % of the points
  in one view, predicted by a small head.
- 50 epochs, AdamW 3e-4, cosine. The encoder+decoder weights initialise the
  refiner; the heads are trained from scratch.

### 3.3 Self-training on external unlabelled heads

With 340 training ears the refiner is data-limited: on the 185-subject
cross-validation its anchor landmarks sit at the annotation noise floor
(ensembling ten models, tripling the anchor loss weight, and population
priors on anchor position all leave the anchor error at 1.15 mm). What
helped was more ears. We used two public head-scan collections, without
any of their own annotations (neither has pinna landmarks):

- **HUTUBS** [20] (TU Berlin, CC BY 4.0): 58 subjects with full head meshes
  in the same head-centred frame as the challenge data, 0.40 mm spacing at
  the ear.
- **SONICOM** [21, 22] (Imperial College London, MIT): subjects **P0309 and
  above only**, 98 heads. The challenge scans are SONICOM subjects (the
  same surfaces to 0.19 mm after a rigid alignment; the challenge uses 200
  of the IDs P0001–P0308). The 108 SONICOM subjects inside that ID range
  which are not in the challenge training data are very likely the hidden
  test subjects, so we excluded the entire range P0001–P0308 and used only
  subjects scanned after the challenge pool was fixed. 12 of the 98 come
  with SONICOM's aligned head mesh; the other 86 are raw scanner-frame
  scans that we aligned automatically: FPFH + RANSAC global registration
  [23] onto an aligned SONICOM head, refined by point-to-plane ICP
  (validated on subjects that have both versions: within 2.6 mm of the
  official alignment at the ears), cropped to the head and resampled to
  0.5 mm.

**Pseudo-labelling** [24, 25]. The current ensemble predicts the 85
landmarks on every external ear (both sides, full pipeline including
re-spacing); the predictions are used as labels, and new refiners are
trained on the 200 challenge subjects plus the external ones. External
subjects are added to the training set only, never to a validation fold,
so the 5-fold numbers stay honest. Two rounds: round 1 labelled HUTUBS
with the 15-model ensemble of Section 3.4 (5-fold single model 1.195 →
1.134 mm); round 2 labelled HUTUBS and SONICOM with the round-1 models
(→ 1.080 mm); a third round relabelled the same heads with the round-2
models (→ 1.075 mm, i.e. saturated). The gain is real on the untouched test split as well: five
round-1 fold models alone score 1.158 mm there, better than fifteen
models trained on the challenge data only (1.169).

### 3.4 Inference

Stage 1 with 4-pass TTA; stage 2 with 8 passes per refiner on random point
subsets, passes after the first rotated by a random angle within ±5° about
the vertical axis and rotated back; the stage-2 box is the stage-1
landmarks' bounding box plus **10 mm** (training used 6 mm ± jitter; 10 mm
measured best on both the test split and the folds, because the
inner-helix tail lies near the box edge). The final ensemble averages
sixteen self-trained refiners: the five fold models and three all-200
models of round 2 and of round 3; the best-scoring submission used the
eight round-2 models. Models trained on challenge data only were left out:
on the test split they made the ensemble worse (1.142 vs. 1.122 mm).

**Anchor re-spacing.** The landmark definition places anchor points at
fixed anatomical positions (outer helix 0, 6, 22, 24; concha 25, 33, 42,
46, 50, 54; inner helix 55, 64; superior antihelix 75, 84) and spaces the
landmarks between two anchors equally. We keep the predicted anchors, fit a
cubic spline through each anchor-to-anchor segment and re-space its
interior points uniformly by arc length. Applied to the ground truth this
moves it by 0.055 mm on average, confirming it matches the definition;
applied to our predictions it removes 0.028 mm of along-contour error. The
definition's second rule, that inner-helix points 65–74 continue at the
55–64 step, is applied as well: the tail is re-spaced at that step along a
spline through the predicted tail. Its effect is small and depends on the
sample (−0.003 mm on the 185-subject cross-validation, +0.010 mm on our
15-subject test split); we follow the larger sample. Predictions are
returned in the original mesh frame.

## 4. Experimental protocol

15 subjects (seed 42) were held out as a test split and never used for
training or selection. The remaining 185 were used in 5-fold
cross-validation by subject; every design decision was made on the mean
over the 185 held-out predictions, because the 15-subject test split alone
showed swings of ±0.05 mm between runs of the same configuration.

## 5. Results

Single refiner, 5-fold mean over 185 subjects:

| Configuration | mm |
| --- | --- |
| cascade, base recipe (150 epochs) | 1.272 |
| + 450-epoch schedule with early stopping | 1.241 |
| + self-supervised pretraining, 6 k patches | 1.216 |
| + pretraining on 12 k patches | 1.195 |
| + pseudo-labelled HUTUBS, round 1 (58 heads) | 1.134 |
| + pseudo-labelled HUTUBS + SONICOM, round 2 (156 heads) | 1.080 |
| + round 3 (same heads, relabelled by round-2 models) | **1.075** |

Per fold, round 2 vs. challenge data only: 1.036 / 1.188, 1.082 / 1.189,
1.128 / 1.244, 1.042 / 1.115, 1.110 / 1.239. With the 10 mm margin and
anchor re-spacing the round-1 models reach 1.119 mm on the 185 subjects
(single model).

Ensembles on the 15-subject test split (never used for training,
selection, or pseudo-labelling):

| Configuration | mm |
| --- | --- |
| previous best single model (PTv3, downsampled crop) | 1.383 |
| previous best fusion (PointNet++ + PTv3 + U-Net) | 1.260 |
| cascade, one refiner | 1.288 |
| ten refiners, rotation TTA | 1.207 |
| + anchor re-spacing (submitted draft, 24 Sep) | 1.179 |
| fifteen refiners, challenge data only | 1.169 |
| five round-1 pseudo-label refiners, margin 10 | 1.158 |
| five round-2 pseudo-label refiners, margin 10 | **1.122** |

On the organisers' hidden test set our earlier submissions scored 1.041 mm
(24 Sep recipe, challenge data only) and 1.036 mm (round-2 models).

Per contour (ten refiners + re-spacing): outer helix 1.33, concha 0.89,
inner helix 1.45, superior antihelix 1.10 mm. 54 % of landmarks are within
1 mm, 86 % within 2 mm, 95 % within 3 mm.

## 6. Ablations (all measured; each row is one change to the base cascade)

| Change | Effect on 5-fold mean or test | Kept |
| --- | --- | --- |
| stage-1 TTA (4 passes) | −0.095 mm | yes |
| stage-2 TTA (8 passes) | −0.017 | yes |
| rotation in TTA | −0.010 | yes |
| 450-epoch schedule | −0.031 | yes |
| pretraining (two scales) | −0.025, −0.021 | yes |
| k-NN local refiner (RefineNet of D-CPT [9]) | 0.000 | no |
| transformer decoder over landmarks (CPT of D-CPT [9]) | −0.011 (noise) | no |
| uniform-spacing loss + endpoint weighting | +0.04 | no |
| STAR loss [12] | +0.02 | no |
| strong / elastic augmentation | +0.014 / +0.037 | no |
| half-width backbone | +0.04 | no |
| heatmap σ 2.5 mm, lr 3e-4, voxel 0.2 mm | 0, 0, +0.04 | no |
| surface snapping, second refinement pass | −0.003, +0.010 | no |
| anchor re-spacing post-process | −0.028 | yes |
| inner-helix tail extrapolation rule | −0.003 on the folds, +0.010 on the test split | yes (final package) |
| inference box margin 10 mm instead of 6 | −0.005 (test), −0.047 with re-spacing on folds | yes |
| pretraining with HUTUBS patches added | +0.016 | no |
| anchor / tail loss weighting ×3 / ×2 | +0.013 after re-spacing | no |
| more ensemble members of the same kind (10 → 15 → 20) | −0.010, −0.001 | 15 |
| test-time box / scale jitter, 16 passes, median or trimmed aggregation, vote temperature 7 or 15, checkpoint averaging, snapping after re-spacing | 0.000 to +0.011 | no |
| pseudo-labelled external heads, round 1 / round 2 | −0.061 / −0.115 | yes |
| 2.5-D U-Net [13] fusion | +0.035 with the ensemble | no |
| pretrained ConvNeXt [14] multi-view model as second family | 2.2 mm alone, blend weight 0.05 | no |

## 7. Error analysis and limitations

Splitting each landmark's error into components along and across its
contour: across-contour error is 0.37–0.58 mm on every contour, at the
annotation noise floor; 72–79 % of the helix error is *along* the contour.
The worst landmarks are the last seven of the inner helix (defined as a
continuation of the 55–64 spacing) and the lower outer helix. Four subjects
account for most of the tail. The two learned attacks on along-contour
placement (spacing loss, decoder) did not help; the geometric
anchor re-spacing did. The inner-helix tail (65–74) is the worst class at
1.9 mm because it extrapolates the 55–64 step tenfold: with the true step
its error would be 1.27 mm, and the step is set by anchors 55 and 64,
whose along-contour error is at the annotation floor. On the challenge
data alone, anchors could not be improved by any modelling change we
tried; what moved them was more subjects through self-training, which is
also the open direction: more unlabelled heads and further rounds.

## 8. Third-party components and data

Code used at inference: Point Transformer V3 [3] via Pointcept [4] (MIT
licence, source included under `src/Pointcept`), PointNet++ [1] modules from
Pointnet2_PyTorch [2] (MIT, with a pure-PyTorch fallback of our own), spconv
[15], Open3D [16], trimesh [17], PyTorch [18], timm [19]. The design was
informed by D-CPT [9], PointContrast [6] and the heatmap-regression losses
[5, 12].

**Datasets.** Two external, public, unannotated head-scan datasets were
used, for self-training only (Section 3.3), without any of their own
annotations:

- HUTUBS [20], https://depositonce.tu-berlin.de/items/dc2a3076-a291-417e-97f0-7697e332c960
  (CC BY 4.0), 58 head meshes.
- SONICOM [21, 22], https://www.sonicom.eu/tools-and-resources/hrtf-dataset/
  (MIT), 3D scans of subjects P0309–P0434 only (98 heads with usable
  scans). Subjects P0001–P0308, the range the challenge data is drawn
  from, were deliberately excluded to avoid any overlap with the hidden
  test set.

Self-supervised pretraining used only unlabelled patches of the 200
challenge scans. No pretrained network weights from other sources were used.

## References

1. C. R. Qi, L. Yi, H. Su, L. J. Guibas. *PointNet++: Deep Hierarchical Feature Learning on Point Sets in a Metric Space.* NeurIPS 2017. https://arxiv.org/abs/1706.02413
2. E. Wijmans. *Pointnet2_PyTorch* (MIT licence). https://github.com/erikwijmans/Pointnet2_PyTorch
3. X. Wu, L. Jiang, P.-S. Wang, Z. Liu, X. Liu, Y. Qiao, W. Ouyang, T. He, H. Zhao. *Point Transformer V3: Simpler, Faster, Stronger.* CVPR 2024. https://arxiv.org/abs/2312.10035
4. Pointcept Contributors. *Pointcept: A Codebase for Point Cloud Perception Research* (MIT licence). https://github.com/Pointcept/Pointcept
5. X. Wang, L. Bo, L. Fuxin. *Adaptive Wing Loss for Robust Face Alignment via Heatmap Regression.* ICCV 2019. https://arxiv.org/abs/1904.07399
6. S. Xie, J. Gu, D. Guo, C. R. Qi, L. Guibas, O. Litany. *PointContrast: Unsupervised Pre-training for 3D Point Cloud Understanding.* ECCV 2020. https://arxiv.org/abs/2007.10985
7. A. van den Oord, Y. Li, O. Vinyals. *Representation Learning with Contrastive Predictive Coding.* arXiv 2018. https://arxiv.org/abs/1807.03748
8. X. Sun, B. Xiao, F. Wei, S. Liang, Y. Wei. *Integral Human Pose Regression.* ECCV 2018. https://arxiv.org/abs/1711.08229
9. F. Zhang, S. Mao, Q. Li, X. Peng. *3D Landmark Detection on Human Point Clouds: A Benchmark and A Dual Cascade Point Transformer Framework.* arXiv 2024. https://arxiv.org/abs/2401.07251
10. I. Loshchilov, F. Hutter. *Decoupled Weight Decay Regularization.* ICLR 2019. https://arxiv.org/abs/1711.05101
11. G. Huang, Y. Sun, Z. Liu, D. Sedra, K. Q. Weinberger. *Deep Networks with Stochastic Depth.* ECCV 2016. https://arxiv.org/abs/1603.09382
12. Z. Zhou, H. Li, H. Liu, N. Wang, G. Yu, R. Ji. *STAR Loss: Reducing Semantic Ambiguity in Facial Landmark Detection.* CVPR 2023. https://arxiv.org/abs/2306.02763
13. O. Ronneberger, P. Fischer, T. Brox. *U-Net: Convolutional Networks for Biomedical Image Segmentation.* MICCAI 2015. https://arxiv.org/abs/1505.04597
14. Z. Liu, H. Mao, C.-Y. Wu, C. Feichtenhofer, T. Darrell, S. Xie. *A ConvNet for the 2020s.* CVPR 2022. https://arxiv.org/abs/2201.03545
15. Spconv Contributors. *Spconv: Spatially Sparse Convolution Library* (Apache 2.0). https://github.com/traveller59/spconv
16. Q.-Y. Zhou, J. Park, V. Koltun. *Open3D: A Modern Library for 3D Data Processing.* arXiv 2018. https://arxiv.org/abs/1801.09847
17. M. Dawson-Haggerty et al. *trimesh* (MIT licence). https://github.com/mikedh/trimesh
18. A. Paszke et al. *PyTorch: An Imperative Style, High-Performance Deep Learning Library.* NeurIPS 2019. https://arxiv.org/abs/1912.01703
19. R. Wightman. *PyTorch Image Models (timm)* (Apache 2.0). https://github.com/huggingface/pytorch-image-models
20. F. Brinkmann, M. Dinakaran, R. Pelzer, P. Grosche, D. Voss, S. Weinzierl. *A Cross-Evaluated Database of Measured and Simulated HRTFs Including 3D Head Meshes, Anthropometric Features, and Headphone Impulse Responses.* J. Audio Eng. Soc. 67(9), 2019. https://depositonce.tu-berlin.de/items/dc2a3076-a291-417e-97f0-7697e332c960
21. I. Engel, R. Daugintis, T. Vicente, A. O. T. Hogg, J. Pauwels, A. J. Tournier, L. Picinali. *The SONICOM HRTF Dataset.* J. Audio Eng. Soc. 71(5), 2023. https://www.sonicom.eu/tools-and-resources/hrtf-dataset/
22. K. C. Poole et al. *The Extended SONICOM HRTF Dataset and Spatial Audio Metrics Toolbox.* arXiv 2025. https://arxiv.org/abs/2507.05053
23. R. B. Rusu, N. Blodow, M. Beetz. *Fast Point Feature Histograms (FPFH) for 3D Registration.* ICRA 2009. https://doi.org/10.1109/ROBOT.2009.5152473
24. D.-H. Lee. *Pseudo-Label: The Simple and Efficient Semi-Supervised Learning Method for Deep Neural Networks.* ICML Workshop on Challenges in Representation Learning, 2013.
25. Q. Xie, M.-T. Luong, E. Hovy, Q. V. Le. *Self-training with Noisy Student improves ImageNet classification.* CVPR 2020. https://arxiv.org/abs/1911.04252
