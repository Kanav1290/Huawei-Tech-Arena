"""
heatmap_loss.py

Adaptive Wing Loss for heatmap supervision in pinna landmark detection.

Two components:
    1. generate_gaussian_heatmaps() -- creates per-point Gaussian target
       heatmaps from ground truth landmark positions and input point clouds.
    2. adaptive_wing_loss() -- computes the Adaptive Wing Loss between
       predicted heatmap logits (after sigmoid) and target Gaussians.

Reference: Wang et al., "Adaptive Wing Loss for Robust Face Alignment via
Heatmap Regression", ICCV 2019.

Why Adaptive Wing Loss specifically:
    - Standard MSE treats foreground (near landmark) and background (far
      from landmark) pixels equally. Since there are ~8000 background
      points per landmark and maybe 5-20 foreground points, background
      dominates the gradient signal and the model learns to predict
      near-zero everywhere, which is technically low-loss but useless.
    - Adaptive Wing Loss upweights foreground pixels and applies a
      logarithmic loss near the landmark (sensitive to small errors, which
      is what you want once predictions are roughly correct) while using a
      linear loss for large errors (bounded, avoids exploding gradients
      early in training when heatmaps are essentially random).
"""

import torch
import torch.nn.functional as F


# ------------------------------------------------------------------ #
# Gaussian target heatmap generation                                   #
# ------------------------------------------------------------------ #
def generate_gaussian_heatmaps(xyz, landmarks, sigma=0.05):
    """
    For each landmark, create a Gaussian probability distribution over
    the input point cloud, peaked at whichever point is closest to the
    true landmark position.

    Arguments:
        xyz:       (B, N, 3) tensor -- input point xyz coordinates,
                   in unit-sphere normalised space.
        landmarks: (B, 85, 3) tensor -- ground truth landmark positions,
                   also in unit-sphere normalised space (same frame as xyz).
        sigma:     Gaussian spread, in the same units as xyz (unit sphere).
                   The unit sphere has radius 1, so sigma=0.05 means the
                   Gaussian falls to ~37% at 5% of the ear's radius, which
                   is about 2-3mm in real-world units. Start here and tune.

    Returns:
        heatmaps: (B, 85, N) float tensor, values in [0, 1].
                  Entry [b, k, i] is how "responsible" point i is for
                  landmark k in batch item b. Peaks near 1.0 at the
                  closest point to each landmark, decays to near 0 elsewhere.
    """
    B, N, _ = xyz.shape
    L = landmarks.shape[1]   # 85

    # xyz:       (B, N, 3)    -> (B, 1, N, 3)
    # landmarks: (B, L, 3)   -> (B, L, 1, 3)
    # squared distances: (B, L, N)
    xyz_exp = xyz.unsqueeze(1)                    # (B, 1, N, 3)
    lm_exp  = landmarks.unsqueeze(2)              # (B, L, 1, 3)
    sq_dist = ((xyz_exp - lm_exp) ** 2).sum(-1)   # (B, L, N)

    # Gaussian kernel: exp(-d^2 / (2*sigma^2))
    heatmaps = torch.exp(-sq_dist / (2 * sigma ** 2))   # (B, L, N)

    return heatmaps


# ------------------------------------------------------------------ #
# Adaptive Wing Loss                                                   #
# ------------------------------------------------------------------ #
def adaptive_wing_loss(
    pred_logits,
    target_heatmaps,
    omega=14.0,
    theta=0.5,
    epsilon=1.0,
    alpha=2.1,
):
    """
    Adaptive Wing Loss between predicted heatmap logits and Gaussian targets.

    Arguments:
        pred_logits:    (B, L, N) raw logits from the model's heatmap heads.
                        We apply sigmoid internally to get probabilities in [0,1].
        target_heatmaps:(B, L, N) Gaussian target heatmaps from
                        generate_gaussian_heatmaps(), values in [0, 1].
        omega:          Controls the boundary between log and linear regions.
                        Larger omega = wider log region = more sensitivity to
                        small errors. Default 14 follows the original paper.
        theta:          Threshold that separates foreground (target > theta)
                        from background (target <= theta) pixels.
                        At sigma=0.05, the Gaussian at 1-sigma distance ~= 0.61,
                        so theta=0.5 roughly means "within 1 sigma of the landmark."
        epsilon:        Controls the curvature of the log region. Smaller epsilon
                        = steeper log = more aggressive gradient for small errors.
        alpha:          Foreground upweight factor. Foreground loss is multiplied
                        by (alpha - target), which is ~1.6 at target=0.5 and
                        approaches alpha=2.1 at target=0.0 (near the threshold).
                        This gives foreground ~2x weight over background.

    Returns: scalar loss (mean over all batch, landmark, and point dimensions)

    Wing Loss formula:
        For error |y - y_hat|:
            if |e| < omega: w * ln(1 + |e|/epsilon)
            else:           |e| - C         where C = omega - omega*ln(1+omega/epsilon)

    Adaptive extension:
        Multiply by (alpha - target) for foreground pixels (target > theta),
        giving higher weight to errors near the true landmark location.
    """
    pred = torch.sigmoid(pred_logits)   # (B, L, N) in [0, 1]
    error = (target_heatmaps - pred).abs()   # (B, L, N)

    # constant C to make loss continuous at the boundary omega
    C = omega * (1 - torch.log(torch.tensor(1.0 + omega / epsilon)))

    # log region (small errors)
    loss_log    = omega * torch.log(1.0 + error / epsilon)
    # linear region (large errors)
    loss_linear = error - C

    # select which formula applies
    loss = torch.where(error < omega, loss_log, loss_linear)

    # adaptive weighting: upweight foreground pixels
    is_foreground = (target_heatmaps > theta).float()
    weight = torch.where(
        target_heatmaps > theta,
        (alpha - target_heatmaps).abs(),   # foreground: weight ~(alpha - target)
        torch.ones_like(target_heatmaps),   # background: weight 1
    )

    loss = loss * weight
    return loss.mean()


# ------------------------------------------------------------------ #
# Combined heatmap supervision loss                                    #
# ------------------------------------------------------------------ #
def heatmap_supervision_loss(
    pred_heatmap_dict,
    xyz,
    landmarks,
    contour_slices,
    sigma=0.05,
    omega=14.0,
    theta=0.5,
    epsilon=1.0,
    alpha=2.1,
):
    """
    Convenience wrapper: generates target Gaussians and computes Adaptive
    Wing Loss for all contours in one call.

    Arguments:
        pred_heatmap_dict: {contour_name: (B, n_pts, N)} -- raw logits
                           from model.forward()'s second return value.
        xyz:               (B, N, 3) -- input point coordinates (unit sphere).
        landmarks:         (B, 85, 3) -- ground truth landmarks (unit sphere).
        contour_slices:    {contour_name: slice} -- which landmark indices
                           belong to each contour.
        sigma, omega, theta, epsilon, alpha: hyperparameters (see above).

    Returns: scalar loss
    """
    # generate full Gaussian heatmaps for all 85 landmarks at once
    target_all = generate_gaussian_heatmaps(xyz, landmarks, sigma=sigma)
    # target_all: (B, 85, N)

    total_loss = 0.0
    n_contours = 0

    for name, sl in contour_slices.items():
        if name not in pred_heatmap_dict:
            continue

        pred_logits = pred_heatmap_dict[name]    # (B, n_pts_in_contour, N)
        target      = target_all[:, sl, :]        # (B, n_pts_in_contour, N)

        total_loss += adaptive_wing_loss(
            pred_logits, target,
            omega=omega, theta=theta, epsilon=epsilon, alpha=alpha,
        )
        n_contours += 1

    return total_loss / max(n_contours, 1)
