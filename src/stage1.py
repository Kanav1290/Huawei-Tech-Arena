"""
stage1.py

Stage 1 = the existing PointNet++ ear localiser. This file holds an exact
copy of PinnaLandmarkNet from model.py so existing checkpoints load, plus
label-free preprocessing that reproduces preprocess.py, plus TTA inference.

Only `--backbone pointnet2` runs are supported as stage 1 (the best arm).
"""

import os
import json
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from common import (
    CONTOUR_SIZES, CONTOUR_SLICES, STAGE1_BOX_MIN, STAGE1_BOX_MAX, N_LM,
)


# ------------------------------------------------------------------ #
# model (verbatim structure of model.py so state dicts match)          #
# ------------------------------------------------------------------ #
def _pn2_modules():
    """pointnet2_ops (compiled CUDA) when available, else the pure-PyTorch
    port in pn2_torch.py. Set PN2_FORCE_TORCH=1 to force the port."""
    if os.environ.get("PN2_FORCE_TORCH", "0") != "1":
        try:
            from pointnet2_ops.pointnet2_modules import PointnetSAModuleMSG, PointnetFPModule
            return PointnetSAModuleMSG, PointnetFPModule, "pointnet2_ops"
        except Exception:
            pass
    from pn2_torch import PointnetSAModuleMSG, PointnetFPModule
    return PointnetSAModuleMSG, PointnetFPModule, "pn2_torch"


class PinnaLandmarkNet(nn.Module):
    """
    Stage-1 localiser: PointNet++ (multi-scale grouping, 3 set-abstraction
    levels + feature propagation back to every point) with a soft-argmax head
    per contour. Input is 8,192 points of the fixed crop around the ear with
    xyz + normal + curvature. Its landmarks are ~1.4 mm off, which is plenty
    for what they are used for: drawing the tight box for stage 2.

    The layer names match the original checkpoints, and the PointNet++
    modules come from `pointnet2_ops` when installed, otherwise from the
    pure-PyTorch port in pn2_torch.py (same parameter names, so either loads
    the same weights).
    """

    def __init__(self, n_sample=8192, heatmap_temp=10.0):
        super().__init__()
        PointnetSAModuleMSG, PointnetFPModule, self.backend = _pn2_modules()
        self.heatmap_temp = heatmap_temp
        self.sa1 = PointnetSAModuleMSG(npoint=2048, radii=[0.05, 0.1], nsamples=[16, 32],
                                       mlps=[[4, 32, 32, 64], [4, 64, 64, 128]])
        self.sa2 = PointnetSAModuleMSG(npoint=512, radii=[0.1, 0.2], nsamples=[16, 32],
                                       mlps=[[192, 64, 64, 128], [192, 128, 128, 256]])
        self.sa3 = PointnetSAModuleMSG(npoint=128, radii=[0.2, 0.4], nsamples=[16, 32],
                                       mlps=[[384, 128, 128, 256], [384, 256, 256, 512]])
        self.fp3 = PointnetFPModule(mlp=[768 + 384, 256, 256])
        self.fp2 = PointnetFPModule(mlp=[256 + 192, 256, 128])
        self.fp1 = PointnetFPModule(mlp=[128 + 4, 128, 128, 128])
        self.heads = nn.ModuleDict()
        for name, n_pts in CONTOUR_SIZES.items():
            self.heads[name] = nn.Sequential(
                nn.Conv1d(128, 128, 1), nn.BatchNorm1d(128), nn.ReLU(inplace=True),
                nn.Conv1d(128, n_pts, 1),
            )

    def forward(self, points):
        xyz = points[:, :, :3].contiguous()
        features = points[:, :, 3:7].transpose(1, 2).contiguous()
        l1_xyz, l1 = self.sa1(xyz, features)
        l2_xyz, l2 = self.sa2(l1_xyz, l1)
        l3_xyz, l3 = self.sa3(l2_xyz, l2)
        l2 = self.fp3(l2_xyz, l3_xyz, l2, l3)
        l1 = self.fp2(l1_xyz, l2_xyz, l1, l2)
        l0 = self.fp1(xyz, l1_xyz, features, l1)
        pred, heat = {}, {}
        for name in CONTOUR_SIZES:
            logits = self.heads[name](l0)
            heat[name] = logits
            w = F.softmax(logits * self.heatmap_temp, dim=2)
            pred[name] = torch.sum(w.unsqueeze(-1) * xyz.unsqueeze(1), dim=2)
        return pred, heat


# ------------------------------------------------------------------ #
# FPS                                                                  #
# ------------------------------------------------------------------ #
def fps(points, n):
    """points (B, N, D) on any device -> (B, n, D). CUDA kernel if available."""
    B, N, D = points.shape
    if N <= n:
        extra = torch.randint(0, N, (B, n - N), device=points.device)
        idx = torch.cat([torch.arange(N, device=points.device).unsqueeze(0).expand(B, -1), extra], 1)
    else:
        idx = None
        if points.is_cuda and os.environ.get("PN2_FORCE_TORCH", "0") != "1":
            try:
                from pointnet2_ops import pointnet2_utils
                idx = pointnet2_utils.furthest_point_sample(points[:, :, :3].contiguous(), n).long()
            except Exception:
                idx = None
        if idx is None:
            idx = _fps_torch(points[:, :, :3], n)
    return torch.gather(points, 1, idx.unsqueeze(-1).expand(-1, -1, D))


def _fps_torch(xyz, n):
    B, N, _ = xyz.shape
    idx = torch.zeros(B, n, dtype=torch.long, device=xyz.device)
    dist = torch.full((B, N), float("inf"), device=xyz.device)
    far = torch.zeros(B, dtype=torch.long, device=xyz.device)
    ar = torch.arange(B, device=xyz.device)
    for i in range(n):
        idx[:, i] = far
        d = ((xyz - xyz[ar, far].unsqueeze(1)) ** 2).sum(-1)
        dist = torch.minimum(dist, d)
        far = dist.argmax(1)
    return idx


# ------------------------------------------------------------------ #
# preprocessing identical to preprocess.py (label-free)                #
# ------------------------------------------------------------------ #
def stage1_input(points7, rng, pre_sample=32768):
    """
    points7: (N, 7) canonical mm (xyz, normal, curvature) for the whole mesh.
    Returns (pre_sample, 7) normalised points, centroid (3,), scale (float).
    """
    xyz = points7[:, :3]
    mask = np.all((xyz >= STAGE1_BOX_MIN) & (xyz <= STAGE1_BOX_MAX), axis=1)
    crop = points7[mask]
    if len(crop) < 256:
        crop = points7[xyz[:, 1] >= 0]
    n = len(crop)
    if n <= pre_sample:
        idx = np.concatenate([np.arange(n), rng.choice(n, pre_sample - n, replace=True)])
    else:
        idx = rng.choice(n, pre_sample, replace=False)
    sampled = crop[idx].astype(np.float32)
    centroid = sampled[:, :3].mean(axis=0)
    sampled[:, :3] -= centroid
    scale = float(np.linalg.norm(sampled[:, :3], axis=1).max())
    sampled[:, :3] /= scale
    return sampled, centroid.astype(np.float32), scale


# ------------------------------------------------------------------ #
# loading + inference                                                  #
# ------------------------------------------------------------------ #
def load_stage1(run_dir, device):
    """Load a stage-1 run directory (best_model.pt + config.json). Returns (model, n_sample)."""
    cfg_path = os.path.join(run_dir, "config.json")
    ckpt_path = os.path.join(run_dir, "best_model.pt")
    cfg = json.load(open(cfg_path)) if os.path.isfile(cfg_path) else {}
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    args = ckpt.get("args", cfg)
    backbone = args.get("backbone", "pointnet2")
    if backbone != "pointnet2":
        raise ValueError(f"stage 1 must be a pointnet2 run, got {backbone!r}")
    n_sample = int(args.get("n_sample", 8192))
    model = PinnaLandmarkNet(n_sample=n_sample).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    print(f"[stage1] {ckpt_path}  epoch={ckpt.get('epoch')}  val={ckpt.get('val_med', float('nan')):.3f}mm  "
          f"backend={model.backend}")
    return model, n_sample


@torch.no_grad()
def predict_stage1(model, points_norm, centroid, scale, n_sample, device, tta=4, seed=0):
    """
    points_norm: (P, 7) normalised stage-1 input. Runs `tta` passes, each
    with a fresh random permutation before FPS (which changes the FPS seed
    point and therefore the sample), and averages. Returns (85, 3) mm
    canonical frame.
    """
    g = torch.Generator().manual_seed(seed)
    pts = torch.from_numpy(points_norm).float()
    acc = torch.zeros(N_LM, 3)
    for _ in range(max(1, tta)):
        perm = torch.randperm(len(pts), generator=g)
        x = pts[perm].unsqueeze(0).to(device)
        x = fps(x, n_sample)
        pred, _ = model(x)
        out = torch.cat([pred[n][0] for n in CONTOUR_SIZES], dim=0).cpu()
        acc += out
    acc /= max(1, tta)
    return acc.numpy() * scale + centroid
