"""
pn2_torch.py

Pure-PyTorch drop-in for the two pointnet2_ops modules used by stage 1
(PointnetSAModuleMSG and PointnetFPModule), with identical parameter names
so the trained checkpoints load unchanged. No compiled CUDA extension is
needed, which matters on the evaluation machine.

Semantics follow pointnet2_ops:
  * ball query keeps the first `nsample` points within `radius` (strict <),
    in index order, and pads with the first found point
  * grouped xyz is expressed relative to the centroid and concatenated
    before the point features (use_xyz=True)
  * feature propagation interpolates with inverse-distance weights over the
    three nearest known points

At 8192 points and 2048 centroids the distance matrices are small enough to
compute densely.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def build_shared_mlp(spec, bn=True):
    """1x1 Conv2d / BatchNorm / ReLU stack with the same layer indices as pointnet2_ops' SharedMLP."""
    layers = []
    for i in range(1, len(spec)):
        layers.append(nn.Conv2d(spec[i - 1], spec[i], kernel_size=1, bias=not bn))
        if bn:
            layers.append(nn.BatchNorm2d(spec[i]))
        layers.append(nn.ReLU(inplace=True))
    return nn.Sequential(*layers)


def furthest_point_sample(xyz, n):
    """(B, N, 3) -> (B, n) indices, starting from index 0 like the CUDA kernel."""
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


def ball_query(radius, nsample, xyz, new_xyz):
    """xyz (B, N, 3), new_xyz (B, M, 3) -> (B, M, nsample) indices into xyz."""
    d2 = torch.cdist(new_xyz, xyz) ** 2                                   # (B, M, N)
    within = d2 < radius * radius
    order = torch.argsort((~within).to(torch.int8), dim=-1, stable=True)[:, :, :nsample]
    cnt = within.sum(-1, keepdim=True)                                    # (B, M, 1)
    pos = torch.arange(nsample, device=xyz.device).view(1, 1, -1)
    first = order[:, :, :1].expand(-1, -1, nsample)
    return torch.where(pos < cnt, order, first)


def gather(features, idx):
    """features (B, C, N), idx (B, M) or (B, M, K) -> (B, C, M) or (B, C, M, K)."""
    B, C = features.shape[:2]
    flat = idx.reshape(B, -1)
    out = torch.gather(features, 2, flat.unsqueeze(1).expand(-1, C, -1))
    return out.view(B, C, *idx.shape[1:])


class PointnetSAModuleMSG(nn.Module):
    """
    Set abstraction with multi-scale grouping: pick npoint centres by
    farthest-point sampling, gather up to nsample neighbours within each
    radius, run the shared MLP and max-pool over the neighbours. Pure
    PyTorch (cdist-based) and slower than the CUDA kernels, but numerically
    the same operation, so the stage-1 weights load unchanged.
    """

    def __init__(self, npoint, radii, nsamples, mlps, bn=True, use_xyz=True):
        super().__init__()
        assert len(radii) == len(nsamples) == len(mlps)
        self.npoint, self.radii, self.nsamples, self.use_xyz = npoint, radii, nsamples, use_xyz
        self.mlps = nn.ModuleList()
        for spec in mlps:
            spec = list(spec)
            if use_xyz:
                spec[0] += 3
            self.mlps.append(build_shared_mlp(spec, bn))

    def forward(self, xyz, features):
        xyz_t = xyz.transpose(1, 2).contiguous()                              # (B, 3, N)
        new_xyz = gather(xyz_t, furthest_point_sample(xyz, self.npoint)).transpose(1, 2).contiguous()
        outs = []
        for radius, nsample, mlp in zip(self.radii, self.nsamples, self.mlps):
            idx = ball_query(radius, nsample, xyz, new_xyz)                    # (B, M, K)
            g_xyz = gather(xyz_t, idx) - new_xyz.transpose(1, 2).unsqueeze(-1)  # (B, 3, M, K)
            g = torch.cat([g_xyz, gather(features, idx)], dim=1) if features is not None else g_xyz
            g = mlp(g)
            outs.append(F.max_pool2d(g, kernel_size=[1, g.size(3)]).squeeze(-1))
        return new_xyz, torch.cat(outs, dim=1)


class PointnetFPModule(nn.Module):
    """Feature propagation: inverse-distance interpolation from the 3 nearest coarse points, then a shared MLP."""

    def __init__(self, mlp, bn=True):
        super().__init__()
        self.mlp = build_shared_mlp(mlp, bn)

    def forward(self, unknown, known, unknown_feats, known_feats):
        if known is not None:
            dist = torch.cdist(unknown, known)                                # (B, n, m)
            d3, idx = torch.topk(dist, 3, dim=-1, largest=False)
            w = 1.0 / (d3 + 1e-8)
            w = w / w.sum(-1, keepdim=True)
            interp = (gather(known_feats, idx) * w.unsqueeze(1)).sum(-1)      # (B, C2, n)
        else:
            interp = known_feats.expand(*known_feats.shape[:2], unknown.size(1))
        feats = torch.cat([interp, unknown_feats], dim=1) if unknown_feats is not None else interp
        return self.mlp(feats.unsqueeze(-1)).squeeze(-1)
