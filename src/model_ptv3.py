"""
model_ptv3.py

Point Transformer V3 -- style backbone for pinna landmark detection.

Implements the core PTv3 ideas in pure PyTorch (no Pointcept/spconv deps):
    - Point cloud serialisation via Morton (Z-order) curve ordering
    - Windowed self-attention within the serialised sequence
    - Shifted windows between consecutive transformer blocks for
      cross-window communication (Swin-style)
    - Hierarchical encoder with progressive spatial pooling
    - Feature propagation decoder with skip connections (same as PointNet++)
    - Same 4 per-contour heatmap heads + soft-argmax as model.py

Key difference from PointNet++:
    PointNet++ aggregates features via max-pooling within local radius balls.
    PTv3 uses self-attention within windows of serialised points, so every
    point in a window can attend to every other point in that window.
    This captures longer-range relationships within each window (e.g. both
    sides of the helix curve) that PointNet++'s local max-pool misses.

Input:  (B, N, 7)  [x, y, z, nx, ny, nz, curvature]
Output: same as model.py -- {contour_name: (B, n_pts, 3)}, heatmaps dict
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

CONTOUR_SIZES = {
    "outer_helix":   25,
    "concha":        30,
    "inner_helix":   20,
    "sup_antihelix": 10,
}
N_LANDMARKS = sum(CONTOUR_SIZES.values())


# ------------------------------------------------------------------ #
# Morton code (Z-order curve) serialisation                           #
# ------------------------------------------------------------------ #
def _spread_bits(x):
    """Spread the bits of a 21-bit integer into every third bit."""
    x = x & 0x1FFFFF
    x = (x | (x << 32)) & 0x1F00000000FFFF
    x = (x | (x << 16)) & 0x1F0000FF0000FF
    x = (x | (x <<  8)) & 0x100F00F00F00F00F
    x = (x | (x <<  4)) & 0x10C30C30C30C30C3
    x = (x | (x <<  2)) & 0x1249249249249249
    return x


def morton_encode(xyz_int):
    """
    Encode (N, 3) integer coordinates to N Morton codes (int64).
    xyz_int: (N, 3) numpy int64 array, values in [0, 2^21)
    """
    x = xyz_int[:, 0].astype(np.int64)
    y = xyz_int[:, 1].astype(np.int64)
    z = xyz_int[:, 2].astype(np.int64)

    # vectorised bit-spreading
    def spread(v):
        v = v & 0x1FFFFF
        v = (v | (v << 32)) & 0x1F00000000FFFF
        v = (v | (v << 16)) & 0x1F0000FF0000FF
        v = (v | (v <<  8)) & 0x100F00F00F00F00F
        v = (v | (v <<  4)) & 0x10C30C30C30C30C3
        v = (v | (v <<  2)) & 0x1249249249249249
        return v

    return spread(x) | (spread(y) << 1) | (spread(z) << 2)


def serialise_points(xyz):
    """
    Sort points by Morton code to get a spatially coherent 1D ordering.
    Points that are close in 3D tend to be close in the serialised sequence.

    xyz: (N, 3) float tensor (unit sphere)
    returns: sort indices (N,) -- apply points[idx] to get sorted order
    """
    # quantise to integers in [0, 2^20)
    xyz_np  = xyz.detach().cpu().numpy()
    mins    = xyz_np.min(axis=0)
    maxs    = xyz_np.max(axis=0)
    ranges  = np.maximum(maxs - mins, 1e-6)
    xyz_int = ((xyz_np - mins) / ranges * (2**20 - 1)).astype(np.int64)
    codes   = morton_encode(xyz_int)
    idx     = np.argsort(codes)
    return torch.from_numpy(idx).long().to(xyz.device)


# ------------------------------------------------------------------ #
# Windowed self-attention                                              #
# ------------------------------------------------------------------ #
class WindowAttention(nn.Module):
    """
    Self-attention within fixed-size windows of a serialised point sequence.
    Complexity: O(N * W) where W is window size, not O(N^2).
    """
    def __init__(self, dim, window_size=64, n_heads=4, dropout=0.0):
        super().__init__()
        assert dim % n_heads == 0
        self.dim         = dim
        self.window_size = window_size
        self.n_heads     = n_heads
        self.head_dim    = dim // n_heads
        self.scale       = self.head_dim ** -0.5

        self.qkv  = nn.Linear(dim, dim * 3, bias=False)
        self.proj = nn.Linear(dim, dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, shift=False):
        """
        x:     (B, N, C) serialised point features
        shift: if True, cyclically shift the sequence by window_size//2
               before windowing (Swin-style cross-window communication)
        returns: (B, N, C)
        """
        B, N, C = x.shape
        W = self.window_size

        if shift:
            x = torch.roll(x, shifts=-(W // 2), dims=1)

        # pad sequence length to multiple of W
        pad = (W - N % W) % W
        if pad > 0:
            x = F.pad(x, (0, 0, 0, pad))
        N_pad = x.shape[1]

        # reshape into windows: (B * n_windows, W, C)
        n_windows = N_pad // W
        x_win = x.reshape(B * n_windows, W, C)

        # multi-head attention within each window
        qkv = self.qkv(x_win).reshape(B * n_windows, W, 3, self.n_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)   # (3, B*nW, heads, W, head_dim)
        q, k, v = qkv.unbind(0)

        attn = (q @ k.transpose(-2, -1)) * self.scale   # (B*nW, heads, W, W)
        attn = F.softmax(attn, dim=-1)
        attn = self.drop(attn)

        out = (attn @ v).transpose(1, 2).reshape(B * n_windows, W, C)
        out = self.proj(out)

        # reassemble sequence
        out = out.reshape(B, N_pad, C)
        if pad > 0:
            out = out[:, :N, :]

        if shift:
            out = torch.roll(out, shifts=W // 2, dims=1)

        return out


# ------------------------------------------------------------------ #
# PTv3 Transformer block (attention + FFN + residuals)                #
# ------------------------------------------------------------------ #
class PTv3Block(nn.Module):
    def __init__(self, dim, window_size=64, n_heads=4, mlp_ratio=4.0, dropout=0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn  = WindowAttention(dim, window_size=window_size,
                                      n_heads=n_heads, dropout=dropout)
        self.norm2 = nn.LayerNorm(dim)
        mlp_dim = int(dim * mlp_ratio)
        self.ffn   = nn.Sequential(
            nn.Linear(dim, mlp_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_dim, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x, shift=False):
        x = x + self.attn(self.norm1(x), shift=shift)
        x = x + self.ffn(self.norm2(x))
        return x


# ------------------------------------------------------------------ #
# Encoder stage: project features + run transformer blocks + pool     #
# ------------------------------------------------------------------ #
class EncoderStage(nn.Module):
    def __init__(self, in_dim, out_dim, n_blocks=2, window_size=64,
                 n_heads=4, pool_ratio=4):
        """
        pool_ratio: downsample points by this factor (random stride pooling).
        """
        super().__init__()
        self.pool_ratio = pool_ratio
        self.input_proj = nn.Linear(in_dim, out_dim)
        self.blocks = nn.ModuleList([
            PTv3Block(out_dim, window_size=window_size, n_heads=n_heads)
            for _ in range(n_blocks)
        ])

    def forward(self, xyz, feats, sort_idx):
        """
        xyz:      (B, N, 3)
        feats:    (B, N, in_dim)
        sort_idx: (B, N) -- Morton sort order for windowing
        returns:  xyz_down (B, N//pool, 3),
                  feats_down (B, N//pool, out_dim),
                  sort_idx_down (B, N//pool),
                  feats_full (B, N, out_dim) -- before pooling, for skip conn
        """
        B, N, _ = xyz.shape

        # sort points by Morton code for spatially coherent windowing
        # sort_idx: (B, N) -- precomputed per-batch-item
        feats_sorted = torch.stack([
            feats[b][sort_idx[b]] for b in range(B)
        ])   # (B, N, in_dim)

        feats_sorted = self.input_proj(feats_sorted)  # (B, N, out_dim)

        # transformer blocks: alternate regular and shifted windows
        for i, block in enumerate(self.blocks):
            feats_sorted = block(feats_sorted, shift=(i % 2 == 1))

        # unsort back to original point order (needed for skip connections
        # and to keep xyz correspondence consistent)
        feats_full = torch.zeros_like(feats_sorted)
        for b in range(B):
            feats_full[b][sort_idx[b]] = feats_sorted[b]

        # stride pooling: keep every pool_ratio-th point in the sorted order
        # (stride sampling in the sorted sequence is approximately uniform
        # in space because Morton order preserves spatial locality)
        keep = N // self.pool_ratio
        pool_idx = sort_idx[:, ::self.pool_ratio][:, :keep]   # (B, keep)

        xyz_down   = torch.stack([xyz[b][pool_idx[b]]        for b in range(B)])
        feats_down = torch.stack([feats_full[b][pool_idx[b]] for b in range(B)])

        # recompute Morton order for the downsampled set
        sort_idx_down = torch.stack([
            serialise_points(xyz_down[b]) for b in range(B)
        ])

        return xyz_down, feats_down, sort_idx_down, feats_full, pool_idx


# ------------------------------------------------------------------ #
# Feature propagation (same as PointNet++, no new deps)               #
# ------------------------------------------------------------------ #
def interpolate_features(xyz_query, xyz_support, feats_support, k=3):
    """
    Inverse-distance-weighted interpolation from sparse support to dense query.
    xyz_query:    (B, N, 3)
    xyz_support:  (B, M, 3)
    feats_support:(B, M, C)
    returns:      (B, N, C)
    """
    B, N, _ = xyz_query.shape
    M       = xyz_support.shape[1]

    # Neighbour selection via cdist, which avoids materialising the
    # (B, N, M, 3) difference tensor.
    k       = min(k, M)
    _, knn_idx = torch.cdist(xyz_query, xyz_support).topk(
        k, dim=-1, largest=False)                               # (B, N, k)

    # Gather only the k neighbours each query needs. Indexing rather than
    # expanding feats_support to (B, N, M, C) first -- that intermediate is
    # ~16GiB at N=8192, M=2048, C=128 and made the decoder unrunnable.
    batch_idx = torch.arange(B, device=xyz_query.device).view(B, 1, 1)
    knn_pts   = xyz_support[batch_idx, knn_idx]                 # (B, N, k, 3)
    knn_feats = feats_support[batch_idx, knn_idx]               # (B, N, k, C)

    # Distances are recomputed directly on the k selected neighbours: cdist
    # loses precision for near-coincident points, and these values set the
    # interpolation weights.
    dist   = torch.norm(xyz_query.unsqueeze(2) - knn_pts, dim=-1)
    weight = 1.0 / torch.clamp(dist, min=1e-5)
    weight = weight / weight.sum(dim=-1, keepdim=True)           # (B, N, k)

    return (weight.unsqueeze(-1) * knn_feats).sum(dim=2)         # (B, N, C)


class DecoderStage(nn.Module):
    def __init__(self, up_dim, skip_dim, out_dim):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(up_dim + skip_dim, out_dim),
            nn.LayerNorm(out_dim),
            nn.GELU(),
            nn.Linear(out_dim, out_dim),
            nn.LayerNorm(out_dim),
            nn.GELU(),
        )

    def forward(self, xyz_up, xyz_down, feats_up, feats_skip):
        """
        Upsample feats_up from xyz_down resolution to xyz_up resolution,
        then concatenate with skip features and apply MLP.
        """
        interp = interpolate_features(xyz_up, xyz_down, feats_up)  # (B, N_up, up_dim)
        fused  = torch.cat([interp, feats_skip], dim=-1)            # (B, N_up, up+skip)
        return self.mlp(fused)                                       # (B, N_up, out_dim)


# ------------------------------------------------------------------ #
# Full PTv3 network                                                    #
# ------------------------------------------------------------------ #
class PinnaLandmarkNetPTv3(nn.Module):
    def __init__(self, in_channels=4, heatmap_temp=10.0):
        """
        in_channels: number of input feature channels beyond xyz.
                     With normals + curvature: 4 (nx, ny, nz, curv).
        """
        super().__init__()
        self.heatmap_temp = heatmap_temp

        # initial embedding
        self.input_embed = nn.Sequential(
            nn.Linear(in_channels, 64),
            nn.LayerNorm(64),
            nn.GELU(),
        )

        # encoder stages (progressive downsampling)
        # stage 1: N -> N/4,   64  -> 128
        # stage 2: N/4 -> N/16, 128 -> 256
        # stage 3: N/16 -> N/64, 256 -> 512
        self.enc1 = EncoderStage(64,  128, n_blocks=2, window_size=64,
                                  n_heads=4, pool_ratio=4)
        self.enc2 = EncoderStage(128, 256, n_blocks=2, window_size=64,
                                  n_heads=8, pool_ratio=4)
        self.enc3 = EncoderStage(256, 512, n_blocks=2, window_size=64,
                                  n_heads=8, pool_ratio=4)

        # decoder stages (feature propagation + skip connections)
        # dec2: feats3 (512) + skip2 (512, enc3 out_dim) -> 256
        # dec1: dec2   (256) + skip1 (256, enc2 out_dim) -> 128
        # dec0: dec1   (128) + skip0 (128, enc1 out_dim) -> 128
        self.dec2 = DecoderStage(512, 512, 256)
        self.dec1 = DecoderStage(256, 256, 128)
        self.dec0 = DecoderStage(128, 128, 128)

        # per-contour heatmap heads (same as model.py)
        self.heads = nn.ModuleDict()
        for name, n_pts in CONTOUR_SIZES.items():
            self.heads[name] = nn.Sequential(
                nn.Conv1d(128, 128, 1),
                nn.BatchNorm1d(128),
                nn.ReLU(inplace=True),
                nn.Conv1d(128, n_pts, 1),
            )

    def forward(self, points):
        """
        points: (B, N, 7)  [x, y, z, nx, ny, nz, curvature]
        returns: pred_landmarks dict, heatmaps dict  (same contract as model.py)
        """
        B, N, _ = points.shape
        xyz      = points[:, :, :3].contiguous()          # (B, N, 3)
        feats_in = points[:, :, 3:]                        # (B, N, 4)

        # embed input features
        feats0 = self.input_embed(feats_in)                # (B, N, 64)

        # compute Morton sort order for each batch item at full resolution
        sort_idx0 = torch.stack([serialise_points(xyz[b]) for b in range(B)])

        # encoder
        xyz1, feats1, sort_idx1, skip0, pool_idx1 = self.enc1(xyz,  feats0, sort_idx0)
        xyz2, feats2, sort_idx2, skip1, pool_idx2 = self.enc2(xyz1, feats1, sort_idx1)
        xyz3, feats3, sort_idx3, skip2, pool_idx3 = self.enc3(xyz2, feats2, sort_idx2)

        # decoder
        dec2 = self.dec2(xyz2, xyz3, feats3, skip2)   # (B, N/16, 256)
        dec1 = self.dec1(xyz1, xyz2, dec2,   skip1)   # (B, N/4,  128)
        dec0 = self.dec0(xyz,  xyz1, dec1,   skip0)   # (B, N,    128)

        # per-contour heads + soft-argmax
        l0_features = dec0.transpose(1, 2).contiguous()   # (B, 128, N) for Conv1d

        pred_landmarks = {}
        heatmaps       = {}

        for name, n_pts in CONTOUR_SIZES.items():
            logits = self.heads[name](l0_features)          # (B, n_pts, N)
            heatmaps[name] = logits

            weights = F.softmax(logits * self.heatmap_temp, dim=2)
            coords  = torch.sum(
                weights.unsqueeze(-1) * xyz.unsqueeze(1), dim=2
            )  # (B, n_pts, 3)
            pred_landmarks[name] = coords

        return pred_landmarks, heatmaps


# ------------------------------------------------------------------ #
# Loss functions (identical to model.py, kept here for convenience)   #
# ------------------------------------------------------------------ #
def landmark_loss(pred_dict, gt_landmarks, contour_slices):
    total_loss  = 0.0
    total_count = 0
    for name, sl in contour_slices.items():
        pred = pred_dict[name]
        gt   = gt_landmarks[:, sl, :]
        dist = torch.norm(pred - gt, dim=-1)
        total_loss  += dist.sum()
        total_count += dist.numel()
    return total_loss / total_count


def contour_smoothness_loss(pred_dict):
    total = 0.0
    n     = 0
    for name, pred in pred_dict.items():
        if pred.shape[1] < 3:
            continue
        diffs        = pred[:, 1:, :]  - pred[:, :-1, :]
        second_diffs = diffs[:, 1:, :] - diffs[:, :-1, :]
        total += torch.norm(second_diffs, dim=-1).mean()
        n += 1
    return total / max(n, 1)
