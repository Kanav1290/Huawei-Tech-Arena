"""
model_refine.py

Stage-2 network.

    points (B, N, 7)  xyz + normal + curvature, normalised (1 unit = 40 mm)
        |
    backbone  -- PointNet++ MSG (default)  or  PTv3 (--backbone ptv3)
        |         per-point features F (B, C, N)
        |
    heatmap + offset head, one per contour
        logit_ik   : how strongly point i votes for landmark k
        offset_ik  : where point i thinks landmark k is, relative to itself
        coarse_k   = sum_i softmax(logit_ik) * (x_i + offset_ik)
        |
    local RefineNet (D-CPT style)
        gather the K nearest points to coarse_k, pool their features with
        distance weights, concat with a global feature and coarse_k,
        MLP -> residual  =>  fine_k = coarse_k + residual

The old head (model.py) is the coarse head without offsets: a convex
combination of input points. It cannot place a landmark between vertices,
and on a curved ridge the combination sits inside the surface. Both new
components fix that.
"""

import sys
import torch
import torch.nn as nn
import torch.nn.functional as F

from common import CONTOUR_SIZES, CONTOUR_SLICES, N_LM, POINTCEPT_DIR
from dataset_refine import SCALE_MM

IN_CHANNELS = 4   # normal (3) + curvature (1); xyz handled separately


# ------------------------------------------------------------------ #
# backbones                                                            #
# ------------------------------------------------------------------ #
class PointNet2Backbone(nn.Module):
    """model.py hierarchy with more centroids, since 2.5x more input points.
    Radii are in normalised units: 1.6/3.2, 4/8, 8/16 mm."""

    def __init__(self, in_channels=IN_CHANNELS):
        super().__init__()
        from pointnet2_ops.pointnet2_modules import PointnetSAModuleMSG, PointnetFPModule
        c = in_channels
        self.sa1 = PointnetSAModuleMSG(npoint=4096, radii=[0.04, 0.08], nsamples=[16, 32],
                                       mlps=[[c, 32, 32, 64], [c, 64, 64, 128]])
        self.sa2 = PointnetSAModuleMSG(npoint=1024, radii=[0.1, 0.2], nsamples=[16, 32],
                                       mlps=[[192, 64, 64, 128], [192, 128, 128, 256]])
        self.sa3 = PointnetSAModuleMSG(npoint=256, radii=[0.2, 0.4], nsamples=[16, 32],
                                       mlps=[[384, 128, 128, 256], [384, 256, 256, 512]])
        self.fp3 = PointnetFPModule(mlp=[768 + 384, 256, 256])
        self.fp2 = PointnetFPModule(mlp=[256 + 192, 256, 128])
        self.fp1 = PointnetFPModule(mlp=[128 + c, 128, 128, 128])
        self.out_channels = 128

    def forward(self, xyz, feats):
        l1_xyz, l1 = self.sa1(xyz, feats)
        l2_xyz, l2 = self.sa2(l1_xyz, l1)
        l3_xyz, l3 = self.sa3(l2_xyz, l2)
        l2 = self.fp3(l2_xyz, l3_xyz, l2, l3)
        l1 = self.fp2(l1_xyz, l2_xyz, l1, l2)
        return self.fp1(xyz, l1_xyz, feats, l1)


class PTv3Backbone(nn.Module):
    """Point Transformer V3 from the Pointcept checkout, trained from scratch
    (S3DIS pretraining did not help in the stage-1 runs). grid_size 0.01 =
    0.4 mm, below the 0.49 mm vertex spacing, so no input points merge."""

    def __init__(self, in_channels=IN_CHANNELS, grid_size=0.01, drop_path=0.1, small=False):
        super().__init__()
        if POINTCEPT_DIR not in sys.path:
            sys.path.insert(0, POINTCEPT_DIR)
        from pointcept.models.point_transformer_v3.point_transformer_v3m1_base import PointTransformerV3
        self.grid_size = grid_size
        if small:   # half width, ~4x fewer parameters, for the 340-ear regime
            enc_c, enc_h, dec_c, dec_h = (16, 32, 64, 128, 192), (1, 2, 4, 8, 12), (32, 32, 64, 128), (2, 2, 4, 8)
        else:
            enc_c, enc_h, dec_c, dec_h = (32, 64, 128, 256, 384), (2, 4, 8, 16, 24), (64, 64, 128, 256), (4, 4, 8, 16)
        self.net = PointTransformerV3(
            in_channels=in_channels,
            enc_channels=enc_c,
            enc_depths=(2, 2, 2, 6, 2),
            enc_num_head=enc_h,
            enc_patch_size=(64, 128, 256, 512, 1024),
            dec_channels=dec_c,
            dec_depths=(2, 2, 2, 2),
            dec_num_head=dec_h,
            dec_patch_size=(64, 128, 256, 512),
            mlp_ratio=4, qkv_bias=True, qk_scale=None,
            attn_drop=0.0, proj_drop=0.0, drop_path=drop_path,
            enable_flash=False,
        )
        self.out_channels = dec_c[0]

    def forward(self, xyz, feats):
        from pointcept.models.utils.structure import Point
        B, N, _ = xyz.shape
        dev = xyz.device
        point = Point(
            coord=xyz.reshape(-1, 3).contiguous(),
            feat=feats.transpose(1, 2).reshape(B * N, -1).contiguous(),
            batch=torch.arange(B, device=dev, dtype=torch.long).repeat_interleave(N),
            offset=torch.arange(1, B + 1, device=dev, dtype=torch.int32) * N,
            grid_size=self.grid_size,
        )
        out = self.net(point)
        return out.feat.reshape(B, N, -1).transpose(1, 2).contiguous()


# ------------------------------------------------------------------ #
# heads                                                                #
# ------------------------------------------------------------------ #
class HeatmapOffsetHead(nn.Module):
    """
    Voting head for one contour. For every input point and every landmark of
    the contour it produces a logit ("how likely is this point to be near
    landmark k") and a 3D offset ("where is landmark k relative to me").
    RefineNet turns these into a landmark by a softmax-weighted average of
    (point + offset), so the answer can lie between mesh vertices.
    Offsets start at zero so the head begins as a plain soft-argmax.
    """

    def __init__(self, feat_dim, n_pts, hidden=128):
        super().__init__()
        self.n_pts = n_pts
        self.trunk = nn.Sequential(
            nn.Conv1d(feat_dim, hidden, 1), nn.BatchNorm1d(hidden), nn.ReLU(inplace=True),
            nn.Conv1d(hidden, hidden, 1), nn.BatchNorm1d(hidden), nn.ReLU(inplace=True),
        )
        self.logits = nn.Conv1d(hidden, n_pts, 1)
        self.offsets = nn.Conv1d(hidden, n_pts * 3, 1)
        nn.init.zeros_(self.offsets.weight)
        nn.init.zeros_(self.offsets.bias)

    def forward(self, feats):
        h = self.trunk(feats)
        logits = self.logits(h)                                   # (B, n, N)
        off = self.offsets(h)                                     # (B, 3n, N)
        B, _, N = off.shape
        off = off.view(B, self.n_pts, 3, N).permute(0, 1, 3, 2)   # (B, n, N, 3)
        return logits, off


class LocalRefiner(nn.Module):
    """
    Per-landmark refinement from the K nearest points (D-CPT RefineNet /
    peak-based coarse-to-fine decoder). Input per landmark:
        pooled local feature (C) + global feature (C) + coarse coord (3)
    Output: bounded residual in normalised units.
    """

    def __init__(self, feat_dim, k=64, hidden=256, max_residual_mm=2.0, tau_mm=1.0):
        super().__init__()
        self.k = k
        self.tau = tau_mm / SCALE_MM
        self.max_res = max_residual_mm / SCALE_MM
        self.local_mlp = nn.Sequential(
            nn.Linear(feat_dim + 3, hidden), nn.ReLU(inplace=True),
            nn.Linear(hidden, hidden), nn.ReLU(inplace=True),
        )
        self.out_mlp = nn.Sequential(
            nn.Linear(hidden + feat_dim + 3, hidden), nn.ReLU(inplace=True),
            nn.Linear(hidden, hidden // 2), nn.ReLU(inplace=True),
            nn.Linear(hidden // 2, 3),
        )
        nn.init.zeros_(self.out_mlp[-1].weight)
        nn.init.zeros_(self.out_mlp[-1].bias)

    def forward(self, xyz, feats, coarse):
        """
        xyz    (B, N, 3)   feats (B, C, N)   coarse (B, L, 3)
        returns residual (B, L, 3)
        """
        B, N, _ = xyz.shape
        L = coarse.shape[1]
        C = feats.shape[1]
        fpts = feats.transpose(1, 2)                                     # (B, N, C)
        d = torch.cdist(coarse, xyz)                                     # (B, L, N)
        k = min(self.k, N)
        dk, idx = torch.topk(d, k, dim=2, largest=False)                 # (B, L, k)
        flat = idx.reshape(B, L * k)
        nb_xyz = torch.gather(xyz, 1, flat.unsqueeze(-1).expand(-1, -1, 3)).view(B, L, k, 3)
        nb_f = torch.gather(fpts, 1, flat.unsqueeze(-1).expand(-1, -1, C)).view(B, L, k, C)
        rel = nb_xyz - coarse.unsqueeze(2)                               # (B, L, k, 3)
        h = self.local_mlp(torch.cat([nb_f, rel], dim=-1))               # (B, L, k, H)
        w = F.softmax(-dk / self.tau, dim=2).unsqueeze(-1)               # (B, L, k, 1)
        pooled = (h * w).sum(dim=2) + h.max(dim=2).values                # (B, L, H)
        g = fpts.max(dim=1).values.unsqueeze(1).expand(-1, L, -1)        # (B, L, C)
        res = self.out_mlp(torch.cat([pooled, g, coarse], dim=-1))       # (B, L, 3)
        return self.max_res * torch.tanh(res)


class DecoderLayer(nn.Module):
    """Pre-norm: self-attention among the 85 landmark queries, cross-attention
    to the point features, feed-forward."""

    def __init__(self, d, heads, dropout=0.0):
        super().__init__()
        self.n1 = nn.LayerNorm(d)
        self.self_attn = nn.MultiheadAttention(d, heads, dropout=dropout, batch_first=True)
        self.n2 = nn.LayerNorm(d)
        self.cross_attn = nn.MultiheadAttention(d, heads, dropout=dropout, batch_first=True)
        self.n3 = nn.LayerNorm(d)
        self.ffn = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, q, mem):
        h = self.n1(q)
        q = q + self.self_attn(h, h, h, need_weights=False)[0]
        h = self.n2(q)
        q = q + self.cross_attn(h, mem, mem, need_weights=False)[0]
        return q + self.ffn(self.n3(q))


class LandmarkDecoder(nn.Module):
    """
    D-CPT style cascade decoder. One learnable query per landmark, positioned
    at the current coordinate estimate. Each layer lets the 85 landmarks
    look at each other (self-attention: contour order, spacing, endpoints)
    and at the point features (cross-attention), then predicts a bounded
    residual. The estimate is updated and re-encoded before the next layer.

    This is the global reasoning the per-point voting head cannot do: which
    position ALONG a ridge is landmark k, given where its neighbours are.
    """

    def __init__(self, feat_dim, n_landmarks=N_LM, d_model=256, n_heads=4,
                 n_layers=2, n_points=8192, max_residual_mm=3.0):
        super().__init__()
        self.n_points = n_points
        self.max_res = max_residual_mm / SCALE_MM
        self.query = nn.Embedding(n_landmarks, d_model)
        self.pos = nn.Sequential(nn.Linear(3, d_model), nn.GELU(), nn.Linear(d_model, d_model))
        self.kv = nn.Linear(feat_dim, d_model)
        self.layers = nn.ModuleList([DecoderLayer(d_model, n_heads) for _ in range(n_layers)])
        self.out = nn.ModuleList()
        for _ in range(n_layers):
            head = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, d_model), nn.GELU(), nn.Linear(d_model, 3))
            nn.init.zeros_(head[-1].weight)
            nn.init.zeros_(head[-1].bias)
            self.out.append(head)

    def forward(self, xyz, feats, coarse):
        """xyz (B,N,3)  feats (B,C,N)  coarse (B,L,3)  ->  list of (B,L,3), last is final"""
        B, N, _ = xyz.shape
        if N > self.n_points:
            idx = torch.randperm(N, device=xyz.device)[: self.n_points]
            xyz_m, f_m = xyz[:, idx], feats[:, :, idx]
        else:
            xyz_m, f_m = xyz, feats
        mem = self.kv(f_m.transpose(1, 2)) + self.pos(xyz_m)           # (B, M, D)
        q = self.query.weight.unsqueeze(0).expand(B, -1, -1)
        cur = coarse
        outs = []
        for layer, head in zip(self.layers, self.out):
            q = layer(q + self.pos(cur), mem)
            cur = cur + self.max_res * torch.tanh(head(q))
            outs.append(cur)
        return outs


# ------------------------------------------------------------------ #
# full network                                                         #
# ------------------------------------------------------------------ #
class RefineNet(nn.Module):
    """
    Stage-2 refiner: point cloud of the tight ear crop in, 85 landmarks out.

    backbone  : "ptv3" (Point Transformer V3, used for all submitted models)
                or "pointnet2" (kept for the ablation).
    heads     : one HeatmapOffsetHead per contour (see above).
    local     : optional k-NN residual refiner (D-CPT style). Measured to give
                nothing on top of the voting head, so the submitted models are
                trained with --no_local_refine and "fine" == "coarse".
    decoder   : optional transformer decoder over landmark queries (ablation
                only, not used).

    forward(points) with points (B, N, 3 + IN_CHANNELS) in normalised units
    returns a dict: "coarse"/"fine" (B, 85, 3), plus per-contour "logits" and
    "offsets" for the heatmap and offset losses.
    """

    def __init__(self, backbone="pointnet2", heatmap_temp=10.0, max_offset_mm=3.0,
                 local_refine=True, local_k=64, grid_size=0.01, drop_path=0.1,
                 decoder=False, decoder_layers=2, decoder_dim=256, decoder_points=8192,
                 small_model=False):
        super().__init__()
        self.backbone_name = backbone
        self.heatmap_temp = heatmap_temp
        self.max_offset = max_offset_mm / SCALE_MM
        if backbone == "pointnet2":
            self.backbone = PointNet2Backbone(IN_CHANNELS)
        elif backbone == "ptv3":
            self.backbone = PTv3Backbone(IN_CHANNELS, grid_size=grid_size, drop_path=drop_path, small=small_model)
        else:
            raise ValueError(backbone)
        C = self.backbone.out_channels
        self.heads = nn.ModuleDict({n: HeatmapOffsetHead(C, k) for n, k in CONTOUR_SIZES.items()})
        self.local = LocalRefiner(C, k=local_k) if (local_refine and not decoder) else None
        self.decoder = LandmarkDecoder(C, d_model=decoder_dim, n_layers=decoder_layers,
                                       n_points=decoder_points) if decoder else None

    def set_deterministic(self):
        """Turn off PTv3's random serialisation-order shuffling (used at inference)."""
        for m in self.modules():
            if hasattr(m, "shuffle_orders"):
                m.shuffle_orders = False

    def forward(self, points):
        if points.shape[-1] != 3 + IN_CHANNELS:
            raise ValueError(f"expected {3 + IN_CHANNELS} columns, got {points.shape[-1]}")
        xyz = points[:, :, :3].contiguous()
        raw = points[:, :, 3:].transpose(1, 2).contiguous()
        feats = self.backbone(xyz, raw)                                  # (B, C, N)

        coarse, logits, offsets = [], {}, {}
        for name in CONTOUR_SIZES:
            lg, off = self.heads[name](feats)
            off = self.max_offset * torch.tanh(off)
            w = F.softmax(lg * self.heatmap_temp, dim=2)
            coarse.append(torch.sum(w.unsqueeze(-1) * (xyz.unsqueeze(1) + off), dim=2))
            logits[name] = lg
            offsets[name] = off
        coarse = torch.cat(coarse, dim=1)                                # (B, 85, 3)

        fine, inter = coarse, []
        if self.decoder is not None:
            inter = self.decoder(xyz, feats, coarse)
            fine = inter[-1]
        elif self.local is not None:
            fine = coarse + self.local(xyz, feats, coarse)
        return {"coarse": coarse, "fine": fine, "inter": inter, "logits": logits, "offsets": offsets}


# ------------------------------------------------------------------ #
# loss                                                                 #
# ------------------------------------------------------------------ #
def adaptive_wing_loss(logits, target, omega=14.0, theta=0.5, epsilon=1.0, alpha=2.1):
    """
    Adaptive Wing loss (Wang et al., ICCV 2019) between sigmoid(logits) and a
    Gaussian heatmap target in [0, 1]. Behaves like a log loss for small
    errors and linearly for large ones, and up-weights the points inside the
    heatmap peak (target > theta) so the few positives are not drowned out by
    the thousands of background points.
    """
    pred = torch.sigmoid(logits)
    err = (target - pred).abs()
    C = omega * (1 - torch.log(torch.tensor(1.0 + omega / epsilon, device=err.device)))
    loss = torch.where(err < omega, omega * torch.log(1.0 + err / epsilon), err - C)
    weight = torch.where(target > theta, (alpha - target).abs(), torch.ones_like(target))
    return (loss * weight).mean()


UNIFORM_CONTOURS = ("inner_helix", "sup_antihelix")   # GT gap CV 0.01 / 0.004


# Anchor landmarks of the challenge definition: the points between two anchors
# are equally spaced, so at inference they are re-derived from the anchors
# (anchor_resample.py). Measured on 5-fold CV: with perfect anchors and our own
# curves the error would be 0.62 mm instead of 1.17, so anchors matter most.
ANCHOR_LM = [0, 6, 22, 24, 25, 33, 42, 46, 50, 54, 55, 64, 75, 84]
TAIL_LM = list(range(65, 75))          # inner-helix continuation, worst class (1.9 mm)


def landmark_weights(endpoint_weight, n_end=2, device="cpu", anchor_weight=1.0, tail_weight=1.0):
    """Per-landmark loss weights: `endpoint_weight` on the first/last n_end
    landmarks of every contour, `anchor_weight` on the 14 anchors,
    `tail_weight` on inner-helix 65-74, 1 elsewhere, normalised to mean 1."""
    w = torch.ones(N_LM, device=device)
    for sl in CONTOUR_SLICES.values():
        w[sl.start:sl.start + n_end] = endpoint_weight
        w[sl.stop - n_end:sl.stop] = endpoint_weight
    w[ANCHOR_LM] = w[ANCHOR_LM] * anchor_weight
    w[TAIL_LM] = w[TAIL_LM] * tail_weight
    return w / w.mean()


def star_loss(out, xyz, gt, heatmap_temp, eps_mm=0.2, w_restrict=0.1):
    """
    STAR loss (Zhou et al., CVPR 2023) adapted to 3D point votes.

    For each landmark, the softmax vote distribution has a covariance; its
    principal axes tell us where the network is uncertain. Ambiguity along a
    ridge shows up as a large eigenvalue in the tangent direction. The
    coordinate error is projected onto those axes and each component is
    scaled by (mean spread / spread along that axis): error along an
    elongated axis is discounted, error across a narrow axis counts fully.
    The scales are detached so the network cannot cheat by inflating the
    spread, and a small restriction term keeps the distributions compact.
    """
    eps = (eps_mm / SCALE_MM) ** 2
    total, restrict, n = 0.0, 0.0, 0
    for name, sl in CONTOUR_SLICES.items():
        w = F.softmax(out["logits"][name] * heatmap_temp, dim=2)         # (B, n, N)
        votes = xyz.unsqueeze(1) + out["offsets"][name]                   # (B, n, N, 3)
        mu = out["coarse"][:, sl, :]                                      # (B, n, 3)
        d = votes - mu.unsqueeze(2)                                       # (B, n, N, 3)
        cov = torch.einsum("bnk,bnki,bnkj->bnij", w, d, d)                # (B, n, 3, 3)
        cov = cov + eps * torch.eye(3, device=cov.device)
        lam, vec = torch.linalg.eigh(cov.detach().float())               # ascending, (B,n,3), (B,n,3,3)
        s = lam.clamp_min(1e-12).sqrt()                                   # spread per axis
        s_bar = s.prod(dim=-1, keepdim=True) ** (1.0 / 3.0)               # geometric mean
        e = mu - gt[:, sl, :]                                             # (B, n, 3)
        e_proj = torch.einsum("bni,bnij->bnj", e, vec)                    # components along axes
        total = total + ((s_bar / s) * e_proj.abs()).sum(-1).mean()
        restrict = restrict + s.mean()
        n += 1
    return total / n, restrict / n * w_restrict


def refine_loss(out, xyz, gt, sigma_mm=1.5, offset_radius_mm=2.5,
                w_heat=0.1, w_off=1.0, w_smooth=0.02, w_coarse=0.5,
                w_uniform=0.0, endpoint_weight=1.0, w_star=0.0, heatmap_temp=10.0,
                anchor_weight=1.0, tail_weight=1.0):
    """
    out: model output dict; xyz (B, N, 3); gt (B, 85, 3), all normalised.
    Returns total loss and detached components (mm where meaningful).
    """
    sigma = sigma_mm / SCALE_MM
    r2 = (offset_radius_mm / SCALE_MM) ** 2
    lw = landmark_weights(endpoint_weight, device=gt.device,
                          anchor_weight=anchor_weight, tail_weight=tail_weight)   # (85,)

    def wl2(p):
        return (torch.norm(p - gt, dim=-1) * lw).mean()

    # with the decoder, supervise every layer's estimate (D-CPT); else just fine
    fine_l = torch.stack([wl2(p) for p in out["inter"]]).mean() if out.get("inter") else wl2(out["fine"])
    coarse_l = wl2(out["coarse"])
    star, star_r = 0.0, 0.0
    if w_star > 0:
        star, star_r = star_loss(out, xyz, gt, heatmap_temp)
        # blend: STAR replaces part of the plain L2 on the coarse estimate
        coarse_l = (1.0 - w_star) * coarse_l + w_star * star + star_r

    uniform = 0.0
    if w_uniform > 0:
        for name in UNIFORM_CONTOURS:
            p = out["fine"][:, CONTOUR_SLICES[name], :]
            g = torch.norm(p[:, 1:] - p[:, :-1], dim=-1)                  # (B, n-1)
            uniform = uniform + (g.var(dim=1) / g.mean(dim=1).clamp_min(1e-6) ** 2).mean()
        uniform = uniform / len(UNIFORM_CONTOURS)

    heat, off_l, smooth = 0.0, 0.0, 0.0
    for name, sl in CONTOUR_SLICES.items():
        g = gt[:, sl, :]
        diff = g.unsqueeze(2) - xyz.unsqueeze(1)                          # (B, n, N, 3)
        d2 = (diff ** 2).sum(-1)
        target = torch.exp(-d2 / (2 * sigma ** 2))
        heat = heat + adaptive_wing_loss(out["logits"][name], target)
        mask = (d2 < r2).float()
        l1 = (out["offsets"][name] - diff).abs().sum(-1)
        off_l = off_l + (l1 * mask).sum() / mask.sum().clamp_min(1.0)
        p = out["fine"][:, sl, :]
        d = p[:, 1:] - p[:, :-1]
        smooth = smooth + torch.norm(d[:, 1:] - d[:, :-1], dim=-1).mean()

    k = len(CONTOUR_SLICES)
    heat, off_l, smooth = heat / k, off_l / k, smooth / k
    total = (fine_l + w_coarse * coarse_l + w_heat * heat + w_off * off_l
             + w_smooth * smooth + w_uniform * uniform)
    return total, {
        "fine_mm": float(torch.norm(out["fine"] - gt, dim=-1).mean().detach()) * SCALE_MM,
        "coarse_mm": float(coarse_l.detach()) * SCALE_MM,
        "heat": float(heat.detach()),
        "offset_mm": float(off_l.detach()) * SCALE_MM,
        "smooth": float(smooth.detach()),
        "uniform": float(uniform.detach()) if torch.is_tensor(uniform) else 0.0,
        "star_mm": float(star.detach()) * SCALE_MM if torch.is_tensor(star) else 0.0,
    }
