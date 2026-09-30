"""
model_mv.py

Multi-view 2D landmark model with an ImageNet-pretrained encoder.

    images (B*K, 5, H, W)
      -> pretrained encoder (timm ConvNeXt / ResNet, features at strides 4..32)
      -> small FPN to stride 4
      -> 85 heatmap logits (B*K, 85, H/4, W/4)
      -> soft-argmax  -> pixel (u, v) per landmark per view + confidence
      -> rendered depth at (u, v) (bilinear, differentiable in u, v)
      -> unproject, rotate back, confidence-weighted average over views
      -> (B, 85, 3) in the normalised crop frame

Why this exists: the point-cloud refiner has no pretraining at all. Image
backbones transfer to small datasets, and this model's errors should be
largely independent of the refiner's, which is what an ensemble needs.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from common import N_LM
from mv_render import IMG_H, IMG_W, PX_UNITS, U0, V0, N_CHANNELS

STRIDE = 4


def build_encoder(name="convnext_tiny", pretrained=True, in_chans=N_CHANNELS):
    """Returns (module, list of channel counts) producing features at strides 4, 8, 16, 32."""
    try:
        import timm
        enc = timm.create_model(name, pretrained=pretrained, in_chans=in_chans,
                                features_only=True, out_indices=(0, 1, 2, 3))
        return enc, list(enc.feature_info.channels())
    except ImportError:
        import torchvision
        r = torchvision.models.resnet34(weights="IMAGENET1K_V1" if pretrained else None)
        w = r.conv1.weight.data                                   # (64, 3, 7, 7)
        conv1 = nn.Conv2d(in_chans, 64, 7, 2, 3, bias=False)
        conv1.weight.data = w.mean(1, keepdim=True).repeat(1, in_chans, 1, 1) * (3.0 / in_chans)
        r.conv1 = conv1

        class Feats(nn.Module):
            def __init__(self, r):
                super().__init__()
                self.stem = nn.Sequential(r.conv1, r.bn1, r.relu, r.maxpool)
                self.l1, self.l2, self.l3, self.l4 = r.layer1, r.layer2, r.layer3, r.layer4

            def forward(self, x):
                x = self.stem(x); f1 = self.l1(x); f2 = self.l2(f1); f3 = self.l3(f2); f4 = self.l4(f3)
                return [f1, f2, f3, f4]
        return Feats(r), [64, 128, 256, 512]


class MVNet(nn.Module):
    def __init__(self, encoder="convnext_tiny", pretrained=True, fpn=128, temp=1.0):
        super().__init__()
        self.encoder, chans = build_encoder(encoder, pretrained)
        self.temp = temp
        self.lat = nn.ModuleList([nn.Conv2d(c, fpn, 1) for c in chans])
        self.smooth = nn.Sequential(nn.Conv2d(fpn, fpn, 3, padding=1), nn.GroupNorm(8, fpn), nn.GELU(),
                                    nn.Conv2d(fpn, fpn, 3, padding=1), nn.GroupNorm(8, fpn), nn.GELU())
        self.head = nn.Conv2d(fpn, N_LM, 1)
        nn.init.normal_(self.head.weight, std=0.001)
        nn.init.constant_(self.head.bias, -2.0)

    def heatmaps(self, images):
        feats = self.encoder(images)                              # strides 4, 8, 16, 32
        x = self.lat[3](feats[3])
        for i in (2, 1, 0):
            x = F.interpolate(x, size=feats[i].shape[-2:], mode="bilinear", align_corners=False) + self.lat[i](feats[i])
        x = self.smooth(x)
        return self.head(x)                                       # (N, 85, H/4, W/4)

    @staticmethod
    def soft_argmax(logits, temp, window=7):
        """
        Argmax over the whole heatmap, then a differentiable soft-argmax
        over a (window x window) patch around it. A global soft-argmax over
        80x64 cells lets thousands of background cells outweigh the peak and
        pulls every landmark toward the image centre (the 5 mm failure);
        restricting it to the peak's neighbourhood removes that.
        Returns full-res pixel (N, L, 2) and confidence = sigmoid(peak logit).
        """
        n, L, h, w = logits.shape
        flat = logits.flatten(2)                                  # (N, L, h*w)
        idx = flat.argmax(-1)                                     # (N, L)
        cy, cx = torch.div(idx, w, rounding_mode="floor"), idx % w
        r = window // 2
        offs = torch.arange(-r, r + 1, device=logits.device)
        yy = (cy[..., None, None] + offs.view(1, 1, -1, 1)).clamp(0, h - 1)   # (N, L, win, 1)
        xx = (cx[..., None, None] + offs.view(1, 1, 1, -1)).clamp(0, w - 1)   # (N, L, 1, win)
        lin = (yy * w + xx).flatten(2)                                         # (N, L, win*win)
        vals = torch.gather(flat, 2, lin)
        prob = F.softmax(vals * temp, dim=-1)
        yyf = yy.expand(-1, -1, -1, window).flatten(2).to(logits.dtype)
        xxf = xx.expand(-1, -1, window, -1).flatten(2).to(logits.dtype)
        u = (prob * xxf).sum(-1) * STRIDE + (STRIDE - 1) / 2      # full-res pixel
        v = (prob * yyf).sum(-1) * STRIDE + (STRIDE - 1) / 2
        conf = torch.sigmoid(flat.max(-1).values)
        return torch.stack([u, v], dim=-1), conf                  # (N, L, 2), (N, L)

    @staticmethod
    def sample_depth(depths, uv):
        """
        depths (N, H, W) with NaN holes; uv (N, L, 2) pixels.
        Nearest-pixel depth. Bilinear sampling was wrong here: it blends the
        surface depth with the background across silhouette edges, and helix
        landmarks lie on those edges in the tilted views (10 mm errors).
        Depth carries no gradient; u, v still do through x and z.
        """
        n, L, _ = uv.shape
        h, w = depths.shape[-2:]
        ui = uv[..., 0].round().long().clamp(0, w - 1)
        vi = uv[..., 1].round().long().clamp(0, h - 1)
        flat = depths.flatten(1)                                  # (N, H*W)
        d = torch.gather(flat, 1, vi * w + ui)                    # (N, L)
        has = torch.isfinite(d)
        # if the exact pixel is empty, fall back to the max valid depth in a 5x5 window
        if (~has).any():
            pad = F.pad(torch.where(torch.isfinite(depths), depths, torch.full_like(depths, -1e9)), (2, 2, 2, 2), value=-1e9)
            patches = F.unfold(pad.unsqueeze(1), 5).view(n, 25, h, w)          # (N, 25, H, W)
            best = patches.max(1).values                                        # (N, H, W)
            fb = torch.gather(best.flatten(1), 1, vi * w + ui)
            ok = fb > -1e8
            d = torch.where(has, d, torch.where(ok, fb, torch.zeros_like(fb)))
            has = has | ok
        d = torch.where(has, d, torch.zeros_like(d)).detach()
        return d, has                                             # (N, L), (N, L)

    @classmethod
    def lift(cls, uv, depths, R):
        """
        uv (N, L, 2) full-res pixels, depths (N, H, W) rendered depth with NaN
        holes, R (N, 3, 3) view rotations. Returns crop-frame points (N, L, 3)
        and a validity mask (N, L). Same maths as mv_render.lift_to_3d:
        view point = (u*px + U0, depth, -(v*px + V0)), then p_view @ R.
        """
        depth, has = cls.sample_depth(depths, uv)
        x = uv[..., 0] * PX_UNITS + U0
        z = -(uv[..., 1] * PX_UNITS + V0)
        p_view = torch.stack([x, depth, z], dim=-1)               # (N, L, 3)
        p3d = torch.einsum("nlj,nji->nli", p_view, R)             # p_view @ R  (R^-1 = R^T)
        return p3d, has

    def forward(self, images, depths, R):
        """
        images (B, K, 5, H, W)  depths (B, K, H, W)  R (B, K, 3, 3)
        returns dict: logits (B*K, 85, h, w), uv (B, K, 85, 2), conf (B, K, 85),
                      p3d_view (B, K, 85, 3) per-view 3D, fused (B, 85, 3)
        """
        B, K = images.shape[:2]
        logits = self.heatmaps(images.flatten(0, 1))
        uv, conf = self.soft_argmax(logits, self.temp)
        p3d, has = self.lift(uv, depths.flatten(0, 1), R.flatten(0, 1))
        p3d = p3d.view(B, K, N_LM, 3)
        w = (conf * has.to(conf.dtype)).view(B, K, N_LM)
        w = w / w.sum(1, keepdim=True).clamp_min(1e-6)
        fused = (p3d * w.unsqueeze(-1)).sum(1)                    # (B, 85, 3)
        return {"logits": logits, "uv": uv.view(B, K, N_LM, 2), "conf": conf.view(B, K, N_LM),
                "has": has.view(B, K, N_LM), "p3d_view": p3d, "fused": fused}


def gaussian_targets(pixels, h, w, sigma_px):
    """pixels (N, L, 2) full-res -> (N, L, h, w) Gaussians at stride-4 resolution."""
    px = (pixels - (STRIDE - 1) / 2) / STRIDE
    ys = torch.arange(h, device=pixels.device, dtype=pixels.dtype)
    xs = torch.arange(w, device=pixels.device, dtype=pixels.dtype)
    dy = ys.view(1, 1, h, 1) - px[..., 1, None, None]
    dx = xs.view(1, 1, 1, w) - px[..., 0, None, None]
    return torch.exp(-(dx ** 2 + dy ** 2) / (2 * sigma_px ** 2))


def focal_heatmap_loss(logits, target, vis):
    """CenterNet-style penalty-reduced focal loss (as in pipeline_2d), only on
    visible landmarks' maps; normalised by the number of positive peaks."""
    p = torch.sigmoid(logits).clamp(1e-6, 1 - 1e-6)
    pos = target.ge(0.999).to(p.dtype)
    neg_w = (1 - target).pow(4)
    pos_l = torch.log(p) * (1 - p).pow(2) * pos
    neg_l = torch.log(1 - p) * p.pow(2) * neg_w * (1 - pos)
    m = vis[..., None, None]
    return -((pos_l + neg_l) * m).sum() / (pos * m).sum().clamp_min(1.0)


def mv_loss(out, batch, sigma_px=1.5, w_heat=1.0, w_pix=1.0, w_3d=1.0):
    """
    Focal heatmap loss (visible landmarks only), pixel L1 (visible), and L2
    on the fused 3D point against GT (always). Returns total and components.
    """
    B, K = batch["images"].shape[:2]
    logits = out["logits"]
    h, w = logits.shape[-2:]
    pix = batch["pixels"].flatten(0, 1)                           # (B*K, 85, 2)
    vis = batch["visible"].flatten(0, 1).to(logits.dtype)         # (B*K, 85)
    target = gaussian_targets(pix, h, w, sigma_px)
    target = target / target.flatten(2).amax(-1).clamp_min(1e-6)[..., None, None]   # peak exactly 1
    heat = focal_heatmap_loss(logits, target, vis)
    pix_l1 = ((out["uv"].flatten(0, 1) - pix).abs().sum(-1) * vis).sum() / vis.sum().clamp_min(1.0)
    l3d = torch.norm(out["fused"] - batch["landmarks"], dim=-1).mean()
    total = w_heat * heat + w_pix * pix_l1 / STRIDE + w_3d * l3d
    return total, {"heat": float(heat.detach()), "pix_px": float(pix_l1.detach()),
                   "fused_mm": float(l3d.detach()) * 40.0}
