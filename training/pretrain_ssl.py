"""
pretrain_ssl.py

Self-supervised pretraining of the refiner's PTv3 backbone on unlabelled
head-scan patches (preprocess_patches.py) plus the ear crops.

Two objectives, both usable with a per-point backbone so the weights load
1:1 into RefineNet.backbone:

  1. Point contrast (PointContrast-style). Each patch is turned into two
     augmented views (different random subsampling, rotation, scale,
     jitter). Points present in both views are positive pairs; every
     other point in the batch is a negative. InfoNCE on L2-normalised
     projections of the per-point features.
  2. Masked geometry. In view B, normals and curvature are zeroed for 50%
     of the points; a small head must predict them from context. This
     forces the backbone to model local surface shape, not just position.

Saves ssl_backbone.pt every epoch: a state dict for RefineNet.backbone.

    python pretrain_ssl.py --epochs 40
"""

import os
import glob
import json
import math
import time
import argparse
import datetime
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from common import DATA_DIR, REFINE_DIR, RUNS_DIR
from dataset_refine import SCALE_MM, _rot
from model_refine import PTv3Backbone, IN_CHANNELS

PATCH_DIR = os.path.join(DATA_DIR, "patches_ssl")


class PatchDataset(Dataset):
    """
    Unlabelled patches for pretraining: the 50 mm cubes cut by
    preprocess_patches.py plus (optionally) the ear crops themselves. Each
    item yields two differently augmented views of the same patch, the
    indices that pair points across the views (the contrastive positives),
    and a masked copy of view 1 whose normals/curvature the model must
    predict back.
    """

    def __init__(self, n_points=16384, mask_frac=0.5, include_ears=True, extra_dirs=()):
        self.files = sorted(glob.glob(os.path.join(PATCH_DIR, "*.npz")))
        if include_ears:
            self.files += sorted(glob.glob(os.path.join(REFINE_DIR, "*.npz")))
        n_own = len(self.files)
        for d in extra_dirs:                       # external-dataset patches (preprocess_external.py)
            self.files += sorted(glob.glob(os.path.join(os.path.expanduser(d), "*.npz")))
        if not self.files:
            raise FileNotFoundError(f"no patches in {PATCH_DIR}; run preprocess_patches.py")
        self.n_points, self.mask_frac = n_points, mask_frac
        print(f"PatchDataset: {len(self.files)} patches ({n_own} own, {len(self.files) - n_own} external)")

    def __len__(self):
        return len(self.files)

    def view(self, pts, rng):
        """One augmented view: subsample indices, rotate/scale/jitter. Returns (pts, idx)."""
        n = len(pts)
        idx = rng.choice(n, self.n_points, replace=n < self.n_points)
        v = pts[idx].copy()
        R = _rot(*np.deg2rad(rng.uniform(-30, 30, size=3)))
        v[:, :3] = v[:, :3] @ R.T * rng.uniform(0.9, 1.1)
        v[:, 3:6] = v[:, 3:6] @ R.T
        v[:, :3] += rng.normal(0, 0.05 / SCALE_MM, size=(len(v), 3)).astype(np.float32)
        return v.astype(np.float32), idx

    def __getitem__(self, i):
        pts = np.load(self.files[i])["points"].astype(np.float32)
        pts[:, :3] = (pts[:, :3] - pts[:, :3].mean(0)) / SCALE_MM
        rng = np.random.default_rng()
        a, ia = self.view(pts, rng)
        b, ib = self.view(pts, rng)
        # correspondences: positions in a and b that come from the same original point
        pos_b = {j: p for p, j in enumerate(ib)}
        pairs = np.array([(p, pos_b[j]) for p, j in enumerate(ia) if j in pos_b], dtype=np.int64)
        if len(pairs) == 0:
            pairs = np.zeros((1, 2), dtype=np.int64)
        # masked geometry targets for view b
        target = b[:, 3:7].copy()
        mask = rng.random(len(b)) < self.mask_frac
        b[mask, 3:7] = 0.0
        return {"a": torch.from_numpy(a), "b": torch.from_numpy(b), "pairs": torch.from_numpy(pairs),
                "target": torch.from_numpy(target), "mask": torch.from_numpy(mask)}


def collate(batch):
    return {
        "a": torch.stack([x["a"] for x in batch]), "b": torch.stack([x["b"] for x in batch]),
        "target": torch.stack([x["target"] for x in batch]), "mask": torch.stack([x["mask"] for x in batch]),
        "pairs": [x["pairs"] for x in batch],
    }


class SSLModel(nn.Module):
    """
    PTv3 backbone (the exact module later loaded into RefineNet.backbone)
    with two throw-away heads: a projection head for the point-contrast
    InfoNCE loss and a regression head for the masked normal/curvature loss.
    """

    def __init__(self, grid_size=0.01, drop_path=0.1, proj_dim=128):
        super().__init__()
        self.backbone = PTv3Backbone(IN_CHANNELS, grid_size=grid_size, drop_path=drop_path)
        C = self.backbone.out_channels
        self.proj = nn.Sequential(nn.Linear(C, C), nn.GELU(), nn.Linear(C, proj_dim))
        self.geo = nn.Sequential(nn.Linear(C, C), nn.GELU(), nn.Linear(C, 4))

    def feats(self, points):
        return self.backbone(points[:, :, :3].contiguous(), points[:, :, 3:].transpose(1, 2).contiguous()).transpose(1, 2)  # (B,N,C)


def info_nce(za, zb, pairs, tau=0.07, max_pairs=1024, rng=None):
    """za, zb (B, N, D) normalised; pairs list of (M_b, 2) index tensors."""
    qs, ks = [], []
    for b, p in enumerate(pairs):
        if len(p) > max_pairs:
            p = p[torch.randperm(len(p))[:max_pairs]]
        qs.append(za[b, p[:, 0]]); ks.append(zb[b, p[:, 1]])
    q, k = torch.cat(qs), torch.cat(ks)                            # (P, D)
    logits = q @ k.t() / tau                                       # (P, P)
    labels = torch.arange(len(q), device=q.device)
    return 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.t(), labels))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--n_points", type=int, default=16384)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight_decay", type=float, default=0.05)
    ap.add_argument("--w_geo", type=float, default=1.0)
    ap.add_argument("--grid_size", type=float, default=0.01)
    ap.add_argument("--drop_path", type=float, default=0.1)
    ap.add_argument("--num_workers", type=int, default=6)
    ap.add_argument("--run_name", default=None)
    ap.add_argument("--save_every", type=int, default=25, help="also keep a named checkpoint every N epochs")
    ap.add_argument("--resume", default=None, help="ssl_full_last.pt of a previous run to continue from")
    ap.add_argument("--extra_patch_dir", nargs="*", default=[],
                    help="additional patch directories, e.g. ../Data/patches_ext (external datasets)")
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.resume:
        run_dir = os.path.dirname(os.path.abspath(args.resume))
    else:
        run_dir = os.path.join(RUNS_DIR, args.run_name or f"{datetime.datetime.now():%Y%m%d_%H%M%S}_ssl_{os.environ.get('SLURM_JOB_ID', os.getpid())}")
    os.makedirs(run_dir, exist_ok=True)
    json.dump(vars(args), open(os.path.join(run_dir, "config.json"), "w"), indent=2)

    ds = PatchDataset(n_points=args.n_points, extra_dirs=args.extra_patch_dir)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers,
                        drop_last=True, collate_fn=collate, persistent_workers=args.num_workers > 0)
    model = SSLModel(grid_size=args.grid_size, drop_path=args.drop_path).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    total = args.epochs * len(loader)
    step, start_epoch = 0, 1
    if args.resume and os.path.isfile(args.resume):
        ck = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ck["model_state"]); opt.load_state_dict(ck["opt_state"])
        step, start_epoch = ck["step"], ck["epoch"] + 1
        print(f"resumed from epoch {ck['epoch']}")
    if start_epoch > args.epochs:
        print("nothing to do: already at the final epoch"); return
    print(f"run_dir: {run_dir}  patches={len(ds)}  iters/epoch={len(loader)}")

    for epoch in range(start_epoch, args.epochs + 1):
        model.train(); t0 = time.time(); s_nce = s_geo = 0.0; nb = 0
        for batch in loader:
            lr = args.lr * (0.5 * (1 + math.cos(math.pi * step / total)) if step > 200 else step / 200)
            for g in opt.param_groups:
                g["lr"] = lr
            a, b = batch["a"].to(device), batch["b"].to(device)
            fa, fb = model.feats(a), model.feats(b)
            za, zb = F.normalize(model.proj(fa), dim=-1), F.normalize(model.proj(fb), dim=-1)
            nce = info_nce(za, zb, [p.to(device) for p in batch["pairs"]])
            pred = model.geo(fb)
            m = batch["mask"].to(device)
            geo = (F.l1_loss(pred, batch["target"].to(device), reduction="none").sum(-1) * m).sum() / m.sum().clamp_min(1)
            loss = nce + args.w_geo * geo
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
            s_nce += float(nce); s_geo += float(geo); nb += 1; step += 1
        ck = {"epoch": epoch, "backbone_state": model.backbone.state_dict(), "args": vars(args)}
        torch.save(ck, os.path.join(run_dir, "ssl_backbone.pt"))
        if epoch % args.save_every == 0:
            torch.save(ck, os.path.join(run_dir, f"ssl_backbone_ep{epoch:03d}.pt"))
        torch.save({"epoch": epoch, "step": step, "model_state": model.state_dict(), "opt_state": opt.state_dict(),
                    "args": vars(args)}, os.path.join(run_dir, "ssl_full_last.pt"))
        print(f"Epoch {epoch:3d}/{args.epochs} nce={s_nce/nb:.3f} geo={s_geo/nb:.3f} lr={lr:.2e} t={time.time()-t0:.0f}s", flush=True)
    print(f"Done -> {run_dir}/ssl_backbone.pt")


if __name__ == "__main__":
    main()
