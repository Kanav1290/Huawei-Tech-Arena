"""
dataset_mv.py

Multi-view dataset for the 2D stage-2 model. Same source data and the same
jittered tight crop as the PTv3 refiner (dataset_refine), then K rendered
views per ear. Returns, per ear:

    images   (K, 5, H, W)   depth, mask, normals (view frame)
    depths   (K, H, W)      raw rendered depth, NaN where empty (for lifting)
    R        (K, 3, 3)      view rotations
    pixels   (K, 85, 2)     GT landmark pixels per view
    visible  (K, 85)        GT visibility per view
    landmarks (85, 3)       GT in the normalised crop frame
    centre   (3,)           box centre (mm) to undo normalisation
"""

import os
import numpy as np
import torch
from torch.utils.data import Dataset

from dataset_refine import (
    SCALE_MM, box_from_landmarks, crop_points, normalise, augment, STRONG_AUG,
)
from mv_render import DEFAULT_VIEWS, view_matrix, render_view, project_landmarks


class MultiViewDataset(Dataset):
    def __init__(self, subject_ids, processed_dir, augment=True, views=DEFAULT_VIEWS,
                 view_jitter_deg=8.0, margin_mm=6.0, jitter_mm=5.0, margin_scale=(0.75, 1.35),
                 val_jitter_mm=2.0, seed=0, strong_aug=False, max_points=65536):
        self.do_augment = augment
        self.views = list(views)
        self.view_jitter = view_jitter_deg
        self.margin_mm, self.jitter_mm, self.margin_scale = margin_mm, jitter_mm, margin_scale
        self.val_jitter_mm, self.seed = val_jitter_mm, seed
        self.aug_kwargs = dict(STRONG_AUG) if strong_aug else {}
        self.aug_kwargs["drop_frac"] = 0.0            # never drop points before rendering
        self.max_points = max_points
        self.items = []
        for sid in subject_ids:
            for side in ("left", "right"):
                p = os.path.join(processed_dir, f"{sid}_{side}.npz")
                if os.path.exists(p):
                    self.items.append((sid, side, p))
        print(f"MultiViewDataset: {len(self.items)} ears, {len(self.views)} views, augment={augment}")

    def __len__(self):
        return len(self.items)

    def render_all(self, pts, lm, rng, jitter):
        imgs, deps, Rs, pix, vis = [], [], [], [], []
        for yaw, pitch in self.views:
            if jitter > 0:
                yaw, pitch = yaw + rng.uniform(-jitter, jitter), pitch + rng.uniform(-jitter, jitter)
            R = view_matrix(yaw, pitch)
            img, dmap = render_view(pts, R)
            p, v = project_landmarks(lm, R, dmap)
            imgs.append(img); deps.append(dmap); Rs.append(R); pix.append(p); vis.append(v)
        return (np.stack(imgs), np.stack(deps), np.stack(Rs), np.stack(pix), np.stack(vis))

    def __getitem__(self, idx):
        sid, side, path = self.items[idx]
        d = np.load(path)
        points, landmarks = d["points"].astype(np.float32), d["landmarks"].astype(np.float32)
        if self.do_augment:
            rng = np.random.default_rng()
            shift = rng.uniform(-self.jitter_mm, self.jitter_mm, size=3).astype(np.float32)
            margin = self.margin_mm * rng.uniform(*self.margin_scale)
            jitter = self.view_jitter
        else:
            rng = np.random.default_rng(self.seed * 100003 + idx)
            shift = rng.uniform(-self.val_jitter_mm, self.val_jitter_mm, size=3).astype(np.float32)
            margin, jitter = self.margin_mm, 0.0
        lo, hi = box_from_landmarks(landmarks, margin, shift)
        pts = crop_points(points, lo, hi)
        if len(pts) > self.max_points:
            pts = pts[rng.choice(len(pts), self.max_points, replace=False)]
        pts, centre = normalise(pts, lo, hi)
        lm = ((landmarks - centre) / SCALE_MM).astype(np.float32)
        if self.do_augment:
            pts, lm = augment(pts, lm, rng, **self.aug_kwargs)
        imgs, deps, Rs, pix, vis = self.render_all(pts, lm, rng, jitter)
        return {
            "images": torch.from_numpy(imgs), "depths": torch.from_numpy(deps), "R": torch.from_numpy(Rs),
            "pixels": torch.from_numpy(pix), "visible": torch.from_numpy(vis),
            "landmarks": torch.from_numpy(lm), "centre": torch.from_numpy(centre), "sid": sid, "side": side,
        }


def collate_mv(batch):
    out = {k: torch.stack([b[k] for b in batch]) for k in ("images", "depths", "R", "pixels", "visible", "landmarks", "centre")}
    out["sid"] = [b["sid"] for b in batch]
    out["side"] = [b["side"] for b in batch]
    return out
