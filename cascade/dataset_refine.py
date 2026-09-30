"""
dataset_refine.py

Stage-2 dataset. Each item is one ear from preprocess_refine.py. At load
time a tight box is cut around the landmarks with a random shift and a
random margin, so the network learns to work with boxes placed by an
imperfect stage 1. Coordinates are normalised by a fixed 40 mm so that
1 unit is always 40 mm (grid sizes, sigmas and offset bounds stay physical).
"""

import os
import numpy as np
import torch
from torch.utils.data import Dataset

SCALE_MM = 40.0


# ------------------------------------------------------------------ #
# crop helpers shared with inference                                   #
# ------------------------------------------------------------------ #
def box_from_landmarks(lm_mm, margin_mm, shift_mm=None):
    """Axis-aligned box around a landmark set, grown by margin_mm on every side (optionally shifted)."""
    lo = lm_mm.min(axis=0) - margin_mm
    hi = lm_mm.max(axis=0) + margin_mm
    if shift_mm is not None:
        lo = lo + shift_mm
        hi = hi + shift_mm
    return lo.astype(np.float32), hi.astype(np.float32)


def crop_points(points_mm, lo, hi, min_points=512):
    """Keep the points inside the box; if that leaves too few (bad box), keep everything."""
    mask = np.all((points_mm[:, :3] >= lo) & (points_mm[:, :3] <= hi), axis=1)
    if mask.sum() < min_points:
        return points_mm
    return points_mm[mask]


def resample_points(points, n_points, rng):
    """Random subset of exactly n_points (without replacement; padded with duplicates if the crop is smaller)."""
    n = len(points)
    if n >= n_points:
        idx = rng.choice(n, n_points, replace=False)
    else:
        idx = np.concatenate([np.arange(n), rng.choice(n, n_points - n, replace=True)])
    return points[idx]


def normalise(points_mm, lo, hi):
    """Centre on the box and divide by the fixed SCALE_MM (40 mm), so 1 unit is always 40 mm."""
    centre = ((lo + hi) / 2.0).astype(np.float32)
    pts = points_mm.copy()
    pts[:, :3] = (pts[:, :3] - centre) / SCALE_MM
    return pts, centre


def prepare_crop(points_mm, lo, hi, n_points, rng):
    """crop -> resample -> normalise. Returns (n_points, C) float32, centre (3,) mm."""
    pts = crop_points(points_mm, lo, hi)
    pts = resample_points(pts, n_points, rng)
    pts, centre = normalise(pts, lo, hi)
    return pts.astype(np.float32), centre


# ------------------------------------------------------------------ #
# augmentation in the normalised frame                                 #
# ------------------------------------------------------------------ #
def _rot(ax, ay, az):
    cx, sx, cy, sy, cz, sz = np.cos(ax), np.sin(ax), np.cos(ay), np.sin(ay), np.cos(az), np.sin(az)
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]], dtype=np.float32)
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=np.float32)
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]], dtype=np.float32)
    return Rz @ Ry @ Rx


STRONG_AUG = dict(rot_z_deg=15.0, rot_xy_deg=10.0, scale_range=(0.90, 1.10),
                  noise_mm=0.10, drop_frac=0.30, anisotropic=True)


def elastic_warp(points, landmarks, rng, n_control=8, amp_mm=1.5, sigma_mm=15.0):
    """
    Smooth random deformation (Gaussian radial-basis field). n_control
    control points get random 3D displacements of std amp_mm; every point and
    landmark is displaced by the RBF-weighted sum, so labels move with the
    surface. Normals are left unchanged (the warp is gentle).
    """
    xyz = points[:, :3]
    lo, hi = xyz.min(0), xyz.max(0)
    ctrl = rng.uniform(lo, hi, size=(n_control, 3)).astype(np.float32)
    disp = rng.normal(0.0, amp_mm / SCALE_MM, size=(n_control, 3)).astype(np.float32)
    s2 = 2.0 * (sigma_mm / SCALE_MM) ** 2

    def field(q):
        d2 = ((q[:, None, :] - ctrl[None, :, :]) ** 2).sum(-1)
        return np.exp(-d2 / s2) @ disp

    points = points.copy()
    points[:, :3] = xyz + field(xyz)
    return points, (landmarks + field(landmarks)).astype(np.float32)


def augment(points, landmarks, rng, rot_z_deg=10.0, rot_xy_deg=5.0,
            scale_range=(0.95, 1.05), noise_mm=0.05, drop_frac=0.10, anisotropic=False,
            elastic=False):
    """
    Training augmentation on a normalised crop and its landmarks: small
    rotation (Z up to 10 deg, X/Y up to 5 deg), isotropic scale, 0.05 mm
    jitter and up to 10 % point dropout. Normals are rotated with the
    points. The stronger options (anisotropic, elastic) were measured to
    hurt and are off for the submitted models.
    """
    if elastic:
        points, landmarks = elastic_warp(points, landmarks, rng)
    R = _rot(np.deg2rad(rng.uniform(-rot_xy_deg, rot_xy_deg)),
             np.deg2rad(rng.uniform(-rot_xy_deg, rot_xy_deg)),
             np.deg2rad(rng.uniform(-rot_z_deg, rot_z_deg)))
    points = points.copy()
    points[:, :3] = points[:, :3] @ R.T
    points[:, 3:6] = points[:, 3:6] @ R.T
    landmarks = landmarks @ R.T
    s = rng.uniform(*scale_range, size=3).astype(np.float32) if anisotropic else rng.uniform(*scale_range)
    points[:, :3] *= s
    landmarks = landmarks * s
    if anisotropic:   # normals are not preserved under anisotropic scaling; re-normalise
        points[:, 3:6] /= s
        points[:, 3:6] /= np.linalg.norm(points[:, 3:6], axis=1, keepdims=True).clip(1e-6)
    points[:, :3] += rng.normal(0.0, noise_mm / SCALE_MM, size=points[:, :3].shape).astype(np.float32)
    if drop_frac > 0:
        keep = int(len(points) * rng.uniform(1.0 - drop_frac, 1.0))
        points = points[rng.choice(len(points), keep, replace=False)]
    return points.astype(np.float32), landmarks.astype(np.float32)


# ------------------------------------------------------------------ #
# dataset                                                              #
# ------------------------------------------------------------------ #
class RefineDataset(Dataset):
    """
    Stage-2 training data. Each item is one ear: the box is placed around the
    ground-truth landmarks with a random shift (jitter_mm) and a random
    margin (margin_mm * margin_scale) so the network learns to cope with the
    imperfect box that stage 1 will give it at test time; the vertices inside
    are cropped, subsampled to n_points, normalised and augmented.
    Validation uses a smaller fixed jitter and no augmentation.
    """

    def __init__(self, subject_ids, processed_dir, n_points=20480, augment=True,
                 margin_mm=6.0, jitter_mm=5.0, margin_scale=(0.75, 1.35),
                 val_jitter_mm=2.0, seed=0, strong_aug=False, elastic_aug=False):
        self.n_points = n_points
        self.do_augment = augment
        self.aug_kwargs = dict(STRONG_AUG) if strong_aug else {}
        if elastic_aug:
            self.aug_kwargs["elastic"] = True
        self.margin_mm = margin_mm
        self.jitter_mm = jitter_mm
        self.margin_scale = margin_scale
        self.val_jitter_mm = val_jitter_mm
        self.seed = seed
        self.items = []
        for sid in subject_ids:
            for side in ("left", "right"):
                p = os.path.join(processed_dir, f"{sid}_{side}.npz")
                if os.path.exists(p):
                    self.items.append((sid, side, p))
                else:
                    print(f"[WARN] missing {p}")
        print(f"RefineDataset: {len(self.items)} ears  (n_points={n_points}, augment={augment})")

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        sid, side, path = self.items[idx]
        d = np.load(path)
        points = d["points"].astype(np.float32)
        landmarks = d["landmarks"].astype(np.float32)

        if self.do_augment:
            rng = np.random.default_rng()
            shift = rng.uniform(-self.jitter_mm, self.jitter_mm, size=3).astype(np.float32)
            margin = self.margin_mm * rng.uniform(*self.margin_scale)
        else:
            rng = np.random.default_rng(self.seed * 100003 + idx)
            shift = rng.uniform(-self.val_jitter_mm, self.val_jitter_mm, size=3).astype(np.float32)
            margin = self.margin_mm

        lo, hi = box_from_landmarks(landmarks, margin, shift)
        pts, centre = prepare_crop(points, lo, hi, self.n_points, rng)
        lm = ((landmarks - centre) / SCALE_MM).astype(np.float32)

        if self.do_augment:
            pts, lm = augment(pts, lm, rng, **self.aug_kwargs)
            if len(pts) < self.n_points:
                pts = resample_points(pts, self.n_points, rng)

        return {
            "points": torch.from_numpy(np.ascontiguousarray(pts)),
            "landmarks": torch.from_numpy(np.ascontiguousarray(lm)),
            "centre": torch.from_numpy(centre),
            "sid": sid,
            "side": side,
        }


def collate_fn(batch):
    return {
        "points": torch.stack([b["points"] for b in batch]),
        "landmarks": torch.stack([b["landmarks"] for b in batch]),
        "centre": torch.stack([b["centre"] for b in batch]),
        "sid": [b["sid"] for b in batch],
        "side": [b["side"] for b in batch],
    }
