"""
dataset.py

Loads preprocessed .npz files, does GPU FPS in the training loop,
applies augmentation during training.

Each item from PinnaDataset returns a randomly subsampled point cloud
(4x the final n_sample, for FPS headroom) plus the full 85 landmarks.
The actual farthest-point sampling down to n_sample happens in the
training loop using the CUDA kernel from pointnet2_ops, batched across
the whole batch at once (fast, no Python loop).
"""

import os
import glob
import numpy as np
import torch
from torch.utils.data import Dataset
from pointnet2_ops import pointnet2_utils

PROJECT_DIR = os.path.expanduser(
    os.environ.get("HUAWEI_PROJECT_DIR", "~/Huawei")
)
PROCESSED_DIR = os.path.join(PROJECT_DIR, "Data", "processed")

N_LM = 85
CONTOUR_SLICES = {
    "outer_helix":   slice(0,  25),
    "concha":        slice(25, 55),
    "inner_helix":   slice(55, 75),
    "sup_antihelix": slice(75, 85),
}


# ------------------------------------------------------------------ #
# GPU FPS (batched, uses the CUDA kernel from pointnet2_ops)          #
# ------------------------------------------------------------------ #
def fps_gpu_batch(points, n):
    """
    Batched farthest point sampling on GPU using the compiled CUDA kernel.
    points: (B, N, D) tensor, D >= 3, xyz must be the first 3 channels.
            Must already be on a CUDA device.
    n:      number of points to sample per batch item
    returns: (B, n, D) tensor
    """
    B, N, D = points.shape
    xyz = points[:, :, :3].contiguous()

    if N <= n:
        idx = torch.cat([
            torch.arange(N, device=points.device).unsqueeze(0).expand(B, -1),
            torch.randint(0, N, (B, n - N), device=points.device),
        ], dim=1)
    else:
        idx = pointnet2_utils.furthest_point_sample(xyz, n).long()

    idx_expanded = idx.unsqueeze(-1).expand(-1, -1, D)
    sampled = torch.gather(points, 1, idx_expanded)
    return sampled


# ------------------------------------------------------------------ #
# augmentation                                                         #
# ------------------------------------------------------------------ #
def augment(points, landmarks):
    angle = float(torch.empty(1).uniform_(-np.pi / 18, np.pi / 18))
    c, s  = np.cos(angle), np.sin(angle)
    Rz    = torch.tensor([
        [c, -s, 0],
        [s,  c, 0],
        [0,  0, 1],
    ], dtype=torch.float32)

    points[:, :3]  = points[:, :3]  @ Rz.T
    points[:, 3:6] = points[:, 3:6] @ Rz.T
    landmarks      = landmarks       @ Rz.T

    scale          = float(torch.empty(1).uniform_(0.95, 1.05))
    points[:, :3] *= scale
    landmarks     *= scale

    points[:, :3] += torch.randn_like(points[:, :3]) * 0.002

    N        = len(points)
    keep_n   = int(N * float(torch.empty(1).uniform_(0.90, 1.0)))
    keep_idx = torch.randperm(N)[:keep_n]
    points   = points[keep_idx]

    return points, landmarks


# ------------------------------------------------------------------ #
# dataset                                                              #
# ------------------------------------------------------------------ #
class PinnaDataset(Dataset):
    def __init__(self, subject_ids, n_sample=8192, augment=True):
        self.n_sample   = n_sample
        self.do_augment = augment

        self.items = []
        for sid in subject_ids:
            for side in ("left", "right"):
                path = os.path.join(PROCESSED_DIR, f"{sid}_{side}.npz")
                if os.path.exists(path):
                    self.items.append(path)
                else:
                    print(f"[WARN] missing {path}")

        print(f"Dataset: {len(self.items)} items  "
              f"(n_sample={n_sample}, augment={augment})")

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        d         = np.load(self.items[idx])
        points    = torch.from_numpy(d["points"]).float()
        landmarks = torch.from_numpy(d["landmarks"]).float()

        N_total = len(points)
        keep    = min(self.n_sample * 4, N_total)
        sub_idx = torch.randperm(N_total)[:keep]
        points  = points[sub_idx]

        if self.do_augment:
            points, landmarks = augment(points, landmarks)

        return {
            "points":    points,
            "landmarks": landmarks,
            "centroid":  torch.from_numpy(d["centroid"]).float(),
            "scale":     torch.from_numpy(d["scale"]).float(),
        }


# ------------------------------------------------------------------ #
# collate                                                              #
# ------------------------------------------------------------------ #
def collate_fn(batch):
    min_n = min(b["points"].shape[0] for b in batch)

    points_list = []
    for b in batch:
        p = b["points"]
        if p.shape[0] > min_n:
            idx = torch.randperm(p.shape[0])[:min_n]
            p = p[idx]
        points_list.append(p)

    points    = torch.stack(points_list)
    landmarks = torch.stack([b["landmarks"] for b in batch])
    centroids = torch.stack([b["centroid"]  for b in batch])
    scales    = torch.stack([b["scale"]     for b in batch])
    return points, landmarks, centroids, scales


# ------------------------------------------------------------------ #
# train/val/test split  (160 / 30 / 10 subjects)                       #
# ------------------------------------------------------------------ #
def get_splits(n_val=15, n_test=15, seed=42):
    """
    Splits by subject (not by ear) so both ears of a subject always land
    in the same split, avoiding train/test leakage between a subject's
    left and right ear.

    Returns: (train_ids, val_ids, test_ids)
    """
    paths = sorted(glob.glob(os.path.join(PROCESSED_DIR, "P*_left.npz")))
    sids  = [os.path.basename(p).replace("_left.npz", "") for p in paths]

    rng = np.random.default_rng(seed)
    sids_shuffled = rng.permutation(sids).tolist()

    test_ids  = sids_shuffled[:n_test]
    val_ids   = sids_shuffled[n_test:n_test + n_val]
    train_ids = sids_shuffled[n_test + n_val:]

    print(f"Split: {len(train_ids)} train / {len(val_ids)} val / "
          f"{len(test_ids)} test subjects  "
          f"({len(train_ids)*2} / {len(val_ids)*2} / {len(test_ids)*2} ears)")

    return train_ids, val_ids, test_ids
