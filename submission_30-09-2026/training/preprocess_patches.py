"""
preprocess_patches.py

Unlabelled training data for self-supervised pretraining of the refiner
backbone: random cubes cut from all 200 full-head meshes. No landmarks are
read. Each patch has the same 7 channels as the refiner input (xyz mm
relative to the cube centre, normal, 2 mm curvature).

Sampling: per subject, `--per_subject` cubes of half-size `--half_mm`.
60% of the centres are drawn from vertices near either ear (inside the
stage-1 boxes, mirrored for the right side), 40% from anywhere on the
scan, so the backbone sees plenty of ear-like geometry but also the rest
of the head.

Output: Data/patches_ssl/{sid}_{k:02d}.npz  with  points (N, 7) float32

    python preprocess_patches.py            # ~200 x 30 patches
"""

import os
import argparse
import numpy as np
from tqdm import tqdm

from common import (
    DATA_DIR, mesh_path, load_mesh_features, list_subjects_with_landmarks,
    STAGE1_BOX_MIN, STAGE1_BOX_MAX,
)

OUT_DIR = os.path.join(DATA_DIR, "patches_ssl")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per_subject", type=int, default=30)
    ap.add_argument("--half_mm", type=float, default=25.0)
    ap.add_argument("--min_points", type=int, default=4096)
    ap.add_argument("--max_points", type=int, default=32768)
    ap.add_argument("--ear_fraction", type=float, default=0.6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    sids = list_subjects_with_landmarks()
    print(f"=== {len(sids)} subjects x {args.per_subject} patches -> {OUT_DIR}")
    n_saved = 0
    for sid in tqdm(sids):
        if not args.overwrite and os.path.exists(os.path.join(OUT_DIR, f"{sid}_{args.per_subject-1:02d}.npz")):
            continue
        verts, normals, curv = load_mesh_features(mesh_path(sid))
        pts7 = np.concatenate([verts, normals, curv[:, None]], axis=1).astype(np.float32)
        ymirror = verts.copy(); ymirror[:, 1] = np.abs(ymirror[:, 1])          # both ears map to +Y
        near_ear = np.all((ymirror >= STAGE1_BOX_MIN) & (ymirror <= STAGE1_BOX_MAX), axis=1)
        ear_idx, all_idx = np.nonzero(near_ear)[0], np.arange(len(verts))
        k, tries = 0, 0
        while k < args.per_subject and tries < args.per_subject * 5:
            tries += 1
            pool = ear_idx if (rng.random() < args.ear_fraction and len(ear_idx) > 0) else all_idx
            c = verts[rng.choice(pool)]
            inside = np.all(np.abs(verts - c) <= args.half_mm, axis=1)
            if inside.sum() < args.min_points:
                continue
            patch = pts7[inside].copy()
            patch[:, :3] -= c
            if len(patch) > args.max_points:
                patch = patch[rng.choice(len(patch), args.max_points, replace=False)]
            np.savez_compressed(os.path.join(OUT_DIR, f"{sid}_{k:02d}.npz"), points=patch)
            k += 1; n_saved += 1
    print(f"Done. {n_saved} patches written")


if __name__ == "__main__":
    main()
