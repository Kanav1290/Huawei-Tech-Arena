"""
preprocess_refine.py

Stage-2 training data: for every ear, *all* mesh vertices in a generous
box around the ground-truth landmarks, at native resolution, with the same
per-vertex features as stage 1 (normal + 2 mm curvature). Millimetres,
canonical left-ear frame.

Why: the stage-1 crop holds ~23k vertices but the network only ever saw
8192 of them. Vertices are 0.49 mm apart and the annotations sit on the
surface (0.25 mm from the nearest vertex). Stage 2 keeps every vertex.

The stored box is bbox(landmarks) +- STORE_MARGIN. The dataset cuts a
tighter, randomly shifted box out of it at load time, so STORE_MARGIN must
exceed max train-time shift (5 mm) + max margin (~8 mm).

Output: Data/processed_refine/{sid}_{side}.npz
    points     (N, 7)  float32   xyz mm + nx ny nz + curvature
    landmarks  (85, 3) float32   mm, canonical frame
    lo, hi     (3,)    float32   stored box (mm)

Usage:
    python preprocess_refine.py
    python preprocess_refine.py --subjects P0001 P0002 --overwrite
"""

import os
import argparse
import numpy as np
from tqdm import tqdm

from common import (
    REFINE_DIR, mesh_path, landmark_path, load_landmarks, load_mesh_features,
    canonical_points, to_canonical, list_subjects_with_landmarks,
)

STORE_MARGIN = 14.0


def crop_box(points7, lo, hi):
    xyz = points7[:, :3]
    mask = np.all((xyz >= lo) & (xyz <= hi), axis=1)
    return points7[mask]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--store_margin", type=float, default=STORE_MARGIN)
    ap.add_argument("--max_points", type=int, default=65536)
    ap.add_argument("--subjects", nargs="*", default=None)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out_dir", type=str, default=REFINE_DIR)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    sids = args.subjects or list_subjects_with_landmarks()
    print(f"=== {len(sids)} subjects -> {args.out_dir} (store_margin={args.store_margin} mm)")

    counts, failed = [], []
    for sid in tqdm(sids):
        outs = {s: os.path.join(args.out_dir, f"{sid}_{s}.npz") for s in ("left", "right")}
        todo = [s for s, p in outs.items() if args.overwrite or not os.path.exists(p)]
        if not todo:
            continue
        mp = mesh_path(sid)
        if not os.path.exists(mp):
            print(f"[WARN] no mesh for {sid}")
            continue
        try:
            verts, normals, curv = load_mesh_features(mp)
            for side in todo:
                lm = to_canonical(load_landmarks(landmark_path(sid, side)), side)
                pts = canonical_points(verts, normals, curv, side)
                lo = lm.min(axis=0) - args.store_margin
                hi = lm.max(axis=0) + args.store_margin
                crop = crop_box(pts, lo, hi)
                if len(crop) < 512:
                    raise ValueError(f"{sid} {side}: only {len(crop)} vertices in box")
                if len(crop) > args.max_points:
                    crop = crop[rng.choice(len(crop), args.max_points, replace=False)]
                np.savez_compressed(
                    outs[side],
                    points=crop.astype(np.float32),
                    landmarks=lm.astype(np.float32),
                    lo=lo.astype(np.float32),
                    hi=hi.astype(np.float32),
                    sid=np.array(sid),
                    side=np.array(side),
                )
                counts.append(len(crop))
        except Exception as e:
            print(f"\n[ERROR] {sid}: {e}")
            failed.append(sid)

    if counts:
        c = np.array(counts)
        print(f"\nstored vertices per ear: mean={c.mean():.0f}  min={c.min()}  max={c.max()}")
    print(f"Done. failed: {failed if failed else 'none'}")


if __name__ == "__main__":
    main()
