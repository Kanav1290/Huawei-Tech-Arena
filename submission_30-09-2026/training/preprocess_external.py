"""
preprocess_external.py

Cuts self-supervised pretraining patches from EXTERNAL head meshes (no
landmarks needed), in the same format as preprocess_patches.py, so they can
be added to the pretraining pool with `pretrain_ssl.py --extra_patch_dir`.

First use --check: it prints, per mesh, the vertex spacing and how many
vertices fall inside our stage-1 ear boxes after scaling. That tells us
(a) whether the external frame matches ours (x forward, y left, z up,
origin on the interaural axis) and (b) how the resolution compares with
our 0.49 mm scans, before any patch is written.

HUTUBS (TU Berlin, CC BY 4.0): ASCII PLY in metres, SOFA frame.
    python preprocess_external.py --src "../Data/external/hutubs/3D head meshes/*.ply" --name hutubs --scale 1000 --check
    python preprocess_external.py --src "../Data/external/hutubs/3D head meshes/*.ply" --name hutubs --scale 1000

Output: Data/patches_ext/<name>_<stem>_<k:02d>.npz  with points (N, 7) float32
"""

import os
import glob
import argparse
import numpy as np
from tqdm import tqdm

from common import DATA_DIR, mesh_features_from_arrays, STAGE1_BOX_MIN, STAGE1_BOX_MAX

OUT_DIR = os.path.join(DATA_DIR, "patches_ext")


def load_external(path, scale, swap=None, flip=None):
    """Read a mesh with open3d, convert to mm and (optionally) re-order / flip axes."""
    import open3d as o3d
    mesh = o3d.io.read_triangle_mesh(path)
    v = np.asarray(mesh.vertices, dtype=np.float64) * scale
    f = np.asarray(mesh.triangles, dtype=np.int32)
    if swap:                                   # e.g. "zxy": new axes = old (z, x, y)
        v = v[:, ["xyz".index(c) for c in swap]]
    if flip:                                   # e.g. "y": negate that axis
        for c in flip:
            v[:, "xyz".index(c)] *= -1.0
    return v.astype(np.float32), f


def spacing_mm(verts, n=5000, rng=None):
    """Mean nearest-neighbour distance of a random vertex subset."""
    from scipy.spatial import cKDTree
    rng = rng or np.random.default_rng(0)
    idx = rng.choice(len(verts), min(n, len(verts)), replace=False)
    d, _ = cKDTree(verts).query(verts[idx], k=2)
    return float(d[:, 1].mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="glob of mesh files")
    ap.add_argument("--name", required=True, help="dataset tag used in the output file names")
    ap.add_argument("--scale", type=float, default=1.0, help="multiply coordinates by this to get mm")
    ap.add_argument("--swap", default=None, help="axis re-order, e.g. zxy")
    ap.add_argument("--flip", default=None, help="axes to negate, e.g. y")
    ap.add_argument("--check", action="store_true", help="only print frame/resolution statistics")
    ap.add_argument("--per_subject", type=int, default=30)
    ap.add_argument("--half_mm", type=float, default=25.0)
    ap.add_argument("--min_points", type=int, default=4096)
    ap.add_argument("--max_points", type=int, default=32768)
    ap.add_argument("--ear_fraction", type=float, default=0.6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    files = sorted(glob.glob(os.path.expanduser(args.src)))
    if not files:
        raise SystemExit(f"no files match {args.src}")
    rng = np.random.default_rng(args.seed)
    os.makedirs(OUT_DIR, exist_ok=True)
    print(f"=== {len(files)} meshes from {args.src}")

    if args.check:
        print(f"{'mesh':28s} {'verts':>8s} {'spacing':>8s} {'ear-box L':>10s} {'ear-box R':>10s} {'spacing@ear':>12s}   bbox min .. max (mm)")
        for p in files[:12]:
            v, _ = load_external(p, args.scale, args.swap, args.flip)
            inL = np.all((v >= STAGE1_BOX_MIN) & (v <= STAGE1_BOX_MAX), axis=1)
            vm = v.copy(); vm[:, 1] *= -1
            inR = np.all((vm >= STAGE1_BOX_MIN) & (vm <= STAGE1_BOX_MAX), axis=1)
            sp_ear = spacing_mm(v[inL], rng=rng) if inL.sum() > 100 else float("nan")
            print(f"{os.path.basename(p):28s} {len(v):8d} {spacing_mm(v, rng=rng):8.2f} {inL.sum():10d} {inR.sum():10d} {sp_ear:12.2f}   "
                  f"{np.round(v.min(0)).astype(int)} .. {np.round(v.max(0)).astype(int)}")
        print("\nOur scans for comparison: ~0.49 mm spacing, ~20-25k vertices inside each ear box.")
        print("If the ear-box counts are near zero the frame differs: try --swap / --flip.")
        return

    n_saved = 0
    for p in tqdm(files):
        stem = os.path.splitext(os.path.basename(p))[0]
        if not args.overwrite and os.path.exists(os.path.join(OUT_DIR, f"{args.name}_{stem}_{args.per_subject-1:02d}.npz")):
            continue
        v, f = load_external(p, args.scale, args.swap, args.flip)
        verts, normals, curv = mesh_features_from_arrays(v, f)
        pts7 = np.concatenate([verts, normals, curv[:, None]], axis=1).astype(np.float32)
        ymirror = verts.copy(); ymirror[:, 1] = np.abs(ymirror[:, 1])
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
            np.savez_compressed(os.path.join(OUT_DIR, f"{args.name}_{stem}_{k:02d}.npz"), points=patch)
            k += 1; n_saved += 1
    print(f"Done. {n_saved} patches written to {OUT_DIR}")


if __name__ == "__main__":
    main()
