"""
stats.py -- run on login node or SLURM before preprocessing.

Prints dataset stats and saves visualisations for the first N subjects
so you can visually verify the bounding box before full preprocessing.

Usage:
    python3 stats.py
    python3 stats.py --pad 20 --n_vis 5
"""

import os
import glob
import argparse
import numpy as np
import open3d as o3d
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tqdm import tqdm

PROJECT_DIR = os.path.expanduser(
    os.environ.get("HUAWEI_PROJECT_DIR", "~/Huawei")
)
BASE_DIR = os.path.join(PROJECT_DIR, "Data")
MESH_DIR = os.path.join(BASE_DIR, "mesh")
LM_DIR   = os.path.join(BASE_DIR, "landmarks")
VIS_DIR  = os.path.join(BASE_DIR, "visualisations")

N_LM = 85

CONTOURS = {
    "outer_helix":   ("red",    slice(0,  25)),
    "concha":        ("lime",   slice(25, 55)),
    "inner_helix":   ("cyan",   slice(55, 75)),
    "sup_antihelix": ("yellow", slice(75, 85)),
}


def load_landmarks(path):
    rows = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if "[" in line:
                start = line.index("[")
                end   = line.index("]")
                vals  = [float(v) for v in line[start+1:end].split()]
            else:
                parts = [p.strip() for p in line.split(",") if p.strip()]
                try:
                    vals = [float(p) for p in parts]
                    if len(vals) == 4:
                        vals = vals[1:]
                except ValueError:
                    continue
            if len(vals) == 3:
                rows.append(vals)
    arr = np.array(rows, dtype=np.float32)
    assert arr.shape == (N_LM, 3), f"Expected (85,3), got {arr.shape} in {path}"
    return arr


def compute_bounds(pad):
    all_pts = []
    for path in sorted(glob.glob(os.path.join(LM_DIR, "P*_*_ear_landmarks.csv"))):
        if "Zone" in path:
            continue
        lm = load_landmarks(path)
        if "_right_" in path:
            lm[:, 1] *= -1
        all_pts.append(lm)

    all_pts = np.concatenate(all_pts, axis=0)
    x, y, z = all_pts[:, 0], all_pts[:, 1], all_pts[:, 2]

    return {
        "x_min": float(x.min()) - pad,
        "x_max": float(x.max()) + pad,
        "y_min": float(y.min()) - pad,
        "y_max": float(y.max()) + pad,
        "z_min": float(z.min()) - pad,
        "z_max": float(z.max()) + pad,
        "pad":   pad,
    }


def visualise(sid, side, verts, landmarks, bounds, out_path):
    n_vis = min(len(verts), 20000)
    idx   = np.random.choice(len(verts), n_vis, replace=False)
    v     = verts[idx]

    fig = plt.figure(figsize=(15, 5))
    fig.patch.set_facecolor("#1a1a1a")

    views = [
        ("Top-down  (XY)", 0, 1, "X (mm)", "Y (mm)"),
        ("Front     (XZ)", 0, 2, "X (mm)", "Z (mm)"),
        ("Side      (YZ)", 1, 2, "Y (mm)", "Z (mm)"),
    ]

    box = [
        (bounds["x_min"], bounds["x_max"]),
        (bounds["y_min"], bounds["y_max"]),
        (bounds["z_min"], bounds["z_max"]),
    ]

    for col, (title, ai, aj, xlabel, ylabel) in enumerate(views):
        ax = fig.add_subplot(1, 3, col + 1)
        ax.set_facecolor("#1a1a1a")
        ax.scatter(v[:, ai], v[:, aj], s=0.3, c="#888888", alpha=0.3, rasterized=True)

        xi0, xi1 = box[ai]
        xj0, xj1 = box[aj]
        rect = plt.Rectangle((xi0, xj0), xi1-xi0, xj1-xj0,
                              lw=1.5, edgecolor="orange",
                              facecolor="none", linestyle="--")
        ax.add_patch(rect)

        for cname, (colour, sl) in CONTOURS.items():
            lm = landmarks[sl]
            ax.scatter(lm[:, ai], lm[:, aj], s=12, c=colour,
                       label=cname, zorder=5)

        ax.set_title(title, color="white", fontsize=9)
        ax.set_xlabel(xlabel, color="#aaaaaa", fontsize=8)
        ax.set_ylabel(ylabel, color="#aaaaaa", fontsize=8)
        ax.tick_params(colors="#aaaaaa", labelsize=7)
        for spine in ax.spines.values():
            spine.set_edgecolor("#444444")
        if col == 0:
            ax.legend(fontsize=6, loc="upper left",
                      facecolor="#333333", labelcolor="white", markerscale=2)

    fig.suptitle(f"{sid} {side} ear  |  pad={bounds['pad']}mm",
                 color="white", fontsize=9)
    plt.tight_layout()
    plt.savefig(out_path, dpi=120, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"  Saved: {out_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pad",   type=float, default=15.0,
                        help="Fixed mm padding around landmark min/max per axis")
    parser.add_argument("--n_vis", type=int,   default=5,
                        help="Number of subjects to visualise")
    args = parser.parse_args()

    mesh_paths = sorted(glob.glob(os.path.join(MESH_DIR, "P*.ply")))
    lm_left    = [p for p in sorted(glob.glob(
                    os.path.join(LM_DIR, "P*_left_ear_landmarks.csv")))
                  if "Zone" not in p]
    lm_right   = [p for p in sorted(glob.glob(
                    os.path.join(LM_DIR, "P*_right_ear_landmarks.csv")))
                  if "Zone" not in p]

    print("\n=== File counts ===")
    print(f"  Meshes:          {len(mesh_paths)}")
    print(f"  Left landmarks:  {len(lm_left)}")
    print(f"  Right landmarks: {len(lm_right)}")

    print("\n=== Vertex counts (first 10 meshes) ===")
    vcounts = []
    for p in tqdm(mesh_paths[:10], desc="  loading"):
        m = o3d.io.read_triangle_mesh(p)
        vcounts.append(len(m.vertices))
    vcounts = np.array(vcounts)
    print(f"  min={vcounts.min()}  max={vcounts.max()}  mean={vcounts.mean():.0f}")

    print("\n=== Landmark statistics (left ear) ===")
    all_lm = np.stack([load_landmarks(p) for p in
                       tqdm(lm_left, desc="  loading")], axis=0)

    for ax, name in enumerate(["X", "Y", "Z"]):
        v = all_lm[:, :, ax].ravel()
        print(f"  {name}: [{v.min():.2f}, {v.max():.2f}]  "
              f"mean={v.mean():.2f}  std={v.std():.2f}")

    lm_std = all_lm.std(axis=0)
    print(f"\n  Mean per-landmark std: {lm_std.mean():.2f} mm  (beat this with your model)")
    print(f"  Max per-landmark std:  {lm_std.max():.2f} mm")

    print(f"\n  Per-contour breakdown:")
    for cname, (colour, sl) in CONTOURS.items():
        sub  = all_lm[:, sl, :]
        diffs = np.diff(sub, axis=1)
        spacing = np.linalg.norm(diffs, axis=2).mean()
        print(f"    {cname:20s}  std={sub.std():.2f}mm  "
              f"spacing={spacing:.2f}mm")

    bounds = compute_bounds(args.pad)
    print(f"\n=== Crop bounds (pad={args.pad}mm fixed) ===")
    for ax in ["x", "y", "z"]:
        lo, hi = bounds[f"{ax}_min"], bounds[f"{ax}_max"]
        print(f"  {ax.upper()}: [{lo:.1f}, {hi:.1f}]  width={hi-lo:.1f}mm")
    print(f"\n  Box: "
          f"{bounds['x_max']-bounds['x_min']:.0f} x "
          f"{bounds['y_max']-bounds['y_min']:.0f} x "
          f"{bounds['z_max']-bounds['z_min']:.0f} mm")

    print(f"\n=== Visualising first {args.n_vis} subjects ===")
    os.makedirs(VIS_DIR, exist_ok=True)

    for p in tqdm(mesh_paths[:args.n_vis], desc="  rendering"):
        sid  = os.path.basename(p).replace(".ply", "")
        mesh = o3d.io.read_triangle_mesh(p)
        if not mesh.has_vertex_normals():
            mesh.compute_vertex_normals()
        verts = np.asarray(mesh.vertices, dtype=np.float32)

        for side in ["left", "right"]:
            lm_path = os.path.join(LM_DIR, f"{sid}_{side}_ear_landmarks.csv")
            if not os.path.exists(lm_path):
                continue
            landmarks = load_landmarks(lm_path)
            v  = verts.copy()
            lm = landmarks.copy()
            if side == "right":
                v[:, 1]  *= -1
                lm[:, 1] *= -1
            visualise(sid, side, v, lm, bounds,
                      os.path.join(VIS_DIR, f"{sid}_{side}_pad{args.pad:.0f}.png"))

    print(f"\nDone. Visualisations in: {VIS_DIR}")
    print(f"If box still too large, try: python3 stats.py --pad 10")
    print(f"If box clips the ear, try:   python3 stats.py --pad 20")


if __name__ == "__main__":
    main()
