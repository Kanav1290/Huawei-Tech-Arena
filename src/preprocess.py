import os
import glob
import argparse
import numpy as np
from config import DATA_DIR, PROCESSED_DIR, VIS_DIR as CONFIG_VIS_DIR

BASE_DIR = DATA_DIR
MESH_DIR = os.path.join(BASE_DIR, "mesh")
LM_DIR   = os.path.join(BASE_DIR, "landmarks")
OUT_DIR  = PROCESSED_DIR
VIS_DIR  = CONFIG_VIS_DIR

N_LM = 85

# Neighbourhood radius for the curvature feature, and how much extra margin to
# keep around the crop while computing it (must exceed the radius, so that
# cropped-region curvature equals whole-head curvature for every kept point).
CURVATURE_RADIUS = 2.0
CURVATURE_MARGIN = 5.0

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

def compute_curvature(verts, radius=2.0):
    """Surface variation: smallest eigenvalue of the local covariance over
    their sum, for neighbours within `radius`.

    Uses scipy rather than open3d's estimate_covariances, which segfaults with
    no traceback on some platforms (seen on macOS/arm64 + open3d 0.18) and
    would take the submission down with it. The ratio is invariant to how the
    covariance is normalised, so this matches the previous values exactly.
    """
    from scipy.spatial import cKDTree

    verts = np.ascontiguousarray(verts, dtype=np.float64)
    n = len(verts)
    tree = cKDTree(verts)

    neighbours = tree.query_ball_point(verts, r=radius, workers=-1)
    counts = np.fromiter((len(nb) for nb in neighbours), dtype=np.int64, count=n)
    flat = np.fromiter((j for nb in neighbours for j in nb),
                       dtype=np.int64, count=int(counts.sum()))
    owner = np.repeat(np.arange(n, dtype=np.int64), counts)

    safe_counts = np.maximum(counts, 1).astype(np.float64)
    nb_pts = verts[flat]

    # per-point mean and second moment of its neighbourhood
    mean = np.empty((n, 3))
    for a in range(3):
        mean[:, a] = np.bincount(owner, weights=nb_pts[:, a], minlength=n)
    mean /= safe_counts[:, None]

    cov = np.empty((n, 3, 3))
    for a in range(3):
        for b in range(a, 3):
            s = np.bincount(owner, weights=nb_pts[:, a] * nb_pts[:, b], minlength=n)
            c = s / safe_counts - mean[:, a] * mean[:, b]
            cov[:, a, b] = c
            cov[:, b, a] = c

    # rounding can push the smallest eigenvalue of a near-planar neighbourhood
    # a hair below zero; the quantity is a non-negative ratio by definition
    w = np.clip(np.linalg.eigvalsh(cov), 0.0, None)   # ascending, symmetric
    sum_w = w.sum(axis=1)
    sum_w[sum_w <= 0] = 1e-6
    curvature = w[:, 0] / sum_w
    # points with a degenerate neighbourhood have no meaningful variation
    curvature[counts < 3] = 0.0
    return curvature.astype(np.float32)

def load_mesh(path):
    # open3d is only needed to read .ply files off disk during preprocessing.
    # estimator.py is handed an in-memory mesh instead, so keeping this import
    # local means the submission never loads open3d at all.
    import open3d as o3d

    mesh = o3d.io.read_triangle_mesh(path)
    if not mesh.has_vertex_normals():
        mesh.compute_vertex_normals()
    verts   = np.asarray(mesh.vertices, dtype=np.float32)
    normals = np.asarray(mesh.vertex_normals, dtype=np.float32)
    return verts, normals


def bounds_mask(verts, bounds, margin=0.0):
    x, y, z = verts[:, 0], verts[:, 1], verts[:, 2]
    return (
        (x >= bounds["x_min"] - margin) & (x <= bounds["x_max"] + margin) &
        (y >= bounds["y_min"] - margin) & (y <= bounds["y_max"] + margin) &
        (z >= bounds["z_min"] - margin) & (z <= bounds["z_max"] + margin)
    )


def crop_with_curvature(verts, normals, bounds):
    """Crop to the ear box and attach per-point curvature, returning (M, 7).

    Curvature is computed on a region CURVATURE_MARGIN larger than the final
    crop. Because the neighbourhood radius is smaller than that margin, every
    kept point still sees its complete neighbourhood, so the values are
    identical to computing curvature on the whole head -- at a fraction of the
    cost, since only the ear survives the crop anyway.
    """
    wide = bounds_mask(verts, bounds, margin=CURVATURE_MARGIN)
    if wide.sum() < 3:
        return np.zeros((0, 7), dtype=np.float32)

    v_wide, n_wide = verts[wide], normals[wide]
    curv = compute_curvature(v_wide, radius=CURVATURE_RADIUS)

    keep = bounds_mask(v_wide, bounds, margin=0.0)
    return np.concatenate(
        [v_wide[keep], n_wide[keep], curv[keep].reshape(-1, 1)], axis=1
    ).astype(np.float32)

def compute_bounds(pad):
    return {
        "x_min": -45.4 - pad, "x_max": 19.3 + pad,
        "y_min":  47.1 - pad, "y_max": 112.8 + pad,
        "z_min": -43.0 - pad, "z_max": 49.7 + pad,
        "pad":   pad,
    }

def random_sample(points, n):
    N = len(points)
    if N <= n:
        idx = np.concatenate([np.arange(N),
                              np.random.choice(N, n - N, replace=True)])
    else:
        idx = np.random.choice(N, n, replace=False)
    return points[idx]

def normalise(points, landmarks):
    centroid    = points[:, :3].mean(axis=0)
    pts         = points.copy()
    pts[:, :3] -= centroid
    scale       = float(np.max(np.linalg.norm(pts[:, :3], axis=1)))
    pts[:, :3] /= scale
    lm          = (landmarks - centroid) / scale
    return pts, lm, centroid, scale

def visualise(sid, side, verts, landmarks, bounds, out_path):
    # imported lazily so estimator.py can reuse the preprocessing helpers
    # without pulling matplotlib onto the submission server's inference path
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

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
    box = [(bounds["x_min"], bounds["x_max"]),
           (bounds["y_min"], bounds["y_max"]),
           (bounds["z_min"], bounds["z_max"])]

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
            ax.scatter(lm[:, ai], lm[:, aj], s=12, c=colour, label=cname, zorder=5)
        ax.set_title(title, color="white", fontsize=9)
        ax.set_xlabel(xlabel, color="#aaaaaa", fontsize=8)
        ax.set_ylabel(ylabel, color="#aaaaaa", fontsize=8)
        ax.tick_params(colors="#aaaaaa", labelsize=7)
        for spine in ax.spines.values():
            spine.set_edgecolor("#444444")
        if col == 0:
            ax.legend(fontsize=6, loc="upper left",
                      facecolor="#333333", labelcolor="white", markerscale=2)

    fig.suptitle(f"{sid} {side} ear  |  pad={bounds['pad']}mm", color="white", fontsize=9)
    plt.tight_layout()
    plt.savefig(out_path, dpi=120, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)

def process_one(sid, side, mesh_path, lm_path, bounds, n_sample, do_vis=True):
    verts, normals = load_mesh(mesh_path)
    landmarks = load_landmarks(lm_path)

    if side == "right":
        verts[:, 1]     *= -1
        normals[:, 1]   *= -1
        landmarks[:, 1] *= -1

    if do_vis:
        visualise(sid, side, verts, landmarks, bounds,
                  os.path.join(VIS_DIR, f"{sid}_{side}.png"))

    cropped = crop_with_curvature(verts, normals, bounds)
    if len(cropped) < 256:
        print(f"  [WARN] {sid} {side}: {len(cropped)} pts after crop, using Y>=0 fallback")
        half = verts[:, 1] >= 0
        curv = compute_curvature(verts[half], radius=CURVATURE_RADIUS)
        cropped = np.concatenate(
            [verts[half], normals[half], curv.reshape(-1, 1)], axis=1
        ).astype(np.float32)

    sampled = random_sample(cropped, n_sample)

    sampled, lm_norm, centroid, scale = normalise(sampled, landmarks)

    np.savez_compressed(
        os.path.join(OUT_DIR, f"{sid}_{side}.npz"),
        points    = sampled.astype(np.float32),
        landmarks = lm_norm.astype(np.float32),
        centroid  = centroid.astype(np.float32),
        scale     = np.array([scale], dtype=np.float32),
    )

def main():
    from tqdm import tqdm

    parser = argparse.ArgumentParser()
    parser.add_argument("--n_sample", type=int,   default=32768)
    parser.add_argument("--pad",      type=float, default=5.0)
    parser.add_argument("--no_vis",   action="store_true",
                        help="Skip the per-ear PNG overlays (much faster).")
    args = parser.parse_args()

    bounds = compute_bounds(args.pad)
    print(f"\n=== Crop bounds (pad={args.pad}mm) ===")
    for ax in ["x", "y", "z"]:
        lo, hi = bounds[f"{ax}_min"], bounds[f"{ax}_max"]
        print(f"  {ax.upper()}: [{lo:.1f}, {hi:.1f}]  width={hi-lo:.1f}mm")

    os.makedirs(OUT_DIR, exist_ok=True)
    os.makedirs(VIS_DIR, exist_ok=True)

    items = []
    for lm_path in sorted(glob.glob(os.path.join(LM_DIR, "P*_*_ear_landmarks.csv"))):
        if "Zone" in lm_path:
            continue
        fname     = os.path.basename(lm_path)
        sid       = fname.split("_")[0]
        side      = "left" if "_left_" in fname else "right"
        mesh_path = os.path.join(MESH_DIR, f"{sid}.ply")
        if not os.path.exists(mesh_path):
            print(f"[WARN] no mesh for {sid}")
            continue
        items.append((sid, side, mesh_path, lm_path))

    print(f"\n=== Processing {len(items)} items (n_sample={args.n_sample}, random sampling) ===\n")

    failed = []
    for sid, side, mesh_path, lm_path in tqdm(items):
        try:
            process_one(sid, side, mesh_path, lm_path, bounds, args.n_sample,
                        do_vis=not args.no_vis)
        except Exception as e:
            print(f"\n[ERROR] {sid} {side}: {e}")
            failed.append((sid, side))

    print(f"\nDone. {len(items)-len(failed)}/{len(items)} succeeded.")
    if failed:
        for f in failed:
            print(f"  FAILED: {f}")

    sid0, side0 = items[0][0], items[0][1]
    npz = os.path.join(OUT_DIR, f"{sid0}_{side0}.npz")
    if os.path.exists(npz):
        d = np.load(npz)
        print(f"\nSanity check -- {os.path.basename(npz)}:")
        print(f"  points:    {d['points'].shape}")
        print(f"  landmarks: {d['landmarks'].shape}")
        print(f"  centroid:  {d['centroid']}")
        print(f"  scale:     {d['scale'][0]:.4f}")
        print(f"  xyz range: [{d['points'][:,:3].min():.3f}, {d['points'][:,:3].max():.3f}]")
        print(f"  lm range:  [{d['landmarks'].min():.3f}, {d['landmarks'].max():.3f}]")

if __name__ == "__main__":
    main()


