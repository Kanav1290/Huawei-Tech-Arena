"""
common.py

Shared paths, constants, mesh / landmark loading, splits and metrics for the
cascade pipeline. Everything in this directory is self-contained: it only
needs the conda env (torch, open3d, scipy, pointnet2_ops) and, for the PTv3
backbone, the Pointcept checkout in ~/Huawei/Pointcept.

Directory layout assumed (override with the HUAWEI_DIR env var):

    ~/Huawei/Data/mesh/P0001.ply
    ~/Huawei/Data/landmarks/P0001_left_ear_landmarks.csv
    ~/Huawei/Data/processed/P0001_left.npz          stage-1 inputs (existing)
    ~/Huawei/Data/processed_refine/P0001_left.npz   stage-2 inputs (new)
    ~/Huawei/runs/<stage1 run>/best_model.pt        existing PointNet++ run
    ~/Huawei/runs_cascade/<run>/                    new runs
    ~/Huawei/Pointcept                              only for --backbone ptv3
"""

import os
import glob
import json
import numpy as np

HUAWEI_DIR = os.path.expanduser(os.environ.get("HUAWEI_DIR", "~/Huawei"))
DATA_DIR = os.path.join(HUAWEI_DIR, "Data")
MESH_DIR = os.path.join(DATA_DIR, "mesh")
LM_DIR = os.path.join(DATA_DIR, "landmarks")
PROCESSED_DIR = os.path.join(DATA_DIR, "processed")
REFINE_DIR = os.path.join(DATA_DIR, "processed_refine")
RUNS_DIR = os.path.join(HUAWEI_DIR, "runs_cascade")
POINTCEPT_DIR = os.path.join(HUAWEI_DIR, "Pointcept")

N_LM = 85
CONTOUR_SIZES = {
    "outer_helix": 25,
    "concha": 30,
    "inner_helix": 20,
    "sup_antihelix": 10,
}
CONTOUR_SLICES = {
    "outer_helix": slice(0, 25),
    "concha": slice(25, 55),
    "inner_helix": slice(55, 75),
    "sup_antihelix": slice(75, 85),
}
THRESHOLDS_MM = (1.0, 2.0, 3.0, 5.0)

# stage-1 fixed crop (preprocess.py, pad = 5 mm), canonical left-ear frame
STAGE1_PAD = 5.0
STAGE1_BOX_MIN = np.array([-45.4 - STAGE1_PAD, 47.1 - STAGE1_PAD, -43.0 - STAGE1_PAD], dtype=np.float32)
STAGE1_BOX_MAX = np.array([19.3 + STAGE1_PAD, 112.8 + STAGE1_PAD, 49.7 + STAGE1_PAD], dtype=np.float32)


def contour_for_index(i):
    for name, sl in CONTOUR_SLICES.items():
        if sl.start <= i < sl.stop:
            return name
    raise ValueError(i)


# ------------------------------------------------------------------ #
# files                                                                #
# ------------------------------------------------------------------ #
def mesh_path(sid):
    return os.path.join(MESH_DIR, f"{sid}.ply")


def landmark_path(sid, side):
    return os.path.join(LM_DIR, f"{sid}_{side}_ear_landmarks.csv")


def load_landmarks(path):
    """Challenge CSV: `index, [x y z]` -> (85, 3) float32 in mm, original frame."""
    rows = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if "[" in line:
                s, e = line.index("["), line.index("]")
                vals = [float(v) for v in line[s + 1:e].split()]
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
    if arr.shape != (N_LM, 3):
        raise ValueError(f"expected (85,3), got {arr.shape} in {path}")
    return arr


def list_subjects_with_landmarks():
    sids = set()
    for p in glob.glob(os.path.join(LM_DIR, "P*_left_ear_landmarks.csv")):
        if "Zone" not in p:
            sids.add(os.path.basename(p).split("_")[0])
    return sorted(sids)


# ------------------------------------------------------------------ #
# mesh features (identical definition to the stage-1 preprocess.py)    #
# ------------------------------------------------------------------ #
def compute_curvature(verts, radius=2.0):
    """Per-vertex curvature proxy: smallest eigenvalue fraction of the 2 mm neighbourhood covariance."""
    import open3d as o3d
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(np.asarray(verts, dtype=np.float64))
    pcd.estimate_covariances(search_param=o3d.geometry.KDTreeSearchParamRadius(radius=radius))
    cov = np.asarray(pcd.covariances)
    w = np.linalg.eigvalsh(cov)
    s = w.sum(axis=1)
    s[s == 0] = 1e-6
    return (w[:, 0] / s).astype(np.float32)


def load_mesh_features(path, curvature_radius=2.0):
    """
    Returns verts (N,3), normals (N,3), curvature (N,) in mm, original frame.
    Curvature is computed on the full mesh exactly as stage-1 preprocessing
    did, so both stages see the same per-vertex features.
    """
    import open3d as o3d
    mesh = o3d.io.read_triangle_mesh(path)
    if len(mesh.vertices) == 0:
        raise ValueError(f"empty mesh {path}")
    if not mesh.has_vertex_normals():
        mesh.compute_vertex_normals()
    verts = np.asarray(mesh.vertices, dtype=np.float32)
    normals = np.asarray(mesh.vertex_normals, dtype=np.float32)
    curv = compute_curvature(verts, curvature_radius)
    return verts, normals, curv


def mesh_features_from_arrays(vertices, faces=None, vertex_normals=None, curvature_radius=2.0):
    """
    Same features as load_mesh_features, from arrays (e.g. a trimesh object):
    vertex normals from the faces when not supplied, 2 mm covariance curvature.
    """
    import open3d as o3d
    verts = np.asarray(vertices, dtype=np.float32)
    if vertex_normals is not None:
        normals = np.asarray(vertex_normals, dtype=np.float32)
    else:
        mesh = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(verts.astype(np.float64)),
                                         o3d.utility.Vector3iVector(np.asarray(faces, dtype=np.int32)))
        mesh.compute_vertex_normals()
        normals = np.asarray(mesh.vertex_normals, dtype=np.float32)
    return verts, normals, compute_curvature(verts, curvature_radius)


def canonical_points(verts, normals, curv, side):
    """(N, 7) = xyz + normal + curvature, right ears reflected to +Y."""
    v = verts.copy()
    n = normals.copy()
    if side == "right":
        v[:, 1] *= -1.0
        n[:, 1] *= -1.0
    return np.concatenate([v, n, curv[:, None]], axis=1).astype(np.float32)


def to_canonical(xyz, side):
    """Mirror right-ear coordinates (Y -> -Y) so both ears look like a left ear to the networks."""
    xyz = np.array(xyz, dtype=np.float32, copy=True)
    if side == "right":
        xyz[:, 1] *= -1.0
    return xyz


def from_canonical(xyz, side):
    """Undo to_canonical: map predictions back to the original mesh frame."""
    return to_canonical(xyz, side)   # reflection is its own inverse


# ------------------------------------------------------------------ #
# splits                                                               #
# ------------------------------------------------------------------ #
def make_split(processed_dir=PROCESSED_DIR, n_val=15, n_test=15, seed=42):
    """
    Replicates dataset.get_splits() from the stage-1 code exactly, so the
    15 test subjects are the same ones every previous run was scored on.
    """
    paths = sorted(glob.glob(os.path.join(processed_dir, "P*_left.npz")))
    sids = [os.path.basename(p).replace("_left.npz", "") for p in paths]
    if not sids:
        raise FileNotFoundError(f"no P*_left.npz in {processed_dir}")
    rng = np.random.default_rng(seed)
    shuffled = rng.permutation(sids).tolist()
    return {
        "test": shuffled[:n_test],
        "val": shuffled[n_test:n_test + n_val],
        "train": shuffled[n_test + n_val:],
        "seed": seed,
    }


def load_split(split_file=None):
    if split_file and os.path.isfile(split_file):
        with open(split_file) as f:
            return json.load(f)
    return make_split()


def cv_folds(split, n_folds=5, seed=42):
    """Folds over train+val subjects; test subjects are never touched."""
    pool = sorted(split["train"] + split["val"])
    rng = np.random.default_rng(seed)
    pool = rng.permutation(pool).tolist()
    chunks = [pool[i::n_folds] for i in range(n_folds)]
    folds = []
    for k in range(n_folds):
        val = chunks[k]
        train = [s for j, c in enumerate(chunks) if j != k for s in c]
        folds.append({"train": train, "val": val})
    return folds


# ------------------------------------------------------------------ #
# metrics                                                              #
# ------------------------------------------------------------------ #
def med_metrics(pred, gt):
    """
    pred, gt: (M, 85, 3) mm. Returns the competition metric (mean over
    ears of the mean landmark distance) plus per-contour / threshold stats.
    """
    pred = np.asarray(pred, dtype=np.float64)
    gt = np.asarray(gt, dtype=np.float64)
    d = np.linalg.norm(pred - gt, axis=-1)                    # (M, 85)
    out = {
        "med_mm": float(d.mean()),
        "std_mm": float(d.std()),
        "median_mm": float(np.median(d)),
        "max_mm": float(d.max()),
        "per_ear_mm": d.mean(axis=1).tolist(),
        "per_contour_mm": {n: float(d[:, sl].mean()) for n, sl in CONTOUR_SLICES.items()},
        "within_pct": {str(t): float((d <= t).mean() * 100) for t in THRESHOLDS_MM},
    }
    return out


def format_metrics(name, m):
    lines = [f"{name:32s} MED={m['med_mm']:.3f}mm  std={m['std_mm']:.3f}  "
             f"median={m['median_mm']:.3f}  max={m['max_mm']:.2f}"]
    pc = m["per_contour_mm"]
    lines.append("    " + "  ".join(f"{n}={pc[n]:.3f}" for n in CONTOUR_SIZES))
    w = m["within_pct"]
    lines.append("    " + "  ".join(f"<{t}mm:{w[str(t)]:.1f}%" for t in THRESHOLDS_MM))
    return "\n".join(lines)


# ------------------------------------------------------------------ #
# surface snapping                                                     #
# ------------------------------------------------------------------ #
class SurfaceSnapper:
    """
    Projects points onto the nearest point of the mesh surface (original
    frame). Uses open3d's raycasting scene when available, otherwise the
    nearest vertex.
    """

    def __init__(self, mesh_file):
        import open3d as o3d
        self.mode = "vertex"
        mesh = o3d.io.read_triangle_mesh(mesh_file)
        self.verts = np.asarray(mesh.vertices, dtype=np.float32)
        try:
            tmesh = o3d.t.geometry.TriangleMesh.from_legacy(mesh)
            self.scene = o3d.t.geometry.RaycastingScene()
            self.scene.add_triangles(tmesh)
            self.mode = "surface"
        except Exception:
            from scipy.spatial import cKDTree
            self.tree = cKDTree(self.verts)

    def __call__(self, xyz):
        xyz = np.asarray(xyz, dtype=np.float32)
        if self.mode == "surface":
            import open3d as o3d
            q = o3d.core.Tensor(xyz, dtype=o3d.core.Dtype.Float32)
            return self.scene.compute_closest_points(q)["points"].numpy().astype(np.float32)
        _, idx = self.tree.query(xyz)
        return self.verts[idx]
