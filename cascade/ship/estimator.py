"""
estimator.py  --  challenge submission interface.

    from src.estimator import LandmarkExtractor
    ext = LandmarkExtractor()                      # defaults must work
    left, right = ext.extract(trimesh_mesh)        # each (85, 3), original mesh frame

Pipeline (see README): stage-1 PointNet++ locates the ear on a fixed crop,
a tight box is drawn around its landmarks, and an ensemble of PTv3
refiners predicts the 85 landmarks from every vertex inside the box, with
test-time augmentation. Right ears are mirrored into the left-ear frame and
mirrored back. Both ears are then post-processed together (postprocess.py).

Layout expected next to this file (built by package_submission.py):
    weights/stage1/{best_model.pt, config.json}
    weights/refiner_00/{best_model.pt, config.json}, refiner_01/, ...
    Pointcept/            (PTv3 source; or have `pointcept` importable)
"""

import os
import sys
from pathlib import Path
from typing import Tuple

import numpy as np

_ROOT = Path(__file__).resolve().parent
os.environ.setdefault("HUAWEI_DIR", str(_ROOT))     # common.POINTCEPT_DIR -> <root>/Pointcept
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

# torch_scatter has no universal wheel and fails to load when built for another
# PyTorch version. Use it when it works, otherwise a pure-PyTorch replacement.
try:
    import torch_scatter  # noqa: F401
except Exception:                                    # ImportError or OSError (undefined symbol)
    import torch_scatter_fallback as _torch_scatter_fallback
    sys.modules["torch_scatter"] = _torch_scatter_fallback


class _TrimeshSnapper:
    """Nearest surface point on the input mesh (original frame), via open3d's
    raycasting scene; falls back to nearest vertex. Never raises: returns None
    when neither backend is available so post-processing can skip snapping."""

    def __init__(self, verts, faces):
        self.mode = None
        self.verts = np.asarray(verts, dtype=np.float32)
        try:
            import open3d as o3d
            if faces is not None and len(faces):
                tm = o3d.t.geometry.TriangleMesh(
                    o3d.core.Tensor(self.verts, dtype=o3d.core.Dtype.Float32),
                    o3d.core.Tensor(np.asarray(faces, dtype=np.int32), dtype=o3d.core.Dtype.Int32))
                self.scene = o3d.t.geometry.RaycastingScene()
                self.scene.add_triangles(tm)
                self.mode = "surface"
        except Exception:
            self.mode = None
        if self.mode is None:
            try:
                from scipy.spatial import cKDTree
                self.tree = cKDTree(self.verts)
                self.mode = "vertex"
            except Exception:
                self.mode = None

    def __call__(self, xyz):
        xyz = np.asarray(xyz, dtype=np.float32)
        if self.mode == "surface":
            import open3d as o3d
            q = o3d.core.Tensor(xyz, dtype=o3d.core.Dtype.Float32)
            return self.scene.compute_closest_points(q)["points"].numpy().astype(np.float32)
        if self.mode == "vertex":
            _, idx = self.tree.query(xyz)
            return self.verts[idx]
        return None


class LandmarkExtractor:
    """Pinna landmark extractor: PointNet++ localiser + PTv3 refiner ensemble."""

    def __init__(self, weights_dir=None, device=None, stage1_tta=4, tta=8, tta_rot_deg=5.0, seed=0,
                 anchor_resample=True, margin_mm=10.0):
        # anchor_resample: after the network, re-space the landmarks between each
        # contour's anchor points at equal arc-length distances, as in the
        # landmark definition (see anchor_resample.py / postprocess.py).
        # margin_mm: how far the stage-2 crop box extends beyond the stage-1
        # landmarks. Training used 6 mm (+-jitter); 10 mm at inference measured
        # best on both the test split and the 5-fold CV.
        import torch
        from stage1 import load_stage1
        from evaluate_cascade import load_refiner

        self.weights = Path(weights_dir) if weights_dir else _ROOT / "weights"
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.stage1_tta, self.tta, self.rot_deg, self.seed = stage1_tta, tta, tta_rot_deg, seed
        self.anchor_resample = anchor_resample

        self.s1_model, self.n_sample = load_stage1(str(self.weights / "stage1"), self.device)
        runs = sorted(p for p in self.weights.glob("refiner_*") if (p / "best_model.pt").exists())
        if not runs:
            raise FileNotFoundError(f"no refiner_* directories under {self.weights}")
        self.refiners = [load_refiner(str(r), "best", self.device) for r in runs]
        self.margin = float(margin_mm) if margin_mm is not None else self.refiners[0][1]["margin_mm"]

    def extract(self, mesh) -> Tuple[np.ndarray, np.ndarray]:
        """
        mesh: trimesh.Trimesh of the full head. Returns (left, right), each an
        (85, 3) float64 array in the mesh's own coordinate frame and units (mm).
        Steps per ear: features -> mirror right ear -> stage-1 box ->
        refiner ensemble with TTA; then both ears -> post-processing -> mirror back.
        """
        from common import mesh_features_from_arrays, canonical_points, from_canonical, to_canonical
        from stage1 import stage1_input, predict_stage1
        from evaluate_cascade import run_refiners
        import postprocess

        verts = np.asarray(mesh.vertices, dtype=np.float32)
        faces = np.asarray(mesh.faces) if hasattr(mesh, "faces") else None
        vn = np.asarray(mesh.vertex_normals, dtype=np.float32) if hasattr(mesh, "vertex_normals") else None
        verts, normals, curv = mesh_features_from_arrays(verts, faces, vertex_normals=vn)

        rng = np.random.default_rng(self.seed)
        raw = {}
        for side in ("left", "right"):
            pts7 = canonical_points(verts, normals, curv, side)
            p, c, s = stage1_input(pts7, rng)
            coarse = predict_stage1(self.s1_model, p, c, s, self.n_sample, self.device, self.stage1_tta, seed=self.seed)
            fine, _ = run_refiners(self.refiners, pts7, coarse, self.margin, self.tta, self.device, rng, rot_deg=self.rot_deg)
            raw[side] = np.asarray(fine, dtype=np.float64)

        if self.anchor_resample:
            snapper = _TrimeshSnapper(verts, faces)

            def snap(xyz_canonical, side):
                if snapper.mode is None:
                    return None
                return to_canonical(snapper(from_canonical(xyz_canonical, side)), side).astype(np.float64)

            left, right = postprocess.apply_pair(raw["left"], raw["right"], snap=snap)
        else:
            left, right = raw["left"], raw["right"]
        return from_canonical(left, "left").astype(np.float64), from_canonical(right, "right").astype(np.float64)


if __name__ == "__main__":
    import argparse, trimesh
    ap = argparse.ArgumentParser(description="Run the extractor on one PLY and print the landmarks.")
    ap.add_argument("mesh")
    args = ap.parse_args()
    ext = LandmarkExtractor()
    left, right = ext.extract(trimesh.load(args.mesh))
    np.set_printoptions(precision=2, suppress=True)
    print("left", left.shape, "\n", left[:3], "...\nright", right.shape, "\n", right[:3], "...")
