"""
estimator.py  --  challenge submission interface.

    from src.estimator import LandmarkExtractor
    ext = LandmarkExtractor()                      # defaults must work
    left, right = ext.extract(trimesh_mesh)        # each (85, 3), original mesh frame

Pipeline (see README): stage-1 PointNet++ locates the ear on a fixed crop,
a tight box is drawn around its landmarks, and an ensemble of PTv3
refiners predicts the 85 landmarks from every vertex inside the box, with
test-time augmentation. Right ears are mirrored into the left-ear frame and
mirrored back.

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


class LandmarkExtractor:
    """Pinna landmark extractor: PointNet++ localiser + PTv3 refiner ensemble."""

    def __init__(self, weights_dir=None, device=None, stage1_tta=4, tta=8, tta_rot_deg=5.0, seed=0,
                 anchor_resample=True, margin_mm=10.0, tail_rule=True):
        # anchor_resample: after the network, re-space the landmarks between each
        # contour's anchor points at equal arc-length distances, as in the
        # landmark definition (see anchor_resample.py; -0.028 mm on our test split).
        # margin_mm: how far the stage-2 crop box extends beyond the stage-1
        # landmarks. Training used 6 mm (+-jitter); 10 mm at inference measured
        # best on both the test split and the 5-fold CV (the inner-helix tail
        # sits near the box edge).
        # tail_rule: also re-space inner-helix landmarks 65-74 at the 55-64 step
        # along the predicted tail, as the landmark definition says. On the
        # 185-subject cross-validation this helps (1.119 -> 1.116 mm); on our
        # 15-subject test split it did not, so it is a parameter.
        import torch
        from stage1 import load_stage1
        from evaluate_cascade import load_refiner

        self.weights = Path(weights_dir) if weights_dir else _ROOT / "weights"
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.stage1_tta, self.tta, self.rot_deg, self.seed = stage1_tta, tta, tta_rot_deg, seed
        self.anchor_resample = anchor_resample
        self.tail_rule = tail_rule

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
        refiner ensemble with TTA -> anchor re-spacing -> mirror back.
        """
        from common import mesh_features_from_arrays, canonical_points, from_canonical
        from stage1 import stage1_input, predict_stage1
        from evaluate_cascade import run_refiners
        from anchor_resample import apply as anchor_apply

        verts = np.asarray(mesh.vertices, dtype=np.float32)
        faces = np.asarray(mesh.faces) if hasattr(mesh, "faces") else None
        vn = np.asarray(mesh.vertex_normals, dtype=np.float32) if hasattr(mesh, "vertex_normals") else None
        verts, normals, curv = mesh_features_from_arrays(verts, faces, vertex_normals=vn)

        rng = np.random.default_rng(self.seed)
        out = {}
        for side in ("left", "right"):
            pts7 = canonical_points(verts, normals, curv, side)
            p, c, s = stage1_input(pts7, rng)
            coarse = predict_stage1(self.s1_model, p, c, s, self.n_sample, self.device, self.stage1_tta, seed=self.seed)
            fine, _ = run_refiners(self.refiners, pts7, coarse, self.margin, self.tta, self.device, rng, rot_deg=self.rot_deg)
            if self.anchor_resample:
                fine = anchor_apply(np.asarray(fine, dtype=np.float64), tail=self.tail_rule).astype(np.float32)
            out[side] = from_canonical(fine, side).astype(np.float64)
        return out["left"], out["right"]


if __name__ == "__main__":
    import argparse, trimesh
    ap = argparse.ArgumentParser(description="Run the extractor on one PLY and print the landmarks.")
    ap.add_argument("mesh")
    args = ap.parse_args()
    ext = LandmarkExtractor()
    left, right = ext.extract(trimesh.load(args.mesh))
    np.set_printoptions(precision=2, suppress=True)
    print("left", left.shape, "\n", left[:3], "...\nright", right.shape, "\n", right[:3], "...")
