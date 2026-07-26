"""
estimator.py

Submission bridge for the Huawei evaluation server. The server instantiates
LandmarkExtractor() with no arguments and calls extract(mesh) with a raw
in-memory head mesh, expecting (left_85x3, right_85x3) in mm.

The preprocessing here must stay in lockstep with preprocess.py + dataset.py,
otherwise inference sees a different distribution than training did:
    full-mesh normals/curvature -> per-side Y-reflection (right only)
    -> fixed-bounds crop -> random 32768 -> FPS to n_sample -> unit-sphere norm
Predictions are then denormalised and the right ear is reflected back.
"""

from typing import Tuple

import os
import warnings

import numpy as np
import torch
from trimesh import Trimesh

from config import CKPT_DIR
from preprocess import (
    CURVATURE_RADIUS,
    compute_bounds,
    compute_curvature,
    crop_with_curvature,
    normalise,
    random_sample,
)

# Landmark index ranges, in the order the challenge expects them stacked.
CONTOUR_SLICES = [
    ("outer_helix",   slice(0,  25)),
    ("concha",        slice(25, 55)),
    ("inner_helix",   slice(55, 75)),
    ("sup_antihelix", slice(75, 85)),
]
N_LM = 85

# preprocess.py samples this many points before the training loop's FPS step.
PRESAMPLE = 32768


class LandmarkExtractor:
    """Predicts 85 pinna landmarks per ear from a raw head mesh."""

    def __init__(self, model_path: str = os.path.join(CKPT_DIR, "best_model.pt"),
                 pad: float = 5.0):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.bounds = compute_bounds(pad)

        ckpt = torch.load(model_path, map_location=self.device, weights_only=False)
        train_args = ckpt.get("args", {})
        self.n_sample = train_args.get("n_sample", 8192)
        backbone = train_args.get("backbone", "pointnet2")

        if backbone == "ptv3":
            from model_ptv3 import PinnaLandmarkNetPTv3
            self.model = PinnaLandmarkNetPTv3(in_channels=4)
        else:
            from model import PinnaLandmarkNet
            self.model = PinnaLandmarkNet(n_sample=self.n_sample)

        self.model.load_state_dict(ckpt["model_state"])
        self.model.to(self.device).eval()

    def _subsample(self, points: np.ndarray, n: int) -> np.ndarray:
        """FPS to n points, matching training. Falls back to random sampling
        when the CUDA op is unavailable (CPU-only eval box)."""
        if len(points) <= n:
            return random_sample(points, n)
        if self.device.type == "cuda":
            try:
                from pointnet2_ops import pointnet2_utils
                xyz = (torch.from_numpy(points[:, :3]).float()
                       .unsqueeze(0).to(self.device).contiguous())
                idx = pointnet2_utils.furthest_point_sample(xyz, n)
                return points[idx.long().squeeze(0).cpu().numpy()]
            except Exception:
                pass
        return random_sample(points, n)

    @torch.no_grad()
    def _predict_one_ear(self, verts: np.ndarray, normals: np.ndarray,
                         side: str) -> np.ndarray:
        """verts/normals: (N, 3) full-head arrays in mm.
        Returns (85, 3) landmarks in the original mesh frame."""
        v, n = verts.copy(), normals.copy()

        # Right ears are canonicalised into the left ear's half-space so a
        # single model handles both; predictions get reflected back at the end.
        if side == "right":
            v[:, 1] *= -1
            n[:, 1] *= -1

        # same crop + curvature contract the training data was built with
        cropped = crop_with_curvature(v, n, self.bounds)
        if len(cropped) < 256:
            # Across all 400 training ears the tightest landmark sat ~10mm
            # inside this box, so this should not fire -- but a hidden subject
            # outside it must still return something rather than fail the run.
            warnings.warn(
                f"{side} ear: only {len(cropped)} points inside the crop box; "
                "falling back to the whole half-head. Prediction will be poor."
            )
            half = v[:, 1] >= 0
            curv = compute_curvature(v[half], radius=CURVATURE_RADIUS)
            cropped = np.concatenate(
                [v[half], n[half], curv.reshape(-1, 1)], axis=1
            ).astype(np.float32)

        sampled = random_sample(cropped, PRESAMPLE)
        sampled = self._subsample(sampled, self.n_sample)

        normed, _, centroid, scale = normalise(sampled, np.zeros((N_LM, 3), dtype=np.float32))

        batch = torch.from_numpy(normed).float().unsqueeze(0).to(self.device)
        pred_dict, _ = self.model(batch)

        landmarks = np.empty((N_LM, 3), dtype=np.float32)
        for name, sl in CONTOUR_SLICES:
            coords = pred_dict[name][0].cpu().numpy()
            landmarks[sl] = coords * scale + centroid

        if side == "right":
            landmarks[:, 1] *= -1

        return landmarks

    def extract(self, mesh: Trimesh) -> Tuple[np.ndarray, np.ndarray]:
        """Returns (left_landmarks, right_landmarks), each (85, 3) in mm."""
        verts = np.asarray(mesh.vertices, dtype=np.float32)
        normals = np.asarray(mesh.vertex_normals, dtype=np.float32)

        left = self._predict_one_ear(verts, normals, "left")
        right = self._predict_one_ear(verts, normals, "right")
        return left, right
