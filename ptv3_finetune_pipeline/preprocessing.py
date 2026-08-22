from __future__ import annotations

import hashlib
import importlib
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np


EarSide = Literal["left", "right"]


@dataclass(frozen=True)
class Ptv3PreprocessConfig:
    """Shared label-free equivalent of the 3D training preprocessors."""

    pad_mm: float = 5.0
    pre_sample_count: int = 32768
    min_crop_points: int = 256
    curvature_radius_mm: float = 2.0
    seed: int = 42

    def __post_init__(self) -> None:
        if self.pad_mm < 0:
            raise ValueError("pad_mm must be non-negative")
        if self.pre_sample_count <= 0:
            raise ValueError("pre_sample_count must be positive")
        if self.min_crop_points <= 0:
            raise ValueError("min_crop_points must be positive")
        if self.curvature_radius_mm <= 0:
            raise ValueError("curvature_radius_mm must be positive")

    @property
    def bbox_min(self) -> np.ndarray:
        return np.array(
            [
                -45.4 - self.pad_mm,
                47.1 - self.pad_mm,
                -43.0 - self.pad_mm,
            ],
            dtype=np.float32,
        )

    @property
    def bbox_max(self) -> np.ndarray:
        return np.array(
            [
                19.3 + self.pad_mm,
                112.8 + self.pad_mm,
                49.7 + self.pad_mm,
            ],
            dtype=np.float32,
        )


@dataclass(frozen=True)
class MeshFeatures:
    vertices: np.ndarray
    normals: np.ndarray
    curvature: np.ndarray


@dataclass(frozen=True)
class PreparedEar:
    points: np.ndarray
    centroid: np.ndarray
    scale: float
    side: EarSide
    cropped_vertex_count: int
    used_fallback_crop: bool


def stable_sample_seed(subject_id: str, side: EarSide, seed: int) -> int:
    if side not in ("left", "right"):
        raise ValueError(f"side must be 'left' or 'right', got {side!r}")
    payload = f"{seed}:{subject_id}:{side}".encode("utf-8")
    digest = hashlib.blake2b(payload, digest_size=8).digest()
    return int.from_bytes(digest, byteorder="little", signed=False)


def deterministic_sample(
    points: np.ndarray,
    count: int,
    seed: int,
) -> np.ndarray:
    points = np.asarray(points)
    if points.ndim != 2 or len(points) == 0:
        raise ValueError(
            f"points must be a non-empty 2D array, got {points.shape}"
        )
    if count <= 0:
        raise ValueError("sample count must be positive")

    rng = np.random.default_rng(seed)
    if len(points) > count:
        indices = rng.choice(len(points), size=count, replace=False)
    elif len(points) < count:
        padding = rng.choice(
            len(points),
            size=count - len(points),
            replace=True,
        )
        indices = np.concatenate([np.arange(len(points)), padding])
    else:
        indices = np.arange(len(points))
    return points[indices]


def prepare_ear_features(
    mesh_features: MeshFeatures,
    subject_id: str,
    side: EarSide,
    config: Ptv3PreprocessConfig,
) -> PreparedEar:
    if side not in ("left", "right"):
        raise ValueError(f"side must be 'left' or 'right', got {side!r}")

    vertices, normals, curvature = _validated_feature_arrays(mesh_features)
    vertices = vertices.copy()
    normals = normals.copy()

    # Training canonicalized right ears into the positive-Y left-ear frame.
    if side == "right":
        vertices[:, 1] *= -1.0
        normals[:, 1] *= -1.0

    points = np.concatenate(
        [vertices, normals, curvature[:, None]],
        axis=1,
    )
    mask = np.logical_and(
        vertices >= config.bbox_min,
        vertices <= config.bbox_max,
    ).all(axis=1)
    cropped = points[mask]
    used_fallback = False
    if len(cropped) < config.min_crop_points:
        used_fallback = True
        cropped = points[vertices[:, 1] >= 0.0]
    if len(cropped) == 0:
        raise ValueError(
            f"{subject_id} {side}: no vertices remain after PTv3 cropping"
        )

    sample_seed = stable_sample_seed(subject_id, side, config.seed)
    sampled = deterministic_sample(
        cropped,
        count=config.pre_sample_count,
        seed=sample_seed,
    ).astype(np.float32, copy=True)

    centroid = sampled[:, :3].mean(axis=0)
    sampled[:, :3] -= centroid
    scale = float(np.linalg.norm(sampled[:, :3], axis=1).max())
    if not np.isfinite(scale) or scale <= 0.0:
        raise ValueError(
            f"{subject_id} {side}: invalid normalization scale {scale}"
        )
    sampled[:, :3] /= scale

    return PreparedEar(
        points=sampled,
        centroid=np.asarray(centroid, dtype=np.float32),
        scale=scale,
        side=side,
        cropped_vertex_count=int(len(cropped)),
        used_fallback_crop=used_fallback,
    )


def restore_predictions_to_mesh_frame(
    normalized_xyz: np.ndarray,
    prepared: PreparedEar,
) -> np.ndarray:
    normalized_xyz = np.asarray(normalized_xyz, dtype=float)
    if normalized_xyz.ndim != 2 or normalized_xyz.shape[1] != 3:
        raise ValueError(
            "normalized_xyz must have shape (N, 3), "
            f"got {normalized_xyz.shape}"
        )
    if not np.isfinite(normalized_xyz).all():
        raise ValueError("normalized_xyz must contain only finite values")

    prediction = normalized_xyz * prepared.scale + prepared.centroid
    if prepared.side == "right":
        prediction[:, 1] *= -1.0
    return prediction


def load_mesh_features(
    mesh_path: str | Path,
    curvature_radius_mm: float = 2.0,
) -> MeshFeatures:
    mesh_path = Path(mesh_path)
    if not mesh_path.is_file():
        raise FileNotFoundError(f"mesh does not exist: {mesh_path}")
    if curvature_radius_mm <= 0:
        raise ValueError("curvature_radius_mm must be positive")

    try:
        open3d = importlib.import_module("open3d")
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "3D mesh preprocessing requires open3d; install the 3D model "
            "environment on a CUDA host"
        ) from exc

    mesh = open3d.io.read_triangle_mesh(str(mesh_path))
    if len(mesh.vertices) == 0:
        raise ValueError(f"mesh contains no vertices: {mesh_path}")
    if not mesh.has_vertex_normals():
        mesh.compute_vertex_normals()

    vertices = np.asarray(mesh.vertices, dtype=np.float32)
    normals = np.asarray(mesh.vertex_normals, dtype=np.float32)

    point_cloud = open3d.geometry.PointCloud()
    point_cloud.points = open3d.utility.Vector3dVector(vertices)
    point_cloud.estimate_covariances(
        search_param=open3d.geometry.KDTreeSearchParamRadius(
            radius=curvature_radius_mm
        )
    )
    covariance = np.asarray(point_cloud.covariances)
    eigenvalues = np.linalg.eigvalsh(covariance)
    denominator = eigenvalues.sum(axis=1)
    denominator[denominator == 0.0] = 1e-6
    curvature = (eigenvalues[:, 0] / denominator).astype(np.float32)

    features = MeshFeatures(
        vertices=vertices,
        normals=normals,
        curvature=curvature,
    )
    _validated_feature_arrays(features)
    return features


def _validated_feature_arrays(
    mesh_features: MeshFeatures,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    vertices = np.asarray(mesh_features.vertices, dtype=np.float32)
    normals = np.asarray(mesh_features.normals, dtype=np.float32)
    curvature = np.asarray(mesh_features.curvature, dtype=np.float32)
    if vertices.ndim != 2 or vertices.shape[1] != 3 or len(vertices) == 0:
        raise ValueError(
            f"vertices must have shape (N, 3), got {vertices.shape}"
        )
    if normals.shape != vertices.shape:
        raise ValueError(
            f"normals must have shape {vertices.shape}, got {normals.shape}"
        )
    if curvature.shape != (len(vertices),):
        raise ValueError(
            "curvature must have shape "
            f"({len(vertices)},), got {curvature.shape}"
        )
    if not all(
        np.isfinite(values).all()
        for values in (vertices, normals, curvature)
    ):
        raise ValueError("mesh features must contain only finite values")
    return vertices, normals, curvature
