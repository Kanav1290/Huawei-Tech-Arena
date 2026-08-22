from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np

from Example_notebook_data.src.ear_cropper import EarCropperConfig
from Example_notebook_data.src.projection_2_5d import (
    project_points_to_image,
    render_vertex_depth_map,
)


EarSide = Literal["left", "right"]
SplitName = Literal["train", "val", "test"]
SPLIT_NAMES = ("train", "val", "test")


@dataclass(frozen=True)
class ProjectionDatasetContract:
    canonical_bbox_min: tuple[float, float, float]
    canonical_bbox_max: tuple[float, float, float]
    image_size: tuple[int, int] = (352, 256)
    splat_radius: int = 1
    schema_version: int = 1
    landmark_count: int = 85
    depth_mode: str = "max"
    canonicalize_right_y: bool = True
    channels: tuple[str, str] = ("depth_normalized", "valid_mask")

    def __post_init__(self) -> None:
        bbox_min = np.asarray(self.canonical_bbox_min, dtype=float)
        bbox_max = np.asarray(self.canonical_bbox_max, dtype=float)
        if bbox_min.shape != (3,) or bbox_max.shape != (3,):
            raise ValueError("canonical bounding boxes must each contain three values")
        if np.any(bbox_min >= bbox_max):
            raise ValueError("canonical_bbox_min must be smaller than canonical_bbox_max")
        if len(self.image_size) != 2 or any(size < 2 for size in self.image_size):
            raise ValueError("image_size must contain a height and width of at least 2")
        if self.splat_radius < 0:
            raise ValueError("splat_radius must be non-negative")
        if self.landmark_count <= 0:
            raise ValueError("landmark_count must be positive")
        if self.depth_mode != "max":
            raise ValueError("canonical depth_mode must be 'max'")
        if not self.canonicalize_right_y:
            raise ValueError("canonicalize_right_y must remain enabled")
        if tuple(self.channels) != ("depth_normalized", "valid_mask"):
            raise ValueError(
                "channels must be ('depth_normalized', 'valid_mask')"
            )

    @property
    def bbox_min_array(self) -> np.ndarray:
        return np.asarray(self.canonical_bbox_min, dtype=float)

    @property
    def bbox_max_array(self) -> np.ndarray:
        return np.asarray(self.canonical_bbox_max, dtype=float)

    @classmethod
    def from_ear_cropper_config(
        cls,
        crop_config: EarCropperConfig,
        image_size: tuple[int, int] = (352, 256),
        splat_radius: int = 1,
    ) -> ProjectionDatasetContract:
        required = (
            crop_config.left_bbox_min,
            crop_config.left_bbox_max,
            crop_config.right_bbox_min,
            crop_config.right_bbox_max,
        )
        if any(value is None for value in required):
            raise ValueError("crop config must contain bounding boxes for both ears")

        left_min = np.asarray(crop_config.left_bbox_min, dtype=float)
        left_max = np.asarray(crop_config.left_bbox_max, dtype=float)
        right_min = np.asarray(crop_config.right_bbox_min, dtype=float)
        right_max = np.asarray(crop_config.right_bbox_max, dtype=float)

        right_canonical_min = right_min.copy()
        right_canonical_max = right_max.copy()
        right_canonical_min[1] = -right_max[1]
        right_canonical_max[1] = -right_min[1]

        canonical_min = np.minimum(left_min, right_canonical_min)
        canonical_max = np.maximum(left_max, right_canonical_max)
        return cls(
            canonical_bbox_min=tuple(canonical_min.tolist()),
            canonical_bbox_max=tuple(canonical_max.tolist()),
            image_size=image_size,
            splat_radius=splat_radius,
        )

    def to_dict(self) -> dict:
        return {
            "schema_version": self.schema_version,
            "canonical_bbox_min": list(self.canonical_bbox_min),
            "canonical_bbox_max": list(self.canonical_bbox_max),
            "image_size": list(self.image_size),
            "splat_radius": self.splat_radius,
            "landmark_count": self.landmark_count,
            "depth_mode": self.depth_mode,
            "canonicalize_right_y": self.canonicalize_right_y,
            "channels": list(self.channels),
        }

    @classmethod
    def from_dict(cls, data: dict) -> ProjectionDatasetContract:
        return cls(
            canonical_bbox_min=tuple(data["canonical_bbox_min"]),
            canonical_bbox_max=tuple(data["canonical_bbox_max"]),
            image_size=tuple(data.get("image_size", (352, 256))),
            splat_radius=int(data.get("splat_radius", 1)),
            schema_version=int(data.get("schema_version", 1)),
            landmark_count=int(data.get("landmark_count", 85)),
            depth_mode=data.get("depth_mode", "max"),
            canonicalize_right_y=bool(data.get("canonicalize_right_y", True)),
            channels=tuple(
                data.get("channels", ("depth_normalized", "valid_mask"))
            ),
        )

    @classmethod
    def load_json(cls, path: str | Path) -> ProjectionDatasetContract:
        with Path(path).open(encoding="utf-8") as config_file:
            return cls.from_dict(json.load(config_file))

    def save_json(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as config_file:
            json.dump(self.to_dict(), config_file, indent=2)


@dataclass(frozen=True)
class ProjectionManifestRecord:
    subject_id: str
    side: EarSide
    split: SplitName
    mesh_path: str
    landmark_path: str

    def to_dict(self) -> dict:
        return {
            "subject_id": self.subject_id,
            "side": self.side,
            "split": self.split,
            "mesh_path": self.mesh_path,
            "landmark_path": self.landmark_path,
        }


@dataclass(frozen=True)
class ProjectionInput:
    side: EarSide
    image: np.ndarray
    cropped_vertex_count: int


@dataclass(frozen=True)
class ProjectionSample:
    subject_id: str
    side: EarSide
    split: SplitName
    image: np.ndarray
    landmark_pixels: np.ndarray
    landmark_pixels_normalized: np.ndarray
    landmark_xz_mm: np.ndarray
    landmarks_xyz_mm: np.ndarray
    cropped_vertex_count: int
    contract_version: int


def canonicalize_points(points: np.ndarray, side: EarSide) -> np.ndarray:
    points = np.asarray(points, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError(f"points must have shape (N, 3), got {points.shape}")
    if side not in ("left", "right"):
        raise ValueError(f"side must be 'left' or 'right', got {side!r}")

    canonical = points.copy()
    if side == "right":
        canonical[:, 1] *= -1
    return canonical


def build_projection_sample(
    vertices: np.ndarray,
    landmarks: np.ndarray,
    subject_id: str,
    side: EarSide,
    split: SplitName,
    contract: ProjectionDatasetContract,
) -> ProjectionSample:
    if split not in SPLIT_NAMES:
        raise ValueError(f"split must be one of {SPLIT_NAMES}, got {split!r}")

    canonical_landmarks = canonicalize_points(landmarks, side)
    if canonical_landmarks.shape != (contract.landmark_count, 3):
        raise ValueError(
            f"landmarks must have shape ({contract.landmark_count}, 3), "
            f"got {canonical_landmarks.shape}"
        )

    bbox_min = contract.bbox_min_array
    bbox_max = contract.bbox_max_array
    landmarks_inside = _points_inside_bbox(
        canonical_landmarks,
        bbox_min,
        bbox_max,
    )
    if not np.all(landmarks_inside):
        outside_indices = np.nonzero(~landmarks_inside)[0].tolist()
        raise ValueError(
            f"{subject_id} {side} has landmarks outside the canonical bbox: "
            f"{outside_indices}"
        )

    projection_input = build_projection_input(
        vertices,
        side,
        contract,
    )

    landmark_pixels, _ = project_points_to_image(
        canonical_landmarks,
        bbox_min,
        bbox_max,
        image_size=contract.image_size,
    )
    height, width = contract.image_size
    pixel_scale = np.array([width - 1, height - 1], dtype=float)
    landmark_pixels_normalized = landmark_pixels / pixel_scale

    return ProjectionSample(
        subject_id=subject_id,
        side=side,
        split=split,
        image=projection_input.image,
        landmark_pixels=landmark_pixels.astype(np.float32),
        landmark_pixels_normalized=landmark_pixels_normalized.astype(np.float32),
        landmark_xz_mm=canonical_landmarks[:, [0, 2]].astype(np.float32),
        landmarks_xyz_mm=canonical_landmarks.astype(np.float32),
        cropped_vertex_count=projection_input.cropped_vertex_count,
        contract_version=contract.schema_version,
    )


def build_projection_input(
    vertices: np.ndarray,
    side: EarSide,
    contract: ProjectionDatasetContract,
) -> ProjectionInput:
    canonical_vertices = canonicalize_points(vertices, side)

    bbox_min = contract.bbox_min_array
    bbox_max = contract.bbox_max_array
    vertex_mask = _points_inside_bbox(canonical_vertices, bbox_min, bbox_max)
    cropped_vertices = canonical_vertices[vertex_mask]
    if len(cropped_vertices) == 0:
        raise ValueError("No vertices inside the bbox")

    depth_map, valid_mask = render_vertex_depth_map(
        cropped_vertices,
        bbox_min,
        bbox_max,
        image_size=contract.image_size,
        depth_mode=contract.depth_mode,
        splat_radius=contract.splat_radius,
    )
    depth_normalized = np.zeros(contract.image_size, dtype=np.float32)
    depth_span = bbox_max[1] - bbox_min[1]
    depth_normalized[valid_mask] = (
        (depth_map[valid_mask] - bbox_min[1]) / depth_span
    ).astype(np.float32)
    np.clip(depth_normalized, 0.0, 1.0, out=depth_normalized)


    image = np.stack(
        [depth_normalized, valid_mask.astype(np.float32)],
        axis=0,
    )

    return ProjectionInput(
        side=side,
        image=image.astype(np.float32),
        cropped_vertex_count=len(cropped_vertices)
    )


def save_projection_sample(sample: ProjectionSample, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        subject_id=np.array(sample.subject_id),
        side=np.array(sample.side),
        split=np.array(sample.split),
        image=sample.image,
        landmark_pixels=sample.landmark_pixels,
        landmark_pixels_normalized=sample.landmark_pixels_normalized,
        landmark_xz_mm=sample.landmark_xz_mm,
        landmarks_xyz_mm=sample.landmarks_xyz_mm,
        cropped_vertex_count=np.array(sample.cropped_vertex_count, dtype=np.int32),
        contract_version=np.array(sample.contract_version, dtype=np.int32),
    )


def load_and_validate_split(path: str | Path) -> dict[str, list[str]]:
    with Path(path).open(encoding="utf-8") as split_file:
        data = json.load(split_file)

    result = {}
    seen = {}
    for split_name in SPLIT_NAMES:
        subject_ids = data.get(split_name)
        if not isinstance(subject_ids, list) or not subject_ids:
            raise ValueError(f"split {split_name!r} must be a non-empty list")
        if len(subject_ids) != len(set(subject_ids)):
            raise ValueError(f"split {split_name!r} contains duplicate subjects")

        for subject_id in subject_ids:
            if not isinstance(subject_id, str) or not subject_id:
                raise ValueError("subject IDs must be non-empty strings")
            if subject_id in seen:
                raise ValueError(
                    f"subject {subject_id} appears in both "
                    f"{seen[subject_id]!r} and {split_name!r}"
                )
            seen[subject_id] = split_name
        result[split_name] = subject_ids

    return result


def build_projection_manifest(
    dataset_root: str | Path,
    split_path: str | Path,
) -> list[ProjectionManifestRecord]:
    dataset_root = Path(dataset_root)
    split = load_and_validate_split(split_path)
    records = []

    for split_name in SPLIT_NAMES:
        for subject_id in split[split_name]:
            mesh_relative = Path("mesh") / f"{subject_id}.ply"
            mesh_path = dataset_root / mesh_relative
            if not mesh_path.is_file():
                raise FileNotFoundError(f"missing mesh: {mesh_path}")

            for side in ("left", "right"):
                landmark_relative = (
                    Path("landmarks")
                    / f"{subject_id}_{side}_ear_landmarks.csv"
                )
                landmark_path = dataset_root / landmark_relative
                if not landmark_path.is_file():
                    raise FileNotFoundError(f"missing landmarks: {landmark_path}")
                records.append(
                    ProjectionManifestRecord(
                        subject_id=subject_id,
                        side=side,
                        split=split_name,
                        mesh_path=mesh_relative.as_posix(),
                        landmark_path=landmark_relative.as_posix(),
                    )
                )

    return records


def save_projection_manifest(
    records: list[ProjectionManifestRecord],
    path: str | Path,
) -> None:
    counts = {
        split_name: sum(record.split == split_name for record in records)
        for split_name in SPLIT_NAMES
    }
    payload = {
        "schema_version": 1,
        "counts": counts,
        "records": [record.to_dict() for record in records],
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as manifest_file:
        json.dump(payload, manifest_file, indent=2)


def _points_inside_bbox(
    points: np.ndarray,
    bbox_min: np.ndarray,
    bbox_max: np.ndarray,
) -> np.ndarray:
    return ((bbox_min <= points) & (points <= bbox_max)).all(axis=1)
