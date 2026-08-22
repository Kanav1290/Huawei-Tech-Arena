from __future__ import annotations

import sys
from typing import Literal, Tuple
from dataclasses import dataclass
import numpy as np
from trimesh import Trimesh
from pathlib import Path
import json


WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
EXAMPLE_ROOT = WORKSPACE_ROOT / "Example_notebook_data"

if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from Example_notebook_data.src.dataset import Dataset

EarSide = Literal["left", "right"]

@dataclass
class EarCropResult:
    side: EarSide
    mesh: Trimesh
    # Every vertex within the crop should have its coordinates bounded by bbox_max and bbox_min.
    bbox_max: np.ndarray
    bbox_min: np.ndarray
    original_vertex_indices: np.ndarray
    original_face_indices: np.ndarray


@dataclass
class EarCropperConfig:
    margin: float = 10.0
    require_all_face_vertices_inside: bool = True
    left_bbox_min: np.ndarray | None = None
    left_bbox_max: np.ndarray | None = None
    right_bbox_min: np.ndarray | None = None
    right_bbox_max: np.ndarray | None = None

    @classmethod
    def from_dataset(
        cls,
        dataset: Dataset,
        margin: float = 10.0,
        require_all_face_vertices_inside: bool = True
    ) -> EarCropperConfig:

        left_landmark_sets = []
        right_landmark_sets = []

        for i in range(len(dataset)):
            landmarks_left, landmarks_right = dataset.get_landmarks(i)
            left_landmark_sets.append(landmarks_left)
            right_landmark_sets.append(landmarks_right)

        return cls.from_landmark_sets(left_landmark_sets, right_landmark_sets, margin, require_all_face_vertices_inside)

    @classmethod
    def from_landmark_sets(
        cls,
        left_landmark_sets,
        right_landmark_sets,
        margin: float = 10.0,
        require_all_face_vertices_inside: bool = True
        ) -> EarCropperConfig:
        if margin < 0:
            raise ValueError(f"margin must be non-negative, got {margin}")

        left_points = cls._stack_landmark_sets("left_landmark_sets", left_landmark_sets)
        right_points = cls._stack_landmark_sets("right_landmark_sets", right_landmark_sets)

        left_bbox_min = left_points.min(axis=0) - margin
        left_bbox_max = left_points.max(axis=0) + margin
        right_bbox_min = right_points.min(axis=0) - margin
        right_bbox_max = right_points.max(axis=0) + margin

        return cls(
            margin,
            require_all_face_vertices_inside,
            left_bbox_min,
            left_bbox_max,
            right_bbox_min,
            right_bbox_max
        )

    def to_dict(self) -> dict:
        return {
            "margin": self.margin,
            "require_all_face_vertices_inside": self.require_all_face_vertices_inside,
            "left_bbox_min": self._array_to_list(self.left_bbox_min),
            "left_bbox_max": self._array_to_list(self.left_bbox_max),
            "right_bbox_min": self._array_to_list(self.right_bbox_min),
            "right_bbox_max": self._array_to_list(self.right_bbox_max)
        }

    @classmethod
    def from_dict(cls, data: dict) -> EarCropperConfig:
        return cls(
            margin = float(data['margin']),
            require_all_face_vertices_inside = bool(data['require_all_face_vertices_inside']),
            left_bbox_min = cls._list_to_array(data['left_bbox_min']),
            left_bbox_max = cls._list_to_array(data['left_bbox_max']),
            right_bbox_min = cls._list_to_array(data['right_bbox_min']),
            right_bbox_max = cls._list_to_array(data['right_bbox_max'])
        )

    @staticmethod
    def _array_to_list(array: np.ndarray | None = None):
        if array is None:
            return None
        return np.asarray(array, dtype=float).tolist()

    @staticmethod
    def _list_to_array(listI: list | None = None) -> np.ndarray:
        if listI is None:
            return None
        return np.asarray(listI, dtype=float)

    @staticmethod
    def _stack_landmark_sets(name: str, landmark_sets) -> np.ndarray:
        if len(landmark_sets) == 0:
            raise ValueError(f"{name} must contain at least one landmark set")

        arrays = []

        for landmarks in landmark_sets:
            landmarks = np.asarray(landmarks, dtype=float)
            if landmarks.ndim != 2 or landmarks.shape[1] != 3:
                raise ValueError(
                    f"Each item in {name} must have shape (N, 3), "
                    f"got {landmarks.shape}"
                )
            if len(landmarks) == 0:
                raise ValueError(f"Each item in {name} must contain at least one point")
            arrays.append(landmarks)

        return np.vstack(arrays)

    def save_json(self, path) -> None:
        path = Path(path)
        with path.open("w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def load_json(cls, path) -> EarCropperConfig:
        path = Path(path)
        with path.open('r', encoding='utf-8') as f:
            data = json.load(f)
        return cls.from_dict(data)


class EarCropper:
    def __init__(self, config: EarCropperConfig | None = None):
        self.config = config or EarCropperConfig()

    def crop_left(self, mesh: Trimesh) -> EarCropResult:
        return self.crop(mesh, "left")

    def crop_right(self, mesh: Trimesh) -> EarCropResult:
        return self.crop(mesh, "right")

    def crop_both(self, mesh: Trimesh) -> Tuple[EarCropResult, EarCropResult]:
        left = self.crop_left(mesh)
        right = self.crop_right(mesh)
        return (left, right)

    def crop(self, mesh: Trimesh, side: EarSide) -> EarCropResult:
        bbox_min, bbox_max = self._get_configured_bbox(side)
        return self.crop_by_bbox(mesh, side, bbox_min, bbox_max)

    def crop_by_points(
            self,
            mesh: Trimesh,
            side: EarSide,
            points,
            margin: float | None = None
            ) -> EarCropResult:
        bbox_min, bbox_max = self.bbox_from_points(points, margin)
        return self.crop_by_bbox(mesh, side, bbox_min, bbox_max)

    def bbox_from_points(
            self,
            points,
            margin: float | None = None
    ) -> Tuple[np.ndarray, np.ndarray]:
        points = np.asarray(points)
        if points.ndim != 2 or points.shape[1] != 3:
            raise ValueError(f"points must have shape (N, 3), got {points.shape}")
        if len(points) == 0:
            raise ValueError("points must contain at least one point")
        if margin is None:
            margin = self.config.margin
        if margin < 0:
            raise ValueError(f"margin must be non-negative, got {margin}")

        bbox_min = points.min(axis=0) - margin
        bbox_max = points.max(axis=0) + margin

        return bbox_min, bbox_max

    def crop_by_bbox(
        self,
        mesh: Trimesh,
        side: EarSide,
        bbox_min: np.ndarray,
        bbox_max: np.ndarray,
    ) -> EarCropResult:
        if side not in ("left", "right"):
            raise ValueError(f"side must be 'left' or 'right', got {side!r}")

        bbox_min = np.asarray(bbox_min, dtype=float)
        bbox_max = np.asarray(bbox_max, dtype=float)

        if bbox_min.shape != (3,):
            raise ValueError(f"bbox_min must have shape (3,), got {bbox_min.shape}")

        if bbox_max.shape != (3,):
            raise ValueError(f"bbox_max must have shape (3,), got {bbox_max.shape}")

        if np.any(bbox_min >= bbox_max):
            raise ValueError(
                f"bbox_min must be smaller than bbox_max on every axis, "
                f"got bbox_min={bbox_min}, bbox_max={bbox_max}"
            )

        return self._crop_by_bbox(mesh, side, bbox_min, bbox_max)

    def _crop_by_bbox(
            self,
            mesh: Trimesh,
            side: EarSide,
            bbox_min,
            bbox_max
            ) -> EarCropResult:
        vertices = np.asarray(mesh.vertices)
        bbox_max = np.asarray(bbox_max)
        bbox_min = np.asarray(bbox_min)

        inside_vertices = ((bbox_min <= vertices) & (vertices <= bbox_max)).all(axis=1)
        face_vertices_inside = inside_vertices[mesh.faces]

        if self.config.require_all_face_vertices_inside:
            inside_faces = face_vertices_inside.all(axis=1)
        else:
            inside_faces = face_vertices_inside.any(axis=1)

        original_face_indices = np.nonzero(inside_faces)[0]
        original_vertex_indices = np.nonzero(inside_vertices)[0]

        cropped_mesh = mesh.submesh([original_face_indices], repair=False, append=True)

        return EarCropResult(
            side= side,
            mesh=cropped_mesh,
            bbox_max=bbox_max,
            bbox_min=bbox_min,
            original_vertex_indices=original_vertex_indices,
            original_face_indices=original_face_indices
            )

    def _get_configured_bbox(self, side: EarSide) -> tuple[np.ndarray, np.ndarray]:
        if side == "left":
            bbox_min = self.config.left_bbox_min
            bbox_max = self.config.left_bbox_max
        elif side == "right":
            bbox_min = self.config.right_bbox_min
            bbox_max = self.config.right_bbox_max
        else:
            raise ValueError(f"side must be 'left' or 'right', got {side!r}")

        if bbox_min is None or bbox_max is None:
            raise ValueError(
                f"No configured bbox for side {side!r}. "
                f"Set {side}_bbox_min and {side}_bbox_max in EarCropperConfig, "
                f"or use crop_by_bbox(...) directly."
            )

        return np.asarray(bbox_min, dtype=float), np.asarray(bbox_max, dtype=float)
