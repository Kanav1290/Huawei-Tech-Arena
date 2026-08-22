import csv
import os
import warnings
from pathlib import Path

import numpy as np
import trimesh

from Example_notebook_data.src.projection_dataset import (
    ProjectionDatasetContract,
    ProjectionManifestRecord,
    build_projection_sample,
    save_projection_sample,
)


REQUIRED_SAMPLE_KEYS = {
    "subject_id",
    "side",
    "split",
    "image",
    "landmark_pixels",
    "landmark_pixels_normalized",
    "landmark_xz_mm",
    "landmarks_xyz_mm",
    "cropped_vertex_count",
    "contract_version",
}


def generate_projection_dataset(
    records: list[ProjectionManifestRecord],
    dataset_root: str | Path,
    contract: ProjectionDatasetContract,
    output_root: str | Path,
    overwrite: bool = False,
) -> dict[str, int]:
    dataset_root = Path(dataset_root)
    output_root = Path(output_root)

    generated_count = 0
    skipped_count = 0
    cached_mesh_path = None
    cached_vertices = None

    for record in records:
        mesh_relative = Path(record.mesh_path)
        landmarks_relative = Path(record.landmark_path)
        if mesh_relative.is_absolute() or landmarks_relative.is_absolute():
            raise ValueError("manifest source paths must be relative to dataset_root")

        mesh_path = dataset_root / mesh_relative
        landmarks_path = dataset_root / landmarks_relative

        destination = output_root / record.split / f"{record.subject_id}_{record.side}.npz"

        if destination.exists() and not overwrite:
            _validate_existing_sample(destination, record, contract)
            skipped_count += 1
            warnings.warn(
                f"The file {destination} already exists and is valid; skipping.",
                RuntimeWarning,
                stacklevel=2,
            )
            continue

        if not mesh_path.is_file():
            raise FileNotFoundError(f"missing mesh: {mesh_path}")
        if not landmarks_path.is_file():
            raise FileNotFoundError(f"missing landmarks: {landmarks_path}")

        if cached_mesh_path != mesh_path:
            cached_vertices = _load_mesh_vertices(mesh_path)
            cached_mesh_path = mesh_path

        landmarks = _load_landmarks(landmarks_path)
        projection_sample = build_projection_sample(
            cached_vertices,
            landmarks,
            record.subject_id,
            record.side,
            record.split,
            contract,
        )
        _save_projection_sample_atomic(projection_sample, destination)
        generated_count += 1

    return {"generated_count": generated_count, "skipped_count": skipped_count}


def _load_mesh_vertices(mesh_path: Path) -> np.ndarray:
    mesh = trimesh.load_mesh(mesh_path, process=False)
    if not isinstance(mesh, trimesh.Trimesh):
        raise TypeError(f"expected a Trimesh in {mesh_path}, got {type(mesh).__name__}")
    vertices = np.asarray(mesh.vertices, dtype=float)
    if vertices.ndim != 2 or vertices.shape[1] != 3 or len(vertices) == 0:
        raise ValueError(f"mesh vertices must have shape (N, 3), got {vertices.shape}")
    if not np.isfinite(vertices).all():
        raise ValueError(f"mesh contains non-finite vertices: {mesh_path}")
    return vertices


def _load_landmarks(landmarks_path: Path) -> np.ndarray:
    with landmarks_path.open("r", newline="", encoding="utf-8") as csvfile:
        reader = csv.reader(csvfile)
        coords = [
            np.fromstring(coordinate_str.strip("[]"), sep=" ")
            for _, coordinate_str in reader
        ]

    landmarks = np.asarray(coords, dtype=float)
    if landmarks.shape != (85, 3):
        raise ValueError(
            f"landmarks must have shape (85, 3), got {landmarks.shape} "
            f"in {landmarks_path}"
        )
    if not np.isfinite(landmarks).all():
        raise ValueError(f"landmarks must contain only finite values: {landmarks_path}")
    return landmarks


def _save_projection_sample_atomic(sample, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(
        f".{destination.stem}.{os.getpid()}.tmp.npz"
    )
    try:
        save_projection_sample(sample, temporary)
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)


def _validate_existing_sample(
    path: Path,
    record: ProjectionManifestRecord,
    contract: ProjectionDatasetContract,
) -> None:
    try:
        with np.load(path, allow_pickle=False) as sample:
            missing = REQUIRED_SAMPLE_KEYS.difference(sample.files)
            if missing:
                raise ValueError(f"missing keys: {sorted(missing)}")
            if sample["subject_id"].item() != record.subject_id:
                raise ValueError("subject_id does not match the manifest")
            if sample["side"].item() != record.side:
                raise ValueError("side does not match the manifest")
            if sample["split"].item() != record.split:
                raise ValueError("split does not match the manifest")
            if tuple(sample["image"].shape) != (2, *contract.image_size):
                raise ValueError("image shape does not match the contract")
            if tuple(sample["landmark_pixels"].shape) != (
                contract.landmark_count,
                2,
            ):
                raise ValueError("landmark shape does not match the contract")
            if int(sample["contract_version"].item()) != contract.schema_version:
                raise ValueError("contract version does not match")
            for key in (
                "image",
                "landmark_pixels",
                "landmark_pixels_normalized",
                "landmark_xz_mm",
                "landmarks_xyz_mm",
            ):
                if not np.isfinite(sample[key]).all():
                    raise ValueError(f"{key} contains non-finite values")
    except Exception as exc:
        raise ValueError(
            f"existing sample is invalid; rerun with overwrite=True: {path}"
        ) from exc
