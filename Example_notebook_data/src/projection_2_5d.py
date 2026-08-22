from __future__ import annotations

from typing import Tuple

import numpy as np


ImageSize = Tuple[int, int]


def project_points_to_image(
    points: np.ndarray,
    bbox_min: np.ndarray,
    bbox_max: np.ndarray,
    image_size: ImageSize,
) -> tuple[np.ndarray, np.ndarray]:
    points, bbox_min, bbox_max = _validate_projection_inputs(
        points,
        bbox_min,
        bbox_max,
        image_size,
    )
    height, width = image_size

    x = points[:, 0]
    y = points[:, 1]
    z = points[:, 2]

    u = (x - bbox_min[0]) / (bbox_max[0] - bbox_min[0]) * (width - 1)
    v = (bbox_max[2] - z) / (bbox_max[2] - bbox_min[2]) * (height - 1)

    pixels = np.stack([u, v], axis=1)
    depths = y.copy()
    return pixels, depths


def render_vertex_depth_map(
    points: np.ndarray,
    bbox_min: np.ndarray,
    bbox_max: np.ndarray,
    image_size: ImageSize,
    depth_mode: str = "max",
    splat_radius: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    if depth_mode not in {"max", "min"}:
        raise ValueError(f"depth_mode must be 'max' or 'min', got {depth_mode!r}")
    if not isinstance(splat_radius, (int, np.integer)) or splat_radius < 0:
        raise ValueError(
            f"splat_radius must be a non-negative integer, got {splat_radius!r}"
        )

    pixels, depths = project_points_to_image(points, bbox_min, bbox_max, image_size)
    height, width = image_size

    pixel_indices = np.rint(pixels).astype(int)
    columns = pixel_indices[:, 0]
    rows = pixel_indices[:, 1]

    flat_indices = []
    flat_depths = []
    for row_offset in range(-splat_radius, splat_radius + 1):
        for column_offset in range(-splat_radius, splat_radius + 1):
            splat_rows = rows + row_offset
            splat_columns = columns + column_offset
            inside_image = (
                (splat_columns >= 0)
                & (splat_columns < width)
                & (splat_rows >= 0)
                & (splat_rows < height)
            )
            flat_indices.append(
                splat_rows[inside_image] * width + splat_columns[inside_image]
            )
            flat_depths.append(depths[inside_image])

    flat_indices = np.concatenate(flat_indices)
    flat_depths = np.concatenate(flat_depths)
    valid_flat = np.zeros(height * width, dtype=bool)
    valid_flat[flat_indices] = True

    initial_depth = -np.inf if depth_mode == "max" else np.inf
    depth_flat = np.full(height * width, initial_depth, dtype=float)
    if depth_mode == "max":
        np.maximum.at(depth_flat, flat_indices, flat_depths)
    else:
        np.minimum.at(depth_flat, flat_indices, flat_depths)

    depth_flat[~valid_flat] = np.nan
    depth_map = depth_flat.reshape(height, width)
    valid_mask = valid_flat.reshape(height, width)

    return depth_map, valid_mask


def sample_depth_at_pixels(
    depth_map: np.ndarray,
    pixels: np.ndarray,
    search_radius: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    depth_map = np.asarray(depth_map, dtype=float)
    pixels = np.asarray(pixels, dtype=float)

    if depth_map.ndim != 2:
        raise ValueError(f"depth_map must have shape (height, width), got {depth_map.shape}")
    if pixels.ndim != 2 or pixels.shape[1] != 2:
        raise ValueError(f"pixels must have shape (N, 2), got {pixels.shape}")
    if search_radius < 0:
        raise ValueError(f"search_radius must be non-negative, got {search_radius}")

    search_radius = int(search_radius)
    height, width = depth_map.shape
    sampled_depths = np.full(len(pixels), np.nan, dtype=float)
    valid = np.zeros(len(pixels), dtype=bool)

    for idx, (column, row) in enumerate(pixels):
        center_column = int(np.rint(column))
        center_row = int(np.rint(row))

        row_min = max(0, center_row - search_radius)
        row_max = min(height, center_row + search_radius + 1)
        column_min = max(0, center_column - search_radius)
        column_max = min(width, center_column + search_radius + 1)

        if row_min >= row_max or column_min >= column_max:
            continue

        patch = depth_map[row_min:row_max, column_min:column_max]
        patch_valid = ~np.isnan(patch)
        if not np.any(patch_valid):
            continue

        patch_rows, patch_columns = np.nonzero(patch_valid)
        image_rows = patch_rows + row_min
        image_columns = patch_columns + column_min
        distances = (image_columns - column) ** 2 + (image_rows - row) ** 2
        nearest = int(np.argmin(distances))

        sampled_depths[idx] = depth_map[image_rows[nearest], image_columns[nearest]]
        valid[idx] = True

    return sampled_depths, valid


def unproject_pixels_to_3d(
    pixels: np.ndarray,
    depths: np.ndarray,
    bbox_min: np.ndarray,
    bbox_max: np.ndarray,
    image_size: ImageSize,
) -> np.ndarray:
    pixels = np.asarray(pixels, dtype=float)
    depths = np.asarray(depths, dtype=float)
    bbox_min = np.asarray(bbox_min, dtype=float)
    bbox_max = np.asarray(bbox_max, dtype=float)
    _validate_bbox_and_image_size(bbox_min, bbox_max, image_size)

    if pixels.ndim != 2 or pixels.shape[1] != 2:
        raise ValueError(f"pixels must have shape (N, 2), got {pixels.shape}")
    if depths.ndim != 1:
        raise ValueError(f"depths must have shape (N,), got {depths.shape}")
    if len(pixels) != len(depths):
        raise ValueError(
            f"pixels and depths must have the same length, got "
            f"{len(pixels)} and {len(depths)}"
        )

    height, width = image_size
    u = pixels[:, 0]
    v = pixels[:, 1]

    x = bbox_min[0] + u / (width - 1) * (bbox_max[0] - bbox_min[0])
    y = depths
    z = bbox_max[2] - v / (height - 1) * (bbox_max[2] - bbox_min[2])

    return np.stack([x, y, z], axis=1)


def _validate_projection_inputs(
    points: np.ndarray,
    bbox_min: np.ndarray,
    bbox_max: np.ndarray,
    image_size: ImageSize,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    points = np.asarray(points, dtype=float)
    bbox_min = np.asarray(bbox_min, dtype=float)
    bbox_max = np.asarray(bbox_max, dtype=float)

    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError(f"points must have shape (N, 3), got {points.shape}")

    _validate_bbox_and_image_size(bbox_min, bbox_max, image_size)
    return points, bbox_min, bbox_max


def _validate_bbox_and_image_size(
    bbox_min: np.ndarray,
    bbox_max: np.ndarray,
    image_size: ImageSize,
) -> None:
    if bbox_min.shape != (3,):
        raise ValueError(f"bbox_min must have shape (3,), got {bbox_min.shape}")
    if bbox_max.shape != (3,):
        raise ValueError(f"bbox_max must have shape (3,), got {bbox_max.shape}")
    if np.any(bbox_min >= bbox_max):
        raise ValueError(
            f"bbox_min must be smaller than bbox_max on every axis, "
            f"got bbox_min={bbox_min}, bbox_max={bbox_max}"
        )

    if len(image_size) != 2:
        raise ValueError(f"image_size must be (height, width), got {image_size}")
    height, width = image_size
    if height < 2 or width < 2:
        raise ValueError(
            f"image_size height and width must both be at least 2, got {image_size}"
        )
