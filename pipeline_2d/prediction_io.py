from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from Example_notebook_data.src.projection_dataset import ProjectionDatasetContract


CONTOUR_SLICES = {
    "outer_helix": slice(0, 25),
    "concha": slice(25, 55),
    "inner_helix": slice(55, 75),
    "sup_antihelix": slice(75, 85),
}

PREDICTION_FIELDNAMES = [
    "subject_id",
    "side",
    "landmark_index",
    "contour",
    "model_name",
    "pred_u_px",
    "pred_v_px",
    "pred_x_mm",
    "pred_z_mm",
    "confidence",
]

XZ_FIELDNAMES = [
    *PREDICTION_FIELDNAMES,
    "gt_u_px",
    "gt_v_px",
    "gt_x_mm",
    "gt_z_mm",
]


def pixels_to_xz_mm(
    pixels: np.ndarray,
    contract: ProjectionDatasetContract,
) -> np.ndarray:
    pixels = np.asarray(pixels, dtype=float)
    if pixels.shape[-1] != 2:
        raise ValueError(f"pixels must end in two coordinates, got {pixels.shape}")
    height, width = contract.image_size
    bbox_min = contract.bbox_min_array
    bbox_max = contract.bbox_max_array
    x = bbox_min[0] + pixels[..., 0] / (width - 1) * (bbox_max[0] - bbox_min[0])
    z = bbox_max[2] - pixels[..., 1] / (height - 1) * (bbox_max[2] - bbox_min[2])
    return np.stack([x, z], axis=-1)


def contour_for_index(index: int) -> str:
    for name, landmark_slice in CONTOUR_SLICES.items():
        if landmark_slice.start <= index < landmark_slice.stop:
            return name
    raise IndexError(f"landmark index out of range: {index}")


def build_prediction_rows(
    subject_id: str,
    side: str,
    model_name: str,
    predicted_pixels: np.ndarray,
    confidence: np.ndarray,
    contract: ProjectionDatasetContract,
) -> list[dict]:
    # check if predicted_pixels is of expected shape
    predicted_pixels = np.asarray(predicted_pixels)
    expected_pixels_shape = (contract.landmark_count, 2)

    if predicted_pixels.shape != expected_pixels_shape:
        raise ValueError(
            f"predicted_pixels must have shape {expected_pixels_shape}, "
            f"got {predicted_pixels.shape}"
            )

    if not np.isfinite(predicted_pixels).all():
        raise ValueError(
            "predicted_pixels must contain only finite values"
        )

    # Check whether confidence has the expected shape.
    confidence = np.asarray(confidence)
    expected_confidence_shape = (contract.landmark_count,)

    if confidence.shape != expected_confidence_shape:
        raise ValueError(
            f"confidence must have shape {expected_confidence_shape}, "
            f"got {confidence.shape}"
        )

    if not np.isfinite(confidence).all():
        raise ValueError(
            "confidence must contain only finite values"
        )

    if (confidence < 0.0).any() or (confidence > 1.0).any():
        raise ValueError(
            "confidence values must be between 0.0 and 1.0"
        )

    predicted_xz = pixels_to_xz_mm(
        predicted_pixels,
        contract,
    )

    rows = []

    for index in range(contract.landmark_count):
        rows.append({
            "subject_id": subject_id,
            "side": side,
            "landmark_index": index,
            "contour": contour_for_index(index),
            "model_name": model_name,
            "pred_u_px": float(predicted_pixels[index][0]),
            "pred_v_px": float(predicted_pixels[index][1]),
            "pred_x_mm": float(predicted_xz[index][0]),
            "pred_z_mm": float(predicted_xz[index][1]),
            "confidence": float(confidence[index]),
        })

    return rows


def append_prediction_rows(
    rows: list[dict],
    subject_id: str,
    side: str,
    model_name: str,
    predicted_pixels: np.ndarray,
    ground_truth_pixels: np.ndarray,
    ground_truth_xz_mm: np.ndarray,
    confidence: np.ndarray,
    contract: ProjectionDatasetContract,
) -> None:
    predicted_xz = pixels_to_xz_mm(predicted_pixels, contract)
    for index in range(contract.landmark_count):
        rows.append({
            "subject_id": subject_id,
            "side": side,
            "landmark_index": index,
            "contour": contour_for_index(index),
            "model_name": model_name,
            "pred_u_px": float(predicted_pixels[index, 0]),
            "pred_v_px": float(predicted_pixels[index, 1]),
            "pred_x_mm": float(predicted_xz[index, 0]),
            "pred_z_mm": float(predicted_xz[index, 1]),
            "confidence": float(confidence[index]),
            "gt_u_px": float(ground_truth_pixels[index, 0]),
            "gt_v_px": float(ground_truth_pixels[index, 1]),
            "gt_x_mm": float(ground_truth_xz_mm[index, 0]),
            "gt_z_mm": float(ground_truth_xz_mm[index, 1]),
        })


def write_xz_predictions(rows: list[dict], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=XZ_FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)


def write_prediction_rows(rows: list[dict], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as output_file:
        writer = csv.DictWriter(
            output_file,
            fieldnames=PREDICTION_FIELDNAMES,
        )
        writer.writeheader()
        writer.writerows(rows)


def read_keyed_csv(path: str | Path) -> dict[tuple[str, str, int], dict]:
    with Path(path).open(newline="", encoding="utf-8") as input_file:
        rows = list(csv.DictReader(input_file))
    keyed = {}
    for row in rows:
        key = (row["subject_id"], row["side"], int(row["landmark_index"]))
        if key in keyed:
            raise ValueError(f"duplicate prediction key in {path}: {key}")
        keyed[key] = row
    if not keyed:
        raise ValueError(f"prediction file is empty: {path}")
    return keyed


def xz_error_summary(rows: list[dict]) -> dict:
    pred = np.array(
        [[float(row["pred_x_mm"]), float(row["pred_z_mm"])] for row in rows]
    )
    gt = np.array(
        [[float(row["gt_x_mm"]), float(row["gt_z_mm"])] for row in rows]
    )
    residual = pred - gt
    distance = np.linalg.norm(residual, axis=1)
    return {
        "n_landmarks": len(rows),
        "mean_xz_error_mm": float(distance.mean()),
        "median_xz_error_mm": float(np.median(distance)),
        "p95_xz_error_mm": float(np.percentile(distance, 95)),
        "max_xz_error_mm": float(distance.max()),
        "mean_abs_x_mm": float(np.abs(residual[:, 0]).mean()),
        "mean_abs_z_mm": float(np.abs(residual[:, 1]).mean()),
    }
