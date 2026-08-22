from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from pipeline_2d.prediction_io import contour_for_index


PREDICTION_3D_FIELDNAMES = [
    "subject_id",
    "side",
    "landmark_index",
    "contour",
    "model_name",
    "pred_x_mm",
    "pred_y_mm",
    "pred_z_mm",
    "confidence",
]


def build_3d_prediction_rows(
    subject_id: str,
    side: str,
    predicted_xyz_mm: np.ndarray,
    confidence: np.ndarray,
    model_name: str,
) -> list[dict]:
    predicted_xyz_mm = np.asarray(predicted_xyz_mm, dtype=float)
    confidence = np.asarray(confidence, dtype=float)
    if not isinstance(subject_id, str) or not subject_id.strip():
        raise ValueError("subject_id must be a non-empty string")
    if side not in ("left", "right"):
        raise ValueError(f"side must be 'left' or 'right', got {side!r}")
    if not isinstance(model_name, str) or not model_name.strip():
        raise ValueError("model_name must be a non-empty string")
    if predicted_xyz_mm.shape != (85, 3):
        raise ValueError(
            "predicted_xyz_mm must have shape (85, 3), "
            f"got {predicted_xyz_mm.shape}"
        )
    if confidence.shape != (85,):
        raise ValueError(
            f"confidence must have shape (85,), got {confidence.shape}"
        )
    if not np.isfinite(predicted_xyz_mm).all():
        raise ValueError("predicted_xyz_mm must contain only finite values")
    if not np.isfinite(confidence).all():
        raise ValueError("confidence must contain only finite values")
    if (confidence < 0.0).any() or (confidence > 1.0).any():
        raise ValueError("confidence values must be between 0.0 and 1.0")

    return [
        {
            "subject_id": subject_id,
            "side": side,
            "landmark_index": index,
            "contour": contour_for_index(index),
            "model_name": model_name,
            "pred_x_mm": float(predicted_xyz_mm[index, 0]),
            "pred_y_mm": float(predicted_xyz_mm[index, 1]),
            "pred_z_mm": float(predicted_xyz_mm[index, 2]),
            "confidence": float(confidence[index]),
        }
        for index in range(85)
    ]


def write_3d_prediction_rows(
    rows: list[dict],
    output_path: str | Path,
) -> None:
    if not rows:
        raise ValueError("at least one 3D prediction row is required")
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as output_file:
        writer = csv.DictWriter(
            output_file,
            fieldnames=PREDICTION_3D_FIELDNAMES,
        )
        writer.writeheader()
        writer.writerows(rows)
