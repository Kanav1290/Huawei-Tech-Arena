from __future__ import annotations

from pathlib import Path

import numpy as np

from pipeline_2d.prediction_3d_io import (
    PREDICTION_3D_FIELDNAMES,
    build_3d_prediction_rows,
    write_3d_prediction_rows,
)


PTV3_PREDICTION_FIELDNAMES = PREDICTION_3D_FIELDNAMES


def build_ptv3_prediction_rows(
    subject_id: str,
    side: str,
    predicted_xyz_mm: np.ndarray,
    confidence: np.ndarray,
    model_name: str = "ptv3_finetune",
) -> list[dict]:
    return build_3d_prediction_rows(
        subject_id=subject_id,
        side=side,
        predicted_xyz_mm=predicted_xyz_mm,
        confidence=confidence,
        model_name=model_name,
    )


def write_ptv3_prediction_rows(
    rows: list[dict],
    output_path: str | Path,
) -> None:
    write_3d_prediction_rows(rows, output_path)
