import csv
import json
from pathlib import Path

import numpy as np


CONTOUR_SLICES = {
    "outer_helix": slice(0, 25),
    "concha": slice(25, 55),
    "inner_helix": slice(55, 75),
    "sup_antihelix": slice(75, 85),
}

FIELDNAMES = [
    "subject_id",
    "side",
    "landmark_index",
    "contour",
    "pred_x_mm",
    "pred_y_mm",
    "pred_z_mm",
    "gt_x_mm",
    "gt_y_mm",
    "gt_z_mm",
]


def _contour_for_index(index):
    for name, landmark_slice in CONTOUR_SLICES.items():
        if landmark_slice.start <= index < landmark_slice.stop:
            return name
    raise IndexError(f"landmark index out of range: {index}")


def build_prediction_records(per_ear_results, item_paths):
    """Convert evaluator output into one ordered record per ear."""
    if len(per_ear_results) != len(item_paths):
        raise ValueError(
            "evaluation results and dataset items must have the same length, "
            f"got {len(per_ear_results)} and {len(item_paths)}"
        )

    records = []
    contour_names = list(CONTOUR_SLICES)

    for result, item_path in zip(per_ear_results, item_paths):
        stem = Path(item_path).stem
        try:
            subject_id, side = stem.rsplit("_", 1)
        except ValueError as exc:
            raise ValueError(f"cannot parse subject and side from {item_path}") from exc

        if side not in {"left", "right"}:
            raise ValueError(f"invalid ear side in processed filename: {item_path}")

        pred = np.concatenate(
            [result["pred_raw"][name] for name in contour_names], axis=0
        )
        gt = np.concatenate(
            [result["gt"][name] for name in contour_names], axis=0
        )
        records.append({
            "subject_id": subject_id,
            "side": side,
            "pred": pred,
            "gt": gt,
        })

    return records


def write_prediction_csv(records, output_path):
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=FIELDNAMES)
        writer.writeheader()

        for record in records:
            pred = np.asarray(record["pred"], dtype=float)
            gt = np.asarray(record["gt"], dtype=float)

            if pred.shape != (85, 3):
                raise ValueError(
                    f"pred must have shape (85, 3), got {pred.shape}"
                )
            if gt.shape != (85, 3):
                raise ValueError(
                    f"gt must have shape (85, 3), got {gt.shape}"
                )

            for index, (pred_xyz, gt_xyz) in enumerate(zip(pred, gt)):
                writer.writerow({
                    "subject_id": record["subject_id"],
                    "side": record["side"],
                    "landmark_index": index,
                    "contour": _contour_for_index(index),
                    "pred_x_mm": pred_xyz[0],
                    "pred_y_mm": pred_xyz[1],
                    "pred_z_mm": pred_xyz[2],
                    "gt_x_mm": gt_xyz[0],
                    "gt_y_mm": gt_xyz[1],
                    "gt_z_mm": gt_xyz[2],
                })


def _error_stats(values):
    values = np.asarray(values, dtype=float)
    if values.size == 0:
        raise ValueError("cannot calculate error statistics for an empty array")
    return {
        "mean_mm": float(values.mean()),
        "std_mm": float(values.std()),
        "median_mm": float(np.median(values)),
        "p95_mm": float(np.percentile(values, 95)),
        "max_mm": float(values.max()),
    }


def _comparison_stats(baseline_errors, oracle_errors):
    baseline = _error_stats(baseline_errors)
    oracle = _error_stats(oracle_errors)
    improvement = baseline["mean_mm"] - oracle["mean_mm"]
    relative = (
        improvement / baseline["mean_mm"] * 100.0
        if baseline["mean_mm"] > 0
        else 0.0
    )
    return {
        "baseline_raw_3d": baseline,
        "oracle_gt_x_pointnet_y_gt_z": oracle,
        "mean_improvement_mm": float(improvement),
        "relative_improvement_percent": float(relative),
    }


def compute_xz_oracle_summary(records):
    """Evaluate perfect GT X/Z coordinates while retaining PointNet Y."""
    if not records:
        raise ValueError("at least one prediction record is required")

    pred_parts = []
    gt_parts = []
    side_parts = []

    for record in records:
        pred = np.asarray(record["pred"], dtype=float)
        gt = np.asarray(record["gt"], dtype=float)
        if pred.shape != (85, 3) or gt.shape != (85, 3):
            raise ValueError(
                "each pred and gt array must have shape (85, 3), "
                f"got {pred.shape} and {gt.shape}"
            )
        if record["side"] not in {"left", "right"}:
            raise ValueError(f"invalid ear side: {record['side']}")

        pred_parts.append(pred)
        gt_parts.append(gt)
        side_parts.extend([record["side"]] * 85)

    pred_all = np.concatenate(pred_parts, axis=0)
    gt_all = np.concatenate(gt_parts, axis=0)
    side_all = np.asarray(side_parts)
    landmark_indices = np.tile(np.arange(85), len(records))

    residual = pred_all - gt_all
    absolute_axis_error = np.abs(residual)
    baseline_errors = np.linalg.norm(residual, axis=1)
    oracle_errors = absolute_axis_error[:, 1]

    summary = {
        "experiment": "perfect_xz_pointnet_y_oracle",
        "definition": {
            "x": "ground_truth_x",
            "y": "pointnet_raw_y",
            "z": "ground_truth_z",
        },
        "coordinate_frame": (
            "PointNet canonical frame; right-ear Y coordinates remain mirrored. "
            "Error magnitudes are invariant to this reflection."
        ),
        "n_ears": len(records),
        "n_landmarks": int(len(baseline_errors)),
        "overall": _comparison_stats(baseline_errors, oracle_errors),
        "absolute_axis_error": {
            axis: _error_stats(absolute_axis_error[:, axis_index])
            for axis_index, axis in enumerate(("x", "y", "z"))
        },
        "per_contour": {},
        "per_side": {},
    }

    for name, landmark_slice in CONTOUR_SLICES.items():
        mask = (
            (landmark_indices >= landmark_slice.start)
            & (landmark_indices < landmark_slice.stop)
        )
        summary["per_contour"][name] = _comparison_stats(
            baseline_errors[mask], oracle_errors[mask]
        )

    for side in ("left", "right"):
        mask = side_all == side
        if np.any(mask):
            summary["per_side"][side] = _comparison_stats(
                baseline_errors[mask], oracle_errors[mask]
            )

    return summary


def write_oracle_summary(summary, output_path):
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as output_file:
        json.dump(summary, output_file, indent=2)
