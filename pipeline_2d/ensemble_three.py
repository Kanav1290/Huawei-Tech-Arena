"""Validation tuning and deployment for PointNet++ + PTv3 + U-Net."""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections.abc import Iterable, Sequence
from pathlib import Path

import numpy as np

from pipeline_2d.prediction_io import (
    CONTOUR_SLICES,
    contour_for_index,
    read_keyed_csv,
)


THREE_MODEL_FIELDNAMES = [
    "subject_id",
    "side",
    "landmark_index",
    "contour",
    "model_name",
    "pred_x_mm",
    "pred_y_mm",
    "pred_z_mm",
    "pointnet_model_name",
    "ptv3_model_name",
    "unet_model_name",
    "pointnet_pred_x_mm",
    "pointnet_pred_y_mm",
    "pointnet_pred_z_mm",
    "ptv3_pred_x_mm",
    "ptv3_pred_y_mm",
    "ptv3_pred_z_mm",
    "unet_pred_x_mm",
    "unet_pred_z_mm",
    "pointnet_weight_x",
    "ptv3_weight_x",
    "unet_weight_x",
    "pointnet_weight_y",
    "ptv3_weight_y",
    "pointnet_weight_z",
    "ptv3_weight_z",
    "unet_weight_z",
    "pointnet_confidence",
    "ptv3_confidence",
    "unet_confidence",
]

XYZ_MODELS = ("pointnet", "ptv3")
XZ_MODELS = ("pointnet", "ptv3", "unet")


def tune_three_model_fusion(
    pointnet_rows: dict,
    ptv3_rows: dict,
    unet_rows: dict,
    step: float = 0.05,
) -> dict:
    arrays = _aligned_labelled_arrays(
        pointnet_rows,
        ptv3_rows,
        unet_rows,
    )
    xz_candidates, y_candidates = _weight_candidates(step)
    global_weights, global_error = _tune_weight_block(
        arrays,
        xz_candidates,
        y_candidates,
    )

    per_contour = {}
    contour_prediction = np.empty_like(arrays["ground_truth"])
    for contour, landmark_slice in CONTOUR_SLICES.items():
        mask = (
            (arrays["landmark_index"] >= landmark_slice.start)
            & (arrays["landmark_index"] < landmark_slice.stop)
        )
        contour_arrays = _masked_arrays(arrays, mask)
        weights, error = _tune_weight_block(
            contour_arrays,
            xz_candidates,
            y_candidates,
        )
        per_contour[contour] = {
            **weights,
            "mean_3d_error_mm": error,
        }
        contour_prediction[mask] = _fused_prediction(
            contour_arrays,
            weights,
        )

    pointnet_error = _mean_3d_error(
        arrays["pointnet_pred"], arrays["ground_truth"]
    )
    ptv3_error = _mean_3d_error(
        arrays["ptv3_pred"], arrays["ground_truth"]
    )
    pointnet_y_unet_xz = arrays["pointnet_pred"].copy()
    pointnet_y_unet_xz[:, 0] = arrays["unet_pred"][:, 0]
    pointnet_y_unet_xz[:, 2] = arrays["unet_pred"][:, 1]
    ptv3_y_unet_xz = arrays["ptv3_pred"].copy()
    ptv3_y_unet_xz[:, 0] = arrays["unet_pred"][:, 0]
    ptv3_y_unet_xz[:, 2] = arrays["unet_pred"][:, 1]
    contour_error = _mean_3d_error(
        contour_prediction,
        arrays["ground_truth"],
    )

    return {
        "schema_version": 1,
        "ensemble": "pointnet2_ptv3_unet",
        "definition": {
            "x": "convex blend of PointNet++, PTv3, and U-Net X",
            "y": "convex blend of PointNet++ and PTv3 Y",
            "z": "convex blend of PointNet++, PTv3, and U-Net Z",
        },
        "ground_truth_used": True,
        "selection_split": "validation",
        "search": {
            "method": "multistart discrete block coordinate search",
            "grid_step": step,
            "non_negative": True,
            "weights_sum_to_one_per_axis": True,
        },
        "n_landmarks": int(len(arrays["ground_truth"])),
        "baselines": {
            "pointnet_mean_3d_error_mm": pointnet_error,
            "ptv3_mean_3d_error_mm": ptv3_error,
            "pointnet_y_unet_xz_mean_3d_error_mm": _mean_3d_error(
                pointnet_y_unet_xz,
                arrays["ground_truth"],
            ),
            "ptv3_y_unet_xz_mean_3d_error_mm": _mean_3d_error(
                ptv3_y_unet_xz,
                arrays["ground_truth"],
            ),
        },
        "global": {
            **global_weights,
            "mean_3d_error_mm": global_error,
        },
        "per_contour": per_contour,
        "per_contour_mean_3d_error_mm": contour_error,
        "recommended_mode": (
            "per_contour" if contour_error < global_error else "global"
        ),
    }


def apply_three_model_ensemble(
    pointnet_rows: dict,
    ptv3_rows: dict,
    unet_rows: dict,
    weights: dict,
    model_name: str = "pointnet2_ptv3_unet_ensemble",
) -> tuple[list[dict], dict]:
    keys = _validated_common_keys(pointnet_rows, ptv3_rows, unet_rows)
    if not isinstance(model_name, str) or not model_name.strip():
        raise ValueError("model_name must be a non-empty string")
    normalized_weights = validate_three_model_weights(weights)
    mode = normalized_weights["mode"]

    output_rows = []
    for key in keys:
        subject_id, side, landmark_index = key
        contour = contour_for_index(landmark_index)
        pointnet = pointnet_rows[key]
        ptv3 = ptv3_rows[key]
        unet = unet_rows[key]
        _validate_contour(pointnet, contour, key, "PointNet++")
        _validate_contour(ptv3, contour, key, "PTv3")
        _validate_contour(unet, contour, key, "U-Net")

        pointnet_xyz = np.array([
            _finite_field(pointnet, "pred_x_mm", key, "PointNet++"),
            _finite_field(pointnet, "pred_y_mm", key, "PointNet++"),
            _finite_field(pointnet, "pred_z_mm", key, "PointNet++"),
        ])
        ptv3_xyz = np.array([
            _finite_field(ptv3, "pred_x_mm", key, "PTv3"),
            _finite_field(ptv3, "pred_y_mm", key, "PTv3"),
            _finite_field(ptv3, "pred_z_mm", key, "PTv3"),
        ])
        unet_xz = np.array([
            _finite_field(unet, "pred_x_mm", key, "U-Net"),
            _finite_field(unet, "pred_z_mm", key, "U-Net"),
        ])
        selected = (
            normalized_weights["per_contour"][contour]
            if mode == "per_contour"
            else normalized_weights["global"]
        )
        prediction = _fuse_one(pointnet_xyz, ptv3_xyz, unet_xz, selected)

        output_rows.append({
            "subject_id": subject_id,
            "side": side,
            "landmark_index": landmark_index,
            "contour": contour,
            "model_name": model_name,
            "pred_x_mm": float(prediction[0]),
            "pred_y_mm": float(prediction[1]),
            "pred_z_mm": float(prediction[2]),
            "pointnet_model_name": pointnet.get("model_name", "pointnet2"),
            "ptv3_model_name": ptv3.get("model_name", "ptv3_finetune"),
            "unet_model_name": unet.get("model_name", "residual_unet_2d"),
            "pointnet_pred_x_mm": float(pointnet_xyz[0]),
            "pointnet_pred_y_mm": float(pointnet_xyz[1]),
            "pointnet_pred_z_mm": float(pointnet_xyz[2]),
            "ptv3_pred_x_mm": float(ptv3_xyz[0]),
            "ptv3_pred_y_mm": float(ptv3_xyz[1]),
            "ptv3_pred_z_mm": float(ptv3_xyz[2]),
            "unet_pred_x_mm": float(unet_xz[0]),
            "unet_pred_z_mm": float(unet_xz[1]),
            "pointnet_weight_x": selected["x"]["pointnet"],
            "ptv3_weight_x": selected["x"]["ptv3"],
            "unet_weight_x": selected["x"]["unet"],
            "pointnet_weight_y": selected["y"]["pointnet"],
            "ptv3_weight_y": selected["y"]["ptv3"],
            "pointnet_weight_z": selected["z"]["pointnet"],
            "ptv3_weight_z": selected["z"]["ptv3"],
            "unet_weight_z": selected["z"]["unet"],
            "pointnet_confidence": _optional_confidence(
                pointnet, key, "PointNet++"
            ),
            "ptv3_confidence": _optional_confidence(ptv3, key, "PTv3"),
            "unet_confidence": _optional_confidence(unet, key, "U-Net"),
        })

    summary = {
        "schema_version": 1,
        "ensemble": "pointnet2_ptv3_unet",
        "ground_truth_used": False,
        "mode": mode,
        "n_subjects": len({row["subject_id"] for row in output_rows}),
        "n_ears": len({
            (row["subject_id"], row["side"]) for row in output_rows
        }),
        "n_landmarks": len(output_rows),
        "ensemble_model_name": model_name,
        "weights": normalized_weights,
    }
    return output_rows, summary


def validate_three_model_weights(weights: dict) -> dict:
    if not isinstance(weights, dict):
        raise ValueError("three-model weights must be a dictionary")
    mode = weights.get("recommended_mode", weights.get("mode", "global"))
    if mode not in ("global", "per_contour"):
        raise ValueError(
            f"fusion mode must be 'global' or 'per_contour', got {mode!r}"
        )

    normalized = {"mode": mode}
    if "global" in weights:
        normalized["global"] = _validated_weight_block(
            weights["global"], "global"
        )
    elif mode == "global":
        raise ValueError("global fusion mode requires global weights")

    if "per_contour" in weights:
        raw_per_contour = weights["per_contour"]
        if not isinstance(raw_per_contour, dict):
            raise ValueError("per_contour weights must be a dictionary")
        missing = sorted(set(CONTOUR_SLICES).difference(raw_per_contour))
        if missing:
            raise ValueError(
                f"per_contour fusion weights are missing contours: {missing}"
            )
        normalized["per_contour"] = {
            contour: _validated_weight_block(
                raw_per_contour[contour],
                f"per_contour.{contour}",
            )
            for contour in CONTOUR_SLICES
        }
    elif mode == "per_contour":
        raise ValueError(
            "per_contour fusion mode requires per_contour weights"
        )
    return normalized


def write_three_model_rows(
    rows: list[dict],
    output_path: str | Path,
) -> None:
    if not rows:
        raise ValueError("at least one three-model prediction row is required")
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as output_file:
        writer = csv.DictWriter(
            output_file,
            fieldnames=THREE_MODEL_FIELDNAMES,
        )
        writer.writeheader()
        writer.writerows(rows)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Tune or apply PointNet++ + PTv3 + U-Net fusion."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    tune = subparsers.add_parser("tune")
    _add_prediction_arguments(tune)
    tune.add_argument("--step", type=float, default=0.05)
    tune.add_argument("--output", type=Path, required=True)

    apply_parser = subparsers.add_parser("apply")
    _add_prediction_arguments(apply_parser)
    apply_parser.add_argument("--weights", type=Path, required=True)
    apply_parser.add_argument("--output", type=Path, required=True)
    apply_parser.add_argument(
        "--model-name",
        default="pointnet2_ptv3_unet_ensemble",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    pointnet_rows = read_keyed_csv(args.pointnet)
    ptv3_rows = read_keyed_csv(args.ptv3)
    unet_rows = read_keyed_csv(args.unet)

    if args.command == "tune":
        result = tune_three_model_fusion(
            pointnet_rows,
            ptv3_rows,
            unet_rows,
            step=args.step,
        )
        _atomic_write_json(result, args.output)
        print(json.dumps(result, indent=2))
        return 0

    with args.weights.open(encoding="utf-8") as weights_file:
        weights = json.load(weights_file)
    rows, summary = apply_three_model_ensemble(
        pointnet_rows,
        ptv3_rows,
        unet_rows,
        weights,
        model_name=args.model_name,
    )
    if args.output.exists():
        print(
            f"Warning: overwriting existing file: {args.output}",
            file=sys.stderr,
        )
    temporary_output = args.output.with_name(args.output.name + ".tmp")
    try:
        write_three_model_rows(rows, temporary_output)
        temporary_output.replace(args.output)
    finally:
        temporary_output.unlink(missing_ok=True)
    summary.update({
        "pointnet_csv": str(args.pointnet.resolve()),
        "ptv3_csv": str(args.ptv3.resolve()),
        "unet_csv": str(args.unet.resolve()),
        "weights_json": str(args.weights.resolve()),
        "output_csv": str(args.output.resolve()),
    })
    print(json.dumps(summary, indent=2))
    return 0


def _add_prediction_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--pointnet", type=Path, required=True)
    parser.add_argument("--ptv3", type=Path, required=True)
    parser.add_argument("--unet", type=Path, required=True)


def _atomic_write_json(value: dict, output_path: Path) -> None:
    if output_path.exists():
        print(
            f"Warning: overwriting existing file: {output_path}",
            file=sys.stderr,
        )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_output = output_path.with_name(output_path.name + ".tmp")
    try:
        with temporary_output.open("w", encoding="utf-8") as output_file:
            json.dump(value, output_file, indent=2)
        temporary_output.replace(output_path)
    finally:
        temporary_output.unlink(missing_ok=True)


def _aligned_labelled_arrays(
    pointnet_rows: dict,
    ptv3_rows: dict,
    unet_rows: dict,
) -> dict:
    keys = _validated_common_keys(pointnet_rows, ptv3_rows, unet_rows)
    pointnet_pred = _xyz_array(pointnet_rows, keys, "pred", "PointNet++")
    ptv3_pred = _xyz_array(ptv3_rows, keys, "pred", "PTv3")
    unet_pred = _xz_array(unet_rows, keys, "pred", "U-Net")
    ground_truth = _xyz_array(pointnet_rows, keys, "gt", "PointNet++")
    ptv3_ground_truth = _xyz_array(ptv3_rows, keys, "gt", "PTv3")
    unet_ground_truth = _xz_array(unet_rows, keys, "gt", "U-Net")
    if not np.allclose(ground_truth, ptv3_ground_truth, atol=1e-4):
        raise ValueError(
            "ground-truth XYZ coordinates differ between PointNet++ and PTv3"
        )
    if not np.allclose(
        ground_truth[:, [0, 2]], unet_ground_truth, atol=1e-4
    ):
        raise ValueError(
            "ground-truth X/Z coordinates differ between 3D and U-Net files"
        )
    return {
        "keys": np.asarray(keys, dtype=object),
        "landmark_index": np.asarray([key[2] for key in keys]),
        "pointnet_pred": pointnet_pred,
        "ptv3_pred": ptv3_pred,
        "unet_pred": unet_pred,
        "ground_truth": ground_truth,
    }


def _validated_common_keys(
    pointnet_rows: dict,
    ptv3_rows: dict,
    unet_rows: dict,
) -> list[tuple[str, str, int]]:
    pointnet_keys = set(pointnet_rows)
    if not pointnet_keys:
        raise ValueError("prediction inputs must not be empty")
    for source, rows in (("PTv3", ptv3_rows), ("U-Net", unet_rows)):
        if set(rows) != pointnet_keys:
            missing_source = sorted(pointnet_keys.difference(rows))[:5]
            missing_pointnet = sorted(set(rows).difference(pointnet_keys))[:5]
            raise ValueError(
                f"prediction keys differ for {source}; "
                f"missing {source}={missing_source}, "
                f"missing PointNet++={missing_pointnet}"
            )
    _validate_complete_ears(pointnet_keys)
    return sorted(pointnet_keys)


def _validate_complete_ears(
    keys: Iterable[tuple[str, str, int]],
) -> None:
    indices_by_ear: dict[tuple[str, str], set[int]] = {}
    for subject_id, side, landmark_index in keys:
        if side not in ("left", "right"):
            raise ValueError(f"invalid prediction side: {side!r}")
        indices_by_ear.setdefault((subject_id, side), set()).add(
            landmark_index
        )
    expected = set(range(85))
    for ear_key, indices in sorted(indices_by_ear.items()):
        if indices != expected:
            missing = sorted(expected.difference(indices))
            unexpected = sorted(indices.difference(expected))
            raise ValueError(
                f"prediction ear {ear_key} must contain landmark indices "
                f"0..84 exactly; missing={missing[:5]}, "
                f"unexpected={unexpected[:5]}"
            )


def _xyz_array(rows: dict, keys: list, prefix: str, source: str) -> np.ndarray:
    result = np.asarray([
        [
            _finite_field(rows[key], f"{prefix}_x_mm", key, source),
            _finite_field(rows[key], f"{prefix}_y_mm", key, source),
            _finite_field(rows[key], f"{prefix}_z_mm", key, source),
        ]
        for key in keys
    ])
    return result


def _xz_array(rows: dict, keys: list, prefix: str, source: str) -> np.ndarray:
    return np.asarray([
        [
            _finite_field(rows[key], f"{prefix}_x_mm", key, source),
            _finite_field(rows[key], f"{prefix}_z_mm", key, source),
        ]
        for key in keys
    ])


def _weight_candidates(step: float) -> tuple[np.ndarray, np.ndarray]:
    if not math.isfinite(step) or not 0.0 < step <= 1.0:
        raise ValueError("grid step must be finite and in (0, 1]")
    units = round(1.0 / step)
    if not math.isclose(units * step, 1.0, abs_tol=1e-9):
        raise ValueError("grid step must divide 1 exactly, for example 0.05")
    triples = []
    for pointnet_units in range(units + 1):
        for ptv3_units in range(units - pointnet_units + 1):
            unet_units = units - pointnet_units - ptv3_units
            triples.append([
                pointnet_units / units,
                ptv3_units / units,
                unet_units / units,
            ])
    pairs = np.asarray([
        [pointnet_units / units, (units - pointnet_units) / units]
        for pointnet_units in range(units + 1)
    ])
    return np.asarray(triples), pairs


def _tune_weight_block(
    arrays: dict,
    xz_candidates: np.ndarray,
    y_candidates: np.ndarray,
) -> tuple[dict, float]:
    starts = [
        (np.array([1.0, 0.0, 0.0]), np.array([1.0, 0.0])),
        (np.array([0.0, 1.0, 0.0]), np.array([0.0, 1.0])),
        (np.array([0.0, 0.0, 1.0]), np.array([1.0, 0.0])),
        (np.array([0.0, 0.0, 1.0]), np.array([0.0, 1.0])),
    ]
    best_weights = None
    best_error = float("inf")
    for xz_start, y_start in starts:
        axis_weights = {
            "x": xz_start.copy(),
            "y": y_start.copy(),
            "z": xz_start.copy(),
        }
        previous = None
        for _ in range(12):
            for axis_index, axis_name, candidates in (
                (0, "x", xz_candidates),
                (1, "y", y_candidates),
                (2, "z", xz_candidates),
            ):
                axis_weights[axis_name] = _best_axis_candidate(
                    arrays,
                    axis_weights,
                    axis_index,
                    candidates,
                )
            signature = tuple(
                tuple(axis_weights[axis]) for axis in ("x", "y", "z")
            )
            if signature == previous:
                break
            previous = signature

        weights = _arrays_to_weight_block(axis_weights)
        error = _mean_3d_error(
            _fused_prediction(arrays, weights),
            arrays["ground_truth"],
        )
        if error < best_error:
            best_error = error
            best_weights = weights
    return best_weights, best_error


def _best_axis_candidate(
    arrays: dict,
    axis_weights: dict[str, np.ndarray],
    axis_index: int,
    candidates: np.ndarray,
) -> np.ndarray:
    current_weights = _arrays_to_weight_block(axis_weights)
    current_prediction = _fused_prediction(arrays, current_weights)
    ground_truth = arrays["ground_truth"]
    other_axes = [index for index in range(3) if index != axis_index]
    fixed_squared = np.square(
        current_prediction[:, other_axes] - ground_truth[:, other_axes]
    ).sum(axis=1)

    if axis_index == 1:
        sources = np.stack([
            arrays["pointnet_pred"][:, 1],
            arrays["ptv3_pred"][:, 1],
        ])
    else:
        unet_index = 0 if axis_index == 0 else 1
        sources = np.stack([
            arrays["pointnet_pred"][:, axis_index],
            arrays["ptv3_pred"][:, axis_index],
            arrays["unet_pred"][:, unet_index],
        ])
    candidate_predictions = candidates @ sources
    axis_squared = np.square(
        candidate_predictions - ground_truth[:, axis_index][None, :]
    )
    errors = np.sqrt(axis_squared + fixed_squared[None, :]).mean(axis=1)
    return candidates[int(np.argmin(errors))].copy()


def _arrays_to_weight_block(axis_weights: dict[str, np.ndarray]) -> dict:
    return {
        "x": dict(zip(XZ_MODELS, map(float, axis_weights["x"]))),
        "y": dict(zip(XYZ_MODELS, map(float, axis_weights["y"]))),
        "z": dict(zip(XZ_MODELS, map(float, axis_weights["z"]))),
    }


def _fused_prediction(arrays: dict, weights: dict) -> np.ndarray:
    pointnet = arrays["pointnet_pred"]
    ptv3 = arrays["ptv3_pred"]
    unet = arrays["unet_pred"]
    prediction = np.empty_like(pointnet)
    prediction[:, 0] = (
        weights["x"]["pointnet"] * pointnet[:, 0]
        + weights["x"]["ptv3"] * ptv3[:, 0]
        + weights["x"]["unet"] * unet[:, 0]
    )
    prediction[:, 1] = (
        weights["y"]["pointnet"] * pointnet[:, 1]
        + weights["y"]["ptv3"] * ptv3[:, 1]
    )
    prediction[:, 2] = (
        weights["z"]["pointnet"] * pointnet[:, 2]
        + weights["z"]["ptv3"] * ptv3[:, 2]
        + weights["z"]["unet"] * unet[:, 1]
    )
    return prediction


def _fuse_one(
    pointnet_xyz: np.ndarray,
    ptv3_xyz: np.ndarray,
    unet_xz: np.ndarray,
    weights: dict,
) -> np.ndarray:
    return np.array([
        weights["x"]["pointnet"] * pointnet_xyz[0]
        + weights["x"]["ptv3"] * ptv3_xyz[0]
        + weights["x"]["unet"] * unet_xz[0],
        weights["y"]["pointnet"] * pointnet_xyz[1]
        + weights["y"]["ptv3"] * ptv3_xyz[1],
        weights["z"]["pointnet"] * pointnet_xyz[2]
        + weights["z"]["ptv3"] * ptv3_xyz[2]
        + weights["z"]["unet"] * unet_xz[1],
    ])


def _validated_weight_block(value: object, location: str) -> dict:
    if not isinstance(value, dict):
        raise ValueError(f"{location} weights must be a dictionary")
    return {
        "x": _validated_axis_weights(value.get("x"), XZ_MODELS, f"{location}.x"),
        "y": _validated_axis_weights(value.get("y"), XYZ_MODELS, f"{location}.y"),
        "z": _validated_axis_weights(value.get("z"), XZ_MODELS, f"{location}.z"),
    }


def _validated_axis_weights(
    value: object,
    expected_models: tuple[str, ...],
    location: str,
) -> dict:
    if not isinstance(value, dict):
        raise ValueError(f"{location} weights must be a dictionary")
    missing = sorted(set(expected_models).difference(value))
    extra = sorted(set(value).difference(expected_models))
    if missing or extra:
        raise ValueError(
            f"{location} must contain exactly {expected_models}; "
            f"missing={missing}, extra={extra}"
        )
    normalized = {}
    for model in expected_models:
        try:
            weight = float(value[model])
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"{location}.{model} must be numeric"
            ) from exc
        if not math.isfinite(weight) or not 0.0 <= weight <= 1.0:
            raise ValueError(
                f"{location}.{model} must be finite and in [0, 1]"
            )
        normalized[model] = weight
    if not math.isclose(sum(normalized.values()), 1.0, abs_tol=1e-6):
        raise ValueError(f"{location} weights must sum to 1")
    return normalized


def _masked_arrays(arrays: dict, mask: np.ndarray) -> dict:
    return {
        key: value[mask]
        for key, value in arrays.items()
        if isinstance(value, np.ndarray)
    }


def _mean_3d_error(prediction: np.ndarray, ground_truth: np.ndarray) -> float:
    return float(np.linalg.norm(prediction - ground_truth, axis=1).mean())


def _validate_contour(
    row: dict,
    expected: str,
    key: tuple[str, str, int],
    source: str,
) -> None:
    actual = row.get("contour")
    if actual not in (None, "", expected):
        raise ValueError(
            f"{source} contour for {key} must be {expected!r}, got {actual!r}"
        )


def _finite_field(
    row: dict,
    field: str,
    key: tuple[str, str, int],
    source: str,
) -> float:
    try:
        value = float(row[field])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(
            f"{source} row {key} is missing a valid {field}"
        ) from exc
    if not math.isfinite(value):
        raise ValueError(f"{source} row {key} has non-finite {field}")
    return value


def _optional_confidence(
    row: dict,
    key: tuple[str, str, int],
    source: str,
) -> float | None:
    raw = row.get("confidence")
    if raw in (None, ""):
        return None
    try:
        confidence = float(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"{source} row {key} has invalid confidence"
        ) from exc
    if not math.isfinite(confidence) or not 0.0 <= confidence <= 1.0:
        raise ValueError(
            f"{source} row {key} confidence must be in [0, 1]"
        )
    return confidence


if __name__ == "__main__":
    raise SystemExit(main())
