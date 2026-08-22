from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from pipeline_2d.prediction_io import CONTOUR_SLICES, read_keyed_csv


def tune_fusion(
    base_rows: dict,
    xz_rows: dict,
    step: float = 0.05,
) -> dict:
    arrays = _aligned_arrays(base_rows, xz_rows)
    global_weights, global_error = _search_weights(arrays, step)
    per_contour = {}
    contour_prediction = arrays["base_pred"].copy()
    for contour, landmark_slice in CONTOUR_SLICES.items():
        mask = (
            (arrays["landmark_index"] >= landmark_slice.start)
            & (arrays["landmark_index"] < landmark_slice.stop)
        )
        contour_arrays = _masked_arrays(arrays, mask)
        weights, error = _search_weights(contour_arrays, step)
        per_contour[contour] = {**weights, "mean_3d_error_mm": error}
        contour_prediction[mask] = _fused_prediction(contour_arrays, weights)

    base_error = _mean_3d_error(arrays["base_pred"], arrays["gt"])
    replacement = _fused_prediction(arrays, {"alpha_x": 1.0, "alpha_z": 1.0})
    replacement_error = _mean_3d_error(replacement, arrays["gt"])
    contour_error = _mean_3d_error(contour_prediction, arrays["gt"])
    return {
        "schema_version": 1,
        "definition": (
            "fused_axis = alpha * xz_model_axis + (1-alpha) * base_3d_axis; "
            "Y always comes from the base 3D model"
        ),
        "grid_step": step,
        "n_landmarks": int(len(arrays["gt"])),
        "base_mean_3d_error_mm": base_error,
        "replacement_mean_3d_error_mm": replacement_error,
        "global": {**global_weights, "mean_3d_error_mm": global_error},
        "per_contour": per_contour,
        "per_contour_mean_3d_error_mm": contour_error,
        "recommended_mode": (
            "per_contour" if contour_error < global_error else "global"
        ),
    }


def apply_fusion(
    base_rows: dict,
    xz_rows: dict,
    weights: dict,
) -> tuple[list[dict], dict]:
    arrays = _aligned_arrays(base_rows, xz_rows)
    prediction = arrays["base_pred"].copy()
    mode = weights.get("recommended_mode", "global")
    if mode == "per_contour":
        for contour, landmark_slice in CONTOUR_SLICES.items():
            mask = (
                (arrays["landmark_index"] >= landmark_slice.start)
                & (arrays["landmark_index"] < landmark_slice.stop)
            )
            contour_arrays = _masked_arrays(arrays, mask)
            prediction[mask] = _fused_prediction(
                contour_arrays,
                weights["per_contour"][contour],
            )
    else:
        prediction = _fused_prediction(arrays, weights["global"])

    output_rows = []
    for index, key in enumerate(arrays["keys"]):
        base = base_rows[key]
        xz = xz_rows[key]
        contour = base.get("contour") or xz.get("contour")
        selected = (
            weights["per_contour"][contour]
            if mode == "per_contour"
            else weights["global"]
        )
        output_rows.append({
            "subject_id": key[0],
            "side": key[1],
            "landmark_index": key[2],
            "contour": contour,
            "pred_x_mm": float(prediction[index, 0]),
            "pred_y_mm": float(prediction[index, 1]),
            "pred_z_mm": float(prediction[index, 2]),
            "gt_x_mm": float(arrays["gt"][index, 0]),
            "gt_y_mm": float(arrays["gt"][index, 1]),
            "gt_z_mm": float(arrays["gt"][index, 2]),
            "base_pred_x_mm": float(arrays["base_pred"][index, 0]),
            "base_pred_z_mm": float(arrays["base_pred"][index, 2]),
            "xz_pred_x_mm": float(arrays["xz_pred"][index, 0]),
            "xz_pred_z_mm": float(arrays["xz_pred"][index, 1]),
            "alpha_x": float(selected["alpha_x"]),
            "alpha_z": float(selected["alpha_z"]),
        })

    residual = prediction - arrays["gt"]
    distance = np.linalg.norm(residual, axis=1)
    summary = {
        "mode": mode,
        "n_landmarks": len(output_rows),
        "mean_3d_error_mm": float(distance.mean()),
        "median_3d_error_mm": float(np.median(distance)),
        "p95_3d_error_mm": float(np.percentile(distance, 95)),
        "max_3d_error_mm": float(distance.max()),
        "mean_abs_x_mm": float(np.abs(residual[:, 0]).mean()),
        "mean_abs_y_mm": float(np.abs(residual[:, 1]).mean()),
        "mean_abs_z_mm": float(np.abs(residual[:, 2]).mean()),
    }
    return output_rows, summary


def _aligned_arrays(base_rows: dict, xz_rows: dict) -> dict:
    if set(base_rows) != set(xz_rows):
        missing_xz = sorted(set(base_rows).difference(xz_rows))[:5]
        missing_base = sorted(set(xz_rows).difference(base_rows))[:5]
        raise ValueError(
            f"prediction keys differ; missing X/Z={missing_xz}, "
            f"missing base={missing_base}"
        )
    keys = sorted(base_rows)
    base_pred = np.array([
        [
            float(base_rows[key]["pred_x_mm"]),
            float(base_rows[key]["pred_y_mm"]),
            float(base_rows[key]["pred_z_mm"]),
        ]
        for key in keys
    ])
    gt = np.array([
        [
            float(base_rows[key]["gt_x_mm"]),
            float(base_rows[key]["gt_y_mm"]),
            float(base_rows[key]["gt_z_mm"]),
        ]
        for key in keys
    ])
    xz_pred = np.array([
        [
            float(xz_rows[key]["pred_x_mm"]),
            float(xz_rows[key]["pred_z_mm"]),
        ]
        for key in keys
    ])
    xz_gt = np.array([
        [
            float(xz_rows[key]["gt_x_mm"]),
            float(xz_rows[key]["gt_z_mm"]),
        ]
        for key in keys
    ])
    if not np.allclose(gt[:, [0, 2]], xz_gt, atol=1e-4):
        raise ValueError("ground-truth X/Z coordinates differ between prediction files")
    return {
        "keys": keys,
        "landmark_index": np.array([key[2] for key in keys]),
        "base_pred": base_pred,
        "xz_pred": xz_pred,
        "gt": gt,
    }


def _masked_arrays(arrays: dict, mask: np.ndarray) -> dict:
    return {
        key: value[mask]
        for key, value in arrays.items()
        if isinstance(value, np.ndarray)
    }


def _search_weights(arrays: dict, step: float) -> tuple[dict, float]:
    if not 0 < step <= 1:
        raise ValueError("grid step must be in (0, 1]")
    values = np.unique(np.append(np.arange(0.0, 1.0 + step / 2, step), 1.0))
    best_error = float("inf")
    best = None
    for alpha_x in values:
        for alpha_z in values:
            weights = {"alpha_x": float(alpha_x), "alpha_z": float(alpha_z)}
            prediction = _fused_prediction(arrays, weights)
            error = _mean_3d_error(prediction, arrays["gt"])
            if error < best_error:
                best_error = error
                best = weights
    return best, best_error


def _fused_prediction(arrays: dict, weights: dict) -> np.ndarray:
    prediction = arrays["base_pred"].copy()
    alpha_x = float(weights["alpha_x"])
    alpha_z = float(weights["alpha_z"])
    prediction[:, 0] = (
        alpha_x * arrays["xz_pred"][:, 0]
        + (1.0 - alpha_x) * arrays["base_pred"][:, 0]
    )
    prediction[:, 2] = (
        alpha_z * arrays["xz_pred"][:, 1]
        + (1.0 - alpha_z) * arrays["base_pred"][:, 2]
    )
    return prediction


def _mean_3d_error(prediction: np.ndarray, ground_truth: np.ndarray) -> float:
    return float(np.linalg.norm(prediction - ground_truth, axis=1).mean())


def write_fusion_predictions(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Tune or apply PointNet/PTV3 + X/Z fusion.")
    subparsers = parser.add_subparsers(dest="command", required=True)
    tune = subparsers.add_parser("tune")
    tune.add_argument("--base-3d", type=Path, required=True)
    tune.add_argument("--xz", type=Path, required=True)
    tune.add_argument("--step", type=float, default=0.05)
    tune.add_argument("--output", type=Path, required=True)
    apply_parser = subparsers.add_parser("apply")
    apply_parser.add_argument("--base-3d", type=Path, required=True)
    apply_parser.add_argument("--xz", type=Path, required=True)
    apply_parser.add_argument("--weights", type=Path, required=True)
    apply_parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    base = read_keyed_csv(args.base_3d)
    xz = read_keyed_csv(args.xz)
    if args.command == "tune":
        result = tune_fusion(base, xz, step=args.step)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w", encoding="utf-8") as output_file:
            json.dump(result, output_file, indent=2)
        print(json.dumps(result, indent=2))
    else:
        with args.weights.open(encoding="utf-8") as weights_file:
            weights = json.load(weights_file)
        rows, summary = apply_fusion(base, xz, weights)
        args.output_dir.mkdir(parents=True, exist_ok=True)
        write_fusion_predictions(rows, args.output_dir / "fusion_predictions.csv")
        with (args.output_dir / "fusion_results.json").open(
            "w", encoding="utf-8"
        ) as output_file:
            json.dump(summary, output_file, indent=2)
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
