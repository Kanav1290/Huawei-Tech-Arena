from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections.abc import Sequence
from pathlib import Path

from pipeline_2d.prediction_io import (
    CONTOUR_SLICES,
    contour_for_index,
    read_keyed_csv,
)


ENSEMBLE_FIELDNAMES = [
    "subject_id",
    "side",
    "landmark_index",
    "contour",
    "model_name",
    "pred_x_mm",
    "pred_y_mm",
    "pred_z_mm",
    "base_model_name",
    "xz_model_name",
    "base_pred_x_mm",
    "base_pred_y_mm",
    "base_pred_z_mm",
    "xz_pred_x_mm",
    "xz_pred_z_mm",
    "alpha_x",
    "alpha_z",
    "base_confidence",
    "xz_confidence",
]


def apply_label_free_ensemble(
    base_rows: dict,
    xz_rows: dict,
    weights: dict,
    model_name: str = "ptv3_unet_ensemble",
) -> tuple[list[dict], dict]:
    if set(base_rows) != set(xz_rows):
        missing_xz = sorted(set(base_rows).difference(xz_rows))[:5]
        missing_base = sorted(set(xz_rows).difference(base_rows))[:5]
        raise ValueError(
            f"prediction keys differ; missing X/Z={missing_xz}, "
            f"missing base 3D={missing_base}"
        )
    if not base_rows:
        raise ValueError("prediction inputs must not be empty")
    if not isinstance(model_name, str) or not model_name.strip():
        raise ValueError("model_name must be a non-empty string")
    _validate_complete_ears(base_rows)

    normalized_weights = validate_fusion_weights(weights)
    mode = normalized_weights["mode"]
    output_rows = []

    for key in sorted(base_rows):
        subject_id, side, landmark_index = key
        if side not in ("left", "right"):
            raise ValueError(f"invalid side for prediction key {key}: {side!r}")
        expected_contour = contour_for_index(landmark_index)
        base = base_rows[key]
        xz = xz_rows[key]
        _validate_contour(base, expected_contour, key, "base 3D")
        _validate_contour(xz, expected_contour, key, "X/Z")

        base_x = _finite_field(base, "pred_x_mm", key, "base 3D")
        base_y = _finite_field(base, "pred_y_mm", key, "base 3D")
        base_z = _finite_field(base, "pred_z_mm", key, "base 3D")
        xz_x = _finite_field(xz, "pred_x_mm", key, "X/Z")
        xz_z = _finite_field(xz, "pred_z_mm", key, "X/Z")
        selected = (
            normalized_weights["per_contour"][expected_contour]
            if mode == "per_contour"
            else normalized_weights["global"]
        )
        alpha_x = selected["alpha_x"]
        alpha_z = selected["alpha_z"]
        fused_x = alpha_x * xz_x + (1.0 - alpha_x) * base_x
        fused_z = alpha_z * xz_z + (1.0 - alpha_z) * base_z

        output_rows.append({
            "subject_id": subject_id,
            "side": side,
            "landmark_index": landmark_index,
            "contour": expected_contour,
            "model_name": model_name,
            "pred_x_mm": fused_x,
            "pred_y_mm": base_y,
            "pred_z_mm": fused_z,
            "base_model_name": base.get("model_name", "base_3d"),
            "xz_model_name": xz.get("model_name", "xz_model"),
            "base_pred_x_mm": base_x,
            "base_pred_y_mm": base_y,
            "base_pred_z_mm": base_z,
            "xz_pred_x_mm": xz_x,
            "xz_pred_z_mm": xz_z,
            "alpha_x": alpha_x,
            "alpha_z": alpha_z,
            "base_confidence": _optional_confidence(base, key, "base 3D"),
            "xz_confidence": _optional_confidence(xz, key, "X/Z"),
        })

    ear_keys = {(row["subject_id"], row["side"]) for row in output_rows}
    base_models = sorted({str(row["base_model_name"]) for row in output_rows})
    xz_models = sorted({str(row["xz_model_name"]) for row in output_rows})
    summary = {
        "schema_version": 1,
        "definition": (
            "fused_axis = alpha * unet_axis + (1-alpha) * base_3d_axis; "
            "Y is copied unchanged from the base 3D model"
        ),
        "ground_truth_used": False,
        "mode": mode,
        "n_subjects": len({row["subject_id"] for row in output_rows}),
        "n_ears": len(ear_keys),
        "n_landmarks": len(output_rows),
        "ensemble_model_name": model_name,
        "base_models": base_models,
        "xz_models": xz_models,
        "weights": normalized_weights,
    }
    return output_rows, summary


def validate_fusion_weights(weights: dict) -> dict:
    if not isinstance(weights, dict):
        raise ValueError("fusion weights must be a dictionary")
    mode = weights.get("recommended_mode", weights.get("mode", "global"))
    if mode not in ("global", "per_contour"):
        raise ValueError(
            f"fusion mode must be 'global' or 'per_contour', got {mode!r}"
        )

    normalized = {"mode": mode}
    if "global" in weights:
        normalized["global"] = _validated_axis_weights(
            weights["global"],
            "global",
        )
    elif mode == "global":
        raise ValueError("global fusion mode requires global weights")

    if "per_contour" in weights:
        per_contour = weights["per_contour"]
        if not isinstance(per_contour, dict):
            raise ValueError("per_contour weights must be a dictionary")
        missing = sorted(set(CONTOUR_SLICES).difference(per_contour))
        if missing:
            raise ValueError(
                f"per_contour fusion weights are missing contours: {missing}"
            )
        normalized["per_contour"] = {
            contour: _validated_axis_weights(
                per_contour[contour],
                f"per_contour.{contour}",
            )
            for contour in CONTOUR_SLICES
        }
    elif mode == "per_contour":
        raise ValueError(
            "per_contour fusion mode requires per_contour weights"
        )
    return normalized


def write_ensemble_rows(rows: list[dict], output_path: str | Path) -> None:
    if not rows:
        raise ValueError("at least one ensemble row is required")
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as output_file:
        writer = csv.DictWriter(
            output_file,
            fieldnames=ENSEMBLE_FIELDNAMES,
        )
        writer.writeheader()
        writer.writerows(rows)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Apply label-free PTv3/base-3D plus U-Net X/Z landmark fusion."
        )
    )
    parser.add_argument("--base-3d", type=Path, required=True)
    parser.add_argument("--xz", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model-name", default="ptv3_unet_ensemble")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    base_rows = read_keyed_csv(args.base_3d)
    xz_rows = read_keyed_csv(args.xz)
    with args.weights.open(encoding="utf-8") as weights_file:
        weights = json.load(weights_file)
    rows, summary = apply_label_free_ensemble(
        base_rows=base_rows,
        xz_rows=xz_rows,
        weights=weights,
        model_name=args.model_name,
    )

    if args.output.exists():
        print(
            f"Warning: overwriting existing file: {args.output}",
            file=sys.stderr,
        )
    temporary_output = args.output.with_name(args.output.name + ".tmp")
    try:
        write_ensemble_rows(rows, temporary_output)
        temporary_output.replace(args.output)
    finally:
        temporary_output.unlink(missing_ok=True)

    summary["base_3d_csv"] = str(args.base_3d.resolve())
    summary["xz_csv"] = str(args.xz.resolve())
    summary["weights_json"] = str(args.weights.resolve())
    summary["output_csv"] = str(args.output.resolve())
    print(json.dumps(summary, indent=2))
    return 0


def _validated_axis_weights(value: object, location: str) -> dict:
    if not isinstance(value, dict):
        raise ValueError(f"{location} weights must be a dictionary")
    return {
        "alpha_x": _validated_alpha(value, "alpha_x", location),
        "alpha_z": _validated_alpha(value, "alpha_z", location),
    }


def _validate_complete_ears(rows: dict) -> None:
    indices_by_ear: dict[tuple[str, str], set[int]] = {}
    for subject_id, side, landmark_index in rows:
        if side not in ("left", "right"):
            raise ValueError(
                f"prediction side must be 'left' or 'right', got {side!r}"
            )
        indices_by_ear.setdefault((subject_id, side), set()).add(
            landmark_index
        )

    expected = set(range(85))
    for ear_key, actual in sorted(indices_by_ear.items()):
        if actual != expected:
            missing = sorted(expected.difference(actual))
            unexpected = sorted(actual.difference(expected))
            raise ValueError(
                f"prediction ear {ear_key} must contain landmark indices "
                f"0..84 exactly; missing={missing[:5]}, "
                f"unexpected={unexpected[:5]}"
            )


def _validated_alpha(value: dict, field: str, location: str) -> float:
    try:
        alpha = float(value[field])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"{location} is missing a valid {field}") from exc
    if not math.isfinite(alpha) or not 0.0 <= alpha <= 1.0:
        raise ValueError(
            f"{location}.{field} must be finite and in [0, 1], got {alpha}"
        )
    return alpha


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
