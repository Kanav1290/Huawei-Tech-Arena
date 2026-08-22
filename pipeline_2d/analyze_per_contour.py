from __future__ import annotations

import argparse
import csv
import json
from collections.abc import Iterable, Mapping
from pathlib import Path

import numpy as np

from pipeline_2d.prediction_io import (
    CONTOUR_SLICES,
    contour_for_index,
    read_keyed_csv,
)


SUMMARY_FIELDNAMES = [
    "contour",
    "n_landmarks",
    "mean_xz_error_mm",
    "std_xz_error_mm",
    "median_xz_error_mm",
    "p95_xz_error_mm",
    "max_xz_error_mm",
    "mean_abs_x_mm",
    "mean_abs_z_mm",
]

REQUIRED_FIELDS = {
    "subject_id",
    "side",
    "landmark_index",
    "pred_x_mm",
    "pred_z_mm",
    "gt_x_mm",
    "gt_z_mm",
}


def summarize_per_contour(
    rows: Iterable[Mapping[str, object]],
) -> list[dict[str, str | int | float]]:
    grouped_residuals: dict[str, list[tuple[float, float]]] = {
        contour: [] for contour in CONTOUR_SLICES
    }
    all_residuals = []
    seen_keys = set()

    for row_number, row in enumerate(rows, start=1):
        missing = REQUIRED_FIELDS.difference(row)
        if missing:
            raise ValueError(
                f"prediction row {row_number} is missing fields: {sorted(missing)}"
            )

        subject_id = str(row["subject_id"]).strip()
        side = str(row["side"]).strip()
        if not subject_id:
            raise ValueError(f"prediction row {row_number} has an empty subject_id")
        if side not in {"left", "right"}:
            raise ValueError(
                f"prediction row {row_number} has invalid side: {side!r}"
            )

        try:
            landmark_index = int(row["landmark_index"])
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"prediction row {row_number} has an invalid landmark_index"
            ) from exc

        contour = contour_for_index(landmark_index)
        supplied_contour = str(row.get("contour", "")).strip()
        if supplied_contour and supplied_contour != contour:
            raise ValueError(
                f"prediction row {row_number} labels landmark {landmark_index} as "
                f"{supplied_contour!r}; expected {contour!r}"
            )

        key = (subject_id, side, landmark_index)
        if key in seen_keys:
            raise ValueError(f"duplicate prediction key: {key}")
        seen_keys.add(key)

        try:
            coordinates = np.asarray(
                [
                    row["pred_x_mm"],
                    row["pred_z_mm"],
                    row["gt_x_mm"],
                    row["gt_z_mm"],
                ],
                dtype=float,
            )
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"prediction row {row_number} contains a non-numeric coordinate"
            ) from exc
        if not np.isfinite(coordinates).all():
            raise ValueError(
                f"prediction row {row_number} contains a non-finite coordinate"
            )

        residual = (
            float(coordinates[0] - coordinates[2]),
            float(coordinates[1] - coordinates[3]),
        )
        grouped_residuals[contour].append(residual)
        all_residuals.append(residual)

    if not all_residuals:
        raise ValueError("prediction rows are empty")

    missing_contours = [
        contour for contour, residuals in grouped_residuals.items() if not residuals
    ]
    if missing_contours:
        raise ValueError(
            f"prediction rows contain no landmarks for contours: {missing_contours}"
        )

    summaries = [
        _summarize_residuals(contour, residuals)
        for contour, residuals in grouped_residuals.items()
    ]
    summaries.append(_summarize_residuals("overall", all_residuals))
    return summaries


def _summarize_residuals(
    contour: str,
    residuals: list[tuple[float, float]],
) -> dict[str, str | int | float]:
    residual = np.asarray(residuals, dtype=float)
    distance = np.linalg.norm(residual, axis=1)
    return {
        "contour": contour,
        "n_landmarks": int(len(distance)),
        "mean_xz_error_mm": float(distance.mean()),
        "std_xz_error_mm": float(distance.std()),
        "median_xz_error_mm": float(np.median(distance)),
        "p95_xz_error_mm": float(np.percentile(distance, 95)),
        "max_xz_error_mm": float(distance.max()),
        "mean_abs_x_mm": float(np.abs(residual[:, 0]).mean()),
        "mean_abs_z_mm": float(np.abs(residual[:, 1]).mean()),
    }


def write_summary_csv(
    summaries: list[dict[str, str | int | float]],
    path: str | Path,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=SUMMARY_FIELDNAMES)
        writer.writeheader()
        writer.writerows(summaries)


def write_summary_json(
    summaries: list[dict[str, str | int | float]],
    source: str | Path,
    path: str | Path,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": 1,
        "metric_definition": (
            "Euclidean distance between predicted and ground-truth X/Z "
            "coordinates in millimetres"
        ),
        "source": str(source),
        "summaries": summaries,
    }
    with path.open("w", encoding="utf-8") as output_file:
        json.dump(payload, output_file, indent=2)


def print_summary(summaries: list[dict[str, str | int | float]]) -> None:
    print(
        f"{'contour':<18} {'n':>6} {'mean':>9} {'median':>9} "
        f"{'p95':>9} {'X MAE':>9} {'Z MAE':>9} {'max':>9}"
    )
    for summary in summaries:
        print(
            f"{summary['contour']:<18} "
            f"{summary['n_landmarks']:>6d} "
            f"{summary['mean_xz_error_mm']:>9.3f} "
            f"{summary['median_xz_error_mm']:>9.3f} "
            f"{summary['p95_xz_error_mm']:>9.3f} "
            f"{summary['mean_abs_x_mm']:>9.3f} "
            f"{summary['mean_abs_z_mm']:>9.3f} "
            f"{summary['max_xz_error_mm']:>9.3f}"
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Calculate per-contour X/Z landmark errors."
    )
    parser.add_argument(
        "--predictions",
        type=Path,
        required=True,
        help="Keyed prediction CSV containing predicted and ground-truth X/Z.",
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=None,
        help="Optional destination for the summary table as CSV.",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=None,
        help="Optional destination for the summary and metric definition as JSON.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = read_keyed_csv(args.predictions)
    summaries = summarize_per_contour(rows.values())

    print(f"Source: {args.predictions}")
    print("Metric: Euclidean X/Z error in millimetres\n")
    print_summary(summaries)

    if args.output_csv is not None:
        write_summary_csv(summaries, args.output_csv)
        print(f"\nCSV saved to: {args.output_csv}")
    if args.output_json is not None:
        write_summary_json(summaries, args.predictions, args.output_json)
        print(f"JSON saved to: {args.output_json}")


if __name__ == "__main__":
    main()
