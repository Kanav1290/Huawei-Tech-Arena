"""Attach landmark labels to prediction rows for validation-only tuning."""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path

import numpy as np

from pipeline_2d.prediction_io import read_keyed_csv


GroundTruthLoader = Callable[[str, str], np.ndarray]
GROUND_TRUTH_FIELDS = ["gt_x_mm", "gt_y_mm", "gt_z_mm"]


def attach_ground_truth_rows(
    prediction_rows: dict[tuple[str, str, int], dict],
    load_ground_truth: GroundTruthLoader,
    subject_ids: Iterable[str] | None = None,
) -> list[dict]:
    """Return selected prediction rows with matching physical XYZ labels."""
    if not prediction_rows:
        raise ValueError("prediction rows must not be empty")

    available_subjects = {key[0] for key in prediction_rows}
    selected_subjects = (
        available_subjects
        if subject_ids is None
        else {str(subject_id) for subject_id in subject_ids}
    )
    if not selected_subjects:
        raise ValueError("subject selection must not be empty")
    missing_subjects = sorted(selected_subjects.difference(available_subjects))
    if missing_subjects:
        raise ValueError(
            "selected subjects are missing from predictions: "
            f"{missing_subjects[:5]}"
        )

    selected_keys = sorted(
        key for key in prediction_rows if key[0] in selected_subjects
    )
    _validate_complete_ears(selected_keys)

    labels_by_ear: dict[tuple[str, str], np.ndarray] = {}
    output_rows = []
    for key in selected_keys:
        subject_id, side, landmark_index = key
        ear_key = (subject_id, side)
        if ear_key not in labels_by_ear:
            labels = np.asarray(
                load_ground_truth(subject_id, side),
                dtype=np.float64,
            )
            if labels.shape != (85, 3):
                raise ValueError(
                    f"landmarks for {ear_key} must have shape (85, 3), "
                    f"got {labels.shape}"
                )
            if not np.isfinite(labels).all():
                raise ValueError(
                    f"landmarks for {ear_key} must contain only finite values"
                )
            labels_by_ear[ear_key] = labels

        ground_truth = labels_by_ear[ear_key][landmark_index]
        row = dict(prediction_rows[key])
        row.update({
            "gt_x_mm": float(ground_truth[0]),
            "gt_y_mm": float(ground_truth[1]),
            "gt_z_mm": float(ground_truth[2]),
        })
        output_rows.append(row)
    return output_rows


def load_landmark_csv(path: str | Path) -> np.ndarray:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"landmark file does not exist: {path}")

    coordinates = []
    with path.open(newline="", encoding="utf-8") as landmark_file:
        for line_number, row in enumerate(csv.reader(landmark_file), start=1):
            if not row or not any(field.strip() for field in row):
                continue
            coordinate_text = " ".join(row[1:]).strip().strip("[]")
            values = np.fromstring(
                coordinate_text.replace(",", " "),
                sep=" ",
            )
            if values.shape != (3,) or not all(
                math.isfinite(float(value)) for value in values
            ):
                raise ValueError(
                    f"invalid landmark coordinate in {path} at line "
                    f"{line_number}: {row}"
                )
            coordinates.append(values)

    result = np.asarray(coordinates, dtype=np.float64)
    if result.shape != (85, 3):
        raise ValueError(
            f"landmark file {path} must contain 85 XYZ rows, "
            f"got shape {result.shape}"
        )
    return result


def load_split_subjects(path: str | Path, split: str) -> list[str]:
    with Path(path).open(encoding="utf-8") as split_file:
        split_data = json.load(split_file)
    try:
        subject_ids = split_data[split]
    except (KeyError, TypeError) as exc:
        raise ValueError(
            f"split file does not contain a {split!r} subject list"
        ) from exc
    if not isinstance(subject_ids, list) or not all(
        isinstance(subject_id, str) and subject_id
        for subject_id in subject_ids
    ):
        raise ValueError(f"split {split!r} must be a list of subject IDs")
    if len(subject_ids) != len(set(subject_ids)):
        raise ValueError(f"split {split!r} contains duplicate subject IDs")
    return subject_ids


def write_labelled_rows(rows: list[dict], output_path: str | Path) -> None:
    if not rows:
        raise ValueError("at least one labelled prediction row is required")
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0])
    for field in GROUND_TRUTH_FIELDS:
        if field not in fieldnames:
            fieldnames.append(field)
    with output_path.open("w", newline="", encoding="utf-8") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Attach physical landmark labels to predictions for validation-only "
            "fusion tuning. Do not use this command in deployment."
        )
    )
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--landmark-dir", type=Path, required=True)
    parser.add_argument("--split-file", type=Path, required=True)
    parser.add_argument(
        "--split",
        choices=("train", "val", "test"),
        default="val",
    )
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    prediction_rows = read_keyed_csv(args.predictions)
    subject_ids = load_split_subjects(args.split_file, args.split)

    def load_ground_truth(subject_id: str, side: str) -> np.ndarray:
        return load_landmark_csv(
            args.landmark_dir
            / f"{subject_id}_{side}_ear_landmarks.csv"
        )

    rows = attach_ground_truth_rows(
        prediction_rows,
        load_ground_truth,
        subject_ids=subject_ids,
    )
    if args.output.exists():
        print(
            f"Warning: overwriting existing file: {args.output}",
            file=sys.stderr,
        )
    temporary_output = args.output.with_name(args.output.name + ".tmp")
    try:
        write_labelled_rows(rows, temporary_output)
        temporary_output.replace(args.output)
    finally:
        temporary_output.unlink(missing_ok=True)

    summary = {
        "purpose": "validation_only_fusion_tuning",
        "ground_truth_used": True,
        "split": args.split,
        "n_subjects": len(subject_ids),
        "n_ears": len({(row["subject_id"], row["side"]) for row in rows}),
        "n_landmarks": len(rows),
        "output_csv": str(args.output.resolve()),
    }
    print(json.dumps(summary, indent=2))
    return 0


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
            raise ValueError(
                f"prediction ear {ear_key} must contain landmark indices "
                "0..84 exactly"
            )


if __name__ == "__main__":
    raise SystemExit(main())
