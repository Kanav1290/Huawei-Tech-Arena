from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Literal

import numpy as np
import trimesh

from pipeline_2d.inference import (
    InferenceBundle,
    load_inference_bundle,
    predict_ear_rows,
)
from pipeline_2d.prediction_io import write_prediction_rows


PredictionSide = Literal["left", "right", "both"]


def discover_mesh_paths(
    mesh_directory: str | Path,
) -> list[Path]:
    mesh_directory = Path(mesh_directory)

    if not mesh_directory.exists():
        raise FileNotFoundError(
            f"mesh directory does not exist: {mesh_directory}"
        )

    mesh_paths = [
        path
        for path in mesh_directory.glob("*.ply")
        if path.is_file()
    ]

    if not mesh_paths:
        raise FileNotFoundError(
            "no .ply mesh files found in directory: "
            f"{mesh_directory}"
        )

    return sorted(
        mesh_paths,
        key=lambda path: path.stem,
    )


def load_mesh_vertices(mesh_path: str | Path) -> np.ndarray:
    mesh_path = Path(mesh_path)
    if not mesh_path.is_file():
        raise FileNotFoundError(f"mesh does not exist: {mesh_path}")

    mesh = trimesh.load_mesh(mesh_path, process=False)
    if not isinstance(mesh, trimesh.Trimesh):
        raise TypeError(
            f"expected a Trimesh, got {type(mesh).__name__}: {mesh_path}"
        )

    vertices = np.asarray(mesh.vertices, dtype=float)
    if vertices.ndim != 2 or vertices.shape[1] != 3 or len(vertices) == 0:
        raise ValueError(
            f"mesh vertices must have shape (N, 3), got {vertices.shape}"
        )

    if not np.isfinite(vertices).all():
        raise ValueError(f"mesh contains non-finite vertices: {mesh_path}")

    return vertices


def predict_mesh_rows(
    bundle: InferenceBundle,
    mesh_path: str | Path,
    subject_id: str,
    side: PredictionSide = "both",
    model_name: str = "residual_unet_2d",
) -> list[dict]:
    if side == "both":
        requested_sides = ("left", "right")
    elif side in ("left", "right"):
        requested_sides = (side,)
    else:
        raise ValueError(
            f"side must be 'left', 'right', or 'both', got {side!r}"
        )

    if not isinstance(subject_id, str) or not subject_id.strip():
        raise ValueError("subject_id must be a non-empty string")

    vertices = load_mesh_vertices(mesh_path)
    rows = []

    for ear_side in requested_sides:
        rows.extend(
            predict_ear_rows(
                bundle=bundle,
                vertices=vertices,
                subject_id=subject_id,
                side=ear_side,
                model_name=model_name,
            )
        )

    return rows


def predict_mesh_dataset_rows(
    bundle: InferenceBundle,
    mesh_paths: Sequence[str | Path],
    side: PredictionSide = "both",
    model_name: str = "residual_unet_2d",
) -> list[dict]:
    ordered_mesh_paths = sorted(
        (Path(mesh_path) for mesh_path in mesh_paths),
        key=lambda mesh_path: mesh_path.stem,
    )

    rows = []

    for mesh_path in ordered_mesh_paths:
        rows.extend(
            predict_mesh_rows(
                bundle=bundle,
                mesh_path=mesh_path,
                subject_id=mesh_path.stem,
                side=side,
                model_name=model_name,
            )
        )

    return rows


def parse_args(
    argv: Sequence[str] | None = None,
) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Predict label-free pinna X/Z landmarks from a 3D mesh."
        )
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        required=True,
        help="Trained U-Net checkpoint.",
    )
    parser.add_argument(
        "--mesh",
        type=Path,
        required=True,
        help="Input PLY mesh.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Destination prediction-only CSV.",
    )
    parser.add_argument(
        "--subject-id",
        default=None,
        help="Subject identifier; defaults to the mesh filename stem.",
    )
    parser.add_argument(
        "--side",
        choices=("left", "right", "both"),
        default="both",
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "mps", "cuda"),
        default="cpu",
    )
    parser.add_argument(
        "--model-name",
        default="residual_unet_2d",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    started = time.perf_counter()

    bundle = load_inference_bundle(
        checkpoint_path=args.checkpoint,
        device=args.device,
    )
    subject_id = args.subject_id or args.mesh.stem

    rows = predict_mesh_rows(
        bundle=bundle,
        mesh_path=args.mesh,
        subject_id=subject_id,
        side=args.side,
        model_name=args.model_name,
    )

    if args.output.exists():
        print(
            f"Warning: overwriting existing file: {args.output}",
            file=sys.stderr,
        )

    temporary_output = args.output.with_name(
        args.output.name + ".tmp"
    )
    try:
        write_prediction_rows(rows, temporary_output)
        temporary_output.replace(args.output)
    finally:
        temporary_output.unlink(missing_ok=True)

    predicted_sides = list(
        dict.fromkeys(row["side"] for row in rows)
    )
    confidence = np.asarray(
        [row["confidence"] for row in rows],
        dtype=float,
    )

    summary = {
        "subject_id": subject_id,
        "sides": predicted_sides,
        "n_ears": len(predicted_sides),
        "n_rows": len(rows),
        "model_name": args.model_name,
        "device": str(bundle.device),
        "checkpoint": str(bundle.checkpoint_path),
        "checkpoint_epoch": bundle.epoch,
        "output_csv": str(args.output.resolve()),
        "confidence": {
            "min": float(confidence.min()),
            "mean": float(confidence.mean()),
            "max": float(confidence.max()),
        },
        "elapsed_seconds": time.perf_counter() - started,
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())