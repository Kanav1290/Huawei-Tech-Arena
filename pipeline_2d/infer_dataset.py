"""Dataset-level label-free inference for the 2D landmark model."""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Sequence
from pathlib import Path

from pipeline_2d.infer_mesh import (
    discover_mesh_paths,
    predict_mesh_dataset_rows,
)
from pipeline_2d.inference import load_inference_bundle
from pipeline_2d.prediction_io import write_prediction_rows


def parse_args(
    argv: Sequence[str] | None = None,
) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Predict label-free pinna X/Z landmarks for a "
            "directory of 3D meshes."
        )
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        required=True,
        help="Trained U-Net checkpoint.",
    )
    parser.add_argument(
        "--mesh-dir",
        type=Path,
        required=True,
        help="Directory containing input PLY meshes.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Destination combined prediction-only CSV.",
    )
    parser.add_argument(
        "--side",
        choices=("left", "right", "both"),
        default="both",
        help="Ear side to predict.",
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "mps", "cuda"),
        default="cpu",
        help="PyTorch inference device.",
    )
    parser.add_argument(
        "--model-name",
        default="residual_unet_2d",
        help="Model identifier stored in prediction rows.",
    )

    return parser.parse_args(argv)


def main(
    argv: Sequence[str] | None = None,
) -> int:
    args = parse_args(argv)
    started = time.perf_counter()

    mesh_paths = discover_mesh_paths(args.mesh_dir)

    if args.output.exists():
        print(
            f"Warning: overwriting existing file: {args.output}",
            file=sys.stderr,
        )

    bundle = load_inference_bundle(
        checkpoint_path=args.checkpoint,
        device=args.device,
    )

    rows = predict_mesh_dataset_rows(
        bundle=bundle,
        mesh_paths=mesh_paths,
        side=args.side,
        model_name=args.model_name,
    )

    if not rows:
        raise RuntimeError(
            "batch inference produced no prediction rows"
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
    predicted_ears = {
        (row["subject_id"], row["side"])
        for row in rows
    }
    confidence = [
        float(row["confidence"])
        for row in rows
    ]

    summary = {
        "mesh_directory": str(args.mesh_dir.resolve()),
        "n_meshes": len(mesh_paths),
        "sides": predicted_sides,
        "n_ears": len(predicted_ears),
        "n_rows": len(rows),
        "model_name": args.model_name,
        "device": str(bundle.device),
        "checkpoint": str(bundle.checkpoint_path),
        "checkpoint_epoch": bundle.epoch,
        "output_csv": str(args.output.resolve()),
        "confidence": {
            "min": min(confidence),
            "mean": sum(confidence) / len(confidence),
            "max": max(confidence),
        },
        "elapsed_seconds": time.perf_counter() - started,
    }

    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
