from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Sequence
from pathlib import Path

from pipeline_2d.infer_mesh import discover_mesh_paths
from ptv3_finetune_pipeline.inference import (
    load_ptv3_inference_bundle,
    predict_ptv3_dataset_rows,
)
from ptv3_finetune_pipeline.prediction_io import (
    write_ptv3_prediction_rows,
)
from ptv3_finetune_pipeline.preprocessing import Ptv3PreprocessConfig


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Predict label-free 3D pinna landmarks with a finetuned PTv3 model."
        )
    )
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--mesh-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--side",
        choices=("left", "right", "both"),
        default="both",
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cuda", "cpu"),
        default="auto",
    )
    parser.add_argument("--model-name", default="ptv3_finetune")
    parser.add_argument("--pad-mm", type=float, default=5.0)
    parser.add_argument("--pre-sample-count", type=int, default=32768)
    parser.add_argument("--min-crop-points", type=int, default=256)
    parser.add_argument("--curvature-radius-mm", type=float, default=2.0)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    started = time.perf_counter()
    mesh_paths = discover_mesh_paths(args.mesh_dir)
    if args.output.exists():
        print(
            f"Warning: overwriting existing file: {args.output}",
            file=sys.stderr,
        )

    preprocess_config = Ptv3PreprocessConfig(
        pad_mm=args.pad_mm,
        pre_sample_count=args.pre_sample_count,
        min_crop_points=args.min_crop_points,
        curvature_radius_mm=args.curvature_radius_mm,
        seed=args.seed,
    )
    bundle = load_ptv3_inference_bundle(
        checkpoint_path=args.checkpoint,
        device=args.device,
    )
    rows = predict_ptv3_dataset_rows(
        bundle=bundle,
        mesh_paths=mesh_paths,
        side=args.side,
        model_name=args.model_name,
        preprocess_config=preprocess_config,
    )
    if not rows:
        raise RuntimeError("PTv3 batch inference produced no prediction rows")

    temporary_output = args.output.with_name(args.output.name + ".tmp")
    try:
        write_ptv3_prediction_rows(rows, temporary_output)
        temporary_output.replace(args.output)
    finally:
        temporary_output.unlink(missing_ok=True)

    ear_keys = {(row["subject_id"], row["side"]) for row in rows}
    confidence = [float(row["confidence"]) for row in rows]
    summary = {
        "mesh_directory": str(args.mesh_dir.resolve()),
        "n_meshes": len(mesh_paths),
        "n_ears": len(ear_keys),
        "n_rows": len(rows),
        "model_name": args.model_name,
        "device": str(bundle.device),
        "checkpoint": str(bundle.checkpoint_path),
        "checkpoint_epoch": bundle.epoch,
        "checkpoint_val_med_mm": bundle.val_med_mm,
        "n_sample": bundle.n_sample,
        "pre_sample_count": preprocess_config.pre_sample_count,
        "right_ear_output_frame": "original mesh frame (Y reflection restored)",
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
