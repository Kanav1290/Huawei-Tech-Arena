"""One-command label-free inference for the three-model ensemble."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import shlex
import shutil
import subprocess
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path


LANDMARK_COUNT = 85
DEFAULT_SOURCE_ROOT = Path(__file__).resolve().parents[1]
CONTOURS = ("outer_helix", "concha", "inner_helix", "sup_antihelix")


@dataclass(frozen=True)
class EnsembleInferenceConfig:
    mesh_dir: Path
    pointnet_checkpoint: Path
    ptv3_checkpoint: Path
    unet_checkpoint: Path
    weights: Path
    output: Path
    work_dir: Path
    summary: Path
    source_root: Path
    pointnet_python: Path
    ptv3_python: Path
    unet_python: Path
    fusion_python: Path
    side: str = "both"
    pointnet_device: str = "cuda"
    ptv3_device: str = "cuda"
    unet_device: str = "auto"
    pad_mm: float = 5.0
    pre_sample_count: int = 32768
    min_crop_points: int = 256
    curvature_radius_mm: float = 2.0
    seed: int = 42


@dataclass(frozen=True)
class InferenceStage:
    name: str
    command: tuple[str, ...]
    output: Path


StageRunner = Callable[[InferenceStage, Path, Mapping[str, str]], None]


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run PointNet++, PTv3, and U-Net inference, then apply frozen "
            "three-model fusion. No landmark labels are read."
        )
    )
    parser.add_argument("--mesh-dir", type=Path, required=True)
    parser.add_argument("--pointnet-checkpoint", type=Path, required=True)
    parser.add_argument("--ptv3-checkpoint", type=Path, required=True)
    parser.add_argument("--unet-checkpoint", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--work-dir",
        type=Path,
        default=None,
        help=(
            "Directory for the three model prediction CSVs. Defaults to "
            "<output-stem>_inputs beside the final output."
        ),
    )
    parser.add_argument(
        "--summary",
        type=Path,
        default=None,
        help="Run-summary JSON path. Defaults beside the final output.",
    )
    parser.add_argument(
        "--source-root",
        type=Path,
        default=DEFAULT_SOURCE_ROOT,
        help="Directory containing pipeline, pipeline_2d, and PTv3 packages.",
    )
    parser.add_argument(
        "--pointnet-python",
        default=os.environ.get("PINNA_POINTNET_PYTHON", sys.executable),
    )
    parser.add_argument(
        "--ptv3-python",
        default=os.environ.get("PINNA_PTV3_PYTHON", sys.executable),
    )
    parser.add_argument(
        "--unet-python",
        default=os.environ.get("PINNA_UNET_PYTHON", sys.executable),
    )
    parser.add_argument(
        "--fusion-python",
        default=os.environ.get("PINNA_FUSION_PYTHON"),
        help="Defaults to --unet-python, whose environment already has NumPy.",
    )
    parser.add_argument(
        "--side",
        choices=("left", "right", "both"),
        default="both",
    )
    parser.add_argument(
        "--pointnet-device",
        choices=("auto", "cuda", "cpu"),
        default="cuda",
    )
    parser.add_argument(
        "--ptv3-device",
        choices=("auto", "cuda", "cpu"),
        default="cuda",
    )
    parser.add_argument(
        "--unet-device",
        choices=("auto", "cuda", "mps", "cpu"),
        default="auto",
    )
    parser.add_argument("--pad-mm", type=float, default=5.0)
    parser.add_argument("--pre-sample-count", type=int, default=32768)
    parser.add_argument("--min-crop-points", type=int, default=256)
    parser.add_argument("--curvature-radius-mm", type=float, default=2.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate inputs and print the execution plan without running it.",
    )
    return parser.parse_args(argv)


def config_from_args(args: argparse.Namespace) -> EnsembleInferenceConfig:
    output = _absolute(args.output)
    work_dir = _absolute(
        args.work_dir
        if args.work_dir is not None
        else output.with_name(f"{output.stem}_inputs")
    )
    summary = _absolute(
        args.summary
        if args.summary is not None
        else output.with_name(f"{output.stem}_summary.json")
    )
    unet_python = _resolve_python(args.unet_python)
    fusion_python = _resolve_python(args.fusion_python or args.unet_python)
    return EnsembleInferenceConfig(
        mesh_dir=_absolute(args.mesh_dir),
        pointnet_checkpoint=_absolute(args.pointnet_checkpoint),
        ptv3_checkpoint=_absolute(args.ptv3_checkpoint),
        unet_checkpoint=_absolute(args.unet_checkpoint),
        weights=_absolute(args.weights),
        output=output,
        work_dir=work_dir,
        summary=summary,
        source_root=_absolute(args.source_root),
        pointnet_python=_resolve_python(args.pointnet_python),
        ptv3_python=_resolve_python(args.ptv3_python),
        unet_python=unet_python,
        fusion_python=fusion_python,
        side=args.side,
        pointnet_device=args.pointnet_device,
        ptv3_device=args.ptv3_device,
        unet_device=args.unet_device,
        pad_mm=args.pad_mm,
        pre_sample_count=args.pre_sample_count,
        min_crop_points=args.min_crop_points,
        curvature_radius_mm=args.curvature_radius_mm,
        seed=args.seed,
    )


def build_inference_stages(
    config: EnsembleInferenceConfig,
) -> tuple[InferenceStage, ...]:
    pointnet_output = config.work_dir / "pointnet_predictions.csv"
    ptv3_output = config.work_dir / "ptv3_predictions.csv"
    unet_output = config.work_dir / "unet_xz_predictions.csv"
    fusion_candidate = _fusion_candidate_path(config.output)
    common_3d = (
        "--mesh-dir",
        str(config.mesh_dir),
        "--side",
        config.side,
        "--pad-mm",
        str(config.pad_mm),
        "--pre-sample-count",
        str(config.pre_sample_count),
        "--min-crop-points",
        str(config.min_crop_points),
        "--curvature-radius-mm",
        str(config.curvature_radius_mm),
        "--seed",
        str(config.seed),
    )
    return (
        InferenceStage(
            name="pointnet2",
            command=(
                str(config.pointnet_python),
                "-m",
                "pipeline.infer_dataset",
                "--checkpoint",
                str(config.pointnet_checkpoint),
                "--output",
                str(pointnet_output),
                "--device",
                config.pointnet_device,
                *common_3d,
            ),
            output=pointnet_output,
        ),
        InferenceStage(
            name="ptv3",
            command=(
                str(config.ptv3_python),
                "-m",
                "ptv3_finetune_pipeline.infer_dataset",
                "--checkpoint",
                str(config.ptv3_checkpoint),
                "--output",
                str(ptv3_output),
                "--device",
                config.ptv3_device,
                *common_3d,
            ),
            output=ptv3_output,
        ),
        InferenceStage(
            name="unet",
            command=(
                str(config.unet_python),
                "-m",
                "pipeline_2d.infer_dataset",
                "--checkpoint",
                str(config.unet_checkpoint),
                "--mesh-dir",
                str(config.mesh_dir),
                "--output",
                str(unet_output),
                "--side",
                config.side,
                "--device",
                config.unet_device,
            ),
            output=unet_output,
        ),
        InferenceStage(
            name="fusion",
            command=(
                str(config.fusion_python),
                "-m",
                "pipeline_2d.ensemble_three",
                "apply",
                "--pointnet",
                str(pointnet_output),
                "--ptv3",
                str(ptv3_output),
                "--unet",
                str(unet_output),
                "--weights",
                str(config.weights),
                "--output",
                str(fusion_candidate),
            ),
            output=fusion_candidate,
        ),
    )


def run_ensemble_inference(
    config: EnsembleInferenceConfig,
    *,
    runner: StageRunner | None = None,
    dry_run: bool = False,
) -> dict:
    mesh_paths = validate_inference_config(config)
    stages = build_inference_stages(config)
    plan = {
        "schema_version": 1,
        "pipeline": "pointnet2_ptv3_unet",
        "ground_truth_used": False,
        "dry_run": dry_run,
        "mesh_directory": str(config.mesh_dir),
        "n_meshes": len(mesh_paths),
        "side": config.side,
        "work_directory": str(config.work_dir),
        "output_csv": str(config.output),
        "summary_json": str(config.summary),
        "stages": [
            {
                "name": stage.name,
                "command": list(stage.command),
                "output": str(stage.output),
            }
            for stage in stages
        ],
    }
    if dry_run:
        return plan

    config.work_dir.mkdir(parents=True, exist_ok=True)
    config.output.parent.mkdir(parents=True, exist_ok=True)
    config.summary.parent.mkdir(parents=True, exist_ok=True)
    environment = _subprocess_environment(config.source_root)
    execute = runner or run_subprocess_stage
    started = time.perf_counter()
    stage_results = []
    for stage in stages:
        stage_started = time.perf_counter()
        execute(stage, config.source_root, environment)
        _require_nonempty_output(stage)
        stage_results.append({
            "name": stage.name,
            "elapsed_seconds": time.perf_counter() - stage_started,
            "output": str(stage.output),
        })

    output_summary = validate_ensemble_output(
        stages[-1].output,
        mesh_paths=mesh_paths,
        side=config.side,
    )
    if config.output.exists():
        print(
            f"Warning: replacing existing final output: {config.output}",
            file=sys.stderr,
        )
    stages[-1].output.replace(config.output)
    stage_results[-1]["output"] = str(config.output)
    summary = {
        **plan,
        "dry_run": False,
        "elapsed_seconds": time.perf_counter() - started,
        "stage_results": stage_results,
        "output_validation": output_summary,
    }
    _atomic_write_json(summary, config.summary)
    return summary


def validate_inference_config(
    config: EnsembleInferenceConfig,
) -> list[Path]:
    if not config.mesh_dir.is_dir():
        raise FileNotFoundError(
            f"mesh directory does not exist: {config.mesh_dir}"
        )
    mesh_paths = sorted(
        (path for path in config.mesh_dir.glob("*.ply") if path.is_file()),
        key=lambda path: path.stem,
    )
    if not mesh_paths:
        raise FileNotFoundError(
            f"no .ply mesh files found in directory: {config.mesh_dir}"
        )
    for label, path in (
        ("PointNet++ checkpoint", config.pointnet_checkpoint),
        ("PTv3 checkpoint", config.ptv3_checkpoint),
        ("U-Net checkpoint", config.unet_checkpoint),
        ("frozen weights", config.weights),
    ):
        if not path.is_file():
            raise FileNotFoundError(f"{label} does not exist: {path}")
    _validate_frozen_weights(config.weights)
    for label, executable in (
        ("PointNet++ Python", config.pointnet_python),
        ("PTv3 Python", config.ptv3_python),
        ("U-Net Python", config.unet_python),
        ("fusion Python", config.fusion_python),
    ):
        if not executable.is_file() or not os.access(executable, os.X_OK):
            raise FileNotFoundError(
                f"{label} is not an executable file: {executable}"
            )
    required_modules = (
        "pipeline/infer_dataset.py",
        "pipeline_2d/infer_dataset.py",
        "pipeline_2d/ensemble_three.py",
        "ptv3_finetune_pipeline/infer_dataset.py",
    )
    for relative_path in required_modules:
        module_path = config.source_root / relative_path
        if not module_path.is_file():
            raise FileNotFoundError(
                f"source root is missing required module: {module_path}"
            )
    if config.output in (
        config.pointnet_checkpoint,
        config.ptv3_checkpoint,
        config.unet_checkpoint,
        config.weights,
    ):
        raise ValueError("output path must not replace an input artifact")
    if config.summary == config.output:
        raise ValueError("summary and output paths must be different")
    generated_paths = {
        config.work_dir / "pointnet_predictions.csv",
        config.work_dir / "ptv3_predictions.csv",
        config.work_dir / "unet_xz_predictions.csv",
        _fusion_candidate_path(config.output),
    }
    if config.output in generated_paths:
        raise ValueError("final output path collides with an intermediate file")
    if config.summary in generated_paths:
        raise ValueError("summary path collides with an intermediate file")
    if config.side not in ("left", "right", "both"):
        raise ValueError(f"invalid inference side: {config.side!r}")
    if not math.isfinite(config.pad_mm) or config.pad_mm < 0:
        raise ValueError("pad_mm must be finite and non-negative")
    if config.pre_sample_count <= 0:
        raise ValueError("pre_sample_count must be positive")
    if config.min_crop_points <= 0:
        raise ValueError("min_crop_points must be positive")
    if (
        not math.isfinite(config.curvature_radius_mm)
        or config.curvature_radius_mm <= 0
    ):
        raise ValueError("curvature_radius_mm must be finite and positive")
    return mesh_paths


def validate_ensemble_output(
    output_path: str | Path,
    *,
    mesh_paths: Sequence[Path],
    side: str,
) -> dict:
    output_path = Path(output_path)
    if not output_path.is_file():
        raise FileNotFoundError(
            f"ensemble output was not created: {output_path}"
        )
    expected_sides = ("left", "right") if side == "both" else (side,)
    expected_keys = {
        (mesh_path.stem, ear_side, landmark_index)
        for mesh_path in mesh_paths
        for ear_side in expected_sides
        for landmark_index in range(LANDMARK_COUNT)
    }
    required_fields = {
        "subject_id",
        "side",
        "landmark_index",
        "model_name",
        "pred_x_mm",
        "pred_y_mm",
        "pred_z_mm",
    }
    actual_keys = set()
    with output_path.open(newline="", encoding="utf-8") as input_file:
        reader = csv.DictReader(input_file)
        fieldnames = reader.fieldnames or []
        missing_fields = sorted(required_fields.difference(fieldnames))
        if missing_fields:
            raise ValueError(
                f"ensemble output is missing fields: {missing_fields}"
            )
        ground_truth_fields = sorted(
            field for field in fieldnames if field.startswith("gt_")
        )
        if ground_truth_fields:
            raise ValueError(
                "label-free ensemble output must not contain ground-truth "
                f"fields: {ground_truth_fields}"
            )
        for row_number, row in enumerate(reader, start=2):
            try:
                landmark_index = int(row["landmark_index"])
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"invalid landmark_index on CSV row {row_number}"
                ) from exc
            key = (row["subject_id"], row["side"], landmark_index)
            if key in actual_keys:
                raise ValueError(f"duplicate ensemble prediction key: {key}")
            actual_keys.add(key)
            for field in ("pred_x_mm", "pred_y_mm", "pred_z_mm"):
                try:
                    value = float(row[field])
                except (TypeError, ValueError) as exc:
                    raise ValueError(
                        f"invalid {field} for ensemble key {key}"
                    ) from exc
                if not math.isfinite(value):
                    raise ValueError(
                        f"non-finite {field} for ensemble key {key}"
                    )
    if actual_keys != expected_keys:
        missing = sorted(expected_keys.difference(actual_keys))[:5]
        unexpected = sorted(actual_keys.difference(expected_keys))[:5]
        raise ValueError(
            "ensemble output keys do not match the requested meshes; "
            f"missing={missing}, unexpected={unexpected}"
        )
    return {
        "n_subjects": len({key[0] for key in actual_keys}),
        "n_ears": len({key[:2] for key in actual_keys}),
        "n_rows": len(actual_keys),
        "ground_truth_fields_present": False,
    }


def run_subprocess_stage(
    stage: InferenceStage,
    source_root: Path,
    environment: Mapping[str, str],
) -> None:
    print(f"\n=== {stage.name} ===", flush=True)
    print(shlex.join(stage.command), flush=True)
    subprocess.run(
        stage.command,
        cwd=source_root,
        env=dict(environment),
        check=True,
    )


def _subprocess_environment(source_root: Path) -> dict[str, str]:
    environment = os.environ.copy()
    existing = environment.get("PYTHONPATH")
    environment["PYTHONPATH"] = (
        str(source_root)
        if not existing
        else os.pathsep.join((str(source_root), existing))
    )
    environment["PYTHONDONTWRITEBYTECODE"] = "1"
    return environment


def _require_nonempty_output(stage: InferenceStage) -> None:
    if not stage.output.is_file() or stage.output.stat().st_size == 0:
        raise RuntimeError(
            f"{stage.name} stage did not create a non-empty output: "
            f"{stage.output}"
        )


def _validate_frozen_weights(weights_path: Path) -> None:
    try:
        with weights_path.open(encoding="utf-8") as weights_file:
            weights = json.load(weights_file)
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"frozen weights are not valid JSON: {weights_path}"
        ) from exc
    if not isinstance(weights, dict):
        raise ValueError("frozen weights must contain a JSON object")
    mode = weights.get("recommended_mode", weights.get("mode", "global"))
    if mode == "global":
        _validate_weight_block(weights.get("global"), "global")
        return
    if mode != "per_contour":
        raise ValueError(f"unsupported frozen weight mode: {mode!r}")
    per_contour = weights.get("per_contour")
    if not isinstance(per_contour, dict):
        raise ValueError("per_contour weights must contain a JSON object")
    missing = sorted(set(CONTOURS).difference(per_contour))
    if missing:
        raise ValueError(f"per_contour weights are missing: {missing}")
    for contour in CONTOURS:
        _validate_weight_block(
            per_contour[contour],
            f"per_contour.{contour}",
        )


def _validate_weight_block(value: object, location: str) -> None:
    if not isinstance(value, dict):
        raise ValueError(f"{location} weights must contain a JSON object")
    for axis, models in (
        ("x", ("pointnet", "ptv3", "unet")),
        ("y", ("pointnet", "ptv3")),
        ("z", ("pointnet", "ptv3", "unet")),
    ):
        axis_weights = value.get(axis)
        if not isinstance(axis_weights, dict):
            raise ValueError(f"{location}.{axis} weights must be an object")
        missing = sorted(set(models).difference(axis_weights))
        extra = sorted(set(axis_weights).difference(models))
        if missing or extra:
            raise ValueError(
                f"{location}.{axis} must contain exactly {models}; "
                f"missing={missing}, extra={extra}"
            )
        numeric = []
        for model in models:
            try:
                weight = float(axis_weights[model])
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"{location}.{axis}.{model} must be numeric"
                ) from exc
            if not math.isfinite(weight) or not 0.0 <= weight <= 1.0:
                raise ValueError(
                    f"{location}.{axis}.{model} must be in [0, 1]"
                )
            numeric.append(weight)
        if not math.isclose(sum(numeric), 1.0, abs_tol=1e-6):
            raise ValueError(f"{location}.{axis} weights must sum to 1")


def _fusion_candidate_path(output_path: Path) -> Path:
    return output_path.with_name(output_path.name + ".candidate")


def _resolve_python(value: str | Path) -> Path:
    raw = os.path.expanduser(str(value))
    if os.sep in raw:
        return Path(os.path.abspath(raw))
    resolved = shutil.which(raw)
    return Path(os.path.abspath(resolved)) if resolved else Path(raw)


def _absolute(path: str | Path) -> Path:
    return Path(path).expanduser().resolve()


def _atomic_write_json(value: dict, output_path: Path) -> None:
    temporary_path = output_path.with_name(output_path.name + ".tmp")
    try:
        with temporary_path.open("w", encoding="utf-8") as output_file:
            json.dump(value, output_file, indent=2)
            output_file.write("\n")
        temporary_path.replace(output_path)
    finally:
        temporary_path.unlink(missing_ok=True)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        config = config_from_args(args)
        summary = run_ensemble_inference(config, dry_run=args.dry_run)
    except (FileNotFoundError, RuntimeError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    except subprocess.CalledProcessError as exc:
        print(
            f"Error: ensemble stage failed with exit code {exc.returncode}",
            file=sys.stderr,
        )
        return exc.returncode or 1
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
