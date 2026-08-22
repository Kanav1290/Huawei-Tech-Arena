from __future__ import annotations

import importlib
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import torch

from pipeline_2d.prediction_3d_io import build_3d_prediction_rows
from ptv3_finetune_pipeline.inference import sample_model_points
from ptv3_finetune_pipeline.preprocessing import (
    EarSide,
    PreparedEar,
    Ptv3PreprocessConfig,
    load_mesh_features,
    prepare_ear_features,
    restore_predictions_to_mesh_frame,
)


PredictionSide = Literal["left", "right", "both"]
PointnetPreprocessConfig = Ptv3PreprocessConfig
CONTOUR_SIZES = {
    "outer_helix": 25,
    "concha": 30,
    "inner_helix": 20,
    "sup_antihelix": 10,
}


@dataclass(frozen=True)
class PointnetInferenceBundle:
    model: torch.nn.Module
    device: torch.device
    checkpoint_path: Path
    epoch: int | None
    val_med_mm: float | None
    n_sample: int
    heatmap_temperature: float


def resolve_pointnet_device(
    device: str | torch.device = "auto",
) -> torch.device:
    if isinstance(device, torch.device):
        resolved = device
    elif device == "auto":
        if not torch.cuda.is_available():
            raise RuntimeError(
                "PointNet++ deployment requires CUDA because pointnet2_ops "
                "uses compiled CUDA kernels"
            )
        resolved = torch.device("cuda")
    else:
        resolved = torch.device(device)
    if resolved.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    if resolved.type not in ("cuda", "cpu"):
        raise ValueError(
            "PointNet++ device must be 'cuda', 'cpu', or 'auto', "
            f"got {resolved}"
        )
    return resolved


def load_pointnet_inference_bundle(
    checkpoint_path: str | Path,
    device: str | torch.device = "auto",
) -> PointnetInferenceBundle:
    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"PointNet++ checkpoint does not exist: {checkpoint_path}"
        )
    resolved_device = resolve_pointnet_device(device)
    checkpoint = torch.load(
        checkpoint_path,
        map_location=resolved_device,
        weights_only=False,
    )
    args = checkpoint.get("args", {})
    if not isinstance(args, dict):
        raise ValueError("PointNet++ checkpoint 'args' must be a dictionary")
    backbone = args.get("backbone", "pointnet2")
    if backbone != "pointnet2":
        raise ValueError(
            "deployment adapter expects backbone='pointnet2', "
            f"got {backbone!r}"
        )
    if "model_state" not in checkpoint:
        raise ValueError("PointNet++ checkpoint is missing 'model_state'")

    model_module = importlib.import_module("pipeline.model")
    model_class = model_module.PinnaLandmarkNet
    n_sample = int(args.get("n_sample", 8192))
    heatmap_temperature = 10.0
    model = model_class(
        n_sample=n_sample,
        heatmap_temp=heatmap_temperature,
    ).to(resolved_device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    return PointnetInferenceBundle(
        model=model,
        device=resolved_device,
        checkpoint_path=checkpoint_path.resolve(),
        epoch=checkpoint.get("epoch"),
        val_med_mm=(
            float(checkpoint["val_med"])
            if checkpoint.get("val_med") is not None
            else None
        ),
        n_sample=n_sample,
        heatmap_temperature=heatmap_temperature,
    )


@torch.inference_mode()
def predict_prepared_ear(
    bundle: PointnetInferenceBundle,
    prepared: PreparedEar,
) -> tuple[np.ndarray, np.ndarray]:
    points = torch.from_numpy(prepared.points).unsqueeze(0).to(bundle.device)
    sampled = sample_model_points(points, bundle.n_sample)
    prediction_by_contour, heatmaps_by_contour = bundle.model(sampled)

    normalized_parts = []
    confidence_parts = []
    for contour, expected_count in CONTOUR_SIZES.items():
        if contour not in prediction_by_contour:
            raise ValueError(
                f"PointNet++ output is missing contour {contour!r}"
            )
        prediction = prediction_by_contour[contour]
        logits = heatmaps_by_contour.get(contour)
        if prediction.shape != (1, expected_count, 3):
            raise ValueError(
                f"PointNet++ {contour} prediction must have shape "
                f"(1, {expected_count}, 3), got {tuple(prediction.shape)}"
            )
        if logits is None or logits.shape[:2] != (1, expected_count):
            actual = None if logits is None else tuple(logits.shape)
            raise ValueError(
                f"PointNet++ {contour} heatmap has invalid shape {actual}"
            )
        normalized_parts.append(prediction[0].detach().cpu().numpy())
        weights = torch.softmax(
            logits * bundle.heatmap_temperature,
            dim=2,
        )
        confidence_parts.append(weights.amax(dim=2)[0].cpu().numpy())

    normalized_xyz = np.concatenate(normalized_parts, axis=0)
    confidence = np.concatenate(confidence_parts, axis=0)
    predicted_xyz_mm = restore_predictions_to_mesh_frame(
        normalized_xyz,
        prepared,
    )
    return predicted_xyz_mm, confidence


def predict_pointnet_mesh_rows(
    bundle: PointnetInferenceBundle,
    mesh_path: str | Path,
    subject_id: str,
    side: PredictionSide = "both",
    model_name: str = "pointnet2",
    preprocess_config: PointnetPreprocessConfig | None = None,
) -> list[dict]:
    if side == "both":
        requested_sides: tuple[EarSide, ...] = ("left", "right")
    elif side in ("left", "right"):
        requested_sides = (side,)
    else:
        raise ValueError(
            f"side must be 'left', 'right', or 'both', got {side!r}"
        )
    if not isinstance(subject_id, str) or not subject_id.strip():
        raise ValueError("subject_id must be a non-empty string")

    config = preprocess_config or PointnetPreprocessConfig()
    mesh_features = load_mesh_features(
        mesh_path,
        curvature_radius_mm=config.curvature_radius_mm,
    )
    rows = []
    for ear_side in requested_sides:
        prepared = prepare_ear_features(
            mesh_features,
            subject_id=subject_id,
            side=ear_side,
            config=config,
        )
        prediction, confidence = predict_prepared_ear(bundle, prepared)
        rows.extend(
            build_3d_prediction_rows(
                subject_id=subject_id,
                side=ear_side,
                predicted_xyz_mm=prediction,
                confidence=confidence,
                model_name=model_name,
            )
        )
    return rows


def predict_pointnet_dataset_rows(
    bundle: PointnetInferenceBundle,
    mesh_paths: list[str | Path],
    side: PredictionSide = "both",
    model_name: str = "pointnet2",
    preprocess_config: PointnetPreprocessConfig | None = None,
) -> list[dict]:
    ordered_paths = sorted(
        (Path(path) for path in mesh_paths),
        key=lambda path: path.stem,
    )
    rows = []
    for mesh_path in ordered_paths:
        rows.extend(
            predict_pointnet_mesh_rows(
                bundle=bundle,
                mesh_path=mesh_path,
                subject_id=mesh_path.stem,
                side=side,
                model_name=model_name,
                preprocess_config=preprocess_config,
            )
        )
    return rows
