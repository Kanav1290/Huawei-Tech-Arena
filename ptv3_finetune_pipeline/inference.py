from __future__ import annotations

import importlib
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import torch

from ptv3_finetune_pipeline.prediction_io import build_ptv3_prediction_rows
from ptv3_finetune_pipeline.preprocessing import (
    EarSide,
    PreparedEar,
    Ptv3PreprocessConfig,
    load_mesh_features,
    prepare_ear_features,
    restore_predictions_to_mesh_frame,
)


PredictionSide = Literal["left", "right", "both"]
CONTOUR_SIZES = {
    "outer_helix": 25,
    "concha": 30,
    "inner_helix": 20,
    "sup_antihelix": 10,
}


@dataclass(frozen=True)
class Ptv3InferenceBundle:
    model: torch.nn.Module
    device: torch.device
    checkpoint_path: Path
    epoch: int | None
    val_med_mm: float | None
    n_sample: int
    heatmap_temperature: float


def resolve_ptv3_device(device: str | torch.device = "auto") -> torch.device:
    if isinstance(device, torch.device):
        resolved = device
    elif device == "auto":
        if not torch.cuda.is_available():
            raise RuntimeError(
                "PTv3 deployment requires a CUDA device because its "
                "farthest-point sampler and Pointcept dependencies are CUDA-based"
            )
        resolved = torch.device("cuda")
    else:
        resolved = torch.device(device)
    if resolved.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    if resolved.type not in ("cuda", "cpu"):
        raise ValueError(
            f"PTv3 device must be 'cuda', 'cpu', or 'auto', got {resolved}"
        )
    return resolved


def load_ptv3_inference_bundle(
    checkpoint_path: str | Path,
    device: str | torch.device = "auto",
) -> Ptv3InferenceBundle:
    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"PTv3 checkpoint does not exist: {checkpoint_path}"
        )
    resolved_device = resolve_ptv3_device(device)
    checkpoint = torch.load(
        checkpoint_path,
        map_location=resolved_device,
        weights_only=False,
    )
    args = checkpoint.get("args", {})
    if not isinstance(args, dict):
        raise ValueError("PTv3 checkpoint 'args' must be a dictionary")
    backbone = args.get("backbone", "ptv3_finetune")
    if backbone != "ptv3_finetune":
        raise ValueError(
            "deployment adapter expects backbone='ptv3_finetune', "
            f"got {backbone!r}"
        )
    if "model_state" not in checkpoint:
        raise ValueError("PTv3 checkpoint is missing 'model_state'")

    model_module = importlib.import_module(
        "ptv3_finetune_pipeline.model_ptv3_finetune"
    )
    model_class = model_module.PinnaLandmarkNetPTv3Finetune
    heatmap_temperature = float(args.get("heatmap_temp", 10.0))
    model = model_class(
        in_channels=4,
        heatmap_temp=heatmap_temperature,
        grid_size=float(args.get("ptv3_grid_size", 0.01)),
        drop_path=float(args.get("ptv3_drop_path", 0.1)),
    ).to(resolved_device)
    model.load_state_dict(checkpoint["model_state"])

    # Serialization-order shuffling is training augmentation, not deployment behaviour.
    # PTv3 stores independent shuffle flags on the backbone and pooling layers.
    for module in model.modules():
        if hasattr(module, "shuffle_orders"):
            module.shuffle_orders = False
    model.eval()

    return Ptv3InferenceBundle(
        model=model,
        device=resolved_device,
        checkpoint_path=checkpoint_path.resolve(),
        epoch=checkpoint.get("epoch"),
        val_med_mm=(
            float(checkpoint["val_med"])
            if checkpoint.get("val_med") is not None
            else None
        ),
        n_sample=int(args.get("n_sample", 8192)),
        heatmap_temperature=heatmap_temperature,
    )


def sample_model_points(
    points: torch.Tensor,
    n_sample: int,
) -> torch.Tensor:
    if points.ndim != 3 or points.shape[0] != 1 or points.shape[2] != 7:
        raise ValueError(
            f"points must have shape (1, N, 7), got {tuple(points.shape)}"
        )
    if n_sample <= 0:
        raise ValueError("n_sample must be positive")

    count = points.shape[1]
    if count == n_sample:
        return points
    if count < n_sample:
        repeats = torch.arange(
            n_sample - count,
            device=points.device,
        ) % count
        indices = torch.cat(
            [torch.arange(count, device=points.device), repeats]
        )
        return points[:, indices, :]
    if points.device.type != "cuda":
        raise RuntimeError(
            "PTv3 farthest-point sampling requires CUDA when N > n_sample"
        )

    try:
        pointnet2_utils = importlib.import_module(
            "pointnet2_ops.pointnet2_utils"
        )
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "pointnet2_ops is required for PTv3 CUDA farthest-point sampling"
        ) from exc

    xyz = points[:, :, :3].contiguous()
    indices = pointnet2_utils.furthest_point_sample(xyz, n_sample).long()
    expanded = indices.unsqueeze(-1).expand(-1, -1, points.shape[2])
    return torch.gather(points, 1, expanded)


@torch.inference_mode()
def predict_prepared_ear(
    bundle: Ptv3InferenceBundle,
    prepared: PreparedEar,
) -> tuple[np.ndarray, np.ndarray]:
    points = torch.from_numpy(prepared.points).unsqueeze(0).to(bundle.device)
    sampled = sample_model_points(points, bundle.n_sample)
    prediction_by_contour, heatmaps_by_contour = bundle.model(sampled)

    normalized_parts = []
    confidence_parts = []
    for contour, expected_count in CONTOUR_SIZES.items():
        if contour not in prediction_by_contour:
            raise ValueError(f"PTv3 output is missing contour {contour!r}")
        prediction = prediction_by_contour[contour]
        logits = heatmaps_by_contour.get(contour)
        if prediction.shape != (1, expected_count, 3):
            raise ValueError(
                f"PTv3 {contour} prediction must have shape "
                f"(1, {expected_count}, 3), got {tuple(prediction.shape)}"
            )
        if logits is None or logits.shape[:2] != (1, expected_count):
            actual = None if logits is None else tuple(logits.shape)
            raise ValueError(
                f"PTv3 {contour} heatmap has invalid shape {actual}"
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


def predict_ptv3_mesh_rows(
    bundle: Ptv3InferenceBundle,
    mesh_path: str | Path,
    subject_id: str,
    side: PredictionSide = "both",
    model_name: str = "ptv3_finetune",
    preprocess_config: Ptv3PreprocessConfig | None = None,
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
    config = preprocess_config or Ptv3PreprocessConfig()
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
            build_ptv3_prediction_rows(
                subject_id=subject_id,
                side=ear_side,
                predicted_xyz_mm=prediction,
                confidence=confidence,
                model_name=model_name,
            )
        )
    return rows


def predict_ptv3_dataset_rows(
    bundle: Ptv3InferenceBundle,
    mesh_paths: list[str | Path],
    side: PredictionSide = "both",
    model_name: str = "ptv3_finetune",
    preprocess_config: Ptv3PreprocessConfig | None = None,
) -> list[dict]:
    ordered_paths = sorted(
        (Path(path) for path in mesh_paths),
        key=lambda path: path.stem,
    )
    rows = []
    for mesh_path in ordered_paths:
        rows.extend(
            predict_ptv3_mesh_rows(
                bundle=bundle,
                mesh_path=mesh_path,
                subject_id=mesh_path.stem,
                side=side,
                model_name=model_name,
                preprocess_config=preprocess_config,
            )
        )
    return rows

