from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn

from Example_notebook_data.src.projection_dataset import (
    EarSide,
    ProjectionDatasetContract,
    build_projection_input,
)
from pipeline_2d.heatmaps import decode_heatmaps
from pipeline_2d.model import PinnaHeatmapNet
from pipeline_2d.prediction_io import build_prediction_rows


@dataclass(frozen=True)
class InferenceBundle:
    model: nn.Module
    contract: ProjectionDatasetContract
    device: torch.device
    checkpoint_path: Path
    epoch: int | None
    best_val_xz_mm: float | None


def resolve_device(
    requested_device: str | torch.device = "auto",
) -> torch.device:
    if str(requested_device) == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")

        mps_backend = getattr(torch.backends, "mps", None)
        if mps_backend is not None and mps_backend.is_available():
            return torch.device("mps")

        return torch.device("cpu")

    device = torch.device(requested_device)

    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")

    if device.type == "mps":
        mps_backend = getattr(torch.backends, "mps", None)
        if mps_backend is None or not mps_backend.is_available():
            raise RuntimeError("MPS was requested but is not available")

    return device


def load_inference_bundle(
    checkpoint_path: str | Path,
    device: str | torch.device = "auto",
) -> InferenceBundle:
    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"checkpoint does not exist: {checkpoint_path}"
        )

    resolved_device = resolve_device(device)
    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False,
    )

    if not isinstance(checkpoint, dict):
        raise TypeError("checkpoint must contain a dictionary")

    required_fields = {
        "model_state",
        "model_config",
        "contract",
    }
    missing_fields = sorted(required_fields - checkpoint.keys())
    if missing_fields:
        raise ValueError(
            f"checkpoint is missing required fields: {missing_fields}"
        )

    contract = ProjectionDatasetContract.from_dict(
        checkpoint["contract"]
    )
    model = PinnaHeatmapNet(**checkpoint["model_config"])

    if model.in_channels != len(contract.channels):
        raise ValueError(
            "model input channels do not match the projection contract"
        )
    if model.n_landmarks != contract.landmark_count:
        raise ValueError(
            "model landmark count does not match the projection contract"
        )

    model.load_state_dict(
        checkpoint["model_state"],
        strict=True,
    )
    model.to(resolved_device)
    model.eval()

    epoch = checkpoint.get("epoch")
    best_val_xz_mm = checkpoint.get("best_val_xz_mm")

    return InferenceBundle(
        model=model,
        contract=contract,
        device=resolved_device,
        checkpoint_path=checkpoint_path.resolve(),
        epoch=int(epoch) if epoch is not None else None,
        best_val_xz_mm=(
            float(best_val_xz_mm)
            if best_val_xz_mm is not None
            else None
        ),
    )


def predict_projection_image(
    model: nn.Module,
    image: np.ndarray,
    contract: ProjectionDatasetContract,
    device: str | torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    image = np.asarray(image)
    expected_image_shape = (
        len(contract.channels),
        *contract.image_size,
    )

    if image.shape != expected_image_shape:
        raise ValueError(
            f"image must have shape {expected_image_shape}, "
            f"got {image.shape}"
        )

    if not np.isfinite(image).all():
        raise ValueError("image must contain only finite values")

    input_tensor = torch.from_numpy(
        np.ascontiguousarray(image, dtype=np.float32)
    )
    input_tensor = input_tensor.unsqueeze(0).to(device)

    model.eval()
    with torch.inference_mode():
        outputs = model(input_tensor)

        if not isinstance(outputs, dict) or "main" not in outputs:
            raise ValueError("model output must contain a 'main' heatmap")

        logits = outputs["main"]
        expected_logits_shape = (
            1,
            contract.landmark_count,
            *contract.image_size,
        )
        if tuple(logits.shape) != expected_logits_shape:
            raise ValueError(
                f"main heatmap must have shape {expected_logits_shape}, "
                f"got {tuple(logits.shape)}"
            )

        predicted_pixels, confidence = decode_heatmaps(logits)

    return (
        predicted_pixels[0].cpu().numpy().astype(np.float32, copy=False),
        confidence[0].cpu().numpy().astype(np.float32, copy=False),
    )


def predict_ear_rows(
    bundle: InferenceBundle,
    vertices: np.ndarray,
    subject_id: str,
    side: EarSide,
    model_name: str = "residual_unet_2d",
) -> list[dict]:
    projection_input = build_projection_input(
        vertices=vertices,
        side=side,
        contract=bundle.contract,
    )

    predicted_pixels, confidence = predict_projection_image(
        model=bundle.model,
        image=projection_input.image,
        contract=bundle.contract,
        device=bundle.device,
    )

    return build_prediction_rows(
        subject_id=subject_id,
        side=side,
        model_name=model_name,
        predicted_pixels=predicted_pixels,
        confidence=confidence,
        contract=bundle.contract,
    )