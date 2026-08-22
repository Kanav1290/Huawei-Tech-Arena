from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from Example_notebook_data.src.projection_dataset import ProjectionDatasetContract
from pipeline_2d.data import Pinna2DDataset
from pipeline_2d.heatmaps import decode_heatmaps
from pipeline_2d.losses import landmark_loss
from pipeline_2d.model import PinnaHeatmapNet


PROJECT_DIR = Path(os.path.expanduser(os.environ.get("HUAWEI_PROJECT_DIR", "~/Huawei")))


def main() -> None:
    parser = argparse.ArgumentParser(description="Run one 2D forward/backward GPU step.")
    parser.add_argument(
        "--data-root",
        type=Path,
        default=PROJECT_DIR / "Data" / "processed_2d",
    )
    parser.add_argument("--width", type=int, default=32)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("the smoke test requires an allocated CUDA GPU")
    device = torch.device("cuda")
    contract = ProjectionDatasetContract.load_json(args.data_root / "contract.json")
    dataset = Pinna2DDataset(args.data_root, "train", contract, augment=True)
    batch = next(iter(DataLoader(dataset, batch_size=1, shuffle=False)))
    image = batch["image"].to(device)
    pixels = batch["landmark_pixels"].to(device)
    model = PinnaHeatmapNet(width=args.width).to(device)

    with torch.autocast(device_type="cuda", dtype=torch.float16):
        outputs = model(image)
        loss, components = landmark_loss(outputs, pixels)
    if outputs["main"].shape != (
        1,
        contract.landmark_count,
        *contract.image_size,
    ):
        raise RuntimeError(f"unexpected output shape: {outputs['main'].shape}")
    if not torch.isfinite(loss):
        raise RuntimeError("loss is not finite")
    loss.backward()
    predicted, confidence = decode_heatmaps(outputs["main"])
    if predicted.shape != (1, contract.landmark_count, 2):
        raise RuntimeError(f"unexpected decoded shape: {predicted.shape}")

    summary = {
        "device": torch.cuda.get_device_name(0),
        "model_parameters": sum(parameter.numel() for parameter in model.parameters()),
        "input_shape": list(image.shape),
        "main_output_shape": list(outputs["main"].shape),
        "aux_output_shape": list(outputs["aux_quarter"].shape),
        "loss": float(loss.detach()),
        "loss_components": {
            key: float(value) for key, value in components.items()
        },
        "decoded_shape": list(predicted.shape),
        "mean_initial_confidence": float(confidence.mean()),
        "peak_gpu_memory_gb": torch.cuda.max_memory_allocated() / 1024**3,
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
