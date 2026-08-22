from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from Example_notebook_data.src.projection_dataset import ProjectionDatasetContract
from pipeline_2d.data import Pinna2DDataset
from pipeline_2d.heatmaps import decode_heatmaps
from pipeline_2d.model import PinnaHeatmapNet
from pipeline_2d.prediction_io import (
    append_prediction_rows,
    write_xz_predictions,
    xz_error_summary,
)


PROJECT_DIR = Path(os.path.expanduser(os.environ.get("HUAWEI_PROJECT_DIR", "~/Huawei")))


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate and export 2D X/Z predictions.")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=PROJECT_DIR / "checkpoints_2d" / "best_model.pt",
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=PROJECT_DIR / "Data" / "processed_2d",
    )
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--model-name", default="residual_unet_2d")
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    contract = ProjectionDatasetContract.from_dict(checkpoint["contract"])
    model = PinnaHeatmapNet(**checkpoint["model_config"]).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    dataset = Pinna2DDataset(args.data_root, args.split, contract, augment=False)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )
    rows = []
    with torch.no_grad():
        for batch in loader:
            image = batch["image"].to(device, non_blocking=True)
            predicted, confidence = decode_heatmaps(model(image)["main"])
            predicted = predicted.cpu().numpy()
            confidence = confidence.cpu().numpy()
            target_pixels = batch["landmark_pixels"].numpy()
            target_xz = batch["landmark_xz_mm"].numpy()
            for item in range(len(predicted)):
                append_prediction_rows(
                    rows,
                    batch["subject_id"][item],
                    batch["side"][item],
                    args.model_name,
                    predicted[item],
                    target_pixels[item],
                    target_xz[item],
                    confidence[item],
                    contract,
                )

    output_dir = args.output_dir or PROJECT_DIR / "Data" / "results_2d" / args.split
    output_dir.mkdir(parents=True, exist_ok=True)
    prediction_path = output_dir / "xz_predictions.csv"
    write_xz_predictions(rows, prediction_path)
    summary = xz_error_summary(rows)
    summary.update({
        "split": args.split,
        "n_ears": len(dataset),
        "checkpoint": str(args.checkpoint),
        "checkpoint_epoch": checkpoint["epoch"],
        "model_name": args.model_name,
        "prediction_csv": prediction_path.name,
    })
    with (output_dir / "results.json").open("w", encoding="utf-8") as output_file:
        json.dump(summary, output_file, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
