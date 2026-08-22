from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from Example_notebook_data.src.projection_dataset import ProjectionDatasetContract
from pipeline_2d.data import Pinna2DDataset
from pipeline_2d.heatmaps import decode_heatmaps
from pipeline_2d.losses import landmark_loss
from pipeline_2d.model import PinnaHeatmapNet


PROJECT_DIR = Path(os.path.expanduser(os.environ.get("HUAWEI_PROJECT_DIR", "~/Huawei")))


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda" and not args.no_amp
    print(f"Device: {device}; mixed precision: {use_amp}")

    contract = ProjectionDatasetContract.load_json(args.data_root / "contract.json")
    train_set = Pinna2DDataset(
        args.data_root,
        "train",
        contract,
        augment=True,
        max_shift=args.max_shift,
        depth_noise_std=args.depth_noise_std,
        mask_dropout=args.mask_dropout,
    )
    val_set = Pinna2DDataset(args.data_root, "val", contract, augment=False)
    loader_options = {
        "batch_size": args.batch_size,
        "num_workers": args.num_workers,
        "pin_memory": device.type == "cuda",
        "persistent_workers": args.num_workers > 0,
    }
    train_loader = DataLoader(
        train_set,
        shuffle=True,
        drop_last=True,
        **loader_options,
    )
    val_loader = DataLoader(val_set, shuffle=False, **loader_options)

    model = PinnaHeatmapNet(width=args.width).to(device)
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M")
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=args.epochs,
        eta_min=args.lr * 0.01,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    args.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    best_metric = math.inf
    bad_epochs = 0
    history = []

    for epoch in range(1, args.epochs + 1):
        started = time.time()
        train_metrics = train_epoch(
            model,
            train_loader,
            optimizer,
            scaler,
            device,
            use_amp,
            args,
        )
        val_metrics = evaluate_model(model, val_loader, device, contract)
        scheduler.step()
        record = {
            "epoch": epoch,
            "lr": optimizer.param_groups[0]["lr"],
            "seconds": time.time() - started,
            **{f"train_{key}": value for key, value in train_metrics.items()},
            **{f"val_{key}": value for key, value in val_metrics.items()},
        }
        history.append(record)
        improved = val_metrics["mean_xz_error_mm"] < best_metric - args.min_delta
        if improved:
            best_metric = val_metrics["mean_xz_error_mm"]
            bad_epochs = 0
            save_checkpoint(
                args.checkpoint_dir / "best_model.pt",
                model,
                optimizer,
                epoch,
                best_metric,
                args,
                contract,
            )
        else:
            bad_epochs += 1
        save_checkpoint(
            args.checkpoint_dir / "last_model.pt",
            model,
            optimizer,
            epoch,
            best_metric,
            args,
            contract,
        )
        with (args.checkpoint_dir / "history.json").open(
            "w", encoding="utf-8"
        ) as history_file:
            json.dump(history, history_file, indent=2)

        marker = " [saved best]" if improved else ""
        print(
            f"Epoch {epoch:3d}/{args.epochs} "
            f"loss={train_metrics['loss']:.4f} "
            f"val_XZ={val_metrics['mean_xz_error_mm']:.3f}mm "
            f"X={val_metrics['mean_abs_x_mm']:.3f} "
            f"Z={val_metrics['mean_abs_z_mm']:.3f} "
            f"lr={record['lr']:.2e} time={record['seconds']:.1f}s{marker}"
        )
        if bad_epochs >= args.patience:
            print(f"Early stopping after {bad_epochs} epochs without improvement.")
            break

    print(f"Best validation X/Z error: {best_metric:.3f} mm")
    print(f"Checkpoint: {args.checkpoint_dir / 'best_model.pt'}")
    print("The test split was not used during training or checkpoint selection.")


def parse_args():
    parser = argparse.ArgumentParser(description="Train the 2.5D X/Z landmark model.")
    parser.add_argument(
        "--data-root",
        type=Path,
        default=PROJECT_DIR / "Data" / "processed_2d",
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=PROJECT_DIR / "checkpoints_2d",
    )
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--width", type=int, default=32)
    parser.add_argument("--sigma", type=float, default=2.5)
    parser.add_argument("--coordinate-weight", type=float, default=10.0)
    parser.add_argument("--shape-weight", type=float, default=1.0)
    parser.add_argument("--auxiliary-weight", type=float, default=0.25)
    parser.add_argument("--temperature", type=float, default=0.1)
    parser.add_argument("--max-shift", type=int, default=8)
    parser.add_argument("--depth-noise-std", type=float, default=0.01)
    parser.add_argument("--mask-dropout", type=float, default=0.01)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--min-delta", type=float, default=0.002)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-amp", action="store_true")
    return parser.parse_args()


def train_epoch(model, loader, optimizer, scaler, device, use_amp, args) -> dict:
    model.train()
    totals = {"loss": 0.0, "heatmap": 0.0, "coordinate": 0.0, "shape": 0.0}
    batches = 0
    for batch in loader:
        image = batch["image"].to(device, non_blocking=True)
        pixels = batch["landmark_pixels"].to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            outputs = model(image)
            loss, components = landmark_loss(
                outputs,
                pixels,
                sigma=args.sigma,
                coordinate_weight=args.coordinate_weight,
                auxiliary_weight=args.auxiliary_weight,
                shape_weight=args.shape_weight,
                temperature=args.temperature,
            )
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        scaler.step(optimizer)
        scaler.update()
        totals["loss"] += float(loss.detach())
        for key in ("heatmap", "coordinate", "shape"):
            totals[key] += float(components[key])
        batches += 1
    return {key: value / max(batches, 1) for key, value in totals.items()}


@torch.no_grad()
def evaluate_model(model, loader, device, contract) -> dict:
    model.eval()
    residuals = []
    height, width = contract.image_size
    bbox_size = contract.bbox_max_array - contract.bbox_min_array
    mm_per_pixel = torch.tensor(
        [bbox_size[0] / (width - 1), bbox_size[2] / (height - 1)],
        device=device,
        dtype=torch.float32,
    )
    for batch in loader:
        image = batch["image"].to(device, non_blocking=True)
        target = batch["landmark_pixels"].to(device, non_blocking=True)
        predicted, _ = decode_heatmaps(model(image)["main"])
        residuals.append((predicted - target) * mm_per_pixel)
    residual = torch.cat(residuals, dim=0)
    distance = torch.linalg.vector_norm(residual, dim=-1)
    return {
        "mean_xz_error_mm": float(distance.mean().cpu()),
        "median_xz_error_mm": float(distance.median().cpu()),
        "mean_abs_x_mm": float(residual[..., 0].abs().mean().cpu()),
        "mean_abs_z_mm": float(residual[..., 1].abs().mean().cpu()),
    }


def save_checkpoint(path, model, optimizer, epoch, best_metric, args, contract) -> None:
    payload = {
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "epoch": epoch,
        "best_val_xz_mm": best_metric,
        "model_config": model.config(),
        "args": vars(args),
        "contract": contract.to_dict(),
    }
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = True


if __name__ == "__main__":
    main()
