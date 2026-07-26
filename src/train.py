"""
train.py

Full training loop for PinnaLandmarkNet with early stopping.
Uses a 170/15/15 train/val/test split -- test set is held out entirely
during training and only touched by evaluate.py at the end.

Usage:
    python3 train.py --epochs 200 --batch_size 6 --lr 1e-3
"""

import os
import json
import time
import argparse
import numpy as np
import torch
from torch.utils.data import DataLoader

from dataset import PinnaDataset, get_splits, fps_gpu_batch, CONTOUR_SLICES, collate_fn
# The losses are identical in model.py and model_ptv3.py; sourcing them from
# model_ptv3 keeps this import free of the pointnet2_ops CUDA extension, so a
# PTv3 run works on a machine that cannot build it. Each backbone class is
# imported lazily below, once we know which one was asked for.
from model_ptv3 import landmark_loss, contour_smoothness_loss, CONTOUR_SIZES
from heatmap_loss import heatmap_supervision_loss
from config import CKPT_DIR, SPLIT_FILE, get_device


# ------------------------------------------------------------------ #
# evaluation                                                            #
# ------------------------------------------------------------------ #
@torch.no_grad()
def evaluate(model, loader, device, n_sample):
    model.eval()
    total_dist  = 0.0
    total_count = 0

    for points, landmarks, centroids, scales in loader:
        points    = points.to(device)
        landmarks = landmarks.to(device)

        sampled = fps_gpu_batch(points, n_sample)
        pred_dict, _ = model(sampled)

        for name, sl in CONTOUR_SLICES.items():
            pred = pred_dict[name]
            gt   = landmarks[:, sl, :]
            dist = torch.norm(pred - gt, dim=-1)

            dist_mm = dist * scales.to(device)
            total_dist  += dist_mm.sum().item()
            total_count += dist_mm.numel()

    model.train()
    return total_dist / total_count


# ------------------------------------------------------------------ #
# early stopping tracker                                               #
# ------------------------------------------------------------------ #
class EarlyStopper:
    def __init__(self, patience_checks, min_delta):
        """
        patience_checks: number of consecutive validation checks without
                          improvement (of at least min_delta) before stopping
        min_delta:        minimum improvement (mm) to count as progress
        """
        self.patience_checks = patience_checks
        self.min_delta       = min_delta
        self.best            = float("inf")
        self.bad_checks      = 0

    def step(self, val_med):
        """Returns True if training should stop."""
        if val_med < self.best - self.min_delta:
            self.best       = val_med
            self.bad_checks = 0
        else:
            self.bad_checks += 1

        return self.bad_checks >= self.patience_checks


# ------------------------------------------------------------------ #
# main                                                                  #
# ------------------------------------------------------------------ #
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs",        type=int,   default=200)
    parser.add_argument("--batch_size",    type=int,   default=6)
    parser.add_argument("--lr",            type=float, default=1e-3)
    parser.add_argument("--weight_decay",  type=float, default=1e-4)
    parser.add_argument("--n_sample",      type=int,   default=8192)
    parser.add_argument("--smooth_weight",   type=float, default=0.05)
    parser.add_argument("--heatmap_weight",  type=float, default=0.1,
                        help="Weight for adaptive wing heatmap loss. "
                             "0 disables it entirely.")
    parser.add_argument("--heatmap_sigma",   type=float, default=0.05,
                        help="Gaussian sigma for target heatmaps, in unit-sphere "
                             "units. 0.05 ~= 3mm real-world at typical ear scale.")
    parser.add_argument("--val_every",     type=int,   default=5)
    parser.add_argument("--seed",          type=int,   default=42)
    parser.add_argument("--n_val",         type=int,   default=15)
    parser.add_argument("--n_test",        type=int,   default=15)
    parser.add_argument("--backbone",      type=str,   default="pointnet2",
                        choices=["pointnet2", "ptv3"],
                        help="Which backbone to use")
    parser.add_argument("--augment",       type=str,   default="mild",
                        choices=["mild", "strong"],
                        help="Training augmentation. 'strong' adds full 3D "
                             "rotation, anisotropic scale, translation, "
                             "feature jitter and occlusion.")
    parser.add_argument("--device",        type=str,   default="auto",
                        help="auto (cuda > mps > cpu), or an explicit device "
                             "such as cpu / cuda / mps.")
    parser.add_argument("--early_stop_patience_checks", type=int,   default=20,
                        help="Stop after this many val checks (x val_every "
                             "epochs) with no improvement >= min_delta")
    parser.add_argument("--early_stop_min_delta",        type=float, default=0.01,
                        help="Minimum mm improvement in val MED to reset patience")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = get_device(args.device)
    print(f"Device: {device}")

    os.makedirs(CKPT_DIR, exist_ok=True)

    # ---- data ----
    trn_ids, val_ids, test_ids = get_splits(
        n_val=args.n_val, n_test=args.n_test, seed=args.seed
    )

    # save the split so evaluate.py uses the exact same test set
    with open(SPLIT_FILE, "w") as f:
        json.dump({
            "train": trn_ids, "val": val_ids, "test": test_ids,
            "seed": args.seed,
        }, f, indent=2)
    print(f"Split saved to {SPLIT_FILE}")

    trn_set = PinnaDataset(trn_ids, n_sample=args.n_sample, augment=args.augment)
    val_set = PinnaDataset(val_ids, n_sample=args.n_sample, augment=False)

    trn_loader = DataLoader(
        trn_set, batch_size=args.batch_size, shuffle=True,
        num_workers=4, pin_memory=True, drop_last=True,
        collate_fn=collate_fn,
    )
    val_loader = DataLoader(
        val_set, batch_size=args.batch_size, shuffle=False,
        num_workers=2, pin_memory=True,
        collate_fn=collate_fn,
    )

    # ---- model ----
    if args.backbone == "ptv3":
        from model_ptv3 import PinnaLandmarkNetPTv3
        model = PinnaLandmarkNetPTv3(in_channels=4).to(device)
        print(f"Backbone: PTv3 (pure PyTorch)")
    else:
        from model import PinnaLandmarkNet
        model = PinnaLandmarkNet(n_sample=args.n_sample).to(device)
        print(f"Backbone: PointNet++ (MSG)")
    print(f"Model params: {sum(p.numel() for p in model.parameters())/1e6:.2f}M")

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs
    )

    early_stopper = EarlyStopper(
        patience_checks=args.early_stop_patience_checks,
        min_delta=args.early_stop_min_delta,
    )

    best_val_med = float("inf")
    history = []

    # ---- training loop ----
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        epoch_loss = 0.0
        n_batches  = 0

        for points, landmarks, centroids, scales in trn_loader:
            points    = points.to(device, non_blocking=True)
            landmarks = landmarks.to(device, non_blocking=True)

            sampled = fps_gpu_batch(points, args.n_sample)

            optimizer.zero_grad()
            pred_dict, heatmaps = model(sampled)

            loss_main   = landmark_loss(pred_dict, landmarks, CONTOUR_SLICES)
            loss_smooth = contour_smoothness_loss(pred_dict)
            loss        = loss_main + args.smooth_weight * loss_smooth

            if args.heatmap_weight > 0:
                loss_heatmap = heatmap_supervision_loss(
                    heatmaps,
                    sampled[:, :, :3],   # xyz only, unit sphere
                    landmarks,
                    CONTOUR_SLICES,
                    sigma=args.heatmap_sigma,
                )
                loss = loss + args.heatmap_weight * loss_heatmap

            loss.backward()
            optimizer.step()

            epoch_loss += loss_main.item()
            n_batches  += 1

        scheduler.step()
        avg_loss = epoch_loss / n_batches
        dt = time.time() - t0

        log_line = (f"Epoch {epoch:4d}/{args.epochs}  "
                    f"train_loss={avg_loss:.4f}  "
                    f"lr={scheduler.get_last_lr()[0]:.2e}  "
                    f"time={dt:.1f}s")

        stop = False
        if epoch % args.val_every == 0 or epoch == args.epochs:
            val_med = evaluate(model, val_loader, device, args.n_sample)
            log_line += f"  val_MED={val_med:.3f}mm"

            if val_med < best_val_med:
                best_val_med = val_med
                torch.save({
                    "epoch":            epoch,
                    "model_state":      model.state_dict(),
                    "optimizer_state":  optimizer.state_dict(),
                    "val_med":          val_med,
                    "args":             vars(args),
                }, os.path.join(CKPT_DIR, "best_model.pt"))
                log_line += "  [saved best]"

            history.append({"epoch": epoch, "train_loss": avg_loss, "val_med": val_med})

            stop = early_stopper.step(val_med)
            if stop:
                log_line += "  [EARLY STOP TRIGGERED]"

        print(log_line, flush=True)

        if epoch % 20 == 0:
            torch.save({
                "epoch":       epoch,
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
            }, os.path.join(CKPT_DIR, f"epoch_{epoch}.pt"))

        if stop:
            print(f"\nEarly stopping at epoch {epoch}: "
                  f"no val MED improvement >= {args.early_stop_min_delta}mm "
                  f"for {args.early_stop_patience_checks} consecutive checks "
                  f"({args.early_stop_patience_checks * args.val_every} epochs).")
            break

    # save training history
    with open(os.path.join(CKPT_DIR, "history.json"), "w") as f:
        json.dump(history, f, indent=2)

    print(f"\nTraining complete. Best val MED: {best_val_med:.3f}mm")
    print(f"Best model saved to: {os.path.join(CKPT_DIR, 'best_model.pt')}")
    print(f"Test set ({len(test_ids)} subjects) was NOT used during training.")
    print(f"Run evaluate.py to get final test set performance.")


if __name__ == "__main__":
    main()
