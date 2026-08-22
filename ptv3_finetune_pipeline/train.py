import os
import json
import time
import datetime
import argparse
import numpy as np
import torch
from torch.utils.data import DataLoader

from dataset import PinnaDataset, get_splits, fps_gpu_batch, CONTOUR_SLICES, collate_fn
from model import PinnaLandmarkNet, CONTOUR_SIZES
from model_ptv3 import PinnaLandmarkNetPTv3
from model_ptv3_finetune import (
    PinnaLandmarkNetPTv3Finetune,
    landmark_loss,
    contour_smoothness_loss,
)
from heatmap_loss import heatmap_supervision_loss

RUNS_DIR = os.path.expanduser("~/Huawei/runs")

@torch.no_grad()
def evaluate(model, loader, device, n_sample):
    model.eval()
    total_dist = 0.0
    total_count = 0
    per_contour = {name: 0.0 for name in CONTOUR_SIZES}
    per_contour_count = {name: 0 for name in CONTOUR_SIZES}
    for points, landmarks, centroids, scales in loader:
        points = points.to(device)
        landmarks = landmarks.to(device)
        sampled = fps_gpu_batch(points, n_sample)
        pred_dict, _ = model(sampled)
        for name, sl in CONTOUR_SLICES.items():
            pred = pred_dict[name]
            gt = landmarks[:, sl, :]
            dist = torch.norm(pred - gt, dim=-1)
            dist_mm = dist * scales.to(device)
            total_dist += dist_mm.sum().item()
            total_count += dist_mm.numel()
            per_contour[name] += dist_mm.sum().item()
            per_contour_count[name] += dist_mm.numel()
    model.train()
    overall = total_dist / max(1, total_count)
    contour_meds = {n: per_contour[n] / max(1, per_contour_count[n]) for n in CONTOUR_SIZES}
    return overall, contour_meds

class EarlyStopper:
    def __init__(self, patience=50, min_delta=0.01):
        self.patience = patience
        self.min_delta = min_delta
        self.best = float("inf")
        self.bad = 0

    def step(self, val_med):
        if val_med < self.best - self.min_delta:
            self.best = val_med
            self.bad = 0
        else:
            self.bad += 1
        return self.bad >= self.patience

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=400)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1.5e-4)
    parser.add_argument("--weight_decay", type=float, default=5e-4)
    parser.add_argument("--n_sample", type=int, default=8192)
    parser.add_argument("--val_every", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n_val", type=int, default=15)
    parser.add_argument("--n_test", type=int, default=15)
    parser.add_argument("--warmup_epochs", type=int, default=10)
    parser.add_argument("--smooth_weight", type=float, default=0.05)
    parser.add_argument("--heatmap_weight", type=float, default=0.10)
    parser.add_argument("--heatmap_sigma", type=float, default=0.02)
    parser.add_argument("--early_stop_patience", type=int, default=50)
    parser.add_argument("--early_stop_min_delta", type=float, default=0.01)
    parser.add_argument("--backbone", type=str, default="ptv3_finetune")
    parser.add_argument("--ptv3_pretrained", type=str, default=None)
    parser.add_argument("--ptv3_grid_size", type=float, default=0.01)
    parser.add_argument("--ptv3_freeze_epochs", type=int, default=0)
    parser.add_argument("--resume", type=str, default=None)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    if args.resume and os.path.isfile(args.resume):
        ckpt = torch.load(args.resume, map_location="cpu", weights_only=False)
        run_dir = ckpt.get("run_dir", os.path.dirname(args.resume))
    else:
        run_name = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        run_dir = os.path.join(RUNS_DIR, run_name)
    os.makedirs(run_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    trn_ids, val_ids, test_ids = get_splits(n_val=args.n_val, n_test=args.n_test, seed=args.seed)

    with open(os.path.join(run_dir, "split.json"), "w") as f:
        json.dump({"train": trn_ids, "val": val_ids, "test": test_ids, "seed": args.seed}, f, indent=2)

    trn_set = PinnaDataset(trn_ids, n_sample=args.n_sample, augment=True)
    val_set = PinnaDataset(val_ids, n_sample=args.n_sample, augment=False)
    trn_loader = DataLoader(trn_set, batch_size=args.batch_size, shuffle=True, num_workers=4, pin_memory=True, drop_last=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False, num_workers=2, pin_memory=True, collate_fn=collate_fn)

    if args.backbone == "ptv3_finetune":
        model = PinnaLandmarkNetPTv3Finetune(
            in_channels=4,
            heatmap_temp=10.0,
            grid_size=args.ptv3_grid_size,
            drop_path=0.1,
            pretrained_path=args.ptv3_pretrained if not args.resume else None,
            freeze_encoder=(args.ptv3_freeze_epochs > 0) and (not args.resume),
        ).to(device)
    elif args.backbone == "ptv3":
        model = PinnaLandmarkNetPTv3(in_channels=4).to(device)
    else:
        model = PinnaLandmarkNet(n_sample=args.n_sample).to(device)

    optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=12, min_lr=1e-6)
    early_stopper = EarlyStopper(patience=args.early_stop_patience, min_delta=args.early_stop_min_delta)

    start_epoch = 1
    best_val_med = float("inf")
    history = []

    if args.resume and os.path.isfile(args.resume):
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state"])
        if "optimizer_state" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer_state"])
        if "scheduler_state" in ckpt:
            scheduler.load_state_dict(ckpt["scheduler_state"])
        start_epoch = ckpt.get("epoch", 0) + 1
        best_val_med = ckpt.get("val_med", float("inf"))
        early_stopper.best = best_val_med
        history_path = os.path.join(run_dir, "history.json")
        if os.path.isfile(history_path):
            with open(history_path, "r") as f:
                history = json.load(f)

    with open(os.path.join(run_dir, "config.json"), "w") as f:
        json.dump(vars(args), f, indent=2)

    for epoch in range(start_epoch, args.epochs + 1):
        if (args.backbone == "ptv3_finetune" and args.ptv3_freeze_epochs > 0 and epoch == args.ptv3_freeze_epochs + 1):
            for param in model.backbone.parameters():
                param.requires_grad = True
            optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr * 0.1, weight_decay=args.weight_decay)
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=12, min_lr=1e-6)

        if epoch <= args.warmup_epochs and not args.resume:
            lr_scale = float(epoch) / float(max(1, args.warmup_epochs))
            for pg in optimizer.param_groups:
                pg["lr"] = args.lr * lr_scale

        t0 = time.time()
        epoch_loss = 0.0
        n_batches = 0
        model.train()
        for points, landmarks, centroids, scales in trn_loader:
            points = points.to(device, non_blocking=True)
            landmarks = landmarks.to(device, non_blocking=True)
            sampled = fps_gpu_batch(points, args.n_sample)
            optimizer.zero_grad()
            pred_dict, heatmaps = model(sampled)
            loss = (
                landmark_loss(pred_dict, landmarks, CONTOUR_SLICES)
                + args.smooth_weight * contour_smoothness_loss(pred_dict)
            )
            if args.heatmap_weight > 0:
                loss = loss + args.heatmap_weight * heatmap_supervision_loss(heatmaps, sampled[:, :, :3], landmarks, CONTOUR_SLICES, sigma=args.heatmap_sigma)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            epoch_loss += loss.item()
            n_batches += 1

        avg_loss = epoch_loss / max(1, n_batches)
        dt = time.time() - t0
        lr_now = optimizer.param_groups[0]["lr"]
        log_line = f"Epoch {epoch:4d}/{args.epochs}  loss={avg_loss:.4f}  lr={lr_now:.2e}  t={dt:.1f}s"
        stop = False
        hist_row = {"epoch": epoch, "train_loss": avg_loss, "lr": lr_now}

        if epoch % args.val_every == 0 or epoch == args.epochs:
            val_med, contour_meds = evaluate(model, val_loader, device, args.n_sample)
            if epoch > args.warmup_epochs:
                scheduler.step(val_med)
            log_line += f"  val={val_med:.3f}mm  [oh={contour_meds['outer_helix']:.3f} co={contour_meds['concha']:.3f} ih={contour_meds['inner_helix']:.3f} sa={contour_meds['sup_antihelix']:.3f}]"
            hist_row["val_med"] = val_med
            hist_row["contour_meds"] = contour_meds
            if val_med < best_val_med:
                best_val_med = val_med
                torch.save({
                    "epoch": epoch,
                    "model_state": model.state_dict(),
                    "optimizer_state": optimizer.state_dict(),
                    "scheduler_state": scheduler.state_dict(),
                    "val_med": val_med,
                    "args": vars(args),
                    "run_dir": run_dir,
                }, os.path.join(run_dir, "best_model.pt"))
                log_line += "  [best]"
            stop = early_stopper.step(val_med)
            if stop:
                log_line += "  [EARLY STOP]"

        history.append(hist_row)
        print(log_line, flush=True)

        if epoch % 20 == 0:
            torch.save({
                "epoch": epoch,
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "scheduler_state": scheduler.state_dict(),
                "val_med": best_val_med,
                "args": vars(args),
            }, os.path.join(run_dir, f"epoch_{epoch}.pt"))

        with open(os.path.join(run_dir, "history.json"), "w") as f:
            json.dump(history, f, indent=2)

        if stop:
            break

if __name__ == "__main__":
    main()
