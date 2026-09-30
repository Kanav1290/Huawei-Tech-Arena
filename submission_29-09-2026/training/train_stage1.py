"""
train_stage1.py

Retrain the stage-1 PointNet++ ear localiser from scratch with the original
recipe (fixed crop, Data/processed, 8192 FPS points, soft-argmax head,
L2 + smoothness + adaptive-wing heatmap loss) but with the same split modes
and fixed schedule as train_refine.py, so it can be cross-validated and
retrained on all 200 subjects like every other component.

Checkpoints are saved in the same format the old train.py used, so
evaluate_cascade.py --stage1_run works on these runs.

    python train_stage1.py --mode holdout
    python train_stage1.py --mode cv --fold 3
    python train_stage1.py --mode all --seed 1
"""

import os
import json
import math
import time
import argparse
import datetime
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

from common import (
    PROCESSED_DIR, RUNS_DIR, CONTOUR_SLICES, CONTOUR_SIZES,
    load_split, cv_folds, list_subjects_with_landmarks,
)
from stage1 import PinnaLandmarkNet, fps
from model_refine import adaptive_wing_loss


# ------------------------------------------------------------------ #
# dataset (replicates dataset.py of the original pipeline)             #
# ------------------------------------------------------------------ #
def augment(points, landmarks):
    angle = float(torch.empty(1).uniform_(-np.pi / 18, np.pi / 18))
    c, s = np.cos(angle), np.sin(angle)
    Rz = torch.tensor([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=torch.float32)
    points[:, :3] = points[:, :3] @ Rz.T
    points[:, 3:6] = points[:, 3:6] @ Rz.T
    landmarks = landmarks @ Rz.T
    scale = float(torch.empty(1).uniform_(0.95, 1.05))
    points[:, :3] *= scale
    landmarks = landmarks * scale
    points[:, :3] += torch.randn_like(points[:, :3]) * 0.002
    keep = int(len(points) * float(torch.empty(1).uniform_(0.90, 1.0)))
    points = points[torch.randperm(len(points))[:keep]]
    return points, landmarks


class Stage1Dataset(Dataset):
    def __init__(self, subject_ids, processed_dir, n_sample=8192, augment=True):
        self.n_sample, self.do_augment = n_sample, augment
        self.items = []
        for sid in subject_ids:
            for side in ("left", "right"):
                p = os.path.join(processed_dir, f"{sid}_{side}.npz")
                if os.path.exists(p):
                    self.items.append(p)
                else:
                    print(f"[WARN] missing {p}")
        print(f"Stage1Dataset: {len(self.items)} ears (augment={augment})")

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        d = np.load(self.items[idx])
        points = torch.from_numpy(d["points"]).float()
        landmarks = torch.from_numpy(d["landmarks"]).float()
        keep = min(self.n_sample * 4, len(points))
        points = points[torch.randperm(len(points))[:keep]]
        if self.do_augment:
            points, landmarks = augment(points, landmarks)
        return points, landmarks, torch.from_numpy(d["centroid"]).float(), torch.from_numpy(d["scale"]).float()


def collate(batch):
    n = min(b[0].shape[0] for b in batch)
    pts = torch.stack([b[0][torch.randperm(b[0].shape[0])[:n]] if b[0].shape[0] > n else b[0] for b in batch])
    return pts, torch.stack([b[1] for b in batch]), torch.stack([b[2] for b in batch]), torch.stack([b[3] for b in batch])


# ------------------------------------------------------------------ #
# losses (as in model.py / heatmap_loss.py)                            #
# ------------------------------------------------------------------ #
def stage1_loss(pred, heat, xyz, gt, smooth_w, heat_w, sigma):
    main, n = 0.0, 0
    smooth, heat_l = 0.0, 0.0
    for name, sl in CONTOUR_SLICES.items():
        p, g = pred[name], gt[:, sl, :]
        main = main + torch.norm(p - g, dim=-1).sum()
        n += p.shape[0] * p.shape[1]
        d = p[:, 1:] - p[:, :-1]
        smooth = smooth + torch.norm(d[:, 1:] - d[:, :-1], dim=-1).mean()
        d2 = ((xyz.unsqueeze(1) - g.unsqueeze(2)) ** 2).sum(-1)
        heat_l = heat_l + adaptive_wing_loss(heat[name], torch.exp(-d2 / (2 * sigma ** 2)))
    k = len(CONTOUR_SLICES)
    main = main / n
    return main + smooth_w * smooth / k + heat_w * heat_l / k, float(main.detach())


@torch.no_grad()
def evaluate(model, loader, device, n_sample):
    model.eval()
    tot, cnt = 0.0, 0
    per = {n: 0.0 for n in CONTOUR_SIZES}
    for pts, gt, _, scale in loader:
        pts, gt, scale = pts.to(device), gt.to(device), scale.to(device)
        pred, _ = model(fps(pts, n_sample))
        for name, sl in CONTOUR_SLICES.items():
            d = torch.norm(pred[name] - gt[:, sl, :], dim=-1) * scale
            tot += d.sum().item()
            cnt += d.numel()
            per[name] += d.sum().item()
    model.train()
    ears = max(1, len(loader.dataset))
    return tot / max(1, cnt), {n: per[n] / (ears * CONTOUR_SIZES[n]) for n in CONTOUR_SIZES}


def lr_at(epoch, args):
    if epoch <= args.warmup_epochs:
        return args.lr * epoch / max(1, args.warmup_epochs)
    t = (epoch - args.warmup_epochs) / max(1, args.epochs - args.warmup_epochs)
    return args.lr * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * t)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="holdout", choices=["holdout", "cv", "all"])
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--n_folds", type=int, default=5)
    ap.add_argument("--split_file", default=None)
    ap.add_argument("--processed_dir", default=PROCESSED_DIR)
    ap.add_argument("--run_name", default=None)
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--warmup_epochs", type=int, default=10)
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--weight_decay", type=float, default=1e-4)
    ap.add_argument("--n_sample", type=int, default=8192)
    ap.add_argument("--smooth_weight", type=float, default=0.05)
    ap.add_argument("--heatmap_weight", type=float, default=0.1)
    ap.add_argument("--heatmap_sigma", type=float, default=0.05)
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    args.backbone = "pointnet2"          # so load_stage1() accepts these runs

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    split = load_split(args.split_file)
    if args.mode == "holdout":
        train_ids, val_ids = split["train"], split["val"]
    elif args.mode == "cv":
        f = cv_folds(split, args.n_folds, args.seed)[args.fold]
        train_ids, val_ids = f["train"], f["val"]
    else:
        train_ids, val_ids = list_subjects_with_landmarks(), split["val"]
    tag = args.mode if args.mode != "cv" else f"cv{args.fold}"
    name = args.run_name or f"{datetime.datetime.now():%Y%m%d_%H%M%S}_stage1_{tag}_{os.environ.get('SLURM_JOB_ID', os.getpid())}"
    run_dir = os.path.join(RUNS_DIR, name)
    os.makedirs(run_dir, exist_ok=True)
    json.dump({"train": train_ids, "val": val_ids, "test": split["test"], "mode": args.mode,
               "fold": args.fold, "seed": args.seed}, open(os.path.join(run_dir, "split.json"), "w"), indent=2)
    json.dump(vars(args), open(os.path.join(run_dir, "config.json"), "w"), indent=2)
    print(f"run_dir: {run_dir}\ntrain={len(train_ids)} val={len(val_ids)} test={len(split['test'])}")

    trn = Stage1Dataset(train_ids, args.processed_dir, args.n_sample, augment=True)
    val = Stage1Dataset(val_ids, args.processed_dir, args.n_sample, augment=False)
    trn_loader = DataLoader(trn, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers,
                            pin_memory=True, drop_last=True, collate_fn=collate)
    val_loader = DataLoader(val, batch_size=args.batch_size, shuffle=False, num_workers=2,
                            pin_memory=True, collate_fn=collate)

    model = PinnaLandmarkNet(n_sample=args.n_sample).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    best, history = float("inf"), []

    def save(path, epoch, val_med):
        torch.save({"epoch": epoch, "model_state": model.state_dict(), "optimizer_state": opt.state_dict(),
                    "val_med": val_med, "args": vars(args), "run_dir": run_dir}, path)

    for epoch in range(1, args.epochs + 1):
        lr = lr_at(epoch, args)
        for g in opt.param_groups:
            g["lr"] = lr
        model.train()
        t0, tot, nb = time.time(), 0.0, 0
        for pts, gt, _, _ in trn_loader:
            pts, gt = pts.to(device, non_blocking=True), gt.to(device, non_blocking=True)
            sampled = fps(pts, args.n_sample)
            opt.zero_grad(set_to_none=True)
            pred, heat = model(sampled)
            loss, main = stage1_loss(pred, heat, sampled[:, :, :3], gt,
                                     args.smooth_weight, args.heatmap_weight, args.heatmap_sigma)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += main
            nb += 1
        val_med, pc = evaluate(model, val_loader, device, args.n_sample)
        history.append({"epoch": epoch, "lr": lr, "train_main": tot / max(1, nb), "val_med": val_med, "contours": pc})
        mark = ""
        if val_med < best:
            best = val_med
            save(os.path.join(run_dir, "best_model.pt"), epoch, val_med)
            mark = " [best]"
        save(os.path.join(run_dir, "last_model.pt"), epoch, val_med)
        json.dump(history, open(os.path.join(run_dir, "history.json"), "w"), indent=1)
        print(f"Epoch {epoch:3d}/{args.epochs} lr={lr:.2e} train={tot/max(1,nb):.4f} val={val_med:.3f}mm "
              f"[oh={pc['outer_helix']:.2f} co={pc['concha']:.2f} ih={pc['inner_helix']:.2f} sa={pc['sup_antihelix']:.2f}] "
              f"t={time.time()-t0:.0f}s{mark}", flush=True)
    print(f"\nDone. best val MED = {best:.3f} mm  ->  {run_dir}")


if __name__ == "__main__":
    main()
