"""
train_mv.py

Train the multi-view 2D stage-2 model. Same split modes, schedule and
run-directory layout as train_refine.py, so evaluate_cascade.py can load it
as another stage-2 member (config.json carries model_type = "mv").

    python train_mv.py --mode holdout
    python train_mv.py --mode cv --fold 2 --encoder resnet34
"""

import os
import json
import math
import time
import argparse
import datetime
import numpy as np
import torch
from torch.utils.data import DataLoader

from common import REFINE_DIR, RUNS_DIR, CONTOUR_SLICES, load_split, cv_folds, list_subjects_with_landmarks
from dataset_mv import MultiViewDataset, collate_mv
from model_mv import MVNet, mv_loss
from mv_render import DEFAULT_VIEWS


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="holdout", choices=["holdout", "cv", "all"])
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--n_folds", type=int, default=5)
    ap.add_argument("--split_file", default=None)
    ap.add_argument("--processed_dir", default=REFINE_DIR)
    ap.add_argument("--run_name", default=None)
    ap.add_argument("--encoder", default="convnext_tiny")
    ap.add_argument("--no_pretrained", action="store_true")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--warmup_epochs", type=int, default=3)
    ap.add_argument("--batch_size", type=int, default=6)
    ap.add_argument("--lr", type=float, default=2e-4, help="head / FPN learning rate")
    ap.add_argument("--lr_backbone", type=float, default=5e-5)
    ap.add_argument("--weight_decay", type=float, default=0.05)
    ap.add_argument("--temp", type=float, default=1.0, help="soft-argmax temperature on logits")
    ap.add_argument("--sigma_px", type=float, default=1.5, help="heatmap target sigma at stride 4")
    ap.add_argument("--margin_mm", type=float, default=6.0)
    ap.add_argument("--jitter_mm", type=float, default=5.0)
    ap.add_argument("--view_jitter_deg", type=float, default=8.0)
    ap.add_argument("--strong_aug", action="store_true")
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    return ap.parse_args()


def subjects_for(args):
    split = load_split(args.split_file)
    if args.mode == "holdout":
        return split["train"], split["val"], split
    if args.mode == "cv":
        f = cv_folds(split, args.n_folds, args.seed)[args.fold]
        return f["train"], f["val"], split
    return list_subjects_with_landmarks(), split["val"], split


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    d = []
    for b in loader:
        out = model(b["images"].to(device), b["depths"].to(device), b["R"].to(device))
        d.append(torch.norm(out["fused"].cpu() - b["landmarks"], dim=-1))
    model.train()
    d = torch.cat(d) * 40.0
    return float(d.mean()), {n: float(d[:, sl].mean()) for n, sl in CONTOUR_SLICES.items()}


def lr_scale(epoch, args):
    if epoch <= args.warmup_epochs:
        return epoch / max(1, args.warmup_epochs)
    t = (epoch - args.warmup_epochs) / max(1, args.epochs - args.warmup_epochs)
    return 0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * t))


def main():
    args = parse_args()
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_ids, val_ids, split = subjects_for(args)
    tag = args.mode if args.mode != "cv" else f"cv{args.fold}"
    name = args.run_name or f"{datetime.datetime.now():%Y%m%d_%H%M%S}_mv_{tag}_{os.environ.get('SLURM_JOB_ID', os.getpid())}"
    run_dir = os.path.join(RUNS_DIR, name)
    os.makedirs(run_dir, exist_ok=True)
    cfg = dict(vars(args), model_type="mv", views=list(DEFAULT_VIEWS), n_points=0)
    json.dump({"train": train_ids, "val": val_ids, "test": split["test"], "mode": args.mode, "fold": args.fold},
              open(os.path.join(run_dir, "split.json"), "w"), indent=2)
    json.dump(cfg, open(os.path.join(run_dir, "config.json"), "w"), indent=2)
    print(f"run_dir: {run_dir}\ntrain={len(train_ids)} val={len(val_ids)} test={len(split['test'])}")

    trn = MultiViewDataset(train_ids, args.processed_dir, augment=True, margin_mm=args.margin_mm,
                           jitter_mm=args.jitter_mm, view_jitter_deg=args.view_jitter_deg,
                           strong_aug=args.strong_aug, seed=args.seed)
    val = MultiViewDataset(val_ids, args.processed_dir, augment=False, margin_mm=args.margin_mm, seed=args.seed)
    trn_loader = DataLoader(trn, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers,
                            pin_memory=True, drop_last=True, collate_fn=collate_mv, persistent_workers=args.num_workers > 0)
    val_loader = DataLoader(val, batch_size=args.batch_size, shuffle=False, num_workers=2, collate_fn=collate_mv)

    model = MVNet(encoder=args.encoder, pretrained=not args.no_pretrained, temp=args.temp).to(device)
    enc_params = list(model.encoder.parameters())
    enc_ids = {id(p) for p in enc_params}
    head_params = [p for p in model.parameters() if id(p) not in enc_ids]
    print(f"encoder={args.encoder}  params={sum(p.numel() for p in model.parameters())/1e6:.2f}M")
    opt = torch.optim.AdamW([{"params": enc_params, "lr": args.lr_backbone},
                             {"params": head_params, "lr": args.lr}], weight_decay=args.weight_decay)
    base_lrs = [g["lr"] for g in opt.param_groups]
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    best, history = float("inf"), []
    for epoch in range(1, args.epochs + 1):
        s = lr_scale(epoch, args)
        for g, b in zip(opt.param_groups, base_lrs):
            g["lr"] = b * s
        model.train(); t0 = time.time(); sums, nb = {}, 0
        for b in trn_loader:
            images, depths, R = b["images"].to(device), b["depths"].to(device), b["R"].to(device)
            b["pixels"], b["visible"], b["landmarks"] = b["pixels"].to(device), b["visible"].to(device), b["landmarks"].to(device)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=device.type == "cuda"):
                out = model(images, depths, R)
            out = {k: (v.float() if torch.is_tensor(v) and v.is_floating_point() else v) for k, v in out.items()}
            loss, comp = mv_loss(out, b, sigma_px=args.sigma_px)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            scaler.step(opt); scaler.update()
            for k, v in comp.items():
                sums[k] = sums.get(k, 0.0) + v
            sums["loss"] = sums.get("loss", 0.0) + float(loss.detach()); nb += 1
        avg = {k: v / max(1, nb) for k, v in sums.items()}
        val_med, pc = evaluate(model, val_loader, device)
        history.append({"epoch": epoch, "val_mm": val_med, "contours": pc, **{f"train_{k}": v for k, v in avg.items()}})
        mark = ""
        ck = {"epoch": epoch, "model_state": model.state_dict(), "val_med": val_med, "args": cfg, "run_dir": run_dir}
        if val_med < best:
            best = val_med; torch.save(ck, os.path.join(run_dir, "best_model.pt")); mark = " [best]"
        torch.save(ck, os.path.join(run_dir, "last_model.pt"))
        json.dump(history, open(os.path.join(run_dir, "history.json"), "w"), indent=1)
        print(f"Epoch {epoch:3d}/{args.epochs} loss={avg['loss']:.4f} train_fused={avg['fused_mm']:.3f}mm "
              f"pix={avg['pix_px']:.2f}px | val={val_med:.3f}mm "
              f"[oh={pc['outer_helix']:.2f} co={pc['concha']:.2f} ih={pc['inner_helix']:.2f} sa={pc['sup_antihelix']:.2f}] "
              f"t={time.time()-t0:.0f}s{mark}", flush=True)
    print(f"\nDone. best val MED = {best:.3f} mm  ->  {run_dir}")


if __name__ == "__main__":
    main()
