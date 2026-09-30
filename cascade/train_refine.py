"""
train_refine.py

Train the stage-2 refiner.

Split modes:
    --mode holdout          existing 170/15/15 split (test never used).
                            Use this first: the test number is directly
                            comparable to the 1.38-1.44 mm stage-1 runs.
    --mode cv --fold k      5-fold CV over the 185 train+val subjects.
    --mode all              train on all 200 subjects (final submission).
                            Validation is then the holdout val subjects,
                            which are in the training set, so it is only a
                            sanity monitor; keep the fixed schedule.

Fixed schedule (warmup + cosine, no early stopping) so every fold and the
final retrain are trained identically. Validation every epoch; best_model.pt
is saved on improvement and last_model.pt every epoch.

Usage (from ~/Huawei/cascade):
    python train_refine.py --backbone pointnet2 --mode holdout
    python train_refine.py --backbone ptv3 --mode cv --fold 2
"""

import os
import sys
import json
import math
import time
import argparse
import datetime
import numpy as np
import torch
from torch.utils.data import DataLoader

from common import (
    REFINE_DIR, RUNS_DIR, CONTOUR_SLICES, CONTOUR_SIZES,
    load_split, cv_folds, list_subjects_with_landmarks,
)
from dataset_refine import RefineDataset, collate_fn, SCALE_MM
from model_refine import RefineNet, refine_loss


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", default="pointnet2", choices=["pointnet2", "ptv3"])
    ap.add_argument("--mode", default="holdout", choices=["holdout", "cv", "all"])
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--n_folds", type=int, default=5)
    ap.add_argument("--split_file", default=None, help="stage-1 split.json; default regenerates it")
    ap.add_argument("--processed_dir", default=REFINE_DIR)
    ap.add_argument("--run_name", default=None)
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--warmup_epochs", type=int, default=5)
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--weight_decay", type=float, default=1e-4)
    ap.add_argument("--n_points", type=int, default=20480)
    ap.add_argument("--margin_mm", type=float, default=6.0)
    ap.add_argument("--jitter_mm", type=float, default=5.0)
    ap.add_argument("--val_jitter_mm", type=float, default=2.0)
    ap.add_argument("--heatmap_temp", type=float, default=10.0)
    ap.add_argument("--max_offset_mm", type=float, default=3.0)
    ap.add_argument("--no_local_refine", action="store_true")
    ap.add_argument("--local_k", type=int, default=64)
    ap.add_argument("--decoder", action="store_true",
                    help="landmark-query transformer decoder (replaces the local refiner)")
    ap.add_argument("--decoder_layers", type=int, default=2)
    ap.add_argument("--decoder_dim", type=int, default=256)
    ap.add_argument("--decoder_points", type=int, default=8192)
    ap.add_argument("--w_uniform", type=float, default=0.0,
                    help="uniform-spacing penalty on inner_helix / sup_antihelix")
    ap.add_argument("--endpoint_weight", type=float, default=1.0,
                    help="loss weight on the first/last 2 landmarks of each contour")
    ap.add_argument("--anchor_weight", type=float, default=1.0,
                    help="loss weight on the 14 anchor landmarks (the points re-derived from them at inference)")
    ap.add_argument("--tail_weight", type=float, default=1.0,
                    help="loss weight on inner-helix landmarks 65-74")
    ap.add_argument("--extra_subjects", default=None,
                    help="text file of pseudo-labelled subject ids (pseudo_label.py) to add to training")
    ap.add_argument("--w_star", type=float, default=0.0,
                    help="STAR loss blend on the coarse estimate, 0..1 (0 = off)")
    ap.add_argument("--strong_aug", action="store_true",
                    help="larger rotations, anisotropic scale, 30%% point dropout")
    ap.add_argument("--small_model", action="store_true", help="half-width PTv3")
    ap.add_argument("--elastic_aug", action="store_true",
                    help="smooth random deformation of each training ear (RBF field, 1.5 mm)")
    ap.add_argument("--swa_last", type=int, default=0,
                    help="average the weights of the last N epochs into swa_model.pt (0 = off)")
    ap.add_argument("--pretrained", default=None,
                    help="ssl_backbone.pt from pretrain_ssl.py to initialise the backbone")
    ap.add_argument("--patience", type=int, default=0,
                    help="stop when val has not improved for this many epochs (0 = never)")
    ap.add_argument("--backbone_lr_mult", type=float, default=1.0,
                    help="learning-rate multiplier for the backbone (use <1 with --pretrained)")
    ap.add_argument("--sigma_mm", type=float, default=1.5)
    ap.add_argument("--offset_radius_mm", type=float, default=2.5)
    ap.add_argument("--w_heat", type=float, default=0.1)
    ap.add_argument("--w_off", type=float, default=1.0)
    ap.add_argument("--w_smooth", type=float, default=0.02)
    ap.add_argument("--w_coarse", type=float, default=0.5)
    ap.add_argument("--grid_size", type=float, default=0.01)
    ap.add_argument("--drop_path", type=float, default=0.1)
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--save_every", type=int, default=0)
    ap.add_argument("--resume", default=None)
    return ap.parse_args()


def subjects_for(args):
    """Train / validation subject ids for the chosen mode. Pseudo-labelled
    external subjects (--extra_subjects, a text file of ids written by
    pseudo_label.py) are added to the TRAINING list only."""
    split = load_split(args.split_file)
    if args.mode == "holdout":
        train, val = split["train"], split["val"]
    elif args.mode == "cv":
        f = cv_folds(split, args.n_folds, args.seed)[args.fold]
        train, val = f["train"], f["val"]
    elif args.mode == "all":
        train, val = list_subjects_with_landmarks(), split["val"]
    else:
        raise ValueError(args.mode)
    if args.extra_subjects:
        extra = [l.strip() for l in open(os.path.expanduser(args.extra_subjects)) if l.strip()]
        print(f"adding {len(extra)} pseudo-labelled subjects to the training set")
        train = list(train) + extra
    return train, val, split


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    d_fine, d_coarse = [], []
    for batch in loader:
        pts = batch["points"].to(device, non_blocking=True)
        gt = batch["landmarks"].to(device, non_blocking=True)
        out = model(pts)
        d_fine.append(torch.norm(out["fine"] - gt, dim=-1).cpu())
        d_coarse.append(torch.norm(out["coarse"] - gt, dim=-1).cpu())
    model.train()
    d_fine = torch.cat(d_fine) * SCALE_MM          # (M, 85)
    d_coarse = torch.cat(d_coarse) * SCALE_MM
    per_contour = {n: float(d_fine[:, sl].mean()) for n, sl in CONTOUR_SLICES.items()}
    return float(d_fine.mean()), float(d_coarse.mean()), per_contour


def lr_at(epoch, args):
    if epoch <= args.warmup_epochs:
        return args.lr * epoch / max(1, args.warmup_epochs)
    t = (epoch - args.warmup_epochs) / max(1, args.epochs - args.warmup_epochs)
    return args.lr * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * t)))


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_ids, val_ids, split = subjects_for(args)
    tag = args.mode if args.mode != "cv" else f"cv{args.fold}"
    if args.resume:
        run_dir = os.path.dirname(os.path.abspath(args.resume))
    else:
        name = args.run_name or f"{datetime.datetime.now():%Y%m%d_%H%M%S}_{args.backbone}_{tag}_{os.environ.get('SLURM_JOB_ID', os.getpid())}"
        run_dir = os.path.join(RUNS_DIR, name)
    os.makedirs(run_dir, exist_ok=True)
    json.dump({"train": train_ids, "val": val_ids, "test": split["test"], "mode": args.mode,
               "fold": args.fold, "seed": args.seed}, open(os.path.join(run_dir, "split.json"), "w"), indent=2)
    json.dump(vars(args), open(os.path.join(run_dir, "config.json"), "w"), indent=2)
    print(f"run_dir: {run_dir}\ndevice: {device}\ntrain={len(train_ids)} val={len(val_ids)} test={len(split['test'])} subjects")

    trn = RefineDataset(train_ids, args.processed_dir, args.n_points, augment=True,
                        margin_mm=args.margin_mm, jitter_mm=args.jitter_mm, seed=args.seed,
                        strong_aug=args.strong_aug, elastic_aug=args.elastic_aug)
    val = RefineDataset(val_ids, args.processed_dir, args.n_points, augment=False,
                        margin_mm=args.margin_mm, val_jitter_mm=args.val_jitter_mm, seed=args.seed)
    trn_loader = DataLoader(trn, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers,
                            pin_memory=True, drop_last=True, collate_fn=collate_fn, persistent_workers=args.num_workers > 0)
    val_loader = DataLoader(val, batch_size=args.batch_size, shuffle=False, num_workers=2,
                            pin_memory=True, collate_fn=collate_fn)

    model = RefineNet(backbone=args.backbone, heatmap_temp=args.heatmap_temp,
                      max_offset_mm=args.max_offset_mm, local_refine=not args.no_local_refine,
                      local_k=args.local_k, grid_size=args.grid_size, drop_path=args.drop_path,
                      decoder=args.decoder, decoder_layers=args.decoder_layers,
                      decoder_dim=args.decoder_dim, decoder_points=args.decoder_points,
                      small_model=args.small_model).to(device)
    print(f"backbone={args.backbone}  params={sum(p.numel() for p in model.parameters())/1e6:.2f}M")
    if args.pretrained:
        ck = torch.load(args.pretrained, map_location=device, weights_only=False)
        state = ck.get("backbone_state", ck)
        missing, unexpected = model.backbone.load_state_dict(state, strict=False)
        n_loaded = len(state) - len(unexpected)
        print(f"pretrained backbone: {args.pretrained}  loaded {n_loaded}/{len(model.backbone.state_dict())} tensors  "
              f"(missing {len(missing)}, unexpected {len(unexpected)})")
    bb_ids = {id(p) for p in model.backbone.parameters()}
    groups = [{"params": [p for p in model.parameters() if id(p) in bb_ids], "lr_mult": args.backbone_lr_mult},
              {"params": [p for p in model.parameters() if id(p) not in bb_ids], "lr_mult": 1.0}]
    opt = torch.optim.AdamW(groups, lr=args.lr, weight_decay=args.weight_decay)

    start, best, history = 1, float("inf"), []
    best_epoch = 0
    if args.resume and os.path.isfile(args.resume):
        ck = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ck["model_state"])
        opt.load_state_dict(ck["optimizer_state"])
        start = ck["epoch"] + 1
        best = ck.get("best_val", float("inf"))
        hp = os.path.join(run_dir, "history.json")
        if os.path.isfile(hp):
            history = json.load(open(hp))
        print(f"resumed from epoch {ck['epoch']}")

    def save(path, epoch, val_med, state=None):
        torch.save({"epoch": epoch, "model_state": state if state is not None else model.state_dict(),
                    "optimizer_state": opt.state_dict(),
                    "val_med": val_med, "best_val": best, "args": vars(args), "run_dir": run_dir}, path)

    swa_state, swa_n = None, 0

    for epoch in range(start, args.epochs + 1):
        lr = lr_at(epoch, args)
        for g in opt.param_groups:
            g["lr"] = lr * g.get("lr_mult", 1.0)
        model.train()
        t0 = time.time()
        sums, nb = {}, 0
        for batch in trn_loader:
            pts = batch["points"].to(device, non_blocking=True)
            gt = batch["landmarks"].to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            out = model(pts)
            loss, comp = refine_loss(out, pts[:, :, :3], gt, sigma_mm=args.sigma_mm,
                                     offset_radius_mm=args.offset_radius_mm, w_heat=args.w_heat,
                                     w_off=args.w_off, w_smooth=args.w_smooth, w_coarse=args.w_coarse,
                                     w_uniform=args.w_uniform, endpoint_weight=args.endpoint_weight,
                                     w_star=args.w_star, heatmap_temp=args.heatmap_temp,
                                     anchor_weight=args.anchor_weight, tail_weight=args.tail_weight)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            for k, v in comp.items():
                sums[k] = sums.get(k, 0.0) + v
            sums["loss"] = sums.get("loss", 0.0) + float(loss.detach())
            nb += 1
        avg = {k: v / max(1, nb) for k, v in sums.items()}

        val_fine, val_coarse, pc = evaluate(model, val_loader, device)
        row = {"epoch": epoch, "lr": lr, "val_fine_mm": val_fine, "val_coarse_mm": val_coarse,
               "val_contours": pc, **{f"train_{k}": v for k, v in avg.items()}}
        history.append(row)
        mark = ""
        if val_fine < best:
            best = val_fine
            best_epoch = epoch
            save(os.path.join(run_dir, "best_model.pt"), epoch, val_fine)
            mark = " [best]"
        save(os.path.join(run_dir, "last_model.pt"), epoch, val_fine)
        if args.swa_last > 0 and epoch > args.epochs - args.swa_last:
            cur = {k: v.detach().clone() for k, v in model.state_dict().items()}
            if swa_state is None:
                swa_state = cur
            else:
                for k, v in cur.items():
                    if v.is_floating_point():
                        swa_state[k].mul_(swa_n / (swa_n + 1)).add_(v / (swa_n + 1))
            swa_n += 1
            save(os.path.join(run_dir, "swa_model.pt"), epoch, val_fine, state=swa_state)
        if args.save_every and epoch % args.save_every == 0:
            save(os.path.join(run_dir, f"epoch_{epoch}.pt"), epoch, val_fine)
        json.dump(history, open(os.path.join(run_dir, "history.json"), "w"), indent=1)
        print(f"Epoch {epoch:3d}/{args.epochs} lr={lr:.2e} loss={avg['loss']:.4f} "
              f"train_fine={avg['fine_mm']:.3f}mm off={avg['offset_mm']:.3f} | "
              f"val fine={val_fine:.3f}mm coarse={val_coarse:.3f}mm "
              f"[oh={pc['outer_helix']:.2f} co={pc['concha']:.2f} ih={pc['inner_helix']:.2f} sa={pc['sup_antihelix']:.2f}] "
              f"t={time.time()-t0:.0f}s{mark}", flush=True)
        if args.patience and epoch - best_epoch >= args.patience:
            print(f"early stop: no improvement for {args.patience} epochs (best epoch {best_epoch})")
            break

    print(f"\nDone. best val fine MED = {best:.3f} mm  ->  {run_dir}")


if __name__ == "__main__":
    main()
