"""
evaluate_cascade.py

Runs the full cascade on a set of subjects and reports every stage so the
gain of each component is visible:

    stage1              existing PointNet++ (with TTA)
    stage2_coarse       refiner heatmap+offset head, before local refiner
    stage2              refiner output (fine), averaged over models and TTA
    stage2_snap         after snapping to the mesh surface

Usage (from ~/Huawei/cascade):
    python evaluate_cascade.py \
        --stage1_run ../runs/20260829_161114_19585088 \
        --refine_runs ../runs_cascade/<run> [more runs ...] \
        --split test

Writes <out_dir>/results.json and <out_dir>/predictions.csv (keyed rows in
the original mesh frame, same columns as the U-Net fusion expects).
"""

import os
import csv
import json
import time
import argparse
import numpy as np
import torch

from common import (
    PROCESSED_DIR, RUNS_DIR, N_LM, CONTOUR_SIZES, contour_for_index,
    mesh_path, landmark_path, load_landmarks, load_mesh_features, canonical_points,
    to_canonical, from_canonical, load_split, cv_folds, med_metrics, format_metrics,
    SurfaceSnapper,
)
from stage1 import load_stage1, predict_stage1, stage1_input
from dataset_refine import SCALE_MM, box_from_landmarks, crop_points, prepare_crop
from model_refine import RefineNet


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage1_run", required=True)
    ap.add_argument("--refine_runs", nargs="+", required=True)
    ap.add_argument("--which", default="best", choices=["best", "last", "swa", "avg"])
    ap.add_argument("--margin_mm", type=float, default=None,
                    help="override the stage-2 box margin at inference (default: the training value, 6 mm)")
    ap.add_argument("--tta_rot_deg", type=float, default=0.0,
                    help="also rotate each stage-2 TTA pass about Z by a random angle within +-deg")
    ap.add_argument("--tta_box_mm", type=float, default=0.0,
                    help="shift the stage-2 box by a random +-mm per axis on each TTA pass (mirrors training jitter)")
    ap.add_argument("--tta_scale", type=float, default=0.0,
                    help="scale each TTA pass by a random factor within 1+-x (mirrors training scale augmentation)")
    ap.add_argument("--agg", default="mean", choices=["mean", "median", "trimmed"],
                    help="how passes x models are combined")
    ap.add_argument("--heatmap_temp", type=float, default=None,
                    help="override the vote softmax temperature at inference (trained with 10)")
    ap.add_argument("--split", default="test", choices=["test", "val", "cv", "all"])
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--n_folds", type=int, default=5)
    ap.add_argument("--split_file", default=None)
    ap.add_argument("--subjects", nargs="*", default=None)
    ap.add_argument("--stage1_from", default="npz", choices=["npz", "mesh"],
                    help="npz = Data/processed (exactly what stage-1 evaluate.py saw); "
                         "mesh = recompute from the PLY (deployment path)")
    ap.add_argument("--stage1_tta", type=int, default=4)
    ap.add_argument("--tta", type=int, default=8)
    ap.add_argument("--iterate", type=int, default=1, help="re-crop around the refined output N times")
    ap.add_argument("--no_snap", action="store_true")
    ap.add_argument("--oracle_box", action="store_true", help="place the stage-2 box on GT (upper bound)")
    ap.add_argument("--out_dir", default=None)
    ap.add_argument("--seed", type=int, default=0)
    return ap.parse_args()


def load_refiner(run_dir, which, device):
    """
    Load one trained refiner from its run directory. `which` is "best",
    "last" or "swa". Returns (model, cfg) where cfg is the training config
    (needed at inference for margin_mm, n_points and the model kind).
    """
    cfg = json.load(open(os.path.join(run_dir, "config.json")))
    if which == "swa" and not os.path.isfile(os.path.join(run_dir, "swa_model.pt")):
        which = "best"
    if which == "avg":
        # poor man's weight averaging: mean of the best and the last checkpoint's parameters
        ck = torch.load(os.path.join(run_dir, "best_model.pt"), map_location=device, weights_only=False)
        last = torch.load(os.path.join(run_dir, "last_model.pt"), map_location=device, weights_only=False)
        for k, v in ck["model_state"].items():
            if v.dtype.is_floating_point and k in last["model_state"]:
                ck["model_state"][k] = 0.5 * (v + last["model_state"][k])
    else:
        ck = torch.load(os.path.join(run_dir, f"{which}_model.pt"), map_location=device, weights_only=False)
    if cfg.get("model_type") == "mv":
        from model_mv import MVNet
        model = MVNet(encoder=cfg["encoder"], pretrained=False, temp=cfg.get("temp", 1.0)).to(device)
        model.load_state_dict(ck["model_state"])
        model.eval()
        model.model_type = "mv"
        print(f"[stage2] {run_dir}  multi-view {cfg['encoder']}  epoch={ck['epoch']}  val={ck['val_med']:.3f}mm")
        return model, cfg
    model = RefineNet(backbone=cfg["backbone"], heatmap_temp=cfg["heatmap_temp"],
                      max_offset_mm=cfg["max_offset_mm"], local_refine=not cfg.get("no_local_refine", False),
                      local_k=cfg.get("local_k", 64), grid_size=cfg.get("grid_size", 0.01),
                      drop_path=cfg.get("drop_path", 0.1),
                      decoder=cfg.get("decoder", False), decoder_layers=cfg.get("decoder_layers", 2),
                      decoder_dim=cfg.get("decoder_dim", 256),
                      decoder_points=cfg.get("decoder_points", 8192),
                      small_model=cfg.get("small_model", False)).to(device)
    model.load_state_dict(ck["model_state"])
    model.set_deterministic()
    model.eval()
    model.model_type = "points"
    print(f"[stage2] {run_dir}  {cfg['backbone']}  epoch={ck['epoch']}  val={ck['val_med']:.3f}mm")
    return model, cfg


@torch.no_grad()
def run_mv(model, crop_norm, tta, device, rng, jitter_deg=6.0):
    """Multi-view model on one normalised crop: renders the views (jittered
    after the first pass), returns the fused (85,3) in the crop frame."""
    from mv_render import DEFAULT_VIEWS, view_matrix, render_view
    pts = crop_norm if len(crop_norm) <= 65536 else crop_norm[rng.choice(len(crop_norm), 65536, replace=False)]
    outs = []
    for t in range(max(1, tta)):
        imgs, deps, Rs = [], [], []
        for yaw, pitch in DEFAULT_VIEWS:
            if t > 0:
                yaw, pitch = yaw + rng.uniform(-jitter_deg, jitter_deg), pitch + rng.uniform(-jitter_deg, jitter_deg)
            R = view_matrix(yaw, pitch)
            img, dmap = render_view(pts, R)
            imgs.append(img); deps.append(dmap); Rs.append(R)
        images = torch.from_numpy(np.stack(imgs)).unsqueeze(0).to(device)
        depths = torch.from_numpy(np.stack(deps)).unsqueeze(0).to(device)
        R = torch.from_numpy(np.stack(Rs)).unsqueeze(0).to(device)
        outs.append(model(images, depths, R)["fused"][0].cpu().numpy())
    return np.mean(outs, axis=0)


def _rot_z(deg):
    c, s = np.cos(np.deg2rad(deg)), np.sin(np.deg2rad(deg))
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=np.float32)


def aggregate(preds, agg="mean"):
    """Combine per-pass/per-model landmark sets (list of (85,3)): mean, median, or trimmed mean (drop 20% extremes)."""
    A = np.stack(preds)
    if agg == "median":
        return np.median(A, axis=0)
    if agg == "trimmed" and len(A) >= 5:
        k = max(1, int(0.1 * len(A)))
        d = np.linalg.norm(A - A.mean(0), axis=-1)                 # (n, 85) distance of each pass from the mean
        order = np.argsort(d, axis=0)                              # per landmark
        keep = order[k:len(A) - k]                                 # drop k nearest-to-extreme on both ends
        out = np.zeros((A.shape[1], 3))
        for l in range(A.shape[1]):
            out[l] = A[keep[:, l], l].mean(0)
        return out
    return A.mean(0)


@torch.no_grad()
def run_refiners(refiners, pts7, box_lm, margin, tta, device, rng, rot_deg=0.0,
                 box_jitter_mm=0.0, scale_jitter=0.0, agg="mean", heatmap_temp=None):
    """refiners: list of (model, cfg). Returns fine (85,3) mm and coarse-head
    (85,3) mm, averaged over models x TTA. Point models get random subsamples
    (and optional Z rotation); multi-view models get re-rendered views.

    Test-time augmentation mirrors the training augmentation. Every pass after
    the first can additionally use a shifted box (box_jitter_mm, as the
    training crop jitter) and a uniform scale (1 +- scale_jitter, as the
    training scale augmentation); predictions are mapped back before averaging.
    """
    from dataset_refine import normalise
    lo0, hi0 = box_from_landmarks(box_lm, margin)
    crop0 = crop_points(pts7, lo0, hi0)
    fine, coarse = [], []
    for model, cfg in refiners:
        if getattr(model, "model_type", "points") == "mv":
            crop_norm, centre = normalise(crop0, lo0, hi0)
            f = run_mv(model, crop_norm.astype(np.float32), tta, device, rng) * SCALE_MM + centre
            fine.append(f); coarse.append(f)
            continue
        n_points = int(cfg.get("n_points", 20480))
        if heatmap_temp is not None and hasattr(model, "heatmap_temp"):
            model.heatmap_temp = float(heatmap_temp)               # vote sharpness at inference
        for t in range(max(1, tta)):
            lo, hi, crop = lo0, hi0, crop0
            if box_jitter_mm > 0 and t > 0:
                shift = rng.uniform(-box_jitter_mm, box_jitter_mm, size=3).astype(np.float32)
                lo, hi = lo0 + shift, hi0 + shift
                crop = crop_points(pts7, lo, hi)
            x, centre = prepare_crop(crop, lo, hi, n_points, rng)
            R = np.eye(3, dtype=np.float32)
            s = 1.0
            if rot_deg > 0 and t > 0:
                R = _rot_z(rng.uniform(-rot_deg, rot_deg))
            if scale_jitter > 0 and t > 0:
                s = float(rng.uniform(1.0 - scale_jitter, 1.0 + scale_jitter))
            if t > 0 and (rot_deg > 0 or scale_jitter > 0):
                x = x.copy()
                x[:, :3] = (x[:, :3] @ R.T) * s
                x[:, 3:6] = x[:, 3:6] @ R.T
            out = model(torch.from_numpy(x).unsqueeze(0).to(device))
            fine.append(((out["fine"][0].cpu().numpy() / s) @ R) * SCALE_MM + centre)
            coarse.append(((out["coarse"][0].cpu().numpy() / s) @ R) * SCALE_MM + centre)
    return aggregate(fine, agg), aggregate(coarse, agg)


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rng = np.random.default_rng(args.seed)

    split = load_split(args.split_file)
    if args.subjects:
        subjects = args.subjects
    elif args.split == "cv":
        subjects = cv_folds(split, args.n_folds)[args.fold]["val"]
    elif args.split == "all":
        subjects = sorted(split["train"] + split["val"] + split["test"])
    else:
        subjects = split[args.split]
    print(f"split={args.split}  subjects={len(subjects)}  device={device}")

    s1_model, n_sample = load_stage1(args.stage1_run, device)
    refiners = [load_refiner(r, args.which, device) for r in args.refine_runs]
    margin = refiners[0][1]["margin_mm"] if args.margin_mm is None else args.margin_mm

    out_dir = args.out_dir or os.path.join(args.refine_runs[0], f"eval_{args.split}{args.fold if args.split == 'cv' else ''}")
    os.makedirs(out_dir, exist_ok=True)

    keys, gts = [], []
    preds = {"stage1": [], "stage2_coarse": [], "stage2": [], "stage2_snap": []}
    t0 = time.time()
    for i, sid in enumerate(subjects):
        verts, normals, curv = load_mesh_features(mesh_path(sid))
        snapper = None if args.no_snap else SurfaceSnapper(mesh_path(sid))
        for side in ("left", "right"):
            pts7 = canonical_points(verts, normals, curv, side)
            gt = None
            lp = landmark_path(sid, side)
            if os.path.exists(lp):
                gt = to_canonical(load_landmarks(lp), side)

            # ---- stage 1 ----
            npz = os.path.join(PROCESSED_DIR, f"{sid}_{side}.npz")
            if args.stage1_from == "npz" and os.path.exists(npz):
                d = np.load(npz)
                s1 = predict_stage1(s1_model, d["points"], d["centroid"], float(d["scale"][0]),
                                    n_sample, device, args.stage1_tta, seed=args.seed + i)
            else:
                p, c, s = stage1_input(pts7, rng)
                s1 = predict_stage1(s1_model, p, c, s, n_sample, device, args.stage1_tta, seed=args.seed + i)

            # ---- stage 2 ----
            box_lm = gt if (args.oracle_box and gt is not None) else s1
            fine, coarse = None, None
            for _ in range(max(1, args.iterate)):
                fine, coarse = run_refiners(refiners, pts7, box_lm, margin, args.tta, device, rng,
                                            rot_deg=args.tta_rot_deg, box_jitter_mm=args.tta_box_mm,
                                            scale_jitter=args.tta_scale, agg=args.agg,
                                            heatmap_temp=args.heatmap_temp)
                box_lm = fine

            snap = fine
            if snapper is not None:
                snap = to_canonical(snapper(from_canonical(fine, side)), side)

            keys.append((sid, side))
            preds["stage1"].append(s1)
            preds["stage2_coarse"].append(coarse)
            preds["stage2"].append(fine)
            preds["stage2_snap"].append(snap)
            if gt is not None:
                gts.append(gt)
        print(f"  [{i+1}/{len(subjects)}] {sid}  {time.time()-t0:.0f}s", flush=True)

    results = {"split": args.split, "subjects": subjects, "stage1_run": args.stage1_run,
               "refine_runs": args.refine_runs, "tta": args.tta, "stage1_tta": args.stage1_tta,
               "iterate": args.iterate, "snap": not args.no_snap, "oracle_box": args.oracle_box}
    if len(gts) == len(keys):
        gts = np.stack(gts)
        print("\n=== RESULTS (%d ears, %d landmarks) ===" % (len(keys), len(keys) * N_LM))
        for name in ("stage1", "stage2_coarse", "stage2", "stage2_snap"):
            m = med_metrics(np.stack(preds[name]), gts)
            results[name] = m
            print(format_metrics(name, m))
        final = "stage2" if args.no_snap else "stage2_snap"
        per_ear = results[final]["per_ear_mm"]
        worst = sorted(zip(per_ear, keys), reverse=True)[:5]
        print("\nworst ears (%s): " % final + ", ".join(f"{s}_{d}={e:.2f}" for e, (s, d) in worst))
        print(f"\ngain over stage 1: {results['stage1']['med_mm'] - results[final]['med_mm']:+.3f} mm")

    json.dump(results, open(os.path.join(out_dir, "results.json"), "w"), indent=1)
    final_name = "stage2" if args.no_snap else "stage2_snap"
    with open(os.path.join(out_dir, "predictions.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["subject_id", "side", "landmark_index", "contour", "model_name",
                    "pred_x_mm", "pred_y_mm", "pred_z_mm", "confidence"])
        for (sid, side), p in zip(keys, preds[final_name]):
            p = from_canonical(p, side)
            for k in range(N_LM):
                w.writerow([sid, side, k, contour_for_index(k), "cascade",
                            f"{p[k,0]:.4f}", f"{p[k,1]:.4f}", f"{p[k,2]:.4f}", "1.0"])
    np.savez_compressed(os.path.join(out_dir, "predictions_all_stages.npz"),
                        keys=np.array(keys), **{k: np.stack(v) for k, v in preds.items()})
    print(f"\nsaved to {out_dir}")


if __name__ == "__main__":
    main()
