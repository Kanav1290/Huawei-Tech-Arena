"""
pseudo_label.py

Self-training data from EXTERNAL head meshes (no annotations): run the full
cascade ensemble on each mesh, keep the prediction as a pseudo landmark set,
and write stage-2 training files in the same format as preprocess_refine.py
so train_refine.py can add them to the training set (never to validation)
with --extra_subjects.

    python pseudo_label.py --src "../Data/external/hutubs/3D head meshes/*.ply" --scale 1000 --prefix H \
        --stage1_run <stage1 run> --refine_runs <run> ... [--tta 8 --tta_rot_deg 5]

Output: Data/processed_refine/<prefix><stem>_{left,right}.npz  (+ a list file
Data/pseudo_<prefix>.txt with the subject ids written)
"""

import os
import glob
import argparse
import numpy as np
import torch

from common import DATA_DIR, REFINE_DIR, mesh_features_from_arrays, canonical_points, from_canonical, to_canonical
from stage1 import load_stage1, stage1_input, predict_stage1
from evaluate_cascade import load_refiner, run_refiners
from anchor_resample import apply as anchor_apply
from preprocess_external import load_external
from preprocess_refine import crop_box, STORE_MARGIN


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--prefix", default="H")
    ap.add_argument("--stage1_run", required=True)
    ap.add_argument("--refine_runs", nargs="+", required=True)
    ap.add_argument("--tta", type=int, default=8)
    ap.add_argument("--stage1_tta", type=int, default=4)
    ap.add_argument("--tta_rot_deg", type=float, default=5.0)
    ap.add_argument("--margin_mm", type=float, default=10.0,
                    help="stage-2 box margin beyond the stage-1 landmarks. 10 mm is what the shipped "
                         "estimator uses; the previous rounds silently used the training value (6 mm)")
    ap.add_argument("--store_margin", type=float, default=STORE_MARGIN)
    ap.add_argument("--max_points", type=int, default=65536)
    ap.add_argument("--min_box_points", type=int, default=8000,
                    help="skip ears whose stage-1 box holds fewer vertices (scan holes, bad frame)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rng = np.random.default_rng(args.seed)
    files = sorted(glob.glob(os.path.expanduser(args.src)))
    print(f"=== {len(files)} meshes, {len(args.refine_runs)} refiners, device {device}")
    s1_model, n_sample = load_stage1(args.stage1_run, device)
    refiners = [load_refiner(r, "best", device) for r in args.refine_runs]
    margin = args.margin_mm if args.margin_mm is not None else refiners[0][1]["margin_mm"]
    print(f"=== stage-2 box margin {margin} mm, tta {args.tta} x rot +-{args.tta_rot_deg} deg, anchor re-spacing on")
    os.makedirs(REFINE_DIR, exist_ok=True)

    written, skipped = [], []
    for i, path in enumerate(files):
        stem = os.path.splitext(os.path.basename(path))[0].split("_")[0]     # pp10_3DheadMesh -> pp10
        sid = f"{args.prefix}{stem}"
        outs = {s: os.path.join(REFINE_DIR, f"{sid}_{s}.npz") for s in ("left", "right")}
        if not args.overwrite and all(os.path.exists(p) for p in outs.values()):
            written.append(sid); continue
        v, f = load_external(path, args.scale)
        verts, normals, curv = mesh_features_from_arrays(v, f)
        for side in ("left", "right"):
            pts7 = canonical_points(verts, normals, curv, side)
            p, c, s = stage1_input(pts7, rng)
            if len(p) < args.min_box_points:
                skipped.append(f"{sid}_{side}({len(p)} pts)"); continue
            coarse = predict_stage1(s1_model, p, c, s, n_sample, device, args.stage1_tta, seed=args.seed)
            fine, _ = run_refiners(refiners, pts7, coarse, margin, args.tta, device, rng, rot_deg=args.tta_rot_deg)
            lm = anchor_apply(np.asarray(fine, dtype=np.float64)).astype(np.float32)   # canonical frame
            lo = lm.min(axis=0) - args.store_margin
            hi = lm.max(axis=0) + args.store_margin
            crop = crop_box(pts7, lo, hi)
            if len(crop) > args.max_points:
                crop = crop[rng.choice(len(crop), args.max_points, replace=False)]
            np.savez_compressed(outs[side], points=crop.astype(np.float32), landmarks=lm,
                                lo=lo.astype(np.float32), hi=hi.astype(np.float32),
                                sid=np.array(sid), side=np.array(side), pseudo=np.array(True))
        if all(os.path.exists(p) for p in outs.values()):
            written.append(sid)
        print(f"  [{i+1}/{len(files)}] {sid}", flush=True)

    # the list file covers EVERY pseudo-labelled subject with this prefix on disk, so several
    # source datasets (e.g. two SONICOM folders) can be labelled in separate runs
    all_ids = sorted({os.path.basename(p)[:-len("_left.npz")] for p in glob.glob(os.path.join(REFINE_DIR, f"{args.prefix}*_left.npz"))
                      if os.path.exists(p.replace("_left.npz", "_right.npz"))})
    list_path = os.path.join(DATA_DIR, f"pseudo_{args.prefix}.txt")
    with open(list_path, "w") as fh:
        fh.write("\n".join(all_ids) + "\n")
    print(f"\nDone. {len(set(written))} subjects labelled this run; {len(all_ids)} with prefix {args.prefix} -> {list_path}; skipped: {skipped or 'none'}")


if __name__ == "__main__":
    main()
