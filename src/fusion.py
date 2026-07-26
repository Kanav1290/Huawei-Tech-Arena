"""
fusion.py

Combines the landmark predictions of several trained backbones into one set.

The motivation is that the backbones are not uniformly better or worse than one
another -- they win different contours. On the runs measured so far:

    contour         PointNet++   PTv3
    outer_helix        1.595     1.657
    concha             1.083     1.126
    inner_helix        1.645     1.684
    sup_antihelix      1.427     1.260     <- PTv3 wins this one

so simply taking the best model per contour already beats either model alone.
Blending does better still, because the two disagree in partly independent ways.

A weight is fitted per (contour, axis): each axis of each contour gets its own
convex combination of the models. That is the finest split the data supports --
30 val ears x 10-30 landmarks per contour -- and it is where the signal is,
since the backbones differ most in how they resolve depth versus in-plane
position.

Weights are fitted on the validation split and then frozen. Test is read once,
with the frozen weights, and never fitted on. Run evaluate.py with
--split val and --split test for each model first, to produce the dumps:

    python3 evaluate.py --checkpoint ckpt_pn2.pt  --tag pointnet2 --split val
    python3 evaluate.py --checkpoint ckpt_pn2.pt  --tag pointnet2 --split test
    python3 evaluate.py --checkpoint ckpt_ptv3.pt --tag ptv3      --split val
    python3 evaluate.py --checkpoint ckpt_ptv3.pt --tag ptv3      --split test
    python3 fusion.py --tags pointnet2 ptv3
"""

import os
import json
import argparse
import itertools
import numpy as np

from config import RESULTS_DIR

CONTOUR_SLICES = {
    "outer_helix":   slice(0,  25),
    "concha":        slice(25, 55),
    "inner_helix":   slice(55, 75),
    "sup_antihelix": slice(75, 85),
}
AXES = ["x", "y", "z"]
N_LM = 85


def load_dump(tag, split):
    path = os.path.join(RESULTS_DIR, f"predictions_{tag}_{split}.npz")
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"missing {path} -- run: python3 evaluate.py --tag {tag} --split {split}"
        )
    d = np.load(path, allow_pickle=True)
    return d["preds"].astype(np.float64), d["gts"].astype(np.float64), \
        [str(e) for e in d["ear_ids"]]


def load_aligned(tags, split):
    """Loads every model's dump for a split and aligns them by ear id."""
    preds, gts, ids = {}, None, None
    for tag in tags:
        p, g, e = load_dump(tag, split)
        if ids is None:
            ids, gts = e, g
        else:
            if e != ids:
                order = {name: i for i, name in enumerate(e)}
                try:
                    idx = np.array([order[name] for name in ids])
                except KeyError as exc:
                    raise ValueError(
                        f"{tag} '{split}' dump covers different ears than the first "
                        f"model -- were they evaluated on the same split.json?"
                    ) from exc
                p, g = p[idx], g[idx]
            if not np.allclose(g, gts, atol=1e-4):
                raise ValueError(
                    f"{tag} '{split}' ground truth differs from the first model's. "
                    "The dumps come from different splits or preprocessing."
                )
        preds[tag] = p
    return preds, gts, ids


def med(pred, gt):
    """Mean Euclidean distance in mm, the challenge metric."""
    return float(np.linalg.norm(pred - gt, axis=-1).mean())


def fit_weights(preds, gts, tags, step=0.05):
    """Per (contour, axis) convex weights over models, chosen on this split.

    Grid search rather than least squares: the objective is Euclidean distance,
    not per-axis squared error, and constraining to the simplex keeps the
    combination interpretable and stops any model getting a negative weight.
    """
    grid = np.arange(0.0, 1.0 + 1e-9, step)
    simplex = [w for w in itertools.product(grid, repeat=len(tags))
               if abs(sum(w) - 1.0) < 1e-9]

    weights = {}
    for contour, sl in CONTOUR_SLICES.items():
        stack = np.stack([preds[t][:, sl, :] for t in tags])   # (M, E, P, 3)
        target = gts[:, sl, :]
        for ax_i, ax in enumerate(AXES):
            model_ax = stack[:, :, :, ax_i]                      # (M, E, P)
            gt_ax = target[:, :, ax_i]
            best_w, best_err = None, np.inf
            for w in simplex:
                blend = np.tensordot(np.array(w), model_ax, axes=(0, 0))
                err = float(np.abs(blend - gt_ax).mean())
                if err < best_err:
                    best_err, best_w = err, w
            weights[f"{contour}.{ax}"] = list(best_w)
    return weights


def apply_weights(preds, tags, weights):
    n_ears = preds[tags[0]].shape[0]
    out = np.zeros((n_ears, N_LM, 3), dtype=np.float64)
    for contour, sl in CONTOUR_SLICES.items():
        for ax_i, ax in enumerate(AXES):
            w = np.array(weights[f"{contour}.{ax}"])
            stack = np.stack([preds[t][:, sl, ax_i] for t in tags])
            out[:, sl, ax_i] = np.tensordot(w, stack, axes=(0, 0))
    return out


def per_contour_table(pred, gt):
    return {name: med(pred[:, sl, :], gt[:, sl, :])
            for name, sl in CONTOUR_SLICES.items()}


def report(title, pred, gt):
    print(f"\n{title}")
    print(f"  overall MED : {med(pred, gt):.4f} mm")
    for name, value in per_contour_table(pred, gt).items():
        print(f"    {name:16s} {value:.4f} mm")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tags", nargs="+", required=True,
                        help="Model tags to fuse, as passed to evaluate.py --tag")
    parser.add_argument("--step", type=float, default=0.05,
                        help="Weight grid resolution")
    parser.add_argument("--fit_split",  type=str, default="val")
    parser.add_argument("--eval_split", type=str, default="test")
    args = parser.parse_args()

    tags = args.tags
    if len(tags) < 2:
        parser.error("need at least two --tags to fuse")

    # ---- fit on validation ----
    fit_preds, fit_gts, fit_ids = load_aligned(tags, args.fit_split)
    print(f"Fitting on '{args.fit_split}': {len(fit_ids)} ears, {len(tags)} models")
    for t in tags:
        print(f"  {t:12s} {med(fit_preds[t], fit_gts):.4f} mm")

    weights = fit_weights(fit_preds, fit_gts, tags, step=args.step)
    report(f"[{args.fit_split}] fused (in-sample, optimistic)",
           apply_weights(fit_preds, tags, weights), fit_gts)

    # ---- apply, frozen, to the held-out split ----
    ev_preds, ev_gts, ev_ids = load_aligned(tags, args.eval_split)
    print(f"\nApplying frozen weights to '{args.eval_split}': {len(ev_ids)} ears")

    singles = {t: med(ev_preds[t], ev_gts) for t in tags}
    for t in tags:
        report(f"[{args.eval_split}] {t}", ev_preds[t], ev_gts)

    fused = apply_weights(ev_preds, tags, weights)
    report(f"[{args.eval_split}] FUSED", fused, ev_gts)

    best_tag = min(singles, key=singles.get)
    best = singles[best_tag]
    fused_med = med(fused, ev_gts)
    delta = fused_med - best
    print(f"\nBest single model on {args.eval_split}: {best_tag} at {best:.4f} mm")
    print(f"Fused: {fused_med:.4f} mm  ({delta:+.4f} mm, "
          f"{100.0 * delta / best:+.2f}%)")
    if delta >= 0:
        print("Fusion did NOT beat the best single model -- report it as such.")

    out = {
        "tags": tags,
        "fit_split": args.fit_split,
        "eval_split": args.eval_split,
        "weights": weights,
        "single_med_mm": singles,
        "fused_med_mm": fused_med,
        "improvement_mm": -delta,
        "improvement_pct": -100.0 * delta / best,
        "fused_per_contour_mm": per_contour_table(fused, ev_gts),
    }
    path = os.path.join(RESULTS_DIR, f"fusion_{'_'.join(tags)}.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved: {path}")


if __name__ == "__main__":
    main()
