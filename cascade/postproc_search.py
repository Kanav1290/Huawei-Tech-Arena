"""
postproc_search.py  --  score post-processing variants on out-of-fold predictions (CPU).

    python postproc_search.py eval_cv/fold0 eval_cv/fold1 ... [--test eval_cv/test8] [--only name,name]
    python postproc_search.py --fake            # synthetic folds from real GT, smoke-tests every variant

Each fold dir holds predictions_all_stages.npz from evaluate_cascade.py.
Variants live in variants/*.py (see variants/_base.py for the interface).
Everything fitted uses the OTHER folds' ground truth (nested CV); apply()
never sees ground truth. Baseline is the shipped estimator's output
(anchor re-spacing of the raw stage-2 ensemble).
"""

import os
import sys
import glob
import time
import argparse
import importlib.util
import traceback

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "variants"))
os.environ.setdefault("HUAWEI_DIR", os.path.dirname(HERE))

from common import landmark_path, load_landmarks, to_canonical, CONTOUR_SLICES   # noqa: E402
from _base import Fold, base, per_ear_error                                       # noqa: E402


# ------------------------------------------------------------------ #
# data                                                                 #
# ------------------------------------------------------------------ #
def gt_for(keys):
    return np.stack([to_canonical(load_landmarks(landmark_path(s, side)), side) for s, side in keys]).astype(np.float64)


def load_fold(d):
    z = np.load(os.path.join(d, "predictions_all_stages.npz"), allow_pickle=True)
    keys = [tuple(k) for k in z["keys"]]
    return Fold(keys, z["stage2"].astype(np.float64), z["stage2_snap"].astype(np.float64), gt_for(keys))


def make_fake_folds(n_folds=3, per_fold=6, seed=0):
    """
    Synthetic predictions with a realistic error structure, for smoke tests only:
    along-contour shift (dominant, as in the report), across-contour noise,
    a fixed per-landmark bias, a growing inner-helix tail error, and S = P
    snapped toward GT (GT lies on the surface).
    """
    from common import LM_DIR
    rng = np.random.default_rng(seed)
    sids = sorted({os.path.basename(p).split("_")[0] for p in glob.glob(os.path.join(LM_DIR, "P*_left_ear_landmarks.csv"))})
    sids = list(rng.permutation(sids)[: n_folds * per_fold])
    bias = rng.normal(0, 0.35, (85, 3))
    folds = []
    for k in range(n_folds):
        keys = [(s, side) for s in sids[k * per_fold:(k + 1) * per_fold] for side in ("left", "right")]
        G = gt_for(keys)
        P = G.copy()
        for sl in CONTOUR_SLICES.values():
            seg = G[:, sl]
            tang = np.gradient(seg, axis=1)
            tang /= np.linalg.norm(tang, axis=-1, keepdims=True).clip(1e-6)
            along = rng.normal(0, 0.9, (len(G), seg.shape[1], 1))
            P[:, sl] = seg + along * tang + rng.normal(0, 0.4, seg.shape)
        P[:, 65:75] += rng.normal(0, 1.0, (len(G), 10, 3)) * np.linspace(0.5, 1.5, 10)[None, :, None]
        P += bias
        S = 0.7 * P + 0.3 * G + rng.normal(0, 0.15, P.shape)
        folds.append(Fold(keys, P, S, G))
    return folds


# ------------------------------------------------------------------ #
# variants                                                             #
# ------------------------------------------------------------------ #
def load_variants(only=None):
    out, errors = [], []
    for path in sorted(glob.glob(os.path.join(HERE, "variants", "*.py"))):
        name = os.path.basename(path)[:-3]
        if name.startswith("_"):
            continue
        try:
            spec = importlib.util.spec_from_file_location(name, path)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            for v in getattr(mod, "VARIANTS", []):
                v.module = name
                if only is None or v.name in only or name in only:
                    out.append(v)
        except Exception:
            errors.append((name, traceback.format_exc()))
    return out, errors


# ------------------------------------------------------------------ #
# scoring                                                              #
# ------------------------------------------------------------------ #
def score(variants, folds, test=None):
    rows = []
    n_ears = sum(len(f.keys) for f in folds)
    base_err = np.concatenate([per_ear_error(base(f), f.G) for f in folds])
    print(f"{len(folds)} folds, {n_ears} ears; baseline (shipped) MED = {base_err.mean():.4f} mm\n")
    print(f"{'variant':34s} {'MED':>8s} {'vs base':>9s} {'ears better':>12s} {'sec':>5s}   status")
    print(f"{'base = anchor re-spacing (shipped)':34s} {base_err.mean():8.4f} {0:+9.4f} {'-':>12s}")
    for v in variants:
        t0 = time.time()
        try:
            errs = []
            for k, f in enumerate(folds):
                others = [g for j, g in enumerate(folds) if j != k]
                params = v.fit(others)
                pred = np.asarray(v.apply(Fold(f.keys, f.P, f.S, None), params), dtype=np.float64)
                assert pred.shape == f.G.shape, f"shape {pred.shape}"
                assert np.isfinite(pred).all(), "non-finite output"
                errs.append(per_ear_error(pred, f.G))
            e = np.concatenate(errs)
            better = (e < base_err).mean() * 100
            rows.append((v.name, e.mean(), e.mean() - base_err.mean(), better, time.time() - t0, "ok", v.module))
        except Exception as ex:
            rows.append((v.name, np.nan, np.nan, np.nan, time.time() - t0, f"FAILED {type(ex).__name__}: {ex}", v.module))
    rows.sort(key=lambda r: (np.nan_to_num(r[1], nan=9e9)))
    for name, m, d, b, t, status, mod in rows:
        print(f"{name:34s} {m:8.4f} {d:+9.4f} {b:11.1f}% {t:5.1f}   {status}")
    if test is not None:
        print(f"\n--- test split ({len(test.keys)} ears, full ensemble); fitted on all folds ---")
        b = per_ear_error(base(test), test.G).mean()
        print(f"{'base':34s} {b:8.4f}")
        for v in variants:
            try:
                pred = v.apply(Fold(test.keys, test.P, test.S, None), v.fit(folds))
                m = per_ear_error(np.asarray(pred, dtype=np.float64), test.G).mean()
                print(f"{v.name:34s} {m:8.4f} {m - b:+9.4f}")
            except Exception as ex:
                print(f"{v.name:34s}   FAILED {ex}")
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folds", nargs="*")
    ap.add_argument("--test", default=None)
    ap.add_argument("--only", default=None, help="comma-separated variant or module names")
    ap.add_argument("--fake", action="store_true", help="synthetic folds for smoke testing")
    args = ap.parse_args()
    only = set(args.only.split(",")) if args.only else None
    variants, errors = load_variants(only)
    for name, tb in errors:
        print(f"!! variant module {name} failed to import:\n{tb}")
    if args.fake:
        folds, test = make_fake_folds(), None
    else:
        folds = [load_fold(d) for d in args.folds]
        test = load_fold(args.test) if args.test else None
    score(variants, folds, test)
    if errors:
        sys.exit(1)


if __name__ == "__main__":
    main()
