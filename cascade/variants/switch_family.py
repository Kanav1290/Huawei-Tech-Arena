"""
Per-contour selection: for each contour choose, on the OTHER folds, the best of
{raw, re-spaced, snapped+re-spaced, half-snap+re-spaced} and apply that choice.
Four categorical parameters only, so it transfers. Also a per-landmark version
of the snap weight (85 scalars in [0,1] chosen on other folds, then smoothed).
"""

import numpy as np

from _base import Variant, base, respace, per_ear_error, CONTOURS


def _candidates(fold):
    P, S = np.asarray(fold.P, dtype=np.float64), np.asarray(fold.S, dtype=np.float64)
    return {
        "raw": P,
        "respaced": respace(P),
        "snap1_respaced": respace(S),
        "snap0.5_respaced": respace(0.5 * P + 0.5 * S),
    }


def _contour_switch_fit(folds):
    choice = {}
    for name, sl in CONTOURS.items():
        errs = {}
        for f in folds:
            for cname, pred in _candidates(f).items():
                e = np.linalg.norm(pred[:, sl] - f.G[:, sl], axis=-1).mean()
                errs[cname] = errs.get(cname, 0.0) + e
        choice[name] = min(errs, key=errs.get)
    return choice


def _contour_switch_apply(fold, choice):
    cands = _candidates(fold)
    out = base(fold).copy()
    for name, sl in CONTOURS.items():
        out[:, sl] = cands[choice[name]][:, sl]
    return out


def _lm_snap_fit(folds):
    """Per-landmark snap weight in {0, .25, .5, .75, 1} minimising error on other folds."""
    grid = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
    tot = np.zeros((len(grid), 85))
    for f in folds:
        P, S = np.asarray(f.P, dtype=np.float64), np.asarray(f.S, dtype=np.float64)
        for gi, a in enumerate(grid):
            pred = respace((1 - a) * P + a * S)
            tot[gi] += np.linalg.norm(pred - f.G, axis=-1).mean(axis=0)
    w = grid[tot.argmin(axis=0)]
    # smooth along each contour so neighbouring landmarks share a weight
    for sl in CONTOURS.values():
        seg = w[sl]
        w[sl] = np.convolve(np.pad(seg, 1, mode="edge"), [0.25, 0.5, 0.25], mode="valid")
    return w


def _lm_snap_apply(fold, w):
    P, S = np.asarray(fold.P, dtype=np.float64), np.asarray(fold.S, dtype=np.float64)
    return respace((1 - w[None, :, None]) * P + w[None, :, None] * S)


VARIANTS = [
    Variant("contour_switch", _contour_switch_fit, _contour_switch_apply,
            description="per contour: best of raw / respaced / snap / half-snap chosen on other folds"),
    Variant("landmark_snap_weight", _lm_snap_fit, _lm_snap_apply,
            description="per-landmark snap weight chosen on other folds, smoothed along contour"),
]
