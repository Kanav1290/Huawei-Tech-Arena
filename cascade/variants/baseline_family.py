"""
First-round candidates: inner-helix tail step estimates, interior-anchor
arc-length prior, snap blends, per-landmark bias correction. All label-free
at apply time; anything fitted uses only the other folds' ground truth.
"""

import numpy as np

from _base import (Variant, Fold, respace, base, chord_cum, point_at_fraction,
                   pairs_by_subject, ANCHORS, TAIL_IDX)
import anchor_resample as ar


# ------------------------------------------------------------------ #
# inner-helix tail: re-space 65-74 along the predicted tail curve      #
# ------------------------------------------------------------------ #
def _steps(X, lo, hi):
    return np.linalg.norm(np.diff(X[:, lo:hi + 1], axis=1), axis=-1).mean(1)


def _apply_tail(P, R, step_vec):
    out = R.copy()
    for n in range(len(P)):
        cs = ar.curve_through(P[n, 64:75])
        if cs is None:
            continue
        C, s = cs
        for i in range(1, 11):
            t = min(i * step_vec[n], s[-1])
            out[n, 64 + i] = C[np.searchsorted(s, t, side="left").clip(0, len(C) - 1)]
        out[n, 64] = R[n, 64]
    return out


def _tail_variant(kind, blend=1.0):
    def fit(folds):
        if kind == "population":
            return float(np.mean([_steps(f.G, 55, 64).mean() for f in folds])) if folds else None
        return None

    def apply(fold, params):
        P, R = fold.P, base(fold)
        s_anchor = _steps(R, 55, 64)
        s_net = _steps(P, 64, 74)
        if kind == "anchors":
            s = s_anchor
        elif kind == "network":
            s = s_net
        elif kind == "lr_avg":
            s = s_anchor.copy()
            for idx in pairs_by_subject(fold.keys).values():
                if len(idx) == 2:
                    s[idx] = s_anchor[idx].mean()
        elif kind == "lr_avg+network":
            s = s_anchor.copy()
            for idx in pairs_by_subject(fold.keys).values():
                if len(idx) == 2:
                    s[idx] = s_anchor[idx].mean()
            s = 0.5 * (s + s_net)
        elif kind == "population":
            if params is None:
                return R
            s = np.full(len(P), params)
        else:
            raise ValueError(kind)
        T = _apply_tail(P, R, s)
        return blend * T + (1 - blend) * R

    return Variant(f"tail:{kind}" + (f"@{blend}" if blend != 1.0 else ""), fit, apply,
                   description=f"inner-helix tail 65-74 re-spaced at step from {kind}")


# ------------------------------------------------------------------ #
# interior anchors toward population arc-length fraction               #
# ------------------------------------------------------------------ #
def _prior_fit(folds):
    G = np.concatenate([f.G for f in folds])
    prior = {}
    for cname, anchors in ANCHORS.items():
        lo, hi = anchors[0], anchors[-1]
        cum = chord_cum(G, lo, hi)
        for a in anchors[1:-1]:
            prior[a] = float((cum[:, a - lo] / cum[:, -1]).mean())
    return prior


def _prior_variant(alpha):
    def apply(fold, prior):
        R = base(fold)
        out = R.copy()
        for cname, anchors in ANCHORS.items():
            lo, hi = anchors[0], anchors[-1]
            for a in anchors[1:-1]:
                placed = point_at_fraction(R, lo, hi, np.full(len(R), prior[a]))
                out[:, a] = alpha * placed + (1 - alpha) * R[:, a]
        return respace(out)
    return Variant(f"prior:{alpha}", _prior_fit, apply,
                   description="interior anchors blended toward population arc-length fraction, re-spaced")


# ------------------------------------------------------------------ #
# snap blends                                                          #
# ------------------------------------------------------------------ #
def _snap_variant(alpha, order):
    def apply(fold, _):
        if order == "before":       # blend raw with snapped, then re-space
            return respace(alpha * fold.S + (1 - alpha) * fold.P)
        R = base(fold)              # re-space, then blend with re-spaced snapped
        return alpha * respace(fold.S) + (1 - alpha) * R
    return Variant(f"snap:{alpha}:{order}", None, apply,
                   description=f"{alpha} x surface-snapped blend, snapping {order} re-spacing")


# ------------------------------------------------------------------ #
# per-landmark bias correction (nested: fitted on other folds)         #
# ------------------------------------------------------------------ #
def _bias_fit(folds):
    R = np.concatenate([base(f) for f in folds])
    G = np.concatenate([f.G for f in folds])
    return (R - G).mean(axis=0)                     # (85, 3)


def _bias_variant(alpha):
    def apply(fold, bias):
        return base(fold) - alpha * bias
    return Variant(f"bias:{alpha}", _bias_fit, apply,
                   description="subtract alpha x mean per-landmark residual fitted on other folds")


def _bias_per_contour_variant(alpha):
    """Same but one 3-vector per contour (fewer parameters, more robust)."""
    def fit(folds):
        b = _bias_fit(folds)
        out = np.zeros_like(b)
        for sl in ar.CONTOUR_SLICES.values():
            out[sl] = b[sl].mean(axis=0)
        return out
    def apply(fold, bias):
        return base(fold) - alpha * bias
    return Variant(f"bias_contour:{alpha}", fit, apply,
                   description="subtract alpha x mean per-contour residual (3 numbers per contour)")


VARIANTS = [
    Variant("raw", None, lambda fold, _: np.asarray(fold.P, dtype=np.float64),
            description="network output, no post-processing"),
    _tail_variant("anchors"),
    _tail_variant("network"),
    _tail_variant("lr_avg"),
    _tail_variant("lr_avg+network"),
    _tail_variant("lr_avg+network", blend=0.5),
    _tail_variant("population"),
    _prior_variant(0.25),
    _prior_variant(0.5),
    _snap_variant(0.5, "before"),
    _snap_variant(1.0, "before"),
    _snap_variant(0.5, "after"),
    _bias_variant(0.5),
    _bias_variant(1.0),
    _bias_per_contour_variant(0.5),
    _bias_per_contour_variant(1.0),
]
