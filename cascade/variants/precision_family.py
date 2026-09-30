"""
Numerical / definitional refinements of the (now enabled) anchor + tail rule:

  fine sampling     spline arc-length table with 4000 samples and linear
                    interpolation instead of nearest-of-400 (removes ~0.04 mm
                    along-curve rounding on every re-spaced landmark)
  tail context      tail curve fitted through 60..74 / 62..74 instead of 64..74
  tail step ratio   step = ratio x (55-64 step), ratio fitted on other folds' GT
"""

import numpy as np
from scipy.interpolate import splprep, splev

from _base import Variant, base
from baseline_family import _steps
import anchor_resample as ar

ANCHORS = ar.ANCHORS


def _curve(P, n=4000):
    k = min(3, len(P) - 1)
    try:
        tck, _ = splprep([P[:, 0], P[:, 1], P[:, 2]], s=0.0, k=k)
    except Exception:
        return None
    u = np.linspace(0, 1, n)
    C = np.stack(splev(u, tck), axis=1)
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(C, axis=0), axis=1))])
    return C, s


def _at(C, s, t):
    """Point at arc length t by linear interpolation of the table."""
    t = np.clip(t, 0, s[-1])
    j = np.searchsorted(s, t, side="right").clip(1, len(s) - 1)
    w = (t - s[j - 1]) / np.maximum(s[j] - s[j - 1], 1e-12)
    return (1 - w) * C[j - 1] + w * C[j]


def _resample_segment(P, n_samples):
    n = len(P)
    if n < 3:
        return P
    cs = _curve(P, n_samples)
    if cs is None:
        return P
    C, s = cs
    out = np.stack([_at(C, s, t) for t in np.linspace(0, s[-1], n)])
    out[0], out[-1] = P[0], P[-1]
    return out


def apply_one(pred, n_samples=4000, tail=True, tail_ctx=64, step_ratio=1.0):
    """Same structure as anchor_resample.apply, with the refinements above."""
    out = pred.copy()
    for name, anchors in ANCHORS.items():
        for a, b in zip(anchors[:-1], anchors[1:]):
            out[a:b + 1] = _resample_segment(pred[a:b + 1], n_samples)
    if not tail:
        return out
    step = np.linalg.norm(np.diff(out[55:65], axis=0), axis=1).mean() * step_ratio
    ctx = pred[tail_ctx:75]                          # curve through tail_ctx..74
    cs = _curve(ctx, n_samples)
    if cs is None:
        return out
    C, s = cs
    # arc-length position of point 64 on the context curve
    s64 = s[np.argmin(np.linalg.norm(C - pred[64], axis=1))]
    for i in range(1, 11):
        out[64 + i] = _at(C, s, s64 + i * step)
    return out


def _v(name, **kw):
    return Variant(name, None, lambda fold, _: np.stack([apply_one(p, **kw) for p in np.asarray(fold.P, dtype=np.float64)]))


def _ratio_fit(folds):
    r = []
    for f in folds:
        r.append(_steps(f.G, 64, 74) / _steps(f.G, 55, 64))      # per-ear GT tail step / 55-64 step
    r = np.concatenate(r)
    return float(np.median(r))


def _ratio_variant(name, **kw):
    return Variant(name, _ratio_fit,
                   lambda fold, ratio: np.stack([apply_one(p, step_ratio=ratio, **kw) for p in np.asarray(fold.P, dtype=np.float64)]))


VARIANTS = [
    _v("fine:notail", tail=False),                       # only the sampling fix, vs shipped base
    _v("fine:tail"),                                     # sampling fix + tail rule
    _v("fine:tail:ctx62", tail_ctx=62),
    _v("fine:tail:ctx60", tail_ctx=60),
    _v("fine:tail:ctx58", tail_ctx=58),
    _ratio_variant("fine:tail:ratio_fit"),
    _ratio_variant("fine:tail:ctx60:ratio_fit", tail_ctx=60),
    Variant("shipped_tail", None, lambda fold, _: np.stack([ar.apply(p, tail=True) for p in np.asarray(fold.P, dtype=np.float64)])),
]
