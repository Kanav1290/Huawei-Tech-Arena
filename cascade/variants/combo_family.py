"""
Combinations: a label-free transform T (tail rule / snap blend) followed by a
per-landmark bias table fitted, on the OTHER folds, to the output of that same
transform, so the two corrections do not double count. Also blended-strength
tail rules.
"""

import numpy as np

from _base import Variant, Fold, base, respace, pairs_by_subject
from baseline_family import _steps, _apply_tail


def _tail(fold, kind):
    P, R = np.asarray(fold.P, dtype=np.float64), base(fold)
    s_anchor = _steps(R, 55, 64)
    if kind == "anchors":
        s = s_anchor
    elif kind == "lr_avg+network":
        s = s_anchor.copy()
        for idx in pairs_by_subject(fold.keys).values():
            if len(idx) == 2:
                s[idx] = s_anchor[idx].mean()
        s = 0.5 * (s + _steps(P, 64, 74))
    else:
        raise ValueError(kind)
    return _apply_tail(P, R, s)


TRANSFORMS = {
    "respaced": lambda f: base(f),
    "tail:anchors": lambda f: _tail(f, "anchors"),
    "tail:anchors@0.5": lambda f: 0.5 * _tail(f, "anchors") + 0.5 * base(f),
    "tail:lrnet@0.5": lambda f: 0.5 * _tail(f, "lr_avg+network") + 0.5 * base(f),
    "snap0.5": lambda f: respace(0.5 * np.asarray(f.P, dtype=np.float64) + 0.5 * np.asarray(f.S, dtype=np.float64)),
}


def _bias_after(tname, alpha, tail_only=False):
    T = TRANSFORMS[tname]

    def fit(folds):
        out = np.concatenate([T(Fold(f.keys, f.P, f.S, None)) for f in folds])
        G = np.concatenate([f.G for f in folds])
        b = (out - G).mean(axis=0)
        if tail_only:
            m = np.zeros(85, bool); m[65:75] = True
            b = b * m[:, None]
        return b

    def apply(fold, b):
        return T(fold) - alpha * b

    return Variant(f"{tname}+bias{'_tail' if tail_only else ''}:{alpha}", fit, apply,
                   description=f"{tname}, then subtract {alpha} x bias table fitted on that output")


VARIANTS = [
    Variant("tail:anchors@0.5", None, lambda f, _: TRANSFORMS["tail:anchors@0.5"](f)),
    Variant("tail:anchors@0.75", None, lambda f, _: 0.75 * _tail(f, "anchors") + 0.25 * base(f)),
    _bias_after("respaced", 0.5, tail_only=True),
    _bias_after("respaced", 1.0, tail_only=True),
    _bias_after("tail:anchors", 0.5),
    _bias_after("tail:anchors", 1.0),
    _bias_after("tail:anchors@0.5", 0.5),
    _bias_after("tail:lrnet@0.5", 0.5),
    _bias_after("snap0.5", 0.5),
]
