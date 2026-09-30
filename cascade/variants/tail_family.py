"""
Refinements of the winning tail rule: combined with half-snap, gated on the
disagreement between the network's own tail spacing and the anchor step, and
with a capped step ratio. All label-free.
"""

import numpy as np

from _base import Variant, base, respace
from baseline_family import _steps, _apply_tail


def _rule(P, R):
    return _apply_tail(P, R, _steps(R, 55, 64))


def _tail_snap(alpha):
    def apply(fold, _):
        P = np.asarray(fold.P, dtype=np.float64)
        Pm = (1 - alpha) * P + alpha * np.asarray(fold.S, dtype=np.float64)
        return _rule(Pm, respace(Pm))
    return Variant(f"tail:anchors+snap{alpha}", None, apply)


def _gated(tau):
    """Apply the rule only to ears whose network tail step differs from the anchor step by > tau."""
    def apply(fold, _):
        P, R = np.asarray(fold.P, dtype=np.float64), base(fold)
        s_a, s_n = _steps(R, 55, 64), _steps(P, 64, 74)
        T = _rule(P, R)
        gate = np.abs(s_n - s_a) / np.maximum(s_a, 1e-6) > tau
        out = R.copy(); out[gate] = T[gate]
        return out
    return Variant(f"tail:anchors:gate{tau}", None, apply)


def _capped(ratio):
    """Step clipped to within [1/ratio, ratio] x the network's own tail step."""
    def apply(fold, _):
        P, R = np.asarray(fold.P, dtype=np.float64), base(fold)
        s_a, s_n = _steps(R, 55, 64), _steps(P, 64, 74)
        s = np.clip(s_a, s_n / ratio, s_n * ratio)
        return _apply_tail(P, R, s)
    return Variant(f"tail:anchors:cap{ratio}", None, apply)


def _partial(n_pts):
    """Apply the rule only to the first n_pts tail landmarks (65..64+n), keep the rest raw."""
    def apply(fold, _):
        P, R = np.asarray(fold.P, dtype=np.float64), base(fold)
        T = _rule(P, R)
        out = R.copy(); out[:, 65:65 + n_pts] = T[:, 65:65 + n_pts]
        return out
    return Variant(f"tail:anchors:first{n_pts}", None, apply)


VARIANTS = [_tail_snap(0.5), _tail_snap(1.0), _gated(0.05), _gated(0.15), _capped(1.3), _capped(1.6),
            _partial(5), _partial(8)]
