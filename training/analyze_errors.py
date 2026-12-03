"""
analyze_errors.py

Post-hoc analysis of saved cascade predictions. CPU only, seconds.

  1. Splits each landmark's error into the component ALONG the contour
     tangent and the component ACROSS it. Along-contour error is the
     "which point along the ridge is landmark 7" ambiguity; across-contour
     error is real localisation error.
  2. Tests arc-length resampling of each predicted contour (interpolating
     spline, no smoothing, endpoints kept) as a post-process.
  3. Lists the worst ears and the worst landmark indices.

    python analyze_errors.py ../runs_cascade/<run>/eval_test/predictions_all_stages.npz
"""

import sys
import numpy as np
from scipy.interpolate import splprep, splev

from common import CONTOUR_SLICES, landmark_path, load_landmarks, to_canonical


def tangents(P):
    """Unit tangents along an ordered contour (one-sided at the ends)."""
    t = np.zeros_like(P)
    t[1:-1] = P[2:] - P[:-2]
    t[0] = P[1] - P[0]
    t[-1] = P[-1] - P[-2]
    return t / np.linalg.norm(t, axis=1, keepdims=True).clip(1e-9)


def resample_arclength(P, keep_ends=True):
    n = len(P)
    try:
        tck, u = splprep([P[:, 0], P[:, 1], P[:, 2]], s=0.0, k=min(3, n - 1))
    except Exception:
        return P
    out = np.stack(splev(np.linspace(0, 1, n), tck), axis=1).astype(P.dtype)
    if keep_ends:
        out[0], out[-1] = P[0], P[-1]
    return out


def main():
    path = sys.argv[1]
    stage = sys.argv[2] if len(sys.argv) > 2 else "stage2_snap"
    d = np.load(path, allow_pickle=True)
    keys = [tuple(k) for k in d["keys"]]
    P = d[stage].astype(np.float64)                          # (M, 85, 3) canonical
    G = np.stack([to_canonical(load_landmarks(landmark_path(s, side)), side) for s, side in keys]).astype(np.float64)
    E = P - G
    dist = np.linalg.norm(E, axis=-1)
    print(f"{stage}: {len(keys)} ears, MED={dist.mean():.3f} mm\n")

    print("=== along vs across contour (mm, mean over landmarks) ===")
    print(f"{'contour':16s} {'total':>7s} {'along':>7s} {'across':>7s} {'along%':>7s}")
    for name, sl in CONTOUR_SLICES.items():
        along, across = [], []
        for m in range(len(keys)):
            T = tangents(G[m, sl])
            e = E[m, sl]
            a = np.abs((e * T).sum(1))
            c = np.sqrt(np.clip((e ** 2).sum(1) - a ** 2, 0, None))
            along.append(a); across.append(c)
        along = np.concatenate(along); across = np.concatenate(across)
        tot = dist[:, sl].mean()
        print(f"{name:16s} {tot:7.3f} {along.mean():7.3f} {across.mean():7.3f} {100*along.mean()/(along.mean()+across.mean()):6.0f}%")

    print("\n=== arc-length resampling of predicted contours (endpoints kept) ===")
    R = P.copy()
    for name, sl in CONTOUR_SLICES.items():
        for m in range(len(keys)):
            R[m, sl] = resample_arclength(P[m, sl])
        before = dist[:, sl].mean()
        after = np.linalg.norm(R[:, sl] - G[:, sl], axis=-1).mean()
        print(f"{name:16s} before={before:.3f}  after={after:.3f}  delta={after-before:+.3f}")
    print(f"{'overall':16s} before={dist.mean():.3f}  after={np.linalg.norm(R-G,axis=-1).mean():.3f}")

    print("\n=== GT spacing regularity (coefficient of variation of gaps within an ear) ===")
    for name, sl in CONTOUR_SLICES.items():
        g = np.linalg.norm(G[:, sl][:, 1:] - G[:, sl][:, :-1], axis=-1)
        cv = (g.std(1) / g.mean(1)).mean()
        gp = np.linalg.norm(P[:, sl][:, 1:] - P[:, sl][:, :-1], axis=-1)
        cvp = (gp.std(1) / gp.mean(1)).mean()
        print(f"{name:16s} gt_cv={cv:.3f}  pred_cv={cvp:.3f}  mean_gap={g.mean():.2f}mm")

    print("\n=== worst ears ===")
    per_ear = dist.mean(1)
    for i in np.argsort(-per_ear)[:6]:
        print(f"  {keys[i][0]}_{keys[i][1]}: {per_ear[i]:.2f} mm   max landmark {dist[i].max():.1f}")
    print("\n=== worst landmark indices (mean over ears) ===")
    per_lm = dist.mean(0)
    for k in np.argsort(-per_lm)[:10]:
        c = [n for n, sl in CONTOUR_SLICES.items() if sl.start <= k < sl.stop][0]
        print(f"  #{k:2d} {c:14s} {per_lm[k]:.2f} mm")


if __name__ == "__main__":
    main()
