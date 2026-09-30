"""
Factorial comparison of post-processing features on the OOF folds + test split.
  A tail rule, B interpolated arc-length table, C half-snap before re-spacing,
  D smoothing spline (s>0) for re-spacing, E tail extrapolation past curve end.
"""
import os, sys, itertools
import numpy as np
from scipy.interpolate import splprep, splev

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.environ.setdefault("HUAWEI_DIR", os.path.dirname(HERE))
from common import landmark_path, load_landmarks, to_canonical
ANCHORS = {"outer_helix": [0, 6, 22, 24], "concha": [25, 33, 42, 46, 50, 54], "inner_helix": [55, 64], "sup_antihelix": [75, 84]}


def curve(P, smooth_s=0.0, n=4000):
    k = min(3, len(P) - 1)
    try:
        tck, _ = splprep([P[:, 0], P[:, 1], P[:, 2]], s=smooth_s, k=k)
    except Exception:
        return None
    C = np.stack(splev(np.linspace(0, 1, n), tck), axis=1)
    return C, np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(C, axis=0), axis=1))])


def at(C, s, t, interp, extrap=False):
    if t > s[-1] and extrap:
        tang = C[-1] - C[-2]; tang /= max(np.linalg.norm(tang), 1e-12)
        return C[-1] + (t - s[-1]) * tang
    t = min(max(t, 0.0), s[-1])
    if not interp:
        return C[np.searchsorted(s, t, side="left").clip(0, len(C) - 1)]
    j = int(np.searchsorted(s, t, side="right").clip(1, len(s) - 1))
    w = (t - s[j - 1]) / max(s[j] - s[j - 1], 1e-12)
    return (1 - w) * C[j - 1] + w * C[j]


def apply(pred, tail, interp, smooth_s=0.0, extrap=False):
    out = pred.copy()
    n_tab = 4000 if interp else 400
    for name, anchors in ANCHORS.items():
        for a, b in zip(anchors[:-1], anchors[1:]):
            P = pred[a:b + 1]
            if len(P) < 3:
                continue
            cs = curve(P, smooth_s if len(P) > 4 else 0.0, n_tab)
            if cs is None:
                continue
            C, s = cs
            seg = np.stack([at(C, s, t, interp) for t in np.linspace(0, s[-1], len(P))])
            seg[0], seg[-1] = P[0], P[-1]
            out[a:b + 1] = seg
    if not tail:
        return out
    step = np.linalg.norm(np.diff(out[55:65], axis=0), axis=1).mean()
    cs = curve(pred[64:75], 0.0, n_tab)
    if cs is None:
        return out
    C, s = cs
    for i in range(1, 11):
        out[64 + i] = at(C, s, i * step, interp, extrap)
    return out


def main():
    data = {}
    for d in [f"fold{k}" for k in range(5)] + ["test8"]:
        z = np.load(os.path.join(HERE, "..", "eval_cv", d, "predictions_all_stages.npz"), allow_pickle=True)
        keys = [tuple(k) for k in z["keys"]]
        data[d] = (z["stage2"].astype(np.float64), z["stage2_snap"].astype(np.float64),
                   np.stack([to_canonical(load_landmarks(landmark_path(s, side)), side) for s, side in keys]))
    folds = [f"fold{k}" for k in range(5)]

    # how often does the tail curve run out (clamping happens)?
    short = 0; tot = 0
    for d in folds:
        P, S, G = data[d]
        for p in P:
            o = apply(p, False, True); step = np.linalg.norm(np.diff(o[55:65], axis=0), axis=1).mean()
            cs = curve(p[64:75]); tot += 1; short += (cs is not None and cs[1][-1] < 10 * step)
    print(f"tail curve shorter than 10 steps (clamping) in {short}/{tot} ears\n")

    def score(cfg, dirs):
        e = []
        for d in dirs:
            P, S, G = data[d]
            Pin = 0.5 * P + 0.5 * S if cfg["C"] else P
            out = np.stack([apply(p, cfg["A"], cfg["B"], cfg["D"], cfg["E"]) for p in Pin])
            e.append(np.linalg.norm(out - G, axis=-1).mean(axis=1))
        return np.concatenate(e)

    base_o = score(dict(A=0, B=0, C=0, D=0.0, E=0), folds); base_t = score(dict(A=0, B=0, C=0, D=0.0, E=0), ["test8"])
    rows = []
    for A, B, C, D, E in itertools.product([0, 1], [0, 1], [0, 1], [0.0, 0.5, 2.0], [0, 1]):
        if E and not A:
            continue
        if (D > 0 or E) and not B:
            continue                       # only explore D/E with interpolation on
        cfg = dict(A=A, B=B, C=C, D=D, E=E)
        o = score(cfg, folds); t = score(cfg, ["test8"])
        rows.append((f"{'A' if A else '-'}{'B' if B else '-'}{'C' if C else '-'}{'D'+str(D) if D else '--'}{'E' if E else '-'}",
                     o.mean(), o.mean() - base_o.mean(), (o < base_o).mean() * 100, t.mean() - base_t.mean()))
    rows.sort(key=lambda r: r[1])
    print(f"{'config':10s} {'OOF MED':>9s} {'vs none':>9s} {'ears<':>7s} {'test8 vs none':>14s}")
    for r in rows:
        print(f"{r[0]:10s} {r[1]:9.4f} {r[2]:+9.4f} {r[3]:6.1f}% {r[4]:+14.4f}")


if __name__ == "__main__":
    main()
