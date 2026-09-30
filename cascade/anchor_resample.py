"""
anchor_resample.py

Post-processing that enforces the challenge's landmark definition:
each contour has anchor landmarks at fixed anatomical positions, and the
landmarks between two anchors are spaced at equal distances along the
contour. The inner helix additionally continues past its last anchor (64)
"for another 10 points with the same neighbour distance".

Given a predicted 85x3 set, this keeps the predicted anchors, fits a curve
through each anchor-to-anchor segment, and re-spaces the interior points
uniformly by arc length. For the inner-helix tail (65-74) it re-spaces the
predicted tail curve with the step measured on 55-64.

Tested on saved predictions (CPU, seconds):
    python anchor_resample.py ../runs_cascade/eval_10fold/predictions_all_stages.npz
"""

import sys
import numpy as np
from scipy.interpolate import splprep, splev

from common import CONTOUR_SLICES, landmark_path, load_landmarks, to_canonical, med_metrics, format_metrics

ANCHORS = {
    "outer_helix": [0, 6, 22, 24],
    "concha": [25, 33, 42, 46, 50, 54],
    "inner_helix": [55, 64],          # then a tail 65..74 at the 55-64 step
    "sup_antihelix": [75, 84],
}
TAIL = (64, 74)
N_SAMPLES = 4000   # arc-length table resolution: a finer table with linear interpolation instead of
                   # nearest-sample lookup on 400 samples (up to ~0.04 mm of along-curve rounding per
                   # landmark); measured -0.0007 mm on 370 out-of-fold ears and -0.0014 mm on the test
                   # split with the full ensemble (A. Gupta, 30 Sep 2026)




def curve_through(P):
    """Cubic (or lower) spline through ordered points; returns a sampler u->xyz and arc-length table."""
    n = len(P)
    k = min(3, n - 1)
    try:
        tck, _ = splprep([P[:, 0], P[:, 1], P[:, 2]], s=0.0, k=k)
    except Exception:
        return None
    u = np.linspace(0, 1, N_SAMPLES)
    C = np.stack(splev(u, tck), axis=1)
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(C, axis=0), axis=1))])
    return C, s


def point_at(C, s, t):
    """Point at arc length t, linearly interpolated between table samples (clamped to the curve)."""
    t = min(max(float(t), 0.0), float(s[-1]))
    j = int(np.searchsorted(s, t, side="right").clip(1, len(s) - 1))
    w = (t - s[j - 1]) / max(s[j] - s[j - 1], 1e-12)
    return (1.0 - w) * C[j - 1] + w * C[j]


def resample_segment(P):
    """Re-space interior points of a segment uniformly by arc length, endpoints fixed."""
    n = len(P)
    if n < 3:
        return P
    cs = curve_through(P)
    if cs is None:
        return P
    C, s = cs
    targets = np.linspace(0, s[-1], n)
    out = np.stack([point_at(C, s, t) for t in targets])
    out[0], out[-1] = P[0], P[-1]
    return out


def apply(pred, tail=False):
    """pred (85,3) -> (85,3) with anchor-aware re-spacing.

    tail=False (default, what the estimator uses): only the anchor-to-anchor
    segments are re-spaced. Measured on the 10-refiner test predictions:
    1.207 -> 1.179 mm. The inner-helix tail rule (tail=True) made things
    worse (inner helix 1.48 -> 1.54 mm), so it is off by default.
    """
    out = pred.copy()
    for name, anchors in ANCHORS.items():
        for a, b in zip(anchors[:-1], anchors[1:]):
            out[a:b + 1] = resample_segment(pred[a:b + 1])
    if not tail:
        return out
    # inner-helix tail: same step as the 55-64 segment, along the predicted tail curve
    a, b = TAIL
    step = np.linalg.norm(np.diff(out[55:65], axis=0), axis=1).mean()
    tail = pred[a:b + 1]                                   # 64..74 (11 points)
    cs = curve_through(tail)
    if cs is not None:
        C, s = cs
        for i in range(1, b - a + 1):
            out[a + i] = point_at(C, s, i * step)
        out[a] = out[64]
    return out


ANCHOR_IDX = sorted({i for a in ANCHORS.values() for i in a})
INTERIOR_IDX = [i for i in range(85) if i not in ANCHOR_IDX and i < 65]   # re-spaced points
TAIL_IDX = list(range(65, 75))                                             # untouched tail


def main():
    """
    python anchor_resample.py <predictions_all_stages.npz> [more npz ...] [--stage stage2_snap]
    Several npz files are pooled (e.g. the five CV folds -> one 185-subject number).
    """
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    stage = "stage2_snap"
    if "--stage" in sys.argv:
        stage = sys.argv[sys.argv.index("--stage") + 1]
        args = [a for a in args if a != stage]
    keys, P = [], []
    for path in args:
        d = np.load(path, allow_pickle=True)
        keys += [tuple(k) for k in d["keys"]]
        P.append(d[stage].astype(np.float64))
    P = np.concatenate(P)
    G = np.stack([to_canonical(load_landmarks(landmark_path(s, side)), side) for s, side in keys]).astype(np.float64)
    print(f"{len(keys)} ears from {len(args)} file(s), stage '{stage}'\n")
    R = np.stack([apply(p, tail=True) for p in P])
    print(format_metrics("before", med_metrics(P, G)))
    print(format_metrics("segments + tail rule", med_metrics(R, G)))
    R_seg = np.stack([apply(p) for p in P])
    print(format_metrics("segments only (default)", med_metrics(R_seg, G)))
    if "--snap" in sys.argv:                       # re-spaced points back onto the mesh surface
        from common import SurfaceSnapper, mesh_path, from_canonical
        R_snap = R_seg.copy()
        cache = {}
        for n, (sid, side) in enumerate(keys):
            if sid not in cache:
                cache[sid] = SurfaceSnapper(mesh_path(sid))
            R_snap[n] = to_canonical(cache[sid](from_canonical(R_seg[n], side)), side)
        print(format_metrics("segments only + snap", med_metrics(R_snap, G)))
        print(format_metrics("segments only + half snap", med_metrics(0.5 * (R_snap + R_seg), G)))
        return
    R_tail = P.copy(); R_tail[:, 64:75] = R[:, 64:75]
    print(format_metrics("tail rule only", med_metrics(R_tail, G)))
    # GT self-check: applying the rule to GT should change it very little
    GG = np.stack([apply(g) for g in G])
    print(f"\nrule applied to ground truth moves it by {np.linalg.norm(GG - G, axis=-1).mean():.3f} mm on average "
          f"(inner-helix tail {np.linalg.norm(GG[:, 65:75] - G[:, 65:75], axis=-1).mean():.3f})")

    # where is the error now? anchors decide the re-spaced points, so split by landmark class
    e0 = np.linalg.norm(P - G, axis=-1)
    e1 = np.linalg.norm(R_seg - G, axis=-1)
    print("\nerror by landmark class (mm)      before   after   n")
    for name, idx in (("anchors", ANCHOR_IDX), ("interior (re-spaced)", INTERIOR_IDX), ("inner-helix tail 65-74", TAIL_IDX)):
        print(f"  {name:28s} {e0[:, idx].mean():7.3f} {e1[:, idx].mean():7.3f}  {len(idx)}")
    print("\nper-anchor error after re-spacing (mm):")
    print("  " + "  ".join(f"{i}:{e1[:, i].mean():.2f}" for i in ANCHOR_IDX))
    # upper bound: what if the anchors were perfect and only the curve shape came from the network?
    Pa = R_seg.copy(); Pa[:, ANCHOR_IDX] = G[:, ANCHOR_IDX]
    Pa = np.stack([apply(p) for p in Pa])
    print(format_metrics("\noracle anchors + our curves", med_metrics(Pa, G)))

    # --- the inner-helix tail (65-74): where does its 1.9 mm come from? ---
    def tail_err(X):
        return np.linalg.norm(X[:, TAIL_IDX] - G[:, TAIL_IDX], axis=-1).mean()
    print(f"\ninner-helix tail 65-74 error (mm):")
    print(f"  raw prediction                      {tail_err(P):.3f}")
    print(f"  tail rule (our step, our curve)     {tail_err(R):.3f}")
    for a in (0.25, 0.5, 0.75):
        print(f"  blend {a:.2f} rule + {1-a:.2f} raw          {tail_err(a * R + (1 - a) * P):.3f}")
    # oracle step: true 55-64 spacing along our predicted tail curve
    Ro = P.copy()
    for n in range(len(P)):
        step = np.linalg.norm(np.diff(G[n, 55:65], axis=0), axis=1).mean()
        cs = curve_through(P[n, 64:75])
        if cs is None:
            continue
        C, s = cs
        for i in range(1, 11):
            Ro[n, 64 + i] = C[np.searchsorted(s, min(i * step, s[-1]), side="left").clip(0, len(C) - 1)]
    print(f"  oracle step along our tail curve    {tail_err(Ro):.3f}")
    # oracle anchor 64 + rule: fixes the start of the tail as well as the step
    Ro2 = Ro.copy(); Ro2[:, 64] = G[:, 64]
    print(f"  oracle 64 + oracle step             {tail_err(Ro2):.3f}   <- what the tail would cost if anchors/step were right")
    # how far is the tail error along vs across the curve? (project onto local GT tangent)
    T = G[:, 65:75] - G[:, 63:73]; T /= np.linalg.norm(T, axis=-1, keepdims=True).clip(1e-6)
    d = P[:, TAIL_IDX] - G[:, TAIL_IDX]
    along = np.abs((d * T).sum(-1)).mean(); across = np.linalg.norm(d - (d * T).sum(-1, keepdims=True) * T, axis=-1).mean()
    print(f"  raw tail error along curve {along:.3f}, across curve {across:.3f}")

    # --- step estimation: the tail is 10 extrapolations of the 55-64 step, so the step estimate is what matters ---
    def steps_of(X, lo, hi):
        return np.linalg.norm(np.diff(X[:, lo:hi + 1], axis=1), axis=-1).mean(1)
    s_gt = steps_of(G, 55, 64)
    s_anchor = steps_of(R_seg, 55, 64)                 # from our anchors 55/64 (what the tail rule uses)
    s_net = steps_of(P, 64, 74)                        # the spacing the network itself predicts in the tail
    s_prior = np.full_like(s_gt, s_gt.mean())          # population constant
    ih_len = np.linalg.norm(np.diff(R_seg[:, 55:65], axis=1), axis=-1).sum(1)   # our 55-64 arc length
    oh_len = np.linalg.norm(np.diff(R_seg[:, 0:25], axis=1), axis=-1).sum(1)    # our outer-helix arc length
    A = np.stack([np.ones_like(oh_len), oh_len, ih_len], 1)
    coef = np.linalg.lstsq(A, s_gt, rcond=None)[0]                                # tiny linear model on ear size
    s_size = A @ coef
    print("\ninner-helix step (mm): true mean %.3f, std across ears %.3f" % (s_gt.mean(), s_gt.std()))
    print(f"  {'estimate':34s} {'|err| mm':>9s} {'tail err with rule':>18s}")

    def tail_with_step(step_vec):
        Rt = P.copy()
        for n in range(len(P)):
            cs = curve_through(P[n, 64:75])
            if cs is None:
                continue
            C, s = cs
            for i in range(1, 11):
                Rt[n, 64 + i] = C[np.searchsorted(s, min(i * step_vec[n], s[-1]), side="left").clip(0, len(C) - 1)]
        return tail_err(Rt)

    # left and right ear of the same subject: average the two step estimates (errors should be independent)
    s_lr = s_anchor.copy()
    by_sid = {}
    for n, (sid, side) in enumerate(keys):
        by_sid.setdefault(sid, []).append(n)
    for idx in by_sid.values():
        if len(idx) == 2:
            s_lr[idx] = s_anchor[idx].mean()
    lr_pairs = sum(len(v) == 2 for v in by_sid.values())
    print(f"  ({lr_pairs} subjects with both ears; true L/R step difference {np.mean([abs(s_gt[v[0]] - s_gt[v[1]]) for v in by_sid.values() if len(v) == 2]):.3f} mm)")
    cands = {"anchors 55/64 (current rule)": s_anchor, "network tail spacing": s_net,
             "anchors, averaged over L+R ears": s_lr,
             "population mean": s_prior, "linear on ear size (in-sample)": s_size,
             "blend anchors+network": 0.5 * (s_anchor + s_net),
             "blend anchors+network+size": (s_anchor + s_net + s_size) / 3, "true step": s_gt}
    for name, sv in cands.items():
        print(f"  {name:34s} {np.abs(sv - s_gt).mean():9.3f} {tail_with_step(sv):18.3f}")

    # --- correspondence test: is each interior anchor at a consistent FRACTION of its contour's length? ---
    # If so, placing it at the population-mean fraction along OUR predicted curve is an alternative
    # to the network's placement (which the ensemble test showed is a shared bias, not variance).
    print("\ninterior anchors by arc-length fraction (GT consistency vs network placement):")
    print(f"  {'anchor':>6s} {'mean frac':>9s} {'GT std (mm)':>11s} {'network err':>11s} {'fraction err':>12s} {'blend 50/50':>11s}")
    Pf = R_seg.copy()
    for cname, anchors in ANCHORS.items():
        sl = CONTOUR_SLICES[cname]
        lo, hi = anchors[0], anchors[-1]
        def cum(X):                      # cumulative chord length along the contour, per ear
            d = np.linalg.norm(np.diff(X[:, lo:hi + 1], axis=1), axis=-1)
            return np.concatenate([np.zeros((len(X), 1)), np.cumsum(d, axis=1)], axis=1)
        cg, cp = cum(G), cum(R_seg)
        for a in anchors[1:-1]:
            frac = cg[:, a - lo] / cg[:, -1]                          # per-ear GT fraction
            fm = frac.mean()
            # how far (in mm along the curve) the GT anchor deviates from the mean-fraction position
            gt_std = (np.abs(frac - fm) * cg[:, -1]).mean()
            # place at mean fraction along the predicted curve (linear interp on the polyline)
            target = fm * cp[:, -1]
            placed = np.empty((len(P), 3))
            for n in range(len(P)):
                j = np.searchsorted(cp[n], target[n]).clip(1, hi - lo)
                t = (target[n] - cp[n, j - 1]) / max(cp[n, j] - cp[n, j - 1], 1e-6)
                placed[n] = (1 - t) * R_seg[n, lo + j - 1] + t * R_seg[n, lo + j]
            e_net = np.linalg.norm(R_seg[:, a] - G[:, a], axis=-1).mean()
            e_frac = np.linalg.norm(placed - G[:, a], axis=-1).mean()
            e_blend = np.linalg.norm(0.5 * (placed + R_seg[:, a]) - G[:, a], axis=-1).mean()
            print(f"  {a:6d} {fm:9.3f} {gt_std:11.2f} {e_net:11.2f} {e_frac:12.2f} {e_blend:11.2f}")
            Pf[:, a] = 0.5 * (placed + R_seg[:, a])
    Pf = np.stack([apply(p) for p in Pf])
    print(format_metrics("\nblend interior anchors 50/50 with fraction prior, re-spaced", med_metrics(Pf, G)))


if __name__ == "__main__":
    main()
