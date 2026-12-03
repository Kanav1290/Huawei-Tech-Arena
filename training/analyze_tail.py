"""
analyze_tail.py

Where does the mean error come from? Splits the competition metric by error
bin (how much of the mean is due to landmarks over 3 mm), lists the worst
ears with a diagnosis (bad stage-1 box / one contour off / scattered), and
gives the "if the failures were merely average" upper bound.

    python analyze_tail.py ../runs_cascade/eval_cv_<job>/fold*/predictions_all_stages.npz
"""

import sys
import numpy as np

from common import CONTOUR_SLICES, landmark_path, load_landmarks, to_canonical
from anchor_resample import apply


def main():
    paths = sys.argv[1:]
    keys, P, S1 = [], [], []
    for path in paths:
        d = np.load(path, allow_pickle=True)
        keys += [tuple(k) for k in d["keys"]]
        P.append(d["stage2_snap"].astype(np.float64))
        S1.append(d["stage1"].astype(np.float64))
    P, S1 = np.concatenate(P), np.concatenate(S1)
    P = np.stack([apply(p) for p in P])                       # what the estimator outputs
    G = np.stack([to_canonical(load_landmarks(landmark_path(s, side)), side) for s, side in keys]).astype(np.float64)
    E = np.linalg.norm(P - G, axis=-1)                        # (ears, 85)
    E1 = np.linalg.norm(S1 - G, axis=-1)
    med = E.mean()
    print(f"{len(keys)} ears   MED = {med:.3f} mm\n")

    print("contribution of each error bin to the mean (mm of the MED):")
    bins = [0, 1, 2, 3, 5, 8, 100]
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (E >= lo) & (E < hi)
        print(f"  {lo:3d}-{hi:<3d} mm: {m.mean()*100:5.1f}% of landmarks, mean {E[m].mean() if m.any() else 0:5.2f}, "
              f"contributes {E[m].sum()/E.size:.3f}")
    for cap in (3.0, 2.0):
        capped = np.minimum(E, cap)
        print(f"  if every landmark over {cap:.0f} mm were exactly {cap:.0f} mm: MED {capped.mean():.3f}")

    per_ear = E.mean(1)
    print(f"\nper-ear MED: median {np.median(per_ear):.3f}, 90th pct {np.percentile(per_ear, 90):.3f}, "
          f"max {per_ear.max():.3f};  ears over 1.5 mm: {(per_ear > 1.5).sum()}, over 2 mm: {(per_ear > 2).sum()}")
    print(f"if the {(per_ear > 1.5).sum()} ears over 1.5 mm were brought to 1.5: MED {np.minimum(per_ear, 1.5).mean():.3f}")

    print("\nworst 15 ears:")
    print(f"  {'ear':16s} {'MED':>6s} {'stage1':>7s} {'oh':>6s} {'co':>6s} {'ih':>6s} {'sa':>6s}  {'>3mm':>5s}  diagnosis")
    order = np.argsort(-per_ear)[:15]
    for i in order:
        c = {n: E[i, sl].mean() for n, sl in CONTOUR_SLICES.items()}
        worst_c = max(c, key=c.get)
        # whole-ear shift? compare the mean offset vector to the per-landmark scatter
        off = (P[i] - G[i]).mean(0); shift = np.linalg.norm(off)
        scatter = np.linalg.norm(P[i] - G[i] - off, axis=-1).mean()
        if E1[i].mean() > 3.0:
            diag = f"stage-1 box off ({E1[i].mean():.1f} mm)"
        elif shift > 0.6 * per_ear[i]:
            diag = f"whole ear shifted {shift:.1f} mm (scatter {scatter:.1f})"
        elif c[worst_c] > 1.8 * per_ear[i]:
            diag = f"{worst_c} contour off ({c[worst_c]:.1f} mm), rest ok"
        else:
            diag = "scattered along contours"
        print(f"  {keys[i][0] + '_' + keys[i][1][0]:16s} {per_ear[i]:6.2f} {E1[i].mean():7.2f} "
              f"{c['outer_helix']:6.2f} {c['concha']:6.2f} {c['inner_helix']:6.2f} {c['sup_antihelix']:6.2f}  "
              f"{(E[i] > 3).sum():5d}  {diag}")

    print("\nlandmarks most often over 3 mm (index: % of ears):")
    freq = (E > 3).mean(0) * 100
    top = np.argsort(-freq)[:12]
    print("  " + "  ".join(f"{k}:{freq[k]:.0f}%" for k in top))


if __name__ == "__main__":
    main()
