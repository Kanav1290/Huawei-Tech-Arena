"""
blend.py

Weighted blend of two 3D prediction sets (e.g. PTv3 refiners and the
ConvNeXt multi-view model). The weight is chosen on a tuning set (the
out-of-fold predictions over 185 subjects) and applied unchanged to the
test set. Global weight and per-contour weights are both reported.

    python blend.py --a_tune A_oof.csv --b_tune B_oof.csv --a_test A_test.csv --b_test B_test.csv

CSVs are the keyed predictions written by evaluate_cascade.py. Build an
out-of-fold CSV from five fold evaluations with:
    (head -1 run0/eval_cv0/predictions.csv; for k in 0 1 2 3 4; do tail -n +2 run$k/eval_cv$k/predictions.csv; done) > oof.csv
"""

import argparse
import numpy as np

from common import CONTOUR_SLICES, landmark_path, load_landmarks, med_metrics, format_metrics
from fuse_unet import read_csv


def load_pair(a_csv, b_csv):
    A = read_csv(a_csv, ["pred_x_mm", "pred_y_mm", "pred_z_mm"])
    B = read_csv(b_csv, ["pred_x_mm", "pred_y_mm", "pred_z_mm"])
    keys = sorted(set(A) & set(B))
    if len(keys) < len(A):
        print(f"warning: {len(A) - len(keys)} ears in A missing from B")
    PA = np.stack([A[k] for k in keys]); PB = np.stack([B[k] for k in keys])
    G = np.stack([load_landmarks(landmark_path(*k)) for k in keys])
    return keys, PA, PB, G


def best_weight(PA, PB, G, step=0.05):
    grid = np.round(np.arange(0.0, 1.0 + 1e-9, step), 4)
    scores = [np.linalg.norm(w * PA + (1 - w) * PB - G, axis=-1).mean() for w in grid]
    i = int(np.argmin(scores))
    return float(grid[i]), float(scores[i]), dict(zip(grid.tolist(), scores))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a_tune", required=True); ap.add_argument("--b_tune", required=True)
    ap.add_argument("--a_test", required=True); ap.add_argument("--b_test", required=True)
    ap.add_argument("--step", type=float, default=0.05)
    args = ap.parse_args()

    _, TA, TB, TG = load_pair(args.a_tune, args.b_tune)
    _, EA, EB, EG = load_pair(args.a_test, args.b_test)
    print(f"tune ears={len(TA)}  test ears={len(EA)}")
    print(f"tune: A alone {np.linalg.norm(TA-TG,axis=-1).mean():.3f}  B alone {np.linalg.norm(TB-TG,axis=-1).mean():.3f}")

    w, s, curve = best_weight(TA, TB, TG, args.step)
    print(f"global weight on A = {w:.2f}  (tune MED {s:.3f});  curve: " +
          " ".join(f"{k:.2f}:{v:.3f}" for k, v in curve.items() if abs(k * 20 - round(k * 20)) < 1e-6 and int(round(k * 20)) % 2 == 0))
    per = {}
    for name, sl in CONTOUR_SLICES.items():
        per[name] = best_weight(TA[:, sl], TB[:, sl], TG[:, sl], args.step)[0]
    print("per-contour weight on A: " + ", ".join(f"{n}={v:.2f}" for n, v in per.items()))

    print("\n=== TEST ===")
    blended_pc = EA.copy()
    for name, sl in CONTOUR_SLICES.items():
        blended_pc[:, sl] = per[name] * EA[:, sl] + (1 - per[name]) * EB[:, sl]
    for label, P in (("A alone", EA), ("B alone", EB), (f"blend global w={w:.2f}", w * EA + (1 - w) * EB),
                     ("blend per-contour", blended_pc)):
        print(format_metrics(label, med_metrics(P, EG)))


if __name__ == "__main__":
    main()
