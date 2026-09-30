"""
fuse_unet.py

Component D: fuse the cascade's XYZ with the U-Net's XZ.

    X = a_x * cascade_x + (1 - a_x) * unet_x
    Z = a_z * cascade_z + (1 - a_z) * unet_z
    Y = cascade_y

a_x, a_z are chosen on the tuning split (val or out-of-fold predictions),
then applied unchanged to the test split. Optionally per contour.

    python fuse_unet.py \
        --cascade_tune ../runs_cascade/<ptv3 run>/eval_val/predictions.csv \
        --cascade_test ../runs_cascade/<ptv3 run>/eval_test/predictions.csv \
        --unet ../runs_cascade/unet_holdout/unet_xz_all.csv

All CSVs are keyed (subject_id, side, landmark_index) in the original mesh
frame, which is what evaluate_cascade.py and pipeline_2d.infer_dataset write.
"""

import csv
import json
import argparse
import numpy as np

from common import (
    N_LM, CONTOUR_SLICES, landmark_path, load_landmarks, med_metrics, format_metrics,
)


def read_csv(path, cols):
    ears = {}
    with open(path) as f:
        for row in csv.DictReader(f):
            key = (row["subject_id"], row["side"])
            ears.setdefault(key, np.full((N_LM, len(cols)), np.nan, dtype=np.float64))
            ears[key][int(row["landmark_index"])] = [float(row[c]) for c in cols]
    for k, v in ears.items():
        if np.isnan(v).any():
            raise ValueError(f"incomplete ear {k} in {path}")
    return ears


def load_set(cascade_csv, unet):
    cas = read_csv(cascade_csv, ["pred_x_mm", "pred_y_mm", "pred_z_mm"])
    keys = sorted(cas)
    missing = [k for k in keys if k not in unet]
    if missing:
        raise ValueError(f"U-Net predictions missing for {missing[:5]}")
    C = np.stack([cas[k] for k in keys])
    U = np.stack([unet[k] for k in keys])
    G = np.stack([load_landmarks(landmark_path(*k)) for k in keys])
    return keys, C, U, G


def fuse(C, U, ax, az):
    out = C.copy()
    out[..., 0] = ax * C[..., 0] + (1 - ax) * U[..., 0]
    out[..., 2] = az * C[..., 2] + (1 - az) * U[..., 1]
    return out


def fuse_per_contour(C, U, weights):
    out = C.copy()
    for name, sl in CONTOUR_SLICES.items():
        ax, az = weights[name]
        out[:, sl, 0] = ax * C[:, sl, 0] + (1 - ax) * U[:, sl, 0]
        out[:, sl, 2] = az * C[:, sl, 2] + (1 - az) * U[:, sl, 1]
    return out


def grid_search(C, U, G, sl=slice(None), step=0.05):
    grid = np.round(np.arange(0.0, 1.0 + 1e-9, step), 4)
    best = (None, float("inf"))
    for ax in grid:
        for az in grid:
            m = np.linalg.norm(fuse(C[:, sl], U[:, sl], ax, az) - G[:, sl], axis=-1).mean()
            if m < best[1]:
                best = ((float(ax), float(az)), float(m))
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cascade_tune", required=True, help="cascade predictions on the tuning split")
    ap.add_argument("--cascade_test", required=True, help="cascade predictions on the test split")
    ap.add_argument("--unet", required=True, help="U-Net XZ predictions (all subjects)")
    ap.add_argument("--step", type=float, default=0.05)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    unet = read_csv(args.unet, ["pred_x_mm", "pred_z_mm"])
    kt, Ct, Ut, Gt = load_set(args.cascade_tune, unet)
    ke, Ce, Ue, Ge = load_set(args.cascade_test, unet)
    print(f"tune ears={len(kt)}  test ears={len(ke)}")

    (ax, az), tune_med = grid_search(Ct, Ut, Gt, step=args.step)
    per = {name: grid_search(Ct, Ut, Gt, sl, args.step)[0] for name, sl in CONTOUR_SLICES.items()}

    results = {
        "global_weights": {"alpha_x": ax, "alpha_z": az, "tune_med_mm": tune_med},
        "per_contour_weights": {n: {"alpha_x": w[0], "alpha_z": w[1]} for n, w in per.items()},
    }
    print(f"\nglobal weights on tuning split: alpha_x={ax:.2f} alpha_z={az:.2f}  (tune MED {tune_med:.3f})")
    print("per-contour weights: " + ", ".join(f"{n}=({w[0]:.2f},{w[1]:.2f})" for n, w in per.items()))

    print("\n=== TEST ===")
    variants = {
        "cascade_only": Ce,
        "unet_xz_cascade_y": fuse(Ce, Ue, 0.0, 0.0),
        "fused_global": fuse(Ce, Ue, ax, az),
        "fused_per_contour": fuse_per_contour(Ce, Ue, per),
    }
    for name, P in variants.items():
        m = med_metrics(P, Ge)
        results[name] = m
        print(format_metrics(name, m))
    gain = results["cascade_only"]["med_mm"] - results["fused_global"]["med_mm"]
    print(f"\nfusion gain over cascade alone (global weights): {gain:+.3f} mm")

    out = args.out or args.cascade_test.replace("predictions.csv", "fusion_results.json")
    json.dump(results, open(out, "w"), indent=1)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
