"""
evaluate.py

Loads the best checkpoint from train.py, runs it on the held-out test
set (the subjects never seen during training or validation), and
reports:
    - overall MED (mm)
    - per-contour MED breakdown
    - % of landmarks within various error thresholds (substitute for F1
      in a regression/landmark-detection setting)
    - per-ear visualisation: predicted vs ground truth landmarks
      overlaid on the mesh

Usage:
    python3 evaluate.py
    python3 evaluate.py --checkpoint checkpoints/best_model.pt
"""

import os
import json
import argparse
import numpy as np
import torch
from torch.utils.data import DataLoader
from scipy.interpolate import splprep, splev
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from dataset import PinnaDataset, fps_gpu_batch, CONTOUR_SLICES, collate_fn
from model import PinnaLandmarkNet, CONTOUR_SIZES
from model_ptv3 import PinnaLandmarkNetPTv3
from prediction_export import (
    build_prediction_records,
    compute_xz_oracle_summary,
    write_oracle_summary,
    write_prediction_csv,
)


# ------------------------------------------------------------------ #
# B-spline smoothing                                                   #
# ------------------------------------------------------------------ #
def smooth_contour(points, smoothing=0.5):
    """
    Fit a B-spline to an ordered set of 3D points and resample at the
    same number of points.

    points:    (N, 3) numpy array -- ordered contour points in mm
    smoothing: spline smoothing factor. 0 = interpolate exactly through
               every point. Higher values allow the spline to deviate
               from the points to achieve a smoother curve.
               0.5 is gentle; try 1.0-2.0 for more aggressive smoothing.

    Returns: (N, 3) smoothed contour, same number of points.
    """
    N = len(points)
    if N < 4:
        return points
    try:
        tck, u = splprep(
            [points[:, 0], points[:, 1], points[:, 2]],
            s=smoothing * N,
            k=3,
            per=False,
        )
        u_new   = np.linspace(0, 1, N)
        smoothed = np.stack(splev(u_new, tck), axis=1)
        return smoothed.astype(np.float32)
    except Exception:
        return points


def smooth_predictions(pred_dict_mm, smoothing=0.5):
    """Apply B-spline smoothing to each contour. Input/output in mm."""
    return {
        name: smooth_contour(pts, smoothing=smoothing)
        for name, pts in pred_dict_mm.items()
    }

PROJECT_DIR = os.path.expanduser(
    os.environ.get("HUAWEI_PROJECT_DIR", "~/Huawei")
)
CKPT_DIR = os.path.join(PROJECT_DIR, "checkpoints")
SPLIT_FILE = os.path.join(CKPT_DIR, "split.json")
RESULTS_DIR = os.path.join(PROJECT_DIR, "Data", "test_results")

CONTOUR_COLOURS = {
    "outer_helix":   "red",
    "concha":        "lime",
    "inner_helix":   "cyan",
    "sup_antihelix": "yellow",
}

THRESHOLDS_MM = [1.0, 2.0, 3.0, 5.0]


# ------------------------------------------------------------------ #
# evaluation                                                            #
# ------------------------------------------------------------------ #
@torch.no_grad()
def run_test(model, loader, device, n_sample, smoothing=0.5):
    """
    Returns:
        all_dist_raw:         (total_landmarks,) flat array -- raw model output
        all_dist_smooth:      (total_landmarks,) flat array -- after B-spline
        per_contour_raw:      {contour_name: list of distances} raw
        per_contour_smooth:   {contour_name: list of distances} smoothed
        per_ear_results:      list of dicts with full prediction data
    """
    model.eval()
    per_contour_raw    = {name: [] for name in CONTOUR_SIZES}
    per_contour_smooth = {name: [] for name in CONTOUR_SIZES}
    per_ear_results = []

    for points, landmarks, centroids, scales in loader:
        points_gpu = points.to(device)

        sampled = fps_gpu_batch(points_gpu, n_sample)
        pred_dict, _ = model(sampled)

        B = points.shape[0]
        for b in range(B):
            scale_b    = scales[b].item()
            centroid_b = centroids[b].numpy()

            subject_pred_raw    = {}
            subject_pred_smooth = {}
            subject_gt          = {}

            for name, sl in CONTOUR_SLICES.items():
                pred_norm = pred_dict[name][b].cpu().numpy()   # (n_pts, 3)
                gt_norm   = landmarks[b, sl, :].numpy()        # (n_pts, 3)

                # convert to mm
                pred_mm = pred_norm * scale_b + centroid_b
                gt_mm   = gt_norm   * scale_b + centroid_b

                # raw distances
                dist_raw = np.linalg.norm(pred_mm - gt_mm, axis=-1)
                per_contour_raw[name].extend(dist_raw.tolist())

                # smooth then compute distances
                pred_smooth = smooth_contour(pred_mm, smoothing=smoothing)
                dist_smooth = np.linalg.norm(pred_smooth - gt_mm, axis=-1)
                per_contour_smooth[name].extend(dist_smooth.tolist())

                subject_pred_raw[name]    = pred_mm
                subject_pred_smooth[name] = pred_smooth
                subject_gt[name]          = gt_mm

            per_ear_results.append({
                "pred_raw":    subject_pred_raw,
                "pred_smooth": subject_pred_smooth,
                "gt":          subject_gt,
                "points_mm":   sampled[b, :, :3].cpu().numpy() * scale_b + centroid_b,
            })

    all_dist_raw    = np.concatenate([np.array(v) for v in per_contour_raw.values()])
    all_dist_smooth = np.concatenate([np.array(v) for v in per_contour_smooth.values()])
    return all_dist_raw, all_dist_smooth, per_contour_raw, per_contour_smooth, per_ear_results


# ------------------------------------------------------------------ #
# visualisation                                                        #
# ------------------------------------------------------------------ #
def visualise_prediction(idx, result, out_path):
    """
    3-view plot per subject:
      grey  = mesh points
      circle = ground truth
      X      = raw model prediction
      +      = B-spline smoothed prediction
    """
    pts = result["points_mm"]

    fig = plt.figure(figsize=(15, 5))
    fig.patch.set_facecolor("#1a1a1a")

    views = [
        ("Top-down  (XY)", 0, 1, "X (mm)", "Y (mm)"),
        ("Front     (XZ)", 0, 2, "X (mm)", "Z (mm)"),
        ("Side      (YZ)", 1, 2, "Y (mm)", "Z (mm)"),
    ]

    for col, (title, ai, aj, xlabel, ylabel) in enumerate(views):
        ax = fig.add_subplot(1, 3, col + 1)
        ax.set_facecolor("#1a1a1a")
        ax.scatter(pts[:, ai], pts[:, aj], s=1.0, c="#555555", alpha=0.3)

        for name, colour in CONTOUR_COLOURS.items():
            gt     = result["gt"][name]
            raw    = result["pred_raw"][name]
            smooth = result["pred_smooth"][name]

            ax.scatter(gt[:, ai], gt[:, aj], s=20, c=colour, marker="o",
                       edgecolors="white", linewidths=0.4, zorder=5,
                       label=f"{name} GT" if col == 0 else None)
            ax.scatter(raw[:, ai], raw[:, aj], s=25, c=colour, marker="x",
                       linewidths=1.2, zorder=6, alpha=0.7,
                       label=f"{name} raw" if col == 0 else None)
            ax.scatter(smooth[:, ai], smooth[:, aj], s=25, c=colour, marker="+",
                       linewidths=1.5, zorder=7,
                       label=f"{name} smooth" if col == 0 else None)

        ax.set_title(title, color="white", fontsize=9)
        ax.set_xlabel(xlabel, color="#aaaaaa", fontsize=8)
        ax.set_ylabel(ylabel, color="#aaaaaa", fontsize=8)
        ax.tick_params(colors="#aaaaaa", labelsize=7)
        for spine in ax.spines.values():
            spine.set_edgecolor("#444444")
        if col == 0:
            ax.legend(fontsize=5, loc="upper left", facecolor="#333333",
                      labelcolor="white", markerscale=1.2, ncol=2)

    fig.suptitle(f"Test subject {idx}  --  circles=ground truth, X=prediction",
                 color="white", fontsize=10)
    plt.tight_layout()
    plt.savefig(out_path, dpi=120, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)


def plot_error_distribution(all_dist, per_contour_dist, out_path):
    """Histogram of landmark errors, overall and per contour."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.patch.set_facecolor("#1a1a1a")

    ax = axes[0]
    ax.set_facecolor("#1a1a1a")
    ax.hist(all_dist, bins=40, color="#4a90d9", edgecolor="white", linewidth=0.3)
    ax.axvline(all_dist.mean(), color="orange", linestyle="--",
              label=f"mean={all_dist.mean():.2f}mm")
    ax.set_title("Overall landmark error distribution", color="white", fontsize=10)
    ax.set_xlabel("Error (mm)", color="#aaaaaa")
    ax.set_ylabel("Count", color="#aaaaaa")
    ax.tick_params(colors="#aaaaaa")
    ax.legend(facecolor="#333333", labelcolor="white")
    for spine in ax.spines.values():
        spine.set_edgecolor("#444444")

    ax = axes[1]
    ax.set_facecolor("#1a1a1a")
    names  = list(per_contour_dist.keys())
    means  = [np.mean(per_contour_dist[n]) for n in names]
    colors = [CONTOUR_COLOURS[n] for n in names]
    ax.bar(names, means, color=colors, edgecolor="white", linewidth=0.5)
    ax.set_title("Mean error per contour", color="white", fontsize=10)
    ax.set_ylabel("Mean MED (mm)", color="#aaaaaa")
    ax.tick_params(colors="#aaaaaa", labelsize=8)
    plt.setp(ax.get_xticklabels(), rotation=20, ha="right")
    for spine in ax.spines.values():
        spine.set_edgecolor("#444444")

    plt.tight_layout()
    plt.savefig(out_path, dpi=120, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)


# ------------------------------------------------------------------ #
# main                                                                  #
# ------------------------------------------------------------------ #
def main():
    global RESULTS_DIR
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str,
                        default=os.path.join(CKPT_DIR, "best_model.pt"))
    parser.add_argument("--n_vis",    type=int,   default=15)
    parser.add_argument("--smoothing", type=float, default=0.5,
                        help="B-spline smoothing factor. 0=no smoothing. "
                             "Try 0.5 (gentle) to 2.0 (aggressive).")
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument("--results_dir", type=str, default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    if args.results_dir:
        RESULTS_DIR = args.results_dir
    elif args.split == "val":
        RESULTS_DIR = os.path.join(PROJECT_DIR, "Data", "val_results")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    os.makedirs(RESULTS_DIR, exist_ok=True)

    with open(SPLIT_FILE) as f:
        split = json.load(f)
    test_ids = split[args.split]
    print(f"Evaluation split: {args.split} ({len(test_ids)} subjects)")
    print(f"Subjects: {test_ids}")

    ckpt = torch.load(args.checkpoint, map_location=device)
    n_sample = ckpt["args"]["n_sample"]
    backbone = ckpt["args"].get("backbone", "pointnet2")

    if backbone == "ptv3":
        model = PinnaLandmarkNetPTv3(in_channels=4).to(device)
        print(f"Backbone: PTv3")
    else:
        model = PinnaLandmarkNet(n_sample=n_sample).to(device)
        print(f"Backbone: PointNet++")

    model.load_state_dict(ckpt["model_state"])
    print(f"Loaded checkpoint from epoch {ckpt['epoch']}, "
          f"val_MED at save time = {ckpt['val_med']:.3f}mm")

    test_set = PinnaDataset(test_ids, n_sample=n_sample, augment=False)
    loader_generator = torch.Generator()
    loader_generator.manual_seed(args.seed)
    test_loader = DataLoader(
        test_set, batch_size=4, shuffle=False,
        num_workers=2, pin_memory=True, collate_fn=collate_fn,
        generator=loader_generator,
    )

    all_raw, all_smooth, per_contour_raw, per_contour_smooth, per_ear_results = run_test(
        model, test_loader, device, n_sample, smoothing=args.smoothing
    )

    prediction_records = build_prediction_records(per_ear_results, test_set.items)
    prediction_csv_path = os.path.join(RESULTS_DIR, "raw_predictions.csv")
    oracle_results_path = os.path.join(RESULTS_DIR, "xz_oracle_results.json")
    write_prediction_csv(prediction_records, prediction_csv_path)
    oracle_summary = compute_xz_oracle_summary(prediction_records)
    oracle_summary["checkpoint"] = args.checkpoint
    oracle_summary["checkpoint_epoch"] = ckpt["epoch"]
    exported_baseline_mean = oracle_summary["overall"]["baseline_raw_3d"]["mean_mm"]
    if not np.isclose(exported_baseline_mean, all_raw.mean(), atol=1e-5):
        raise RuntimeError(
            "exported prediction MED does not match evaluator MED: "
            f"{exported_baseline_mean} vs {all_raw.mean()}"
        )
    write_oracle_summary(oracle_summary, oracle_results_path)

    oracle_overall = oracle_summary["overall"]
    print("\n=== PERFECT X/Z + POINTNET Y ORACLE ===\n")
    print(
        "Raw PointNet MED:  "
        f"{oracle_overall['baseline_raw_3d']['mean_mm']:.3f} mm"
    )
    print(
        "Oracle MED:        "
        f"{oracle_overall['oracle_gt_x_pointnet_y_gt_z']['mean_mm']:.3f} mm"
    )
    print(
        "Mean improvement:  "
        f"{oracle_overall['mean_improvement_mm']:.3f} mm "
        f"({oracle_overall['relative_improvement_percent']:.1f}%)"
    )
    print(f"Predictions saved to: {prediction_csv_path}")
    print(f"Oracle results saved to: {oracle_results_path}")

    # ---- print results: raw ----
    print(f"\n=== RAW Model Output ({len(test_ids)} subjects, "
          f"{len(test_ids)*2} ears, {len(all_raw)} landmarks) ===\n")
    print(f"Overall MED:  {all_raw.mean():.3f} mm  (std={all_raw.std():.3f})")
    print(f"Median error: {np.median(all_raw):.3f} mm")
    print(f"Max error:    {all_raw.max():.3f} mm")
    print(f"\nPer-contour MED (raw):")
    raw_contour_stats = {}
    for name, dists in per_contour_raw.items():
        dists = np.array(dists)
        raw_contour_stats[name] = {"mean": float(dists.mean()), "std": float(dists.std()), "median": float(np.median(dists))}
        print(f"  {name:20s}  mean={dists.mean():.3f}mm  median={np.median(dists):.3f}mm  std={dists.std():.3f}mm")

    print(f"\nAccuracy within thresholds (raw):")
    for t in THRESHOLDS_MM:
        print(f"  within {t}mm: {(all_raw <= t).mean()*100:.1f}%")

    # ---- print results: smoothed ----
    print(f"\n=== B-SPLINE SMOOTHED (smoothing={args.smoothing}) ===\n")
    print(f"Overall MED:  {all_smooth.mean():.3f} mm  (std={all_smooth.std():.3f})")
    print(f"Median error: {np.median(all_smooth):.3f} mm")
    print(f"Max error:    {all_smooth.max():.3f} mm")
    print(f"\nPer-contour MED (smoothed):")
    smooth_contour_stats = {}
    for name, dists in per_contour_smooth.items():
        dists = np.array(dists)
        smooth_contour_stats[name] = {"mean": float(dists.mean()), "std": float(dists.std()), "median": float(np.median(dists))}
        delta = raw_contour_stats[name]["mean"] - dists.mean()
        print(f"  {name:20s}  mean={dists.mean():.3f}mm  median={np.median(dists):.3f}mm  std={dists.std():.3f}mm  "
              f"(delta={delta:+.3f}mm)")

    print(f"\nAccuracy within thresholds (smoothed):")
    for t in THRESHOLDS_MM:
        print(f"  within {t}mm: {(all_smooth <= t).mean()*100:.1f}%")

    delta_overall = all_raw.mean() - all_smooth.mean()
    print(f"\nOverall improvement from B-spline: {delta_overall:+.3f}mm "
          f"({'better' if delta_overall > 0 else 'worse'})")

    # ---- save stats ----
    results = {
        "checkpoint": args.checkpoint,
        "checkpoint_epoch": ckpt["epoch"],
        "evaluation_seed": args.seed,
        "smoothing": args.smoothing,
        "n_test_subjects": len(test_ids),
        "n_test_ears": len(test_ids) * 2,
        "n_landmarks": int(len(all_raw)),
        "prediction_csv": os.path.basename(prediction_csv_path),
        "xz_oracle_results": os.path.basename(oracle_results_path),
        "xz_oracle": oracle_summary,
        "raw": {
            "overall_med_mm": float(all_raw.mean()),
            "overall_std_mm": float(all_raw.std()),
            "overall_median_mm": float(np.median(all_raw)),
            "overall_max_mm": float(all_raw.max()),
            "per_contour": raw_contour_stats,
            "threshold_accuracy_pct": {str(t): float((all_raw <= t).mean()*100) for t in THRESHOLDS_MM},
        },
        "smoothed": {
            "overall_med_mm": float(all_smooth.mean()),
            "overall_std_mm": float(all_smooth.std()),
            "overall_median_mm": float(np.median(all_smooth)),
            "overall_max_mm": float(all_smooth.max()),
            "per_contour": smooth_contour_stats,
            "threshold_accuracy_pct": {str(t): float((all_smooth <= t).mean()*100) for t in THRESHOLDS_MM},
        },
    }
    with open(os.path.join(RESULTS_DIR, "test_results.json"), "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nStats saved to: {os.path.join(RESULTS_DIR, 'test_results.json')}")

    # ---- visualisations ----
    print(f"\nSaving visualisations...")
    plot_error_distribution(
        all_raw, per_contour_raw,
        os.path.join(RESULTS_DIR, "error_distribution_raw.png")
    )
    plot_error_distribution(
        all_smooth, per_contour_smooth,
        os.path.join(RESULTS_DIR, "error_distribution_smooth.png")
    )

    n_vis = min(args.n_vis, len(per_ear_results))
    for i in range(n_vis):
        visualise_prediction(
            i, per_ear_results[i],
            os.path.join(RESULTS_DIR, f"test_subject_{i:02d}.png")
        )

    print(f"Visualisations saved to: {RESULTS_DIR}")
    print(f"\nDone.")


if __name__ == "__main__":
    main()
