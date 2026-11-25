"""
particle_count_comparison.py

Compares prediction accuracy (plain GNS, and EnKF-corrected if present)
across multiple particle-count experiments, e.g. 3000 vs 4000 particles.

Each --results_dir must contain ground_truth.npy and plain_trajectories.npy
(enkf_trajectories.npy is optional -- included in the comparison if present).

Usage:
    python particle_count_comparison.py \
        --results_dir 3000=/path/to/enkf_dynamic_3000_tuned/ \
        --results_dir 4000=/path/to/enkf_dynamic_4000_tuned/ \
        --out_dir /path/to/output/

Writes:
    particle_count_comparison_table.csv
    particle_count_comparison_table.txt
    particle_count_comparison_plot.png
"""

import argparse
import csv
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({
    "font.size": 14,
    "axes.titlesize": 16,
    "axes.labelsize": 15,
    "xtick.labelsize": 13,
    "ytick.labelsize": 13,
    "legend.fontsize": 13,
})

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from metrics_utils import compute_all_metrics


def load_experiment(label, results_dir):
    ground_truth = np.load(os.path.join(results_dir, "ground_truth.npy"))
    plain = np.load(os.path.join(results_dir, "plain_trajectories.npy"))
    plain_metrics = compute_all_metrics(plain, ground_truth)

    enkf_metrics = None
    enkf_path = os.path.join(results_dir, "enkf_trajectories.npy")
    if os.path.exists(enkf_path):
        enkf = np.load(enkf_path)
        enkf_metrics = compute_all_metrics(enkf, ground_truth)

    return {
        "label": label,
        "n_particles": ground_truth.shape[1],
        "n_frames": ground_truth.shape[0],
        "plain": plain_metrics,
        "enkf": enkf_metrics,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results_dir", action="append", required=True,
                    help="LABEL=PATH, repeatable, e.g. --results_dir 3000=/path/to/dir/")
    p.add_argument("--out_dir", required=True)
    args = p.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    experiments = []
    for entry in args.results_dir:
        label, path = entry.split("=", 1)
        experiments.append(load_experiment(label, path))
    # sort by particle count for a sensible left-to-right/table order
    experiments.sort(key=lambda e: e["n_particles"])

    # ---- table ----
    csv_path = os.path.join(args.out_dir, "particle_count_comparison_table.csv")
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["label", "n_particles", "n_frames", "plain_rmse", "plain_mse", "plain_r2",
                    "enkf_rmse", "enkf_mse", "enkf_r2", "enkf_improvement_pct"])
        for e in experiments:
            pm = e["plain"]["overall"]
            if e["enkf"] is not None:
                em = e["enkf"]["overall"]
                improvement = 100.0 * (pm["rmse"] - em["rmse"]) / pm["rmse"] if pm["rmse"] != 0 else float("nan")
                w.writerow([e["label"], e["n_particles"], e["n_frames"],
                            f"{pm['rmse']:.6e}", f"{pm['mse']:.6e}", f"{pm['r2']:.6f}",
                            f"{em['rmse']:.6e}", f"{em['mse']:.6e}", f"{em['r2']:.6f}",
                            f"{improvement:.3f}"])
            else:
                w.writerow([e["label"], e["n_particles"], e["n_frames"],
                            f"{pm['rmse']:.6e}", f"{pm['mse']:.6e}", f"{pm['r2']:.6f}",
                            "", "", "", ""])
    print(f"Saved -> {csv_path}")

    txt_path = os.path.join(args.out_dir, "particle_count_comparison_table.txt")
    with open(txt_path, "w") as f:
        f.write("Effect of particle count on GNS prediction accuracy\n")
        f.write("=" * 78 + "\n\n")
        f.write(f"{'Particles':>10} | {'Frames':>7} | {'Plain RMSE':>12} | "
                f"{'EnKF RMSE':>12} | {'R2 (plain)':>11} | {'EnKF gain':>10}\n")
        f.write("-" * 78 + "\n")
        for e in experiments:
            pm = e["plain"]["overall"]
            if e["enkf"] is not None:
                em = e["enkf"]["overall"]
                improvement = 100.0 * (pm["rmse"] - em["rmse"]) / pm["rmse"] if pm["rmse"] != 0 else float("nan")
                f.write(f"{e['n_particles']:>10} | {e['n_frames']:>7} | {pm['rmse']:>12.6e} | "
                        f"{em['rmse']:>12.6e} | {pm['r2']:>11.6f} | {improvement:>9.2f}%\n")
            else:
                f.write(f"{e['n_particles']:>10} | {e['n_frames']:>7} | {pm['rmse']:>12.6e} | "
                        f"{'n/a':>12} | {pm['r2']:>11.6f} | {'n/a':>10}\n")
        f.write("-" * 78 + "\n\n")
        f.write("Reading this: 'Plain RMSE' is the trained model's own rollout error\n")
        f.write("(no EnKF correction) -- this is the direct measure of how particle\n")
        f.write("count affects prediction quality, holding everything else fixed.\n")
    print(f"Saved -> {txt_path}")

    # ---- plot ----
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    colors = plt.cm.viridis(np.linspace(0.15, 0.85, len(experiments)))
    for e, c in zip(experiments, colors):
        n_frames = e["n_frames"]
        axes[0].plot(range(n_frames), e["plain"]["per_frame"]["rmse"],
                     label=f"{e['label']} particles (plain GNS)", color=c)
    axes[0].set_xlabel("Rollout frame")
    axes[0].set_ylabel("RMSE (drift from ground truth)")
    axes[0].set_title("Prediction drift vs. particle count (plain GNS, no EnKF)")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    labels = [e["label"] for e in experiments]
    plain_vals = [e["plain"]["overall"]["rmse"] for e in experiments]
    has_enkf = all(e["enkf"] is not None for e in experiments)
    x = np.arange(len(labels))
    if has_enkf:
        enkf_vals = [e["enkf"]["overall"]["rmse"] for e in experiments]
        width = 0.35
        axes[1].bar(x - width / 2, plain_vals, width, label="Plain GNS", color="#e74c3c")
        axes[1].bar(x + width / 2, enkf_vals, width, label="GNS + EnKF", color="#2ecc71")
        axes[1].legend()
    else:
        axes[1].bar(x, plain_vals, color="#e74c3c")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([f"{l} particles" for l in labels])
    axes[1].set_ylabel("Overall RMSE")
    axes[1].set_title("Overall rollout error by particle count")
    axes[1].grid(alpha=0.3, axis="y")

    plt.tight_layout()
    plot_path = os.path.join(args.out_dir, "particle_count_comparison_plot.png")
    plt.savefig(plot_path, dpi=150)
    print(f"Saved -> {plot_path}")


if __name__ == "__main__":
    main()
