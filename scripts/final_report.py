"""
final_report.py

Pulls together everything the run produced -- training wall-clock time,
which checkpoint was selected and why, and RMSE/MSE/R2 before (plain GNS)
and after (GNS + EnKF) -- into one final_results.json + final_results.txt.

NOTE on reading the before/after numbers: the EnKF run in this pipeline
observes only a FRACTION of particles (see --obs_fraction passed to
gns_enkf_rollout.py in the SLURM script, default 0.1 = 10%) every
--assim_every steps. That is a deliberate choice, not the script's default
(which is obs_fraction=1.0). Observing 100% of particles every few steps
would mean periodically handing the filter the entire true state, which
makes the "after" numbers look better mostly because you fed it the
answer, not because the correction is doing real data-assimilation work.
10% observed particles is a more honest test of what EnKF buys you.
"""

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from metrics_utils import compute_all_metrics


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--enkf_results_dir", required=True, help="dir with plain_trajectories.npy, enkf_trajectories.npy, ground_truth.npy")
    p.add_argument("--best_checkpoint_json", required=True)
    p.add_argument("--training_time_file", required=True, help="text file containing training duration in seconds")
    p.add_argument("--output_dir", required=True)
    args = p.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    ground_truth = np.load(os.path.join(args.enkf_results_dir, "ground_truth.npy"))
    plain = np.load(os.path.join(args.enkf_results_dir, "plain_trajectories.npy"))
    enkf = np.load(os.path.join(args.enkf_results_dir, "enkf_trajectories.npy"))

    before = compute_all_metrics(plain, ground_truth)["overall"]
    after = compute_all_metrics(enkf, ground_truth)["overall"]

    with open(args.best_checkpoint_json) as f:
        best_ckpt = json.load(f)

    with open(args.training_time_file) as f:
        training_seconds = float(f.read().strip())

    result = {
        "training_time_seconds": training_seconds,
        "training_time_human": seconds_to_human(training_seconds),
        "selected_checkpoint": best_ckpt,
        "before_enkf_plain_gns": before,
        "after_enkf": after,
        "improvement": {
            "rmse_reduction_pct": pct_change(before["rmse"], after["rmse"]),
            "mse_reduction_pct": pct_change(before["mse"], after["mse"]),
            "r2_gain": after["r2"] - before["r2"],
        },
    }

    json_path = os.path.join(args.output_dir, "final_results.json")
    with open(json_path, "w") as f:
        json.dump(result, f, indent=2)
    print(f"Saved -> {json_path}")

    txt_path = os.path.join(args.output_dir, "final_results.txt")
    with open(txt_path, "w") as f:
        f.write("GNS + EnKF final pipeline results\n")
        f.write("=" * 40 + "\n\n")
        f.write(f"Training time: {result['training_time_human']} ({training_seconds:.1f} s)\n")
        f.write(f"Selected checkpoint: {best_ckpt['model_file']} "
                f"(picked by lowest rollout RMSE on test.npz)\n\n")
        f.write("BEFORE EnKF (plain GNS rollout):\n")
        f.write(f"  RMSE = {before['rmse']:.6e}\n")
        f.write(f"  MSE  = {before['mse']:.6e}\n")
        f.write(f"  R2   = {before['r2']:.6f}\n\n")
        f.write("AFTER EnKF:\n")
        f.write(f"  RMSE = {after['rmse']:.6e}\n")
        f.write(f"  MSE  = {after['mse']:.6e}\n")
        f.write(f"  R2   = {after['r2']:.6f}\n\n")
        f.write(f"RMSE reduced by {result['improvement']['rmse_reduction_pct']:.1f}%\n")
        f.write(f"MSE reduced by {result['improvement']['mse_reduction_pct']:.1f}%\n")
        f.write(f"R2 improved by {result['improvement']['r2_gain']:.6f}\n")
    print(f"Saved -> {txt_path}")


def pct_change(before, after):
    if before == 0:
        return float("nan")
    return 100.0 * (before - after) / before


def seconds_to_human(s):
    h = int(s // 3600)
    m = int((s % 3600) // 60)
    sec = int(s % 60)
    return f"{h}h {m}m {sec}s"


if __name__ == "__main__":
    main()
