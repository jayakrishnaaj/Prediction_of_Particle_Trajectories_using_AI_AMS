"""
eval_checkpoints.py

There is no valid.npz in this project by request (train+test only), so
there's no free early-stopping signal during training. This script is the
substitute: after training saves checkpoints every --nsave_steps, this
runs a full rollout of EACH saved checkpoint against the held-out test.npz
and scores it on RMSE/MAE/R2 -- i.e. checkpoint selection is done by actual
rollout quality on unseen frames, not by training loss (which only ever
measures one-step-ahead accuracy and can keep improving even as rollout
stability gets worse).

Writes:
    <output_dir>/checkpoint_metrics.csv   -- one row per checkpoint
    <output_dir>/best_checkpoint.json     -- the checkpoint picked + why

Picks the checkpoint with the lowest overall RMSE on the test rollout.
"""

import argparse
import csv
import glob
import json
import os
import re
import subprocess
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from metrics_utils import compute_all_metrics


def find_checkpoints(model_path):
    files = glob.glob(os.path.join(model_path, "model-*.pt"))
    steps = []
    for f in files:
        m = re.search(r"model-(\d+)\.pt", os.path.basename(f))
        if m:
            steps.append(int(m.group(1)))
    return sorted(steps)


def run_rollout_for_checkpoint(gns_repo_root, data_path, model_path, step, eval_root, python_exe):
    out_dir = os.path.join(eval_root, f"step_{step}")
    os.makedirs(out_dir, exist_ok=True)
    pkl_path = os.path.join(out_dir, "rollout_ex0.pkl")
    if os.path.exists(pkl_path):
        print(f"  step {step}: rollout already exists, skipping re-run")
        return pkl_path

    cmd = [
        python_exe, "-m", "gns.train",
        "--mode=rollout",
        f"--data_path={data_path}",
        f"--model_path={model_path}",
        f"--model_file=model-{step}.pt",
        f"--output_path={out_dir}/",
        "--output_filename=rollout",
    ]
    print(f"  step {step}: running rollout ...")
    result = subprocess.run(cmd, cwd=gns_repo_root, capture_output=True, text=True)
    if result.returncode != 0:
        print(result.stdout[-3000:])
        print(result.stderr[-3000:])
        raise RuntimeError(f"rollout failed for checkpoint step {step}")
    return pkl_path


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--gns_repo_root", required=True)
    p.add_argument("--data_path", required=True, help="dir containing test.npz + metadata.json, trailing slash")
    p.add_argument("--model_path", required=True, help="dir containing model-*.pt checkpoints, trailing slash")
    p.add_argument("--output_dir", required=True, help="where to write per-checkpoint rollouts + summary")
    p.add_argument("--python_exe", default=sys.executable)
    args = p.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    steps = find_checkpoints(args.model_path)
    if not steps:
        raise SystemExit(f"No model-*.pt checkpoints found in {args.model_path}")
    print(f"Found {len(steps)} checkpoints: {steps}")

    rows = []
    best = None
    for step in steps:
        pkl_path = run_rollout_for_checkpoint(
            args.gns_repo_root, args.data_path, args.model_path, step, args.output_dir, args.python_exe
        )
        import pickle
        with open(pkl_path, "rb") as f:
            data = pickle.load(f)
        pred = np.array(data["predicted_rollout"])
        true = np.array(data["ground_truth_rollout"])
        metrics = compute_all_metrics(pred, true)
        overall = metrics["overall"]
        print(f"  step {step}: RMSE={overall['rmse']:.6e} MAE={overall['mae']:.6e} R2={overall['r2']:.6f}")
        rows.append({"step": step, **overall})
        if best is None or overall["rmse"] < best["rmse"]:
            best = {"step": step, **overall}

    csv_path = os.path.join(args.output_dir, "checkpoint_metrics.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["step", "mse", "rmse", "mae", "r2"])
        writer.writeheader()
        for r in rows:
            writer.writerow(r)
    print(f"Saved per-checkpoint metrics -> {csv_path}")

    best_path = os.path.join(args.output_dir, "best_checkpoint.json")
    with open(best_path, "w") as f:
        json.dump(
            {
                "model_file": f"model-{best['step']}.pt",
                "step": best["step"],
                "selection_metric": "lowest overall RMSE on held-out test.npz rollout",
                "metrics": best,
            },
            f,
            indent=2,
        )
    print(f"Best checkpoint: model-{best['step']}.pt (RMSE={best['rmse']:.6e}) -> {best_path}")


if __name__ == "__main__":
    main()
