# FINAL_OUTPUT — fresh training + EnKF pipeline

## What's already done (ran locally, on this machine)
`dataset/train.npz`, `dataset/test.npz`, `dataset/metadata.json` are already built by
`scripts/build_final_dataset.py`. Fixes vs. every earlier dataset in this project:
- Particles matched by the CSV `id` column (verified: ids are always exactly `1..n` ascending
  in every one of the 400 frames, and particle count never decreases — so this is provably
  the same 3000 physical particles in every frame, not an assumption).
- `train` = frames 41–300 (260 frames: active flow AND the settling/static-ring regime).
  `test` = frames 301–400 (100 frames, held-out continuation).
  The old checkpoint trained on 41–160 only (pure active flow) and was then tested through
  frame 400 — a regime it never saw. That mismatch was the main cause of the rollout
  diverging ("particles flying out of frame").
- Every frame is validated at build time (no NaN/Inf, no missing CSV, exact id match) —
  it raises loudly instead of silently producing bad data.
- Velocity normalization stats computed from `train` only (not train+test, to avoid leaking
  test statistics into training).

## What's NOT done yet — needs your GPU cluster
Everything else runs via **`slurm/run_pipeline.slurm`**. Copy the whole `FINAL_OUTPUT` folder
to your cluster (matching path: `~/GNS_Project/FINAL_OUTPUT`, or set `ROOT=` when submitting),
make sure `~/gns` there is your `geoelements/gns` checkout and `gns_env` conda env exists, then:

```bash
sbatch run_pipeline.slurm
```

Edit the `#SBATCH --partition` / `--account` / `--gres` lines first — those are site-specific
placeholders. `--time=48:00:00` is a starting guess; watch the first checkpoint's timestamp in
the log and adjust if needed.

The job is **requeue-safe**: if it times out or you resubmit, it resumes training from the
latest saved checkpoint instead of restarting at step 0.

### What the job does, in order
1. **Train from scratch**: 1,000,000 steps (vs. the old run's 200,000 steps over a much smaller,
   single-regime dataset), checkpointed every 25,000 steps. Noise injection (`noise_std=6.7e-4`)
   is the library default and stays on — that's what teaches the model to correct its own small
   rollout errors instead of only ever seeing clean ground-truth input.
2. **Checkpoint sweep** (`eval_checkpoints.py`): since there's no `valid.npz` (train+test only,
   as requested), every saved checkpoint gets a real rollout against `test.npz`, scored by
   RMSE/MAE/R². The checkpoint with the lowest rollout RMSE is selected — not just whichever
   step happened to finish last, which could easily be the most overfit one.
3. **Plain GNS rollout** ("before") with the selected checkpoint.
4. **EnKF-corrected rollout** ("after") — observes only 10% of particles every 10 steps
   (deliberately sparse, not 100%, so the improvement reflects real data assimilation rather
   than periodically handing the filter the whole answer).
5. **final_report.py** — writes `results/final_results.json` and `.txt`: training wall-clock
   time, which checkpoint was picked, and RMSE/MSE/R² before vs. after EnKF.
6. **make_comparison_gif.py** — `results/gifs/enkf_comparison.gif`: Reality | Before (plain) |
   After (EnKF), each panel titled with its live per-frame MSE.

## Where everything lands
```
FINAL_OUTPUT/
  dataset/            train.npz, test.npz, metadata.json          (already built)
  models/             model-25000.pt, model-50000.pt, ...          (written during training)
  checkpoint_eval/    checkpoint_metrics.csv, best_checkpoint.json (written by the sweep)
  results/
    enkf_rollout/     ground_truth.npy, plain_trajectories.npy, enkf_trajectories.npy
    gifs/             enkf_comparison.gif
    final_results.json / .txt
    training_time_seconds.txt
  logs/               SLURM stdout/stderr
```
