# Reviewer 286h: Five-Seed Matched Ablation Protocol

## Purpose

This workflow completes the missing five-seed replications for two ablation
baselines requested in Reviewer 286h:

1. Uniform prediction-level KD.
2. Teacher-Reliability-weighted prediction-level KD.

It reuses the existing five-seed DLF-ModDrop and SCAD/CFCompatKD results and
reuses the already completed seed 1114 results for the two ablation baselines.
It must not retrain or overwrite those existing results.

## Seed plan

The paired seed set is exactly 1111, 1112, 1113, 1114, and 1115.

- Seed 1114 is reused from the existing locked Uniform-KD and Reliability-KD
  runs. The runner verifies that both checkpoints exist and that the
  Reliability-KD teacher/student initialization SHA-256 matches the Gate 3
  manifest.
- Seeds 1111, 1112, 1113, and 1115 are newly trained for each ablation method.
- DLF-ModDrop and SCAD/CFCompatKD are reused from the existing five-seed paired
  benchmark. They are never retrained by this workflow.

Thus, the formal workload is eight additional training runs: four Uniform-KD
runs plus four Teacher-Reliability-KD runs.

## Matched conditions

For each seed and each method:

- Use the same MOSI train/validation/test split.
- Initialize the frozen plain-DLF teacher from that seed's Gate 3
  validation-best checkpoint.
- Initialize the Student DLF backbone from the same seed-specific Gate 3
  checkpoint.
- Use the same MissingModalityWrapper, learnable missing-modality tokens,
  zero-initialized mask adapter, and LAV/LA/LV/L evaluation conditions.
- Use the same ModDrop missing-mask sampler and seed-specific generator
  (seed + 104729).
- Keep the original DLF full-view task/auxiliary objective and the missing-view
  five-head task objective unchanged.
- Keep eta=1.0 and lambda_kd=1.0.
- Use Adam, the same configuration file, batch size, learning rate, scheduler,
  early-stopping rule, and validation objective.
- Select the main checkpoint using validation J only. Never select a checkpoint
  using test metrics.

The only intended method difference is the sample weighting applied to the
prediction-level SmoothL1 KD term.

### Uniform KD

    L_KD = mean_i SmoothL1(s_i^m, t_i^LAV)

Every training example has equal weight.

### Teacher Reliability KD

    r_i = exp(-abs(t_i^LAV - y_i))
    L_KD = sum_i r_i * SmoothL1(s_i^m, t_i^LAV) / (sum_i r_i + 1e-8)

Reliability is computed from the frozen teacher's full-view prediction and the
ground-truth label for training samples. It is not multiplied by Compatibility.
The full-view task loss and missing-view task loss remain unweighted.

### SCAD / CFCompatKD

SCAD uses the already frozen train-only Compatibility cache and its existing
five-seed outputs. It is not retrained in this workflow.

## Test-set handling and provenance

- Uniform KD training follows the existing Stage 2 protocol: train/validation
  only; test evaluation is performed once after training on the validation-best
  checkpoint.
- The existing Reliability-KD benchmark script evaluates test metrics each
  epoch as diagnostics, but scheduler updates, early stopping, and checkpoint
  selection use validation J only. After training, the validation-best
  checkpoint is reloaded and its test metrics are recomputed. This workflow
  preserves that established script/protocol for comparability with the
  already completed seed 1114 run. Test metrics never select a checkpoint.
- Seed 1114 is explicitly marked as reused, not newly trained.
- The runner validates Gate 3 checkpoint SHA-256 values against the existing
  five-seed checkpoint manifest.
- New result directories are isolated under result/reviewer286h_ablation_v1/;
  logs are isolated under log/reviewer286h_ablation_v1/.
- The runner refuses to overwrite an existing checkpoint or partial run.
  Completed runs are skipped on resume; partial artifacts cause a hard stop.

## Commands

Run from the repository root, after checking that the expected Gate 3
checkpoints and existing seed-1114 artifacts are present.

    python run_reviewer286h_ablation.py --action preflight --method all --gpu-ids 2
    python run_reviewer286h_ablation.py --action smoke --gpu-ids 2
    python run_reviewer286h_ablation.py --action train --method all --gpu-ids 2
    python run_reviewer286h_ablation.py --action evaluate --gpu-ids 2
    python run_reviewer286h_ablation.py --action aggregate

If the server uses a different GPU, replace 2 with the desired visible GPU ID.
The runner trains sequentially, one process at a time. Do not launch the same
action in parallel.

## Outputs

The aggregation action writes:

- ablation_per_seed_long.csv
- ablation_mean_std.csv (sample SD, ddof=1)
- ablation_paired_comparisons.csv
- ablation_summary.md
- ablation_provenance.json

The long table contains the four methods, five seeds, four input conditions
(LAV, LA, LV, L), and six metrics (Acc-7, Acc-5, Acc-2, F1, Corr, MAE).

Do not copy any results into the paper until the generated files and checkpoint
provenance have been reviewed. Report all metrics, including those that do not
favor SCAD; do not select seeds or metrics after observing results.
