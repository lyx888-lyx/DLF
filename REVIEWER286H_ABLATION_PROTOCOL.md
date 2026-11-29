# Reviewer 286h: Five-Seed Matched Ablation Protocol

## Purpose

This workflow completes the matched ablations requested in Reviewer 286h:
1. Uniform prediction-level KD.
2. Condition-wise rank-calibrated Teacher Reliability KD.

The existing five-seed DLF-ModDrop and SCAD/CFCompatKD results are reused.
Uniform KD reuses its existing seed 1114 result and newly trains seeds 1111,
1112, 1113, and 1115. The existing raw Teacher-Reliability seed 1114 is NOT
reused for the calibrated baseline because it did not use condition-wise
rank calibration.

## Seed plan and workload

The common seed set is 1111, 1112, 1113, 1114, and 1115.

- Uniform KD: four new runs (1111, 1112, 1113, 1115) plus the locked existing
  seed 1114 result.
- Condition-wise Teacher Reliability KD: five new runs (1111-1115).
- DLF-ModDrop and SCAD/CFCompatKD: reuse the existing five-seed paired results.

The total additional workload is nine training runs: four Uniform-KD runs and
five condition-wise Teacher-Reliability-KD runs.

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

The only intended method difference is the weighting of the prediction-level
SmoothL1 KD term.

### Uniform KD

    L_KD = mean_i SmoothL1(s_i^m, t_i^LAV)

Every training example has equal weight.

### Condition-wise rank-calibrated Teacher Reliability KD

The raw teacher-reliability score is the original paper's score:

    r_i = exp(-abs(t_i^LAV - y_i))

For each target condition m in {LA, LV, L}, we separately rank the training
samples by the absolute full-view teacher error e_i=abs(t_i^LAV-y_i), using
average ranks for ties, and map the rank to a high-is-good weight:

    R_i^(m) = 1 - (rank_m(e_i)-0.5)/N

The resulting weights are used only for samples assigned to the corresponding
missing condition. The score is based on the full-view frozen teacher and
training labels only; no validation or test labels are used.

Because the teacher always receives complete LAV input, e_i is intrinsically
independent of the student's target missing condition. Therefore the three
separately computed rank maps are mathematically identical for a fixed
training set. The implementation retains separate LA/LV/L cache columns and
per-sample mode lookup to apply the same condition-wise calibration procedure
without pretending that the underlying full-view reliability score is
condition-dependent.

The original uncalibrated Reliability-KD seed1114 run is preserved as a
historical artifact but is excluded from the matched five-seed condition-wise
reliability comparison.

### SCAD / CFCompatKD

SCAD uses the existing train-only Compatibility cache and its existing
five-seed outputs. It is not retrained in this workflow.

## Test-set handling and provenance

- Uniform KD training follows the existing Stage 2 protocol: train/validation
  only; test evaluation is performed once after training on the validation-best
  checkpoint.
- The condition-wise reliability script preserves the established Reliability
  benchmark protocol: test metrics are evaluated each epoch as diagnostics,
  but scheduler updates, early stopping, and checkpoint selection use
  validation J only. The validation-best checkpoint is reloaded and its test
  metrics are recomputed. Test metrics never select a checkpoint.
- Seed 1114 is reused only for Uniform KD; all five condition-wise reliability
  seeds are newly trained.
- The runner validates Gate 3 checkpoint SHA-256 values against the existing
  five-seed checkpoint manifest.
- New outputs are isolated under result/reviewer286h_ablation_v1/ and
  log/reviewer286h_ablation_v1/.
- The runner refuses to overwrite an existing checkpoint or partial run.
  Completed runs are skipped on resume; partial artifacts cause a hard stop.

## Commands

Run from the repository root:

    python run_reviewer286h_ablation.py --action preflight --method all --gpu-ids 2
    python run_reviewer286h_ablation.py --action smoke --gpu-ids 2
    python run_reviewer286h_ablation.py --action train --method all --gpu-ids 2
    python run_reviewer286h_ablation.py --action evaluate --gpu-ids 2
    python run_reviewer286h_ablation.py --action aggregate

Replace GPU ID 2 if a different visible GPU should be used. Training is
sequential, one process at a time. Do not launch the same action in parallel.

## Outputs

The aggregation action writes:
- ablation_per_seed_long.csv
- ablation_mean_std.csv (sample SD, ddof=1)
- ablation_paired_comparisons.csv
- ablation_summary.md
- ablation_provenance.json

The long table contains four methods, five seeds, four input conditions
(LAV, LA, LV, L), and six metrics (Acc-7, Acc-5, Acc-2, F1, Corr, MAE).

Do not copy results into the paper until the generated files and checkpoint
provenance have been reviewed. Report all metrics, including those that do not
favor SCAD; do not select seeds or metrics after observing results.
