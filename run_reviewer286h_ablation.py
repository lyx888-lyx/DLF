#!/usr/bin/env python3
"""Reproducible five-seed ablation runner for Reviewer 286h.

Runs only the missing Uniform-KD and Teacher-Reliability-KD replications.
Seed 1114 is reused from the existing locked result; DLF-ModDrop and SCAD
five-seed results are never retrained or overwritten.
"""
import argparse
import hashlib
import json
import math
import shlex
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
SEEDS = (1111, 1112, 1113, 1114, 1115)
NEW_SEEDS = (1111, 1112, 1113, 1115)
RELIABILITY_SEEDS = SEEDS
MODES = ("LAV", "LA", "LV", "L")
METRICS = ("acc_7", "acc_5", "acc_2", "F1_score", "Corr", "MAE")
LOWER_IS_BETTER = {"MAE"}
RESULT_ROOT = Path("result/reviewer286h_ablation_v1")
MANIFEST = Path("result/missing_baseline/cf_compat_kd_v1/benchmark_multiseed/checkpoint_manifest.csv")
PAIRED = Path("result/missing_baseline/cf_compat_kd_v1/benchmark_multiseed/paired_seed_results.csv")
OLD_UNIFORM = Path("result/missing_baseline/fixedkd/test/mosi_per_seed.csv")
OLD_RELIABILITY = Path("result/missing_baseline/reliability_kd_v1/benchmark_train/mosi_per_seed.csv")
UNIFORM_EVAL = RESULT_ROOT / "uniform_kd/evaluation/fixedkd/test/mosi_per_seed.csv"


def absolute(path):
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def sha256(path):
    digest = hashlib.sha256()
    with absolute(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_seed_row(path, seed):
    path = absolute(path)
    if not path.is_file():
        raise FileNotFoundError("Required result file is missing: {}".format(path))
    frame = pd.read_csv(path)
    if "Seed" not in frame.columns:
        raise ValueError("Result file has no Seed column: {}".format(path))
    frame["Seed"] = frame["Seed"].astype(int)
    if frame["Seed"].duplicated().any():
        raise ValueError("Duplicate seed rows in {}".format(path))
    selected = frame.loc[frame["Seed"] == int(seed)]
    if len(selected) != 1:
        raise ValueError("Expected exactly one seed {} row in {}".format(seed, path))
    return selected.iloc[0]


def gate3_manifest():
    path = absolute(MANIFEST)
    if not path.is_file():
        raise FileNotFoundError("Five-seed checkpoint manifest missing: {}".format(path))
    frame = pd.read_csv(path)
    frame["Seed"] = frame["Seed"].astype(int)
    if frame["Seed"].duplicated().any() or tuple(sorted(frame["Seed"])) != SEEDS:
        raise ValueError("Gate3 manifest must contain seeds 1111-1115 exactly once.")
    return frame.set_index("Seed")


def verify_gate3(seed, manifest):
    row = manifest.loc[int(seed)]
    checkpoint = absolute(row["Gate3Checkpoint"])
    if not checkpoint.is_file():
        raise FileNotFoundError("Gate3 checkpoint missing for seed {}: {}".format(seed, checkpoint))
    actual = sha256(checkpoint)
    if actual != str(row["Gate3SHA256"]):
        raise ValueError("Gate3 SHA256 mismatch for seed {}.".format(seed))
    return checkpoint, actual


def output_checkpoint(method, seed, smoke=False):
    if method == "uniform":
        path = Path("pt/missing_baseline/fixed_kd/DLF_mosi_seed{}_best.pth".format(seed))
    elif method == "reliability":
        path = Path("pt/reviewer286h_ablation_v1/conditionwise_reliability/DLF_mosi_seed{}_best.pth".format(seed))
    else:
        raise ValueError(method)
    if smoke:
        path = path.parent / "smoke" / path.name
    return path


def method_directory(method):
    return "uniform_kd" if method == "uniform" else "teacher_reliability_conditionwise"


def method_seeds(method):
    return NEW_SEEDS if method == "uniform" else RELIABILITY_SEEDS


def train_result_file(method, seed, smoke=False):
    if smoke:
        return RESULT_ROOT / "smoke" / method_directory(method) / "seed{}".format(seed) / "smoke" / "mosi_per_seed.csv"
    return RESULT_ROOT / method_directory(method) / "seed{}".format(seed) / "train" / "mosi_per_seed.csv"


def verify_training_row(method, seed, path, manifest):
    row = read_seed_row(path, seed)
    expected = str(manifest.loc[int(seed), "Gate3SHA256"])
    for field in ("TeacherCheckpointSHA256", "StudentInitCheckpointSHA256"):
        if field not in row or str(row[field]) != expected:
            raise ValueError("{} seed{} has incorrect {}.".format(method, seed, field))
    checkpoint = absolute(row["Checkpoint"])
    expected_checkpoint = absolute(output_checkpoint(method, seed))
    if checkpoint.resolve() != expected_checkpoint.resolve():
        raise ValueError("{} seed{} checkpoint path is unexpected: {}".format(method, seed, checkpoint))
    if not checkpoint.is_file():
        raise FileNotFoundError("Trained checkpoint missing: {}".format(checkpoint))
    return row


def verify_locked_seed1114(manifest):
    # Reuse only the existing Uniform-KD seed1114 run. The historical raw
    # Reliability-KD seed1114 is not the condition-wise calibrated method.
    uniform = read_seed_row(OLD_UNIFORM, 1114)
    uniform_checkpoint = absolute(uniform["Checkpoint"])
    expected_uniform = absolute(output_checkpoint("uniform", 1114))
    if uniform_checkpoint.resolve() != expected_uniform.resolve() or not uniform_checkpoint.is_file():
        raise FileNotFoundError("Locked Uniform-KD seed1114 checkpoint/result is unavailable or mismatched.")
    expected_sha = str(manifest.loc[1114, "Gate3SHA256"])
    return expected_sha


def method_complete(method, seed, manifest):
    checkpoint = absolute(output_checkpoint(method, seed))
    result_file = absolute(train_result_file(method, seed))
    has_checkpoint, has_result = checkpoint.is_file(), result_file.is_file()
    if has_checkpoint != has_result:
        raise RuntimeError(
            "Partial {} seed{} artifacts detected. Checkpoint exists={}, result exists={}. "
            "Do not overwrite; inspect or quarantine the partial run first.".format(
                method, seed, has_checkpoint, has_result
            )
        )
    if has_checkpoint:
        verify_training_row(method, seed, result_file, manifest)
        return True
    return False


def preflight(method):
    manifest = gate3_manifest()
    for seed in SEEDS:
        verify_gate3(seed, manifest)
    verify_locked_seed1114(manifest)
    methods = ("uniform", "reliability") if method == "all" else (method,)
    for name in methods:
        for seed in method_seeds(name):
            if method_complete(name, seed, manifest):
                print("[COMPLETE] {} seed{}".format(name, seed))
            else:
                print("[READY] {} seed{}".format(name, seed))
    print("Preflight passed. Uniform KD trains 1111/1112/1113/1115 and reuses 1114; condition-wise reliability trains all five seeds.")
    return manifest


def run_command(args):
    print("\n$ {}".format(shlex.join([str(x) for x in args])), flush=True)
    subprocess.run([str(x) for x in args], cwd=str(ROOT), check=True)


def train_one(method, seed, gpu_ids, num_workers, smoke=False, max_epochs=None):
    manifest = gate3_manifest()
    verify_gate3(seed, manifest)
    if method_complete(method, seed, manifest) and not smoke:
        print("[SKIP] {} seed{} is already complete.".format(method, seed))
        return

    if smoke:
        result_dir = RESULT_ROOT / "smoke" / method_directory(method) / "seed{}".format(seed)
        checkpoint = absolute(output_checkpoint(method, seed, smoke=True))
        if checkpoint.exists() or (result_dir / "smoke/mosi_per_seed.csv").exists():
            raise RuntimeError("Smoke artifacts already exist for {} seed{}; refusing to overwrite.".format(method, seed))
    else:
        result_dir = RESULT_ROOT / method_directory(method) / "seed{}".format(seed) / "train"
        checkpoint = absolute(output_checkpoint(method, seed))
        if checkpoint.exists():
            raise RuntimeError("Refusing to overwrite existing checkpoint: {}".format(checkpoint))

    log_dir = Path("log/reviewer286h_ablation_v1") / ("smoke" if smoke else method_directory(method)) / "seed{}".format(seed)
    script = "train_fixed_kd.py" if method == "uniform" else "train_conditionwise_reliability_kd.py"
    command = [
        sys.executable, script,
        "--dataset", "mosi",
        "--seeds", str(seed),
        "--eta", "1.0",
        "--lambda-kd", "1.0",
        "--num-workers", str(num_workers),
        "--gpu-ids", *[str(x) for x in gpu_ids],
        "--model-save-dir", "pt",
        "--result-dir", str(result_dir),
        "--log-dir", str(log_dir),
    ]
    if smoke:
        command += ["--smoke-test", "--max-epochs", str(min(max_epochs or 2, 2))]
    elif max_epochs is not None:
        command += ["--max-epochs", str(max_epochs)]

    run_command(command)
    result_file = result_dir / ("smoke" if smoke else "") / "mosi_per_seed.csv"
    if not result_file.is_file():
        raise FileNotFoundError("Training completed without expected result file: {}".format(result_file))
    if not checkpoint.is_file():
        raise FileNotFoundError("Training completed without expected checkpoint: {}".format(checkpoint))
    if not smoke:
        verify_training_row(method, seed, result_file, manifest)
    print("[OK] {} seed{} completed.".format(method, seed))


def train_all(method, gpu_ids, num_workers, max_epochs=None):
    preflight(method)
    methods = ("uniform", "reliability") if method == "all" else (method,)
    for name in methods:
        for seed in method_seeds(name):
            train_one(name, seed, gpu_ids, num_workers, smoke=False, max_epochs=max_epochs)


def smoke_all(gpu_ids, num_workers):
    manifest = gate3_manifest()
    verify_gate3(1112, manifest)
    for method in ("uniform", "reliability"):
        train_one(method, 1112, gpu_ids, num_workers, smoke=True, max_epochs=2)
    print("Smoke tests completed. Smoke checkpoints/results are isolated from formal outputs.")


def evaluate_uniform(gpu_ids, num_workers):
    manifest = gate3_manifest()
    for seed in NEW_SEEDS:
        verify_gate3(seed, manifest)
        checkpoint = absolute(output_checkpoint("uniform", seed))
        result = absolute(train_result_file("uniform", seed))
        if not checkpoint.is_file() or not result.is_file():
            raise FileNotFoundError("Uniform-KD seed{} must be trained before test evaluation.".format(seed))
    target = absolute(UNIFORM_EVAL)
    if target.exists():
        frame = pd.read_csv(target)
        if set(frame["Seed"].astype(int)) == set(NEW_SEEDS) and len(frame) == len(NEW_SEEDS):
            print("[SKIP] Uniform-KD test evaluation already contains the four new seeds.")
            return
        raise RuntimeError("Existing Uniform-KD test evaluation is incomplete; refusing to overwrite.")
    command = [
        sys.executable, "eval_missing.py",
        "--dataset", "mosi",
        "--seeds", *[str(x) for x in NEW_SEEDS],
        "--method", "fixedkd",
        "--split", "test",
        "--confirm-test-once",
        "--num-workers", str(num_workers),
        "--gpu-ids", *[str(x) for x in gpu_ids],
        "--model-save-dir", "pt",
        "--result-dir", str(RESULT_ROOT / "uniform_kd/evaluation"),
    ]
    run_command(command)
    frame = pd.read_csv(target)
    if set(frame["Seed"].astype(int)) != set(NEW_SEEDS) or len(frame) != len(NEW_SEEDS):
        raise ValueError("Uniform-KD test evaluation did not produce exactly the four requested seeds.")
    print("[OK] Uniform-KD test split evaluated once for seeds 1111, 1112, 1113, 1115.")


def load_uniform_rows():
    new = pd.read_csv(absolute(UNIFORM_EVAL))
    old = pd.read_csv(absolute(OLD_UNIFORM))
    old = old.loc[old["Seed"].astype(int) == 1114]
    frame = pd.concat([new, old], ignore_index=True)
    frame["Seed"] = frame["Seed"].astype(int)
    if frame["Seed"].duplicated().any() or tuple(sorted(frame["Seed"])) != SEEDS:
        raise ValueError("Uniform-KD results must contain seeds 1111-1115 exactly once.")
    return frame.set_index("Seed")


def load_reliability_rows():
    rows = []
    for seed in RELIABILITY_SEEDS:
        path = RESULT_ROOT / "teacher_reliability_conditionwise" / "seed{}".format(seed) / "train/mosi_per_seed.csv"
        rows.append(read_seed_row(path, seed))
    frame = pd.DataFrame(rows)
    frame["Seed"] = frame["Seed"].astype(int)
    if frame["Seed"].duplicated().any() or tuple(sorted(frame["Seed"])) != SEEDS:
        raise ValueError("Condition-wise Teacher-Reliability-KD results must contain seeds 1111-1115 exactly once.")
    return frame.set_index("Seed")


def value_from_row(method, row, mode, metric):
    if method == "DLF-ModDrop":
        return float(row["ModDrop_{}_test_{}".format(mode, metric)])
    if method == "SCAD":
        return float(row["CFCompat_{}_test_{}".format(mode, metric)])
    if method == "Uniform KD":
        return float(row["{}_{}".format(mode, metric)])
    if method == "Condition-wise Teacher Reliability KD":
        return float(row["{}_test_{}".format(mode, metric)])
    raise ValueError(method)


def aggregate():
    manifest = gate3_manifest()
    verify_locked_seed1114(manifest)
    paired = pd.read_csv(absolute(PAIRED))
    paired["Seed"] = paired["Seed"].astype(int)
    if paired["Seed"].duplicated().any() or tuple(sorted(paired["Seed"])) != SEEDS:
        raise ValueError("Existing ModDrop/SCAD paired results must contain seeds 1111-1115.")
    paired = paired.set_index("Seed")
    uniform = load_uniform_rows()
    reliability = load_reliability_rows()

    methods = ("DLF-ModDrop", "Uniform KD", "Condition-wise Teacher Reliability KD", "SCAD")
    rows = []
    for seed in SEEDS:
        for method in methods:
            source = paired.loc[seed] if method in ("DLF-ModDrop", "SCAD") else (
                uniform.loc[seed] if method == "Uniform KD" else reliability.loc[seed]
            )
            for mode in MODES:
                for metric in METRICS:
                    value = value_from_row(method, source, mode, metric)
                    if not math.isfinite(value):
                        raise ValueError("Non-finite value: seed={}, method={}, mode={}, metric={}".format(
                            seed, method, mode, metric
                        ))
                    rows.append({
                        "Seed": seed, "Method": method, "Mode": mode,
                        "Metric": metric, "Value": value,
                    })
    long = pd.DataFrame(rows)
    out = absolute(RESULT_ROOT / "aggregate")
    out.mkdir(parents=True, exist_ok=True)
    long.to_csv(out / "ablation_per_seed_long.csv", index=False)

    summary = (
        long.groupby(["Method", "Mode", "Metric"], sort=False)["Value"]
        .agg(n="count", mean="mean", sample_sd=lambda x: x.std(ddof=1))
        .reset_index()
    )
    summary.to_csv(out / "ablation_mean_std.csv", index=False)

    try:
        from scipy.stats import ttest_rel, wilcoxon
    except Exception:
        ttest_rel = wilcoxon = None

    comparisons = []
    for method in ("Uniform KD", "Condition-wise Teacher Reliability KD", "SCAD"):
        for mode in MODES:
            for metric in METRICS:
                local = long.loc[
                    long["Mode"].eq(mode) & long["Metric"].eq(metric)
                    & long["Method"].isin(("DLF-ModDrop", method))
                ].pivot(index="Seed", columns="Method", values="Value").sort_index()
                if len(local) != 5 or local.isna().any().any():
                    raise ValueError("Paired comparison is incomplete for {} {} {}.".format(method, mode, metric))
                delta = local[method] - local["DLF-ModDrop"]
                wins = int((delta < 0).sum()) if metric in LOWER_IS_BETTER else int((delta > 0).sum())
                p_t = float(ttest_rel(local[method], local["DLF-ModDrop"]).pvalue) if ttest_rel else np.nan
                try:
                    p_w = float(wilcoxon(delta, alternative="two-sided", method="exact").pvalue) if wilcoxon else np.nan
                except Exception:
                    p_w = np.nan
                comparisons.append({
                    "Method_vs_ModDrop": method, "Mode": mode, "Metric": metric,
                    "mean_paired_delta": float(delta.mean()),
                    "sample_sd_paired_delta": float(delta.std(ddof=1)),
                    "wins_out_of_5": wins, "paired_t_p": p_t, "wilcoxon_exact_p": p_w,
                })
    comparison = pd.DataFrame(comparisons)
    comparison.to_csv(out / "ablation_paired_comparisons.csv", index=False)

    def fmt(method, mode, metric, scale=1.0, digits=3):
        r = summary.loc[
            summary.Method.eq(method) & summary.Mode.eq(mode) & summary.Metric.eq(metric)
        ].iloc[0]
        return "{:.{d}f} ± {:.{d}f}".format(
            float(r["mean"]) * scale, float(r["sample_sd"]) * scale, d=digits
        )

    lines = [
        "# Reviewer 286h: five-seed paired ablation results",
        "",
        "All entries are mean ± sample standard deviation (n=5). Accuracies and F1 are shown in percent.",
        "Uniform KD reuses locked seed 1114 and newly trains 1111, 1112, 1113, and 1115. Condition-wise Teacher Reliability KD newly trains all five seeds.",
        "",
        "| Method | Mode | Acc-7 (%) | Acc-5 (%) | Acc-2 (%) | F1 (%) | Corr | MAE |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for method in methods:
        for mode in MODES:
            lines.append("| {} | {} | {} | {} | {} | {} | {} | {} |".format(
                method, mode,
                fmt(method, mode, "acc_7", 100, 2),
                fmt(method, mode, "acc_5", 100, 2),
                fmt(method, mode, "acc_2", 100, 2),
                fmt(method, mode, "F1_score", 100, 2),
                fmt(method, mode, "Corr", 1, 4),
                fmt(method, mode, "MAE", 1, 4),
            ))
    lines += [
        "",
        "## Paired comparisons against DLF-ModDrop",
        "",
        "For MAE, a negative paired delta favors the compared method; for all other metrics, a positive delta favors it.",
        "P-values are descriptive paired tests across five seeds and should not be interpreted as definitive evidence with this small n.",
        "",
        "| Method | Mode | Metric | Mean paired delta | SD | Wins/5 | Paired t p | Exact Wilcoxon p |",
        "|---|---|---|---:|---:|---:|---:|---:|",
    ]
    for _, r in comparison.iterrows():
        lines.append("| {} | {} | {} | {:.6f} | {:.6f} | {} | {} | {} |".format(
            r.Method_vs_ModDrop, r.Mode, r.Metric,
            r.mean_paired_delta, r.sample_sd_paired_delta, int(r.wins_out_of_5),
            "NA" if pd.isna(r.paired_t_p) else "{:.4g}".format(r.paired_t_p),
            "NA" if pd.isna(r.wilcoxon_exact_p) else "{:.4g}".format(r.wilcoxon_exact_p),
        ))
    (out / "ablation_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    provenance = {
        "base_commit": "276fc26e6e7d1998f7dd746edfca1efbbb691e55",
        "seeds": list(SEEDS),
        "uniform_kd_newly_trained_seeds": list(NEW_SEEDS),
        "uniform_kd_reused_seed": 1114,
        "conditionwise_reliability_newly_trained_seeds": list(RELIABILITY_SEEDS),
        "conditionwise_reliability_reused_seed": None,
        "methods": list(methods),
        "primary_checkpoint_selection": "validation J only",
        "uniform_kd_test_evaluation": "once after training",
        "conditionwise_teacher_reliability_kd_test_evaluation": "per epoch diagnostics plus final validation-best checkpoint evaluation; test metrics do not select checkpoints",
        "std_definition": "sample standard deviation, ddof=1",
    }
    (out / "ablation_provenance.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
    print("Aggregation complete:")
    for path in sorted(out.iterdir()):
        print(path)
    print("\nReview the generated CSV/Markdown before using any values in the paper.")


def parse_args():
    parser = argparse.ArgumentParser(description="Reviewer 286h five-seed ablation workflow.")
    parser.add_argument("--action", required=True, choices=("preflight", "smoke", "train", "evaluate", "aggregate"))
    parser.add_argument("--method", choices=("all", "uniform", "reliability"), default="all")
    parser.add_argument("--gpu-ids", nargs="+", type=int, default=[2])
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--max-epochs", type=int, default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    if args.action == "preflight":
        preflight(args.method)
    elif args.action == "smoke":
        smoke_all(args.gpu_ids, args.num_workers)
    elif args.action == "train":
        train_all(args.method, args.gpu_ids, args.num_workers, args.max_epochs)
    elif args.action == "evaluate":
        evaluate_uniform(args.gpu_ids, args.num_workers)
    elif args.action == "aggregate":
        aggregate()


if __name__ == "__main__":
    main()
