#!/usr/bin/env python3
"""Parallel seed-level runner for Reviewer 286h ablations.

Each independent seed is assigned to exactly one GPU. The repository's
assign_gpu() uses only gpu_ids[0], so this runner launches one process per GPU
rather than passing several GPU IDs to a single process.
"""
import argparse
import subprocess
import sys
from pathlib import Path

from run_reviewer286h_ablation import (
    ROOT,
    RESULT_ROOT,
    absolute,
    gate3_manifest,
    method_complete,
    method_directory,
    method_seeds,
    output_checkpoint,
    preflight,
    train_result_file,
    verify_gate3,
    verify_training_row,
)


def build_command(method, seed, gpu_id, num_workers, max_epochs=None):
    result_dir = RESULT_ROOT / method_directory(method) / "seed{}".format(seed) / "train"
    log_dir = Path("log/reviewer286h_ablation_v1") / method_directory(method) / "seed{}".format(seed)
    script = "train_fixed_kd.py" if method == "uniform" else "train_conditionwise_reliability_kd.py"
    command = [
        sys.executable, script,
        "--dataset", "mosi",
        "--seeds", str(seed),
        "--eta", "1.0",
        "--lambda-kd", "1.0",
        "--num-workers", str(num_workers),
        "--gpu-ids", str(gpu_id),
        "--model-save-dir", "pt",
        "--result-dir", str(result_dir),
        "--log-dir", str(log_dir),
    ]
    if max_epochs is not None:
        command += ["--max-epochs", str(max_epochs)]
    return command, result_dir, log_dir


def run_parallel(method, gpu_ids, num_workers, max_epochs=None):
    if len(set(gpu_ids)) != len(gpu_ids):
        raise ValueError("GPU IDs must be unique.")
    if not gpu_ids:
        raise ValueError("Provide at least one GPU ID.")

    manifest = preflight(method)
    methods = ("uniform", "reliability") if method == "all" else (method,)
    jobs = []

    for name in methods:
        for seed in method_seeds(name):
            verify_gate3(seed, manifest)
            if method_complete(name, seed, manifest):
                print("[SKIP] {} seed{} is already complete.".format(name, seed), flush=True)
                continue
            command, result_dir, log_dir = build_command(
                name, seed, gpu_ids[0], num_workers, max_epochs
            )
            jobs.append((name, seed, command, result_dir, log_dir))

    if not jobs:
        print("All requested seed runs are already complete.")
        return

    print(
        "Launching {} remaining seed jobs with {} GPUs: {}".format(
            len(jobs), len(gpu_ids), gpu_ids
        ),
        flush=True,
    )

    for start in range(0, len(jobs), len(gpu_ids)):
        batch = jobs[start:start + len(gpu_ids)]
        running = []

        for slot, (name, seed, _, result_dir, log_dir) in enumerate(batch):
            gpu_id = gpu_ids[slot]
            command, result_dir, log_dir = build_command(
                name, seed, gpu_id, num_workers, max_epochs
            )
            console_dir = Path("log/reviewer286h_ablation_v1/parallel_console") / method_directory(name)
            console_dir.mkdir(parents=True, exist_ok=True)
            console_path = console_dir / "seed{}.stdout.log".format(seed)
            console_handle = console_path.open("w", encoding="utf-8")
            print(
                "[START] {} seed{} -> GPU {} | console log: {}".format(
                    name, seed, gpu_id, console_path
                ),
                flush=True,
            )
            process = subprocess.Popen(
                command,
                cwd=str(ROOT),
                stdout=console_handle,
                stderr=subprocess.STDOUT,
            )
            running.append((name, seed, process, console_handle, console_path))

        failures = []
        for name, seed, process, console_handle, console_path in running:
            return_code = process.wait()
            console_handle.close()
            if return_code != 0:
                failures.append(
                    "{} seed{} exited with code {} (see {})".format(
                        name, seed, return_code, console_path
                    )
                )
                continue

            result_file = absolute(train_result_file(name, seed))
            checkpoint = absolute(output_checkpoint(name, seed))
            if not result_file.is_file() or not checkpoint.is_file():
                failures.append(
                    "{} seed{} returned success but result/checkpoint is missing "
                    "(result={}, checkpoint={})".format(
                        name, seed, result_file, checkpoint
                    )
                )
                continue
            verify_training_row(name, seed, result_file, manifest)
            print("[DONE] {} seed{} verified.".format(name, seed), flush=True)

        if failures:
            raise RuntimeError(
                "One or more parallel jobs failed:\n" + "\n".join(failures)
                + "\nInspect the listed logs before resuming. Do not delete or overwrite artifacts blindly."
            )

    print("All requested parallel seed jobs completed and passed provenance checks.", flush=True)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run Reviewer 286h ablation seeds concurrently, one process per GPU."
    )
    parser.add_argument("--method", choices=("all", "uniform", "reliability"), default="all")
    parser.add_argument("--gpu-ids", nargs="+", type=int, default=[0, 1, 2, 3])
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--max-epochs", type=int, default=None)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_parallel(args.method, args.gpu_ids, args.num_workers, args.max_epochs)
