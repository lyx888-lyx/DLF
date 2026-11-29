"""Fixed reliability-gated prediction KD helpers for Stage 3A."""
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .fixed_kd_utils import (
    assert_initial_lav_equivalence,
    assert_teacher_not_in_optimizer,
    build_frozen_teacher,
    checkpoint_sha256,
    teacher_grad_count,
    teacher_lav_prediction,
)


def reliability_weights(teacher_prediction, labels):
    prediction = teacher_prediction.detach().clone().view(-1)
    target = labels.detach().view(-1)
    if not torch.isfinite(prediction).all() or not torch.isfinite(target).all():
        raise FloatingPointError("Teacher prediction and labels must be finite.")
    weight = torch.exp(-torch.abs(prediction - target))
    if not torch.isfinite(weight).all() or torch.any(weight <= 0) or torch.any(weight > 1):
        raise FloatingPointError("Reliability must be finite and in (0,1].")
    return weight


def reliability_kd_loss(student_prediction, teacher_prediction, weights):
    student = student_prediction.view(-1)
    teacher = teacher_prediction.detach().clone().view(-1)
    weight = weights.detach().view(-1).to(student)
    each = torch.nn.functional.smooth_l1_loss(student, teacher, reduction="none")
    if each.shape != weight.shape:
        raise ValueError("KD and reliability shape mismatch.")
    value = torch.sum(weight * each) / (torch.sum(weight) + 1e-8)
    if not torch.isfinite(value):
        raise FloatingPointError("Reliability KD is non-finite.")
    return value, each


def reliability_checkpoint_path(root, dataset, seed):
    return Path(root) / "missing_baseline" / "reliability_kd_v1" / "DLF_{}_seed{}_best.pth".format(dataset, seed)


def stats(values):
    values = torch.as_tensor(values, dtype=torch.float64).view(-1)
    if values.numel() == 0:
        raise ValueError("Reliability statistics require values.")
    quantiles = torch.quantile(values, torch.tensor([.1, .25, .5, .75, .9, .95], dtype=torch.float64))
    return {"mean": float(values.mean()), "std": float(values.std(unbiased=False)), "min": float(values.min()),
            "p10": float(quantiles[0]), "p25": float(quantiles[1]), "median": float(quantiles[2]),
            "p75": float(quantiles[3]), "p90": float(quantiles[4]), "p95": float(quantiles[5]),
            "max": float(values.max())}


def reliability_static_summary(epoch_rows, provenance="regenerated_from_existing_artifacts_without_training"):
    """Static seed summary, deliberately distinct from the per-epoch metric table."""
    frame = pd.DataFrame(epoch_rows)
    if frame.empty or not {"Seed", "Epoch", "J_valid", "J_test"}.issubset(frame):
        raise ValueError("Epoch metrics must include Seed/Epoch/J_valid/J_test.")
    rows = []
    for seed, local in frame.groupby("Seed", sort=True):
        valid_best = local.loc[local.J_valid.idxmin()]
        test_best = local.loc[local.J_test.idxmin()]
        row = {
            "Seed": int(seed), "EpochCount": int(len(local)),
            "BestValidEpoch": int(valid_best.Epoch), "BestValidJ": float(valid_best.J_valid),
            "J_test_at_valid_best": float(valid_best.J_test),
            "BestObservedTestEpoch": int(test_best.Epoch), "BestObservedTestJ": float(test_best.J_test),
            "provenance": provenance,
        }
        for column in ("KD_loss", "ESS_fraction", "reliability_mean", "teacher_error_mean", "train_teacher_student_abs_gap"):
            if column in local:
                row["mean_{}".format(column)] = float(local[column].mean())
        rows.append(row)
    return pd.DataFrame(rows)


def write_reliability_static_summary(epoch_csv, output_csv):
    """Regenerate only the recoverable static Stage 3A summary from epoch CSV."""
    summary = reliability_static_summary(pd.read_csv(epoch_csv))
    summary.to_csv(output_csv, index=False)
    return summary


def reliability_quartile_rows(records, seed, epoch):
    """Future Stage 3A runs emit genuine reliability quartiles from batch records."""
    frame = pd.DataFrame(records)
    required = {"reliability", "teacher_error", "kd", "student_missing_abs_label_error"}
    if frame.empty or not required.issubset(frame):
        raise ValueError("Raw reliability diagnostics are required for quartiles.")
    ordered = frame.sort_values(["reliability", "sample_index"], kind="mergesort").copy()
    ordered["reliability_quartile"] = pd.qcut(np.arange(len(ordered)), 4, labels=["Q1_low", "Q2", "Q3", "Q4_high"])
    rows = []
    for group, local in ordered.groupby("reliability_quartile", observed=False):
        rows.append({
            "Seed": int(seed), "Epoch": int(epoch), "quartile": str(group), "count": int(len(local)),
            "mean_reliability": float(local.reliability.mean()), "mean_teacher_error": float(local.teacher_error.mean()),
            "mean_unweighted_kd": float(local.kd.mean()),
            "mean_student_missing_abs_label_error": float(local.student_missing_abs_label_error.mean()),
        })
    return rows


def build_conditionwise_reliability_cache(teacher, train_loader, device):
    """Build train-only, per-condition rank-calibrated teacher-reliability weights."""
    from .missing_utils import MISSING_MODES

    records = []
    teacher.eval()
    for batch in train_loader:
        text = batch["text"].to(device)
        audio = batch["audio"].to(device)
        vision = batch["vision"].to(device)
        labels = batch["labels"]["M"].to(device).view(-1)
        indices = batch["index"].view(-1).detach().cpu().numpy().astype(int)
        prediction = teacher_lav_prediction(teacher, text, audio, vision).view(-1)
        errors = torch.abs(prediction - labels).detach().cpu().numpy()
        for index, error, pred, label in zip(
            indices, errors,
            prediction.detach().cpu().numpy(),
            labels.detach().cpu().numpy(),
        ):
            records.append({
                "sample_index": int(index),
                "teacher_prediction": float(pred),
                "label": float(label),
                "teacher_error": float(error),
                "raw_reliability": float(np.exp(-float(error))),
            })

    frame = pd.DataFrame(records)
    if frame.empty or frame["sample_index"].duplicated().any():
        raise ValueError("Condition-wise reliability cache must contain unique train samples.")
    frame = frame.sort_values("sample_index", kind="mergesort").reset_index(drop=True)
    n = len(frame)
    if not np.isfinite(frame[["teacher_error", "raw_reliability"]].to_numpy()).all():
        raise FloatingPointError("Non-finite teacher reliability score in train cache.")

    cache = {}
    for mode in MISSING_MODES:
        # Lower teacher error means higher reliability; reverse the ascending
        # average rank, matching SCAD's high-is-good compatibility orientation.
        rank = frame["teacher_error"].rank(method="average", ascending=True)
        weight = 1.0 - (rank.to_numpy(dtype=float) - 0.5) / float(n)
        if not np.isfinite(weight).all() or np.any(weight <= 0.0) or np.any(weight >= 1.0):
            raise FloatingPointError("Condition-wise reliability weights must lie in (0,1).")
        frame["rank_{}".format(mode)] = rank.to_numpy(dtype=float)
        frame["reliability_weight_{}".format(mode)] = weight
        cache[mode] = {
            int(index): float(value)
            for index, value in zip(frame["sample_index"], weight)
        }

    reference = frame["reliability_weight_{}".format(MISSING_MODES[0])].to_numpy()
    for mode in MISSING_MODES[1:]:
        if not np.allclose(
            reference,
            frame["reliability_weight_{}".format(mode)].to_numpy(),
            rtol=0.0,
            atol=0.0,
        ):
            raise RuntimeError("Mode-independent full-view teacher reliability should yield identical rank maps.")
    return cache, frame


def lookup_conditionwise_reliability_weights(sample_indices, modality_mask, cache, device, dtype):
    """Look up each sample's calibrated reliability weight for its sampled mode."""
    mode_by_mask = {
        (1, 1, 0): "LA",
        (1, 0, 1): "LV",
        (1, 0, 0): "L",
    }
    indices = torch.as_tensor(sample_indices).view(-1).detach().cpu().tolist()
    masks = modality_mask.detach().cpu()
    if len(indices) != int(masks.size(0)):
        raise ValueError("Sample-index and modality-mask batch sizes differ.")
    values = []
    for index, mask in zip(indices, masks):
        key = tuple(int(value.item()) for value in mask)
        if key not in mode_by_mask:
            raise ValueError("Unsupported missing-modality mask: {}".format(key))
        mode = mode_by_mask[key]
        try:
            values.append(cache[mode][int(index)])
        except KeyError as exc:
            raise KeyError(
                "Training sample {} is absent from the {} reliability cache.".format(index, mode)
            ) from exc
    result = torch.tensor(values, device=device, dtype=dtype)
    if not torch.isfinite(result).all() or torch.any(result <= 0) or torch.any(result >= 1):
        raise FloatingPointError("Invalid condition-wise reliability weights.")
    return result
