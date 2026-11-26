import os
import sys
from typing import Any, cast
import torch
from torch.utils.data import DataLoader

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from core.model import model_wrap
from training.finetuning import FineTuner, adapter_exists
from data.loaders import TuningDataset, JointDataset, filter_dataset, kfold_splits
from evaluation.text import MetricsCalculator
from evaluation.pipeline import evaluate_single, predictions_complete, result_paths
from evaluation.results import collect_metric_means, read_metric_means
from evaluation.ranking import cross_fold_rank
from experiments.stage import sharded_main
from experiments.registry import STAGES
from observability import configure_environment, configure_logging
from config import (
    paths,
    DEFAULT_SEED,
    SPLIT_SEED,
    N_FOLDS,
    R_GRID,
    R_LABELS,
)
from utils import set_seed
from utils import script_dirs

configure_environment()
configure_logging()

# ── Configuration ───────────────────────────────────────────────────

OUTPUTS_DIR, RESULTS_DIR, METRICS_DIR = script_dirs(paths.R_TUNING_DIR)

LABEL_TO_R = {label: value for value, label in R_LABELS.items()}

# Stratified CV over the 880 train images, sharing SPLIT_SEED folds with 04 so
# both selections use identical splits. The test set is only for final reporting.
FOLDS = [(set(t), set(v)) for t, v in kfold_splits(split="train", n_folds=N_FOLDS, seed=SPLIT_SEED)]

# ── Helpers ─────────────────────────────────────────────────────────


def _best_hp_combo() -> tuple[float, float]:
    ranked_csv = os.path.join(paths.HP_TUNING_DIR, "rank.csv")
    df = pd.read_csv(ranked_csv)
    row = df.iloc[0]
    return float(row["seg_weight"]), float(row["recall_weight"])


def _fold_version_name(label: str, fold: int) -> str:
    return f"05_r_parameter_tuning/{label}/fold{fold}"


def _adapter_path(label: str, fold: int) -> str:
    return os.path.join(paths.FINETUNED_DIR, _fold_version_name(label, fold), "epoch_3")


# ── Training ────────────────────────────────────────────────────────


def _fold_evaluated(label, fold, val_ids) -> bool:
    """True when this fold's Joint metrics exist, or its predictions cover all of val_ids."""
    inference_path, metrics_path = result_paths(RESULTS_DIR, METRICS_DIR, f"{label}_fold{fold}", "Joint")
    if os.path.exists(metrics_path):
        return True
    expected = len(filter_dataset(JointDataset(split="train"), val_ids))
    return predictions_complete(inference_path, expected)


def train_model(top_r, label, seg_weight, recall_weight, train_ids, val_ids, fold):
    version_name = _fold_version_name(label, fold)
    epoch3_path = _adapter_path(label, fold)

    if _fold_evaluated(label, fold, val_ids) or adapter_exists(epoch3_path):
        print(f"  Checkpoint or evaluation results exist at {epoch3_path}, skipping training.")
        return

    print("  Loading model...")
    with model_wrap() as wrapper:
        finetuner = FineTuner(
            cast(Any, wrapper.model),
            wrapper.processor,
            paths.VQA_ADAPTER,
            version_name=version_name,
            seg_weight=seg_weight,
            recall_weight=recall_weight,
            top_r=top_r,
        )

        print("  Loading data...")
        dataset = TuningDataset(processor=wrapper.processor)
        dataset = filter_dataset(dataset, train_ids)
        generator = torch.Generator().manual_seed(DEFAULT_SEED)
        dataloader = DataLoader(dataset, batch_size=1, shuffle=True, generator=generator)

        print(f"  Training ({len(dataloader)} batches, " f"accum={finetuner.gradient_accumulation_steps})...")
        finetuner.train(dataloader=dataloader)

        del finetuner


# ── Evaluation ──────────────────────────────────────────────────────


def _fold_data(val_ids):
    """Build (dataset, name, has_mask, skip_text) tuples for a given fold."""
    joint = filter_dataset(JointDataset(split="train"), val_ids)
    return [(joint, "Joint", True, False)]


def evaluate_model(label, fold, val_ids, calculator):
    """Evaluate a single fold model on its held-out fold."""
    prefix = f"{label}_fold{fold}"
    adapter_path = _adapter_path(label, fold)
    ds_objects = _fold_data(val_ids)
    results = {"model": label, "fold": fold}

    for ds, ds_name, has_mask, skip_text in ds_objects:
        evaluate_single(
            prefix,
            adapter_path,
            ds,
            ds_name,
            calculator,
            RESULTS_DIR,
            METRICS_DIR,
            has_mask=has_mask,
            skip_text=skip_text,
        )
        _, metrics_path = result_paths(RESULTS_DIR, METRICS_DIR, prefix, ds_name)
        if not os.path.exists(metrics_path):
            print(f"  {label} fold{fold}: no metrics, skipping.")
            return None
        results.update(read_metric_means(metrics_path))
    return results


# ── Main ────────────────────────────────────────────────────────────


# ── Disk rebuild (parallel finalize) ───────────────────────────────


def _collect_eval_result(label: str, fold: int) -> dict | None:
    """Rebuild one (label, fold) eval row from the cached metrics parquets (no model)."""
    return collect_metric_means(
        METRICS_DIR,
        f"{label}_fold{fold}",
        ["Joint"],
        {"model": label, "fold": fold},
        metric_key_prefix=False,
    )


def _aggregate_and_rank(eval_results: list[dict]) -> None:
    """Cross-fold aggregate + ranking (single-process, disk-derived input)."""
    df = pd.DataFrame(eval_results)

    metric_cols = [c for c in df.columns if c not in ("model", "fold")]
    rows = []
    for label, g in df.groupby("model"):
        for m in metric_cols:
            rows.append(
                {
                    "model": label,
                    "metric": m,
                    "mean": float(g[m].mean()),
                    "std": float(g[m].std(ddof=1)),
                }
            )
    agg = pd.DataFrame(rows).sort_values(["model", "metric"])
    agg.to_csv(os.path.join(OUTPUTS_DIR, "aggregate_metrics.csv"), index=False)
    print("\nAggregate metrics saved.")

    summary, winner = cross_fold_rank(
        df,
        "IoU_AUC",
        group_cols=["model"],
        fold_col="fold",
        n_folds=N_FOLDS,
    )
    ranked_path = os.path.join(OUTPUTS_DIR, "rank.csv")
    summary.to_csv(ranked_path, index=False)

    print("\n" + "=" * 60)
    print("  CROSS-FOLD CV RANKING (mean ± std)")
    print("=" * 60)
    print(summary[["model", "score_mean", "score_std"]].to_string(index=False))
    print(f"\nRanked results saved to: {ranked_path}")
    print(
        f"\n>>> Best IoU-AUC: {winner['model']} "
        f"(IoU_AUC={float(winner['score_mean']):.4f} ±{float(winner['score_std']):.4f})"
    )


def finalize() -> None:
    """Single-process aggregation: rebuild rank.csv from per-unit disk artifacts."""
    set_seed(DEFAULT_SEED)
    paths.ensure_dirs(RESULTS_DIR, METRICS_DIR)

    eval_results = []
    for top_r in R_GRID:
        label = R_LABELS[top_r]
        for fold in range(N_FOLDS):
            result = _collect_eval_result(label, fold)
            if result is not None:
                eval_results.append(result)

    if not eval_results:
        print("\nNo evaluation results.")
        return

    _aggregate_and_rank(eval_results)


def run_unit(label: str, fold: int) -> None:
    """Train and evaluate a single (R label, fold) grid cell."""
    set_seed(DEFAULT_SEED)
    paths.ensure_dirs(RESULTS_DIR, METRICS_DIR)

    if label not in LABEL_TO_R:
        raise SystemExit(f"--label must be one of {sorted(LABEL_TO_R)}")
    if not 0 <= fold < len(FOLDS):
        raise SystemExit(f"--fold must be in [0, {len(FOLDS) - 1}]")

    seg_weight, recall_weight = _best_hp_combo()
    train_ids, val_ids = FOLDS[fold]

    train_model(LABEL_TO_R[label], label, seg_weight, recall_weight, train_ids, val_ids, fold)
    evaluate_model(label, fold, val_ids, MetricsCalculator())


# ── Main ────────────────────────────────────────────────────────────


def run_full():
    set_seed(DEFAULT_SEED)
    paths.ensure_dirs(RESULTS_DIR, METRICS_DIR)

    seg_weight, recall_weight = _best_hp_combo()

    # ── Phase 1: Training (per fold) ──
    print("=" * 60)
    print("PHASE 1: Training with varying r parameter (3-fold CV)")
    print(f"  seg_weight={seg_weight}, recall_weight={recall_weight}")
    print(f"  r_grid={R_GRID}")
    print("=" * 60)

    for top_r in R_GRID:
        label = R_LABELS[top_r]
        for fold, (train_ids, val_ids) in enumerate(FOLDS):
            print(f"\n--- r={top_r} ({label}) fold {fold} ---")
            train_model(top_r, label, seg_weight, recall_weight, train_ids, val_ids, fold)

    # ── Phase 2: Evaluation (per fold) ──
    print("\n" + "=" * 60)
    print("PHASE 2: Evaluation (per fold)")
    print("=" * 60)

    calculator = MetricsCalculator()

    eval_results = []
    for top_r in R_GRID:
        label = R_LABELS[top_r]
        for fold, (_train_ids, val_ids) in enumerate(FOLDS):
            result = evaluate_model(label, fold, val_ids, calculator)
            if result is not None:
                eval_results.append(result)

    if not eval_results:
        print("\nNo evaluation results.")
        return

    # ── Phase 3: Cross-fold ranking by mean IoU-AUC ──
    _aggregate_and_rank(eval_results)


if __name__ == "__main__":
    sharded_main(STAGES["05"], run_unit=run_unit, finalize=finalize, run_full=run_full)
