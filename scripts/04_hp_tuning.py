import os
import sys
import torch
from typing import Any, cast

import pandas as pd
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from training.finetuning import FineTuner, adapter_exists
from data.loaders import TuningDataset, JointDataset, filter_dataset
from evaluation.text import MetricsCalculator
from evaluation.pipeline import evaluate_single, predictions_complete, result_paths
from evaluation.results import collect_metric_means, read_metric_means
from evaluation.ranking import cross_fold_rank
from experiments.stage import sharded_main
from experiments.registry import STAGES
from observability import configure_environment, configure_logging, current_run_id, read_training_metrics
from config import (
    paths,
    DEFAULT_SEED,
    SPLIT_SEED,
    N_FOLDS,
    SEG_WEIGHT_GRID,
    RECALL_WEIGHT_GRID,
)
from core.model import model_wrap
from utils import script_dirs, set_seed, write_health, read_health

configure_environment()
configure_logging()

OUTPUTS_DIR, RESULTS_DIR, METRICS_DIR = script_dirs(paths.HP_TUNING_DIR)
# One JSONL file per run so concurrent runs never interleave.
DIAG_DIR = os.path.join(OUTPUTS_DIR, "diagnostics")
DIAG_LOG = os.path.join(DIAG_DIR, f"{current_run_id()}.jsonl")

SEG_WEIGHT_RANGE = SEG_WEIGHT_GRID
RECALL_WEIGHT_RANGE = RECALL_WEIGHT_GRID

NUM_EPOCHS = 3
# A trial is INVALID if Epoch 3 never completed or utils.write_health rejected
# it (skipped-step fraction over config.MAX_SKIPPED_FRACTION / non-finite final
# loss).

# ── Helpers ─────────────────────────────────────────────────────────


def _version_key(seg_weight: float, recall_weight: float) -> str:
    """Sanitized name for result/metrics files (no path separator)."""
    return f"seg{seg_weight}_rec{recall_weight}"


def _version_name(seg_weight: float, recall_weight: float) -> str:
    """Nested version name so checkpoints live under models/finetuned/04_hp_tuning/."""
    return f"04_hp_tuning/{_version_key(seg_weight, recall_weight)}"


def _fold_version_name(seg_weight: float, recall_weight: float, fold: int) -> str:
    return f"{_version_name(seg_weight, recall_weight)}/fold{fold}"


def _epoch3_path(seg_weight: float, recall_weight: float, fold: int | None = None) -> str:
    vn = (
        _fold_version_name(seg_weight, recall_weight, fold)
        if fold is not None
        else _version_name(seg_weight, recall_weight)
    )
    return os.path.join(paths.FINETUNED_DIR, vn, "epoch_3")


def _training_metrics(seg_weight: float, recall_weight: float, fold: int) -> dict | None:
    fields = read_training_metrics(DIAG_DIR, {"seg": seg_weight, "rec": recall_weight, "fold": fold})
    if fields is None:
        return None
    columns = ("total_loss", "vqa_loss", "seg_loss", "precision", "recall")
    return {"seg_weight": seg_weight, "recall_weight": recall_weight, **{c: fields[c] for c in columns}}


def _failed_metrics(seg_weight: float, recall_weight: float, fold: int) -> dict:
    return {
        "seg_weight": seg_weight,
        "recall_weight": recall_weight,
        "fold": fold,
        "total_loss": float("nan"),
        "vqa_loss": float("nan"),
        "seg_loss": float("nan"),
        "precision": float("nan"),
        "recall": float("nan"),
        "invalid": True,
        "skipped_fraction": float("nan"),
    }


def _build_folds():
    """Build the stratified N_FOLDS split once, shared across stages."""
    from data.loaders import kfold_splits

    folds = kfold_splits(split="train", n_folds=N_FOLDS, seed=SPLIT_SEED)
    return [(set(train), set(val)) for train, val in folds]


# ── Phase 1: Training (per fold) ───────────────────────────────────


def _fold_evaluated(seg_weight: float, recall_weight: float, fold: int, val_ids) -> bool:
    """True when this fold's Joint metrics exist, or its predictions cover all of val_ids."""
    inference_path, metrics_path = result_paths(
        RESULTS_DIR, METRICS_DIR, f"{_version_key(seg_weight, recall_weight)}_fold{fold}", "Joint"
    )
    if os.path.exists(metrics_path):
        return True
    expected = len(filter_dataset(JointDataset(split="train"), val_ids))
    return predictions_complete(inference_path, expected)


def train_single_combo_fold(
    seg_weight: float,
    recall_weight: float,
    train_ids,
    val_ids,
    fold: int,
    combo_idx: int,
    total_combos: int,
) -> dict:
    version_name = _fold_version_name(seg_weight, recall_weight, fold)
    print(
        f"\n--- [{combo_idx}/{total_combos}] seg={seg_weight}, rec={recall_weight}, "
        f"fold {fold} ({NUM_EPOCHS} epochs) ---"
    )

    evaluated = _fold_evaluated(seg_weight, recall_weight, fold, val_ids)
    if evaluated or adapter_exists(_epoch3_path(seg_weight, recall_weight, fold)):
        metrics = _training_metrics(seg_weight, recall_weight, fold)
        if metrics is not None or evaluated:
            if metrics is None:
                metrics = _failed_metrics(seg_weight, recall_weight, fold)
                print("  Evaluation results exist but training diagnostics are missing; skipping training.")
            else:
                print(f"  Epoch {NUM_EPOCHS} checkpoint or evaluation results exist, skipping training.")
            health = read_health(version_name) or {}
            metrics["fold"] = fold
            metrics["invalid"] = bool(health.get("invalid", False))
            metrics["skipped_fraction"] = health.get("skipped_fraction", 0.0)
            return metrics
        print(f"  Epoch {NUM_EPOCHS} checkpoint exists but diagnostics are missing; retraining.")

    try:
        print("  Loading model...")
        with model_wrap() as wrapper:
            finetuner = FineTuner(
                cast(Any, wrapper.model),
                wrapper.processor,
                paths.VQA_ADAPTER,
                version_name=version_name,
                seg_weight=seg_weight,
                recall_weight=recall_weight,
                fold=fold,
                diag_path=DIAG_LOG,
                diag_tags={"seg": seg_weight, "rec": recall_weight, "fold": fold},
            )

            print("  Loading data...")
            dataset = TuningDataset(processor=wrapper.processor)
            dataset = filter_dataset(dataset, train_ids)
            generator = torch.Generator().manual_seed(DEFAULT_SEED)
            dataloader = DataLoader(dataset, batch_size=1, shuffle=True, generator=generator)

            print(f"  Training ({len(dataloader)} batches, {NUM_EPOCHS} epochs)...")
            summary = finetuner.train(epochs=NUM_EPOCHS, dataloader=dataloader)

            metrics = _training_metrics(seg_weight, recall_weight, fold)
            if metrics is None:
                raise RuntimeError(
                    f"training finished but no epoch diagnostics were written for "
                    f"seg={seg_weight} rec={recall_weight} fold={fold}"
                )

            del finetuner

        health = write_health(version_name, summary)

        metrics["fold"] = fold
        metrics["invalid"] = health["invalid"]
        metrics["skipped_fraction"] = health["skipped_fraction"]

        print(f"  Done — total={float(metrics['total_loss']):.4f}")
        if health["invalid"]:
            print(f"  INVALID (skipped_fraction={health['skipped_fraction']:.3f})")
        return metrics

    except Exception as e:
        print(f"  FAILED: {e}")
        return _failed_metrics(seg_weight, recall_weight, fold)


def save_training_results(results: list[dict]) -> str:
    paths.ensure_dirs(OUTPUTS_DIR)

    df = pd.DataFrame(results)
    df = df.sort_values(["seg_weight", "recall_weight"]).reset_index(drop=True)

    csv_out = os.path.join(OUTPUTS_DIR, "hp_tune_fold_comparison.csv")
    df.to_csv(csv_out, index=False)

    print("\n========================================")
    print("       TRAINING PHASE COMPLETE")
    print("========================================")
    print(df.to_string(index=False))
    print(f"\nSaved to: {csv_out}")
    return csv_out


# ── Phase 2: Joint Evaluation (per fold) ──────────────────────────


def evaluate_combo_fold(
    seg_weight: float,
    recall_weight: float,
    val_ids,
    fold: int,
    combo_idx: int,
    total_combos: int,
    calculator: MetricsCalculator,
) -> dict | None:
    vn_key = _version_key(seg_weight, recall_weight)
    vn = _fold_version_name(seg_weight, recall_weight, fold)
    adapter = _epoch3_path(seg_weight, recall_weight, fold)

    _, metrics_path = result_paths(RESULTS_DIR, METRICS_DIR, f"{vn_key}_fold{fold}", "Joint")

    print(f"\n--- [{combo_idx}/{total_combos}] Eval seg={seg_weight}, rec={recall_weight}, fold {fold} ---")

    health = read_health(_fold_version_name(seg_weight, recall_weight, fold))
    if health is not None and health.get("invalid", False):
        print("  Trial marked INVALID, skipping eval.")
        return None

    if os.path.exists(metrics_path):
        print("  Results cached, skipping model load.")
        result = {"seg_weight": seg_weight, "recall_weight": recall_weight, "fold": fold}
        result.update(read_metric_means(metrics_path))
        print(f"  IoU_AUC={result.get('IoU_AUC', 0.0):.4f}")
        return result

    dataset = JointDataset(split="train")
    dataset = filter_dataset(dataset, val_ids)

    try:
        evaluate_single(
            f"{vn_key}_fold{fold}",
            adapter,
            dataset,
            "Joint",
            calculator,
            RESULTS_DIR,
            METRICS_DIR,
            has_mask=True,
            skip_text=False,
        )

        if not os.path.exists(metrics_path):
            print("  No metrics produced, skipping.")
            return None

        result = {"seg_weight": seg_weight, "recall_weight": recall_weight, "fold": fold}
        result.update(read_metric_means(metrics_path))

        iou_auc = result.get("IoU_AUC", 0.0)
        ar = result.get("Attention_Ratio", 0.0)
        bsert = result.get("BERTScore_F1", 0.0)
        print(f"  IoU_AUC={iou_auc:.4f}  AR={ar:.4f}  BERTScore={bsert:.4f}")

        return result

    except Exception as e:
        print(f"  FAILED: {e}")
        return None


# ── Phase 3: Cross-fold Ranking ────────────────────────────────────


def cross_fold_rank_and_save(eval_results: list[dict]) -> None:
    """Rank configs by mean IoU-AUC.

    Guards (see ``evaluation.ranking.cross_fold_rank``): every ranked config
    needs all ``K`` folds and the ranking metric may not be NaN. ``score_std``
    is the sample std across folds.
    """
    df = pd.DataFrame(eval_results)
    group_cols = ["seg_weight", "recall_weight"]

    summary, winner = cross_fold_rank(
        df,
        "IoU_AUC",
        group_cols=group_cols,
        fold_col="fold",
        n_folds=N_FOLDS,
    )

    ranked_path = os.path.join(OUTPUTS_DIR, "rank.csv")
    summary.to_csv(ranked_path, index=False)

    print("\n========================================")
    print("    CROSS-FOLD CV RANKING (mean ± std)")
    print("========================================")
    metric_cols = [c for c in df.columns if c not in set(group_cols) | {"fold"}]
    cols = group_cols + ["score_mean", "score_std"] + [f"{m}_mean" for m in metric_cols]
    print(summary[[c for c in cols if c in summary.columns]].to_string(index=False))
    print(f"\nRanked results saved to: {ranked_path}")

    print(
        f"\n>>> Best IoU-AUC: seg_weight={winner['seg_weight']}, recall_weight={winner['recall_weight']}, "
        f"IoU_AUC={float(winner['score_mean']):.4f} (±{float(winner['score_std']):.4f})"
    )


# ── Disk rebuild (parallel finalize) ───────────────────────────────


def _collect_training_result(seg_weight: float, recall_weight: float, fold: int) -> dict | None:
    """Rebuild one Phase-1 training row from on-disk artifacts (no model)."""
    if not adapter_exists(_epoch3_path(seg_weight, recall_weight, fold)):
        return None
    metrics = _training_metrics(seg_weight, recall_weight, fold)
    if metrics is None:
        return _failed_metrics(seg_weight, recall_weight, fold)
    health = read_health(_fold_version_name(seg_weight, recall_weight, fold)) or {}
    metrics["fold"] = fold
    metrics["invalid"] = bool(health.get("invalid", False))
    metrics["skipped_fraction"] = health.get("skipped_fraction", 0.0)
    return metrics


def _collect_eval_result(seg_weight: float, recall_weight: float, fold: int) -> dict | None:
    """Rebuild one Phase-2 eval row from the cached metrics parquet (no model)."""
    health = read_health(_fold_version_name(seg_weight, recall_weight, fold))
    if health is not None and health.get("invalid", False):
        return None
    prefix = f"{_version_key(seg_weight, recall_weight)}_fold{fold}"
    return collect_metric_means(
        METRICS_DIR,
        prefix,
        ["Joint"],
        {"seg_weight": seg_weight, "recall_weight": recall_weight, "fold": fold},
        metric_key_prefix=False,
    )


def finalize() -> None:
    """Single-process aggregation: rebuild rank.csv from per-unit disk artifacts."""
    set_seed(DEFAULT_SEED)
    paths.ensure_dirs(OUTPUTS_DIR, RESULTS_DIR, METRICS_DIR)

    train_results: list[dict] = []
    eval_results: list[dict] = []
    for seg_w in SEG_WEIGHT_RANGE:
        for rec_w in RECALL_WEIGHT_RANGE:
            for fold in range(N_FOLDS):
                tr = _collect_training_result(seg_w, rec_w, fold)
                if tr is not None:
                    train_results.append(tr)
                er = _collect_eval_result(seg_w, rec_w, fold)
                if er is not None:
                    eval_results.append(er)

    if train_results:
        save_training_results(train_results)
    else:
        print("\nNo training results found on disk.")

    if eval_results:
        cross_fold_rank_and_save(eval_results)
    else:
        print("\nNo evaluation results to rank.")


def run_unit(seg_weight: float, recall_weight: float, fold: int) -> None:
    """Train and evaluate a single (seg_weight, recall_weight, fold) grid cell."""
    set_seed(DEFAULT_SEED)
    paths.ensure_dirs(OUTPUTS_DIR, RESULTS_DIR, METRICS_DIR)

    folds = _build_folds()
    if not 0 <= fold < len(folds):
        raise SystemExit(f"--fold must be in [0, {len(folds) - 1}]")
    train_ids, val_ids = folds[fold]

    train_single_combo_fold(seg_weight, recall_weight, train_ids, val_ids, fold, 1, 1)

    calculator = MetricsCalculator()
    evaluate_combo_fold(seg_weight, recall_weight, val_ids, fold, 1, 1, calculator)


# ── Main ───────────────────────────────────────────────────────────


def run_full() -> None:
    set_seed(DEFAULT_SEED)

    folds = _build_folds()
    paths.ensure_dirs(OUTPUTS_DIR)
    print(f"\nBuilt {N_FOLDS} stratified folds, multi-polyp balanced.")
    total_train = len(SEG_WEIGHT_RANGE) * len(RECALL_WEIGHT_RANGE) * N_FOLDS
    print("=" * 60)
    print(f"PHASE 1: Training — {total_train} combinations×folds × {NUM_EPOCHS} epochs")
    print("=" * 60)

    results = []
    combo_idx = 0
    for seg_w in SEG_WEIGHT_RANGE:
        for rec_w in RECALL_WEIGHT_RANGE:
            for fold, (train_ids, val_ids) in enumerate(folds):
                combo_idx += 1
                results.append(
                    train_single_combo_fold(seg_w, rec_w, train_ids, val_ids, fold, combo_idx, total_train)
                )

    save_training_results(results)

    paths.ensure_dirs(RESULTS_DIR, METRICS_DIR)
    calculator = MetricsCalculator()

    total_eval = len(SEG_WEIGHT_RANGE) * len(RECALL_WEIGHT_RANGE) * N_FOLDS
    print("\n" + "=" * 60)
    print(f"PHASE 2: Joint evaluation — {total_eval} configs×folds")
    print("=" * 60)

    eval_results = []
    combo_idx = 0
    for seg_w in SEG_WEIGHT_RANGE:
        for rec_w in RECALL_WEIGHT_RANGE:
            for fold, (_train_ids, val_ids) in enumerate(folds):
                combo_idx += 1
                result = evaluate_combo_fold(seg_w, rec_w, val_ids, fold, combo_idx, total_eval, calculator)
                if result is not None:
                    eval_results.append(result)

    # ── Phase 3: Rank by mean IoU-AUC ──
    if eval_results:
        cross_fold_rank_and_save(eval_results)
    else:
        print("\nNo evaluation results to rank.")


if __name__ == "__main__":
    sharded_main(STAGES["04"], run_unit=run_unit, finalize=finalize, run_full=run_full)
