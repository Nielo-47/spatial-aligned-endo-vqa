import json
import os
import sys
from typing import Any, cast

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from training.finetuning import FineTuner, adapter_exists
from data.loaders import TuningDataset, JointDataset, KvasirSEG
from evaluation.text import MetricsCalculator
from evaluation.pipeline import compute_metrics_from_parquet, evaluate_dataset, predictions_complete, result_paths
from evaluation.aggregate import aggregate_to_frame, build_aggregate
from evaluation.ranking import rank_by_metric
from evaluation import stats
from evaluation.results import metrics_exist
from experiments.stage import sharded_main
from experiments.registry import STAGES
from observability import configure_environment, configure_logging
from config import paths, SPLIT_SEED, SEED_GRID
from utils import script_dirs, read_final_hyperparameters, set_seed
from core.model import model_wrap

configure_environment()
configure_logging()

# ── Configuration ───────────────────────────────────────────────────

OUTPUTS_DIR, RESULTS_DIR, METRICS_DIR = script_dirs(paths.SEED_EVAL_DIR)

SEEDS = SEED_GRID

# Test only these core metrics, to avoid multiple-comparison inflation.
TARGET_STAT_METRICS = [
    "iou@0.3",
    "iou@0.5",
    "iou@0.7",
    "attention_ratio",
    "pixel_ap",
    "js_divergence",
]

# ── Helpers ─────────────────────────────────────────────────────────

FINAL_ADAPTER = os.path.join(paths.FINETUNED_TRAIN_FINAL_DIR, "final", "epoch_3")


def _adapter_path(seed: int) -> str:
    if seed == SPLIT_SEED:
        return FINAL_ADAPTER
    return os.path.join(paths.FINETUNED_SEED_EVAL_DIR, f"seed_{seed}", "epoch_3")


# ── Training ────────────────────────────────────────────────────────


def train_model(seed: int, seg_weight: float, recall_weight: float, top_r: int | None) -> None:
    version_name = f"07_seed_stat_eval/seed_{seed}"

    if adapter_exists(_adapter_path(seed)):
        print(f"  Checkpoint exists at {_adapter_path(seed)}, skipping training.")
        return

    set_seed(seed)

    print("  Loading model...")
    with model_wrap(quantize=False) as wrapper:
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
        dataset = TuningDataset(processor=wrapper.processor, random_state=seed)

        generator = torch.Generator().manual_seed(seed)
        dataloader = DataLoader(dataset, batch_size=1, shuffle=True, generator=generator)

        print(f"  Training ({len(dataloader)} batches, " f"accum={finetuner.gradient_accumulation_steps})...")
        finetuner.train(dataloader=dataloader)

        del finetuner


# ── Evaluation Helpers ──────────────────────────────────────────────


def compute_across_seed_stats(aggregate):
    across = {}

    all_datasets = set()
    for seed_label in aggregate.values():
        all_datasets.update(seed_label.keys())

    for ds_name in sorted(all_datasets):
        metric_means = {}

        for seed_label, ds_metrics in aggregate.items():
            if ds_name not in ds_metrics:
                continue
            for metric_name, values in ds_metrics[ds_name].items():
                if metric_name not in metric_means:
                    metric_means[metric_name] = []
                metric_means[metric_name].append(values["mean"])

        across[ds_name] = {}
        for metric_name, means_list in metric_means.items():
            across[ds_name][metric_name] = {
                "mean": float(np.mean(means_list)),
                "std": (float(np.std(means_list, ddof=1)) if len(means_list) > 1 else 0.0),
            }

    return across


# ── Statistical Testing ─────────────────────────────────────────────


def run_statistical_tests(results_dir, ds_key):
    baseline_metrics_path = result_paths(results_dir, METRICS_DIR, "baseline", ds_key)[1]
    if not os.path.exists(baseline_metrics_path):
        print(f"  Baseline metrics not found for {ds_key}, skipping statistical tests.")
        return None

    baseline_df = pd.read_parquet(baseline_metrics_path).sort_values("id").reset_index(drop=True)
    metric_cols = [c for c in baseline_df.columns if c != "id"]

    filtered_metrics = [m for m in metric_cols if any(tm in m.lower() for tm in TARGET_STAT_METRICS)]
    if not filtered_metrics:
        filtered_metrics = metric_cols

    seed_dfs = {}
    for seed in SEEDS:
        seed_metrics_path = result_paths(results_dir, METRICS_DIR, f"seed_{seed}", ds_key)[1]
        if not os.path.exists(seed_metrics_path):
            continue
        seed_df = pd.read_parquet(seed_metrics_path).sort_values("id").reset_index(drop=True)
        if len(baseline_df) != len(seed_df):
            raise AssertionError(
                f"Data alignment error on '{ds_key}' for seed '{seed}'. "
                f"Baseline rows: {len(baseline_df)}, Seed rows: {len(seed_df)}. "
                "Paired tests require identical splits."
            )
        if not baseline_df["id"].equals(seed_df["id"]):
            base_ids = baseline_df["id"].tolist()
            seed_ids = seed_df["id"].tolist()
            if base_ids != seed_ids:
                raise AssertionError(f"ID mismatch on '{ds_key}' for seed '{seed}'")
        seed_dfs[seed] = seed_df

    results = stats.paired_tests_across_seeds(
        baseline_df,
        seed_dfs,
        metric_cols,
        id_col="id",
        target_metrics=filtered_metrics,
    )

    return results


# ── Main ────────────────────────────────────────────────────────────


# ── Dataset helpers ─────────────────────────────────────────────────


def _datasets_to_eval():
    return [
        (JointDataset(split="test"), "Joint", True, False),
        (KvasirSEG(split="val"), "Kvasir-SEG", True, True),
    ]


def _evaluate_cached(model_label: str, adapter_path: str, name: str, calculator, datasets_to_eval) -> None:
    """Score cached/partial results without loading a model unless required."""
    ds_names = [ds_name for _, ds_name, _, _ in datasets_to_eval]
    if metrics_exist(METRICS_DIR, model_label, ds_names):
        print(f"  {model_label} results fully cached, skipping.")
        return

    pending = [
        (ds, ds_name, has_mask, skip_text)
        for ds, ds_name, has_mask, skip_text in datasets_to_eval
        if not os.path.exists(result_paths(RESULTS_DIR, METRICS_DIR, model_label, ds_name)[1])
    ]
    if not pending:
        print(f"  {model_label} results fully cached, skipping.")
        return

    needs_inference = any(
        not predictions_complete(
            result_paths(RESULTS_DIR, METRICS_DIR, model_label, ds_name)[0], len(ds)
        )
        for ds, ds_name, _, _ in pending
    )

    if needs_inference:
        if not adapter_exists(adapter_path):
            print(f"  {model_label}: checkpoint not found; cannot complete inference.")
            return
        print("  Loading model...")
        with model_wrap(adapter_path=adapter_path, name=name, quantize=False) as wrapper:
            for ds, ds_name, has_mask, skip_text in pending:
                out, m_out = result_paths(RESULTS_DIR, METRICS_DIR, model_label, ds_name)
                if not predictions_complete(out, len(ds)):
                    evaluate_dataset(wrapper, ds, ds_name, has_mask, out)
                compute_metrics_from_parquet(
                    out,
                    m_out,
                    calculator,
                    skip_text=skip_text,
                )
    else:
        print("  Scoring cached predictions without model load...")
        for ds, ds_name, has_mask, skip_text in pending:
            out, m_out = result_paths(RESULTS_DIR, METRICS_DIR, model_label, ds_name)
            compute_metrics_from_parquet(
                out,
                m_out,
                calculator,
                skip_text=skip_text,
            )


def evaluate_baseline(calculator, datasets_to_eval) -> None:
    _evaluate_cached("baseline", paths.VQA_ADAPTER, "baseline_vqa", calculator, datasets_to_eval)


def evaluate_seed(seed: int, calculator, datasets_to_eval) -> None:
    print(f"\n{'=' * 60}")
    print(f"Model: seed_{seed}")
    print(f"{'=' * 60}")
    _evaluate_cached(f"seed_{seed}", _adapter_path(seed), "eval_adapter", calculator, datasets_to_eval)


# ── Aggregation / stats (single-process finalize) ───────────────────


def finalize() -> None:
    paths.ensure_dirs(RESULTS_DIR, METRICS_DIR)

    datasets_to_eval = _datasets_to_eval()

    # ── Phase 3: Aggregate ──
    aggregate = build_aggregate(METRICS_DIR, corpus_results_dir=RESULTS_DIR)
    # Cross-seed stats summarize the trained seeds only; the baseline adapter
    # stays in `aggregate` because it anchors the ranking below.
    seed_labels = {f"seed_{seed}" for seed in SEEDS}
    across_seeds = compute_across_seed_stats(
        {name: ds_metrics for name, ds_metrics in aggregate.items() if name in seed_labels}
    )

    print(f"\n{'=' * 60}")
    print("PHASE 3: Aggregate")
    print(f"{'=' * 60}")

    dataset_dfs = {}

    for dataset_name in ["Joint", "Kvasir-SEG"]:
        df = aggregate_to_frame(aggregate, dataset=dataset_name, include_dataset=False)
        agg_path = os.path.join(OUTPUTS_DIR, f"aggregate_metrics_{dataset_name.lower()}.csv")
        df.to_csv(agg_path, index=False)

        print(f"\nAggregate metrics ({dataset_name}) saved to {agg_path}")
        print(df.to_string(index=False))

        if not df.empty:
            wide = df.pivot(index="model", columns="metric", values="mean").reset_index()
            wide.columns = ["model"] + [f"{dataset_name}_{c}" for c in wide.columns if c != "model"]
            dataset_dfs[dataset_name] = wide

    across_rows = []
    for dataset_name, metrics in across_seeds.items():
        for metric_name, values in metrics.items():
            across_rows.append(
                {
                    "dataset": dataset_name,
                    "metric": metric_name,
                    "mean": values["mean"],
                    "std": values["std"],
                }
            )

    across_df = pd.DataFrame(across_rows)
    across_path = os.path.join(OUTPUTS_DIR, "aggregate_metrics_across_seeds.csv")
    across_df.to_csv(across_path, index=False)

    print(f"\nAcross-seeds summary saved to {across_path}")
    print(across_df.to_string(index=False))

    if dataset_dfs:
        merged = dataset_dfs.get("Joint", pd.DataFrame())
        for ds_name in ["Kvasir-SEG"]:
            if ds_name in dataset_dfs and not merged.empty:
                merged = merged.merge(dataset_dfs[ds_name], on="model", how="outer")

        if not merged.empty:
            rank_metric = "Joint_IoU_AUC" if "Joint_IoU_AUC" in merged.columns else "Joint_AUC-IoU"
            merged = rank_by_metric(merged, rank_metric)

            ranked_path = os.path.join(OUTPUTS_DIR, "rank.csv")
            merged.to_csv(ranked_path, index=False)

            print(f"\nCombined ranking saved to {ranked_path}")
            print(merged.to_string(index=False))

    # ── Phase 4: Statistical Tests ──
    print(f"\n{'=' * 60}")
    print("PHASE 4: Statistical Tests (custom vs baseline)")
    print(f"{'=' * 60}")

    stat_results = {}

    for _, ds_name, _, _ in datasets_to_eval:
        print(f"\n--- {ds_name} ---")
        ds_results = run_statistical_tests(RESULTS_DIR, ds_name)
        if ds_results is None:
            continue

        stat_results[ds_name] = ds_results

        for metric_name, tests in ds_results.items():
            w = tests["wilcoxon"]
            t = tests["paired_ttest"]
            sig_w = w["significant_seeds"]
            sig_t = t["significant_seeds"]
            print(
                f"  {metric_name:25s} | Wilcoxon p={w['median_pvalue']:.4f} ({sig_w}/{len(SEEDS)} sig) "
                f"| t-test p={t['median_pvalue']:.4f} ({sig_t}/{len(SEEDS)} sig)"
            )

    stat_path = os.path.join(OUTPUTS_DIR, "statistical_tests.json")
    with open(stat_path, "w") as f:
        json.dump(stat_results, f, indent=2, default=str)

    print(f"\nStatistical test results saved to {stat_path}")


# ── Shardable units ─────────────────────────────────────────────────


def run_seed(seed: int) -> None:
    """Train (unless it reuses the final model) and evaluate a single seed."""
    paths.ensure_dirs(RESULTS_DIR, METRICS_DIR)
    hparams = read_final_hyperparameters()

    print(f"\n--- seed={seed} ---")
    train_model(seed, hparams["seg_weight"], hparams["recall_weight"], hparams["top_r"])
    evaluate_seed(seed, MetricsCalculator(), _datasets_to_eval())


def run_baseline() -> None:
    """Evaluate only the baseline VQA adapter."""
    paths.ensure_dirs(RESULTS_DIR, METRICS_DIR)
    evaluate_baseline(MetricsCalculator(), _datasets_to_eval())


def run_unit(seed: int | None = None, baseline: bool = False) -> None:
    """Dispatch a single shard: the baseline adapter or one seed."""
    if baseline:
        run_baseline()
        return
    if seed is None:
        raise SystemExit("--seed or --baseline is required")
    run_seed(seed)


# ── Main ────────────────────────────────────────────────────────────


def run_full() -> None:
    paths.ensure_dirs(RESULTS_DIR, METRICS_DIR)

    hparams = read_final_hyperparameters()
    seg_weight = hparams["seg_weight"]
    recall_weight = hparams["recall_weight"]
    top_r = hparams["top_r"]

    # ── Phase 1: Training with varying seeds ──
    print("=" * 60)
    print("PHASE 1: Training with varying random seeds")
    print(f"  seg_weight={seg_weight}, recall_weight={recall_weight}, r={top_r}")
    print(f"  seeds={SEEDS}  (seed={SPLIT_SEED} reuses final model)")
    print("=" * 60)

    for seed in SEEDS:
        print(f"\n--- seed={seed} ---")
        train_model(seed, seg_weight, recall_weight, top_r)

    # ── Phase 2: Evaluation ──
    print("\n" + "=" * 60)
    print("PHASE 2: Evaluation on Joint and SEG datasets")
    print("=" * 60)

    calculator = MetricsCalculator()
    datasets_to_eval = _datasets_to_eval()

    print(f"\n{'=' * 60}")
    print("Model: baseline VQA adapter")
    print(f"{'=' * 60}")
    evaluate_baseline(calculator, datasets_to_eval)

    for seed in SEEDS:
        evaluate_seed(seed, calculator, datasets_to_eval)

    # ── Phase 3+4: Aggregate + Statistical Tests ──
    finalize()


if __name__ == "__main__":
    sharded_main(STAGES["07"], run_unit=run_unit, finalize=finalize, run_full=run_full)
