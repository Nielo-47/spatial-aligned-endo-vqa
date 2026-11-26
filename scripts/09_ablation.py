import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from data.loaders import KvasirVQA, JointDataset, KvasirSEG
from evaluation.pipeline import evaluate_single
from evaluation.text import MetricsCalculator
from evaluation.aggregate import aggregate_to_frame, build_aggregate
from evaluation.ranking import rank_by_metric
from experiments.stage import sharded_main
from experiments.registry import STAGES
from observability import configure_environment, configure_logging
from config import (
    paths,
)
from utils import script_dirs

configure_environment()
configure_logging()

# label -> adapter path; None runs the unmodified base model. "final" must keep
# its name: it prefixes the metric files. Baselines are re-inferred only when
# their predictions are missing; models whose adapter is gone are reported instead.
MODELS = {
    "baseline_qwen": None,
    "baseline_vqa": paths.VQA_ADAPTER,
    "no_spatial_loss": os.path.join(paths.FINETUNED_DIR, "text_only", "epoch_3"),
    "final": os.path.join(paths.FINETUNED_TRAIN_FINAL_DIR, "final", "epoch_3"),
}

DATASETS = [
    (KvasirVQA(split="test"), "KvasirVQA", False),
    (JointDataset(split="test"), "Joint", True),
    (KvasirSEG(split="val"), "Kvasir-SEG", True),
]

OUTPUTS_DIR, RESULTS_DIR, METRICS_DIR = script_dirs(paths.ABLATION_EVAL_DIR)

DATASET_NAMES = {ds_name for _, ds_name, _ in DATASETS}


def run_unit(model: str, dataset: str) -> None:
    """Inference + metrics for a single (model, dataset) pair."""
    model_label, ds_name = model, dataset
    if model_label not in MODELS:
        raise SystemExit(f"--model must be one of {sorted(MODELS)}")
    matches = [d for d in DATASETS if d[1] == ds_name]
    if not matches:
        raise SystemExit(f"--dataset must be one of {sorted(DATASET_NAMES)}")

    paths.ensure_dirs(RESULTS_DIR, METRICS_DIR)
    dataset, _, has_mask = matches[0]
    evaluate_single(
        model_label,
        MODELS[model_label],
        dataset,
        ds_name,
        MetricsCalculator(),
        RESULTS_DIR,
        METRICS_DIR,
        has_mask=has_mask,
        attn="sdpa" if ds_name == "KvasirVQA" else "eager",
        quantize=False,
    )


def finalize() -> None:
    paths.ensure_dirs(RESULTS_DIR, METRICS_DIR)

    print("\n=== Aggregating metrics ===")
    aggregate = build_aggregate(METRICS_DIR, corpus_results_dir=RESULTS_DIR)

    df = aggregate_to_frame(aggregate)
    df["metric"] = df["metric"].replace({"AUC-IoU": "IoU_AUC"})
    agg_path = os.path.join(OUTPUTS_DIR, "aggregate_metrics_ablation.csv")
    df.to_csv(agg_path, index=False)
    print(f"Saved aggregate metrics to {agg_path}")

    if df.empty:
        print("No metrics to rank.")
        return

    print("\n=== Per-Dataset Rankings ===")
    for ds_name in ["KvasirVQA", "Joint", "Kvasir-SEG"]:
        ds_df = df[df["dataset"] == ds_name]
        if ds_df.empty:
            continue
        wide = ds_df.pivot(index="model", columns="metric", values="mean").reset_index()
        if "IoU_AUC" not in wide.columns:
            print(f"\n--- {ds_name} ---")
            print("No spatial metrics; skipping IoU-AUC ranking.")
            continue
        ranked = rank_by_metric(wide, "IoU_AUC")
        rank_path = os.path.join(OUTPUTS_DIR, f"rank_{ds_name}.csv")
        ranked.to_csv(rank_path, index=False)
        print(f"\n--- {ds_name} ---")
        print(ranked.to_string(index=False))

    print("\n=== Final Aggregated Ranking ===")

    covered = set(zip(df["model"], df["dataset"]))
    gaps = [(m, ds) for m in MODELS for _, ds, _ in DATASETS if (m, ds) not in covered]
    if gaps:
        print("Missing metrics -- re-run inference for these pairs, then re-run this script:")
        for model_label, ds_name in gaps:
            print(f"  {model_label} / {ds_name}")
        return

    wide_all = df.pivot_table(index="model", columns=["dataset", "metric"], values="mean")
    wide_all.columns = [f"{ds}_{metric}" for ds, metric in wide_all.columns]
    wide_all = wide_all.reset_index()

    ranked_all = rank_by_metric(wide_all, "Joint_IoU_AUC")
    agg_rank_path = os.path.join(OUTPUTS_DIR, "rank_aggregated.csv")
    ranked_all.to_csv(agg_rank_path, index=False)
    print(f"Saved aggregated ranking to {agg_rank_path}")
    print(ranked_all[["model", "score"]].to_string(index=False))
    print("\nFull metrics:")
    print(ranked_all.to_string(index=False))


def run_full() -> None:
    paths.ensure_dirs(RESULTS_DIR, METRICS_DIR)

    calculator = MetricsCalculator()

    for model_label, adapter_path in MODELS.items():
        for dataset, ds_name, has_mask in DATASETS:
            evaluate_single(
                model_label,
                adapter_path,
                dataset,
                ds_name,
                calculator,
                RESULTS_DIR,
                METRICS_DIR,
                has_mask=has_mask,
                attn="sdpa" if ds_name == "KvasirVQA" else "eager",
                quantize=False,
            )

    finalize()


if __name__ == "__main__":
    sharded_main(STAGES["09"], run_unit=run_unit, finalize=finalize, run_full=run_full)
