import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from data.loaders import KvasirInstrument, CVCClinicDB, CVCColonDB, ETISLarib, CVC300
from evaluation.pipeline import evaluate_single
from evaluation.text import MetricsCalculator
from evaluation.aggregate import aggregate_to_frame, build_aggregate
from experiments.stage import sharded_main
from experiments.registry import STAGES
from observability import configure_environment, configure_logging
from config import paths
from utils import script_dirs

configure_environment()
configure_logging()

# Key must stay "full": it prefixes the metric files under outputs/10_ood_eval/metrics.
MODELS = {
    "full": os.path.join(paths.FINETUNED_TRAIN_FINAL_DIR, "full", "epoch_3"),
}

DATASETS = [
    (KvasirInstrument(split="test"), "KvasirInstrument", True),
    (CVCClinicDB(split="test"), "CVCClinicDB", True),
    (CVCColonDB(split="test"), "CVCColonDB", True),
    (ETISLarib(split="test"), "ETISLarib", True),
    (CVC300(split="test"), "CVC300", True),
]

OUTPUTS_DIR, RESULTS_DIR, METRICS_DIR = script_dirs(paths.OOD_EVAL_DIR)

DATASET_NAMES = {ds_name for _, ds_name, _ in DATASETS}


def run_unit(dataset: str) -> None:
    """Inference + metrics for a single OOD dataset."""
    ds_name = dataset
    matches = [d for d in DATASETS if d[1] == ds_name]
    if not matches:
        raise SystemExit(f"--dataset must be one of {sorted(DATASET_NAMES)}")

    paths.ensure_dirs(RESULTS_DIR, METRICS_DIR)
    dataset, _, has_mask = matches[0]
    for model_label, adapter_path in MODELS.items():
        evaluate_single(
            model_label,
            adapter_path,
            dataset,
            ds_name,
            MetricsCalculator(),
            RESULTS_DIR,
            METRICS_DIR,
            has_mask=has_mask,
            skip_text=True,
            quantize=False,
        )


def finalize() -> None:
    paths.ensure_dirs(RESULTS_DIR, METRICS_DIR)

    print("\n=== Aggregating metrics ===")
    aggregate = build_aggregate(METRICS_DIR, corpus_results_dir=RESULTS_DIR)

    df = aggregate_to_frame(aggregate)
    agg_path = os.path.join(OUTPUTS_DIR, "aggregate_metrics_ood.csv")
    df.to_csv(agg_path, index=False)
    print(f"Saved aggregate metrics to {agg_path}")

    if not df.empty:
        print("\n=== Results ===")
        wide = df.pivot(index=["model", "dataset"], columns="metric", values="mean")
        print(wide.to_string())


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
                skip_text=True,
                quantize=False,
            )

    finalize()


if __name__ == "__main__":
    sharded_main(STAGES["10"], run_unit=run_unit, finalize=finalize, run_full=run_full)
