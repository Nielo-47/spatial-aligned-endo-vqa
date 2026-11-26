"""Stage 12 — Florence-2 MT system-level comparison."""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from dotenv import load_dotenv

load_dotenv()

from config import SYSTEM_COMPARISON_DATASETS
from data import loaders
from experiments.registry import STAGES
from experiments.stage import sharded_main
from integration.florence import (
    MODEL_LABEL,
    OUTPUTS_DIR,
    RESULTS_DIR,
    METRICS_DIR,
    get_wrapper,
    prepare,
    reexec_in_venv,
)
from observability import configure_environment, configure_logging
from utils import finalize_aggregate, run_eval_unit, system_limit
from evaluation.results import metrics_exist

configure_environment()
configure_logging()

DATASET_CLASSES = {
    name: getattr(loaders, name) for name in SYSTEM_COMPARISON_DATASETS
}


def run_unit(dataset: str) -> None:
    if dataset not in DATASET_CLASSES:
        raise SystemExit(f"--dataset must be one of {sorted(DATASET_CLASSES)}")

    if metrics_exist(METRICS_DIR, MODEL_LABEL, [dataset]):
        print(f"  {MODEL_LABEL} metrics for {dataset} exist, skipping.")
        return

    prepare()
    reexec_in_venv(os.path.abspath(__file__))
    run_eval_unit(
        wrapper_factory=get_wrapper,
        dataset_cls=DATASET_CLASSES[dataset],
        ds_name=dataset,
        model_label=MODEL_LABEL,
        results_dir=RESULTS_DIR,
        metrics_dir=METRICS_DIR,
        limit=system_limit(),
    )


def finalize() -> None:
    print("\n=== Aggregating Florence-2 metrics ===")
    finalize_aggregate(
        metrics_dir=METRICS_DIR,
        results_dir=RESULTS_DIR,
        outputs_dir=OUTPUTS_DIR,
        csv_name="aggregate_metrics_florence.csv",
        note=(
            "NOTE: Florence-2 emits a binary segmentation mask, so IoU is identical across\n"
            "      thresholds and Attention_Ratio is degenerate by construction.\n"
            "      Reported as-is (metrics unchanged by design)."
        ),
    )


def run_full() -> None:
    for dataset in SYSTEM_COMPARISON_DATASETS:
        run_unit(dataset)
    finalize()


if __name__ == "__main__":
    sharded_main(
        STAGES["12"],
        run_unit=run_unit,
        finalize=finalize,
        run_full=run_full,
        prepare=prepare,
    )
