import os
import sys
from typing import Any, cast

import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from training.finetuning import FineTuner
from data.loaders import TuningDataset, JointDataset, KvasirSEG
from evaluation.text import MetricsCalculator
from evaluation.pipeline import compute_metrics_from_parquet, evaluate_dataset, predictions_complete, result_paths
from evaluation.aggregate import aggregate_to_frame, build_aggregate
from evaluation.results import metrics_exist
from experiments.stage import sharded_main
from experiments.registry import STAGES
from observability import configure_environment, configure_logging
from config import paths, DEFAULT_SEED
from core.model import model_wrap
from utils import script_dirs, set_seed

configure_environment()
configure_logging()

# ── Configuration ───────────────────────────────────────────────────

VERSION_NAME = "08_spatial_loss_impact/text_only"

OUTPUTS_DIR, RESULTS_DIR, METRICS_DIR = script_dirs(paths.SPATIAL_LOSS_EVAL_DIR)

DATASETS_TO_EVAL = [
    (JointDataset(split="test"), "Joint", False),
    (KvasirSEG(split="val"), "Kvasir-SEG", True),
]


# ── Training ────────────────────────────────────────────────────────


def train_model() -> None:
    checkpoint = FineTuner.latest_checkpoint(VERSION_NAME)

    if checkpoint is not None:
        print(f"Checkpoint exists at {checkpoint}, skipping training.")
        return

    set_seed(DEFAULT_SEED)

    print("Loading model...")
    with model_wrap(quantize=False) as wrapper:
        finetuner = FineTuner(
            cast(Any, wrapper.model),
            wrapper.processor,
            paths.VQA_ADAPTER,
            version_name=VERSION_NAME,
            use_spatial_loss=False,
        )

        print("Loading data...")
        dataset = TuningDataset(processor=wrapper.processor, random_state=DEFAULT_SEED)

        generator = torch.Generator().manual_seed(DEFAULT_SEED)
        dataloader = DataLoader(dataset, batch_size=1, shuffle=True, generator=generator)

        print(f"Training ({len(dataloader)} batches, " f"accum={finetuner.gradient_accumulation_steps})...")
        finetuner.train(dataloader=dataloader)

        del finetuner


# ── Evaluation ──────────────────────────────────────────────────────


def evaluate_model() -> None:
    paths.ensure_dirs(RESULTS_DIR)

    ds_names = [ds_name for _, ds_name, _ in DATASETS_TO_EVAL]
    if metrics_exist(METRICS_DIR, "text_only", ds_names):
        print("  All cached metrics present, skipping evaluation.")
        return

    pending = [
        (ds, ds_name, skip_text)
        for ds, ds_name, skip_text in DATASETS_TO_EVAL
        if not os.path.exists(result_paths(RESULTS_DIR, METRICS_DIR, "text_only", ds_name)[1])
    ]
    if not pending:
        print("  All cached metrics present, skipping evaluation.")
        return

    missing_names = [ds_name for _, ds_name, _ in pending]
    print(f"  Missing cached metrics for {missing_names}; evaluating.")

    needs_inference = any(
        not predictions_complete(
            result_paths(RESULTS_DIR, METRICS_DIR, "text_only", ds_name)[0], len(ds)
        )
        for ds, ds_name, _ in pending
    )

    calculator = MetricsCalculator()

    if needs_inference:
        adapter_path = FineTuner.latest_checkpoint(VERSION_NAME)
        if adapter_path is None:
            raise FileNotFoundError(f"No trained adapter found for {VERSION_NAME}")

        print("\nLoading model...")
        with model_wrap(adapter_path=adapter_path, name="text_only", quantize=False) as wrapper:
            for ds, ds_name, skip_text in pending:
                out, m_out = result_paths(RESULTS_DIR, METRICS_DIR, "text_only", ds_name)
                if not predictions_complete(out, len(ds)):
                    evaluate_dataset(wrapper, ds, ds_name, has_mask=True, output_path=out)
                compute_metrics_from_parquet(out, m_out, calculator, skip_text=skip_text)
    else:
        print("\nScoring cached predictions without model load...")
        for ds, ds_name, skip_text in pending:
            out, m_out = result_paths(RESULTS_DIR, METRICS_DIR, "text_only", ds_name)
            compute_metrics_from_parquet(out, m_out, calculator, skip_text=skip_text)


# ── Aggregate ───────────────────────────────────────────────────────


def aggregate_results() -> None:
    aggregate = build_aggregate(METRICS_DIR, corpus_results_dir=RESULTS_DIR)

    df = aggregate_to_frame(aggregate)
    agg_path = os.path.join(OUTPUTS_DIR, "aggregate_metrics_joint.csv")
    df.to_csv(agg_path, index=False)

    print(f"\nAggregate metrics saved to {agg_path}")
    if not df.empty:
        print(df.to_string(index=False))


# ── Main ────────────────────────────────────────────────────────────


def run_unit(**_kwargs) -> None:
    run_full()


def run_full() -> None:
    print("=" * 60)
    print("PHASE 1: Training (text-only loss, no spatial attention loss)")
    print(f"  seed={DEFAULT_SEED}")
    print("=" * 60)
    train_model()

    print("\n" + "=" * 60)
    print("PHASE 2: Evaluation on Joint and Kvasir-SEG")
    print("=" * 60)
    evaluate_model()

    print("\n" + "=" * 60)
    print("PHASE 3: Aggregate")
    print("=" * 60)
    aggregate_results()


def main():
    sharded_main(STAGES["08"], run_unit=run_unit, run_full=run_full)


if __name__ == "__main__":
    main()
