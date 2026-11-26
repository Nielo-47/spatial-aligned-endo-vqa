"""Stage 14 — full in-house model vs the system-level baselines.

Evaluates the ``06_train_final/full/epoch_3`` adapter on the four shared
``SYSTEM_COMPARISON_DATASETS`` and merges those metrics with the Stage 11
(VGRefine), Stage 12 (Florence-2 MT), and Stage 13 (A³Tune-GT) metrics.

The prior stage metrics are assumed to be complete and ID-aligned. The stage
only evaluates the full model, aggregates the five spatial metrics, and writes
the comparison tables; it does not validate, grade, or archive prior outputs.
"""

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from dotenv import load_dotenv

load_dotenv()

from config import IOU_THRESHOLDS, SYSTEM_COMPARISON_DATASETS, paths
from data import loaders
from evaluation.aggregate import aggregate_to_frame, build_aggregate
from evaluation.pipeline import evaluate_single
from evaluation.stats import paired_tests_by_id
from evaluation.text import MetricsCalculator
from experiments.registry import STAGES
from experiments.stage import sharded_main
from observability import configure_environment, configure_logging
from training.finetuning import adapter_exists
from utils import script_dirs, system_limit

configure_environment()
configure_logging()

OUTPUTS_DIR, RESULTS_DIR, METRICS_DIR = script_dirs(paths.FULL_VS_SYSTEMS_DIR)

MODEL_LABEL = "qwen_full"
FULL_ADAPTER = os.path.join(paths.FINETUNED_TRAIN_FINAL_DIR, "full", "epoch_3")

METRICS = ("Attention_Ratio", "IoU_AUC", "Pixel_AP", *(f"IoU@{t}" for t in IOU_THRESHOLDS))
DATASET_CLASSES = {
    name: getattr(loaders, name) for name in SYSTEM_COMPARISON_DATASETS
}

EXTERNAL_SOURCES = {
    "baseline_vqa_vgrefine": paths.VGREFINE_EVAL_DIR,
    "florence_mt": paths.FLORENCE_EVAL_DIR,
    "a3tune_gt": paths.A3TUNE_EVAL_DIR,
}
MODEL_ORDER = (MODEL_LABEL, *EXTERNAL_SOURCES)

LONG_COLUMNS = ["model", "dataset", "metric", "mean", "std"]
WIDE_COLUMNS = [
    "model",
    *[f"{dataset}_{metric}" for dataset in SYSTEM_COMPARISON_DATASETS for metric in METRICS],
]
DELTA_COLUMNS = [
    "system",
    "dataset",
    "metric",
    "full_mean",
    "system_mean",
    "delta",
    "relative_pct",
    "interpretation",
]
PAIRED_COLUMNS = [
    "system",
    "dataset",
    "metric",
    "n_pairs",
    "full_mean",
    "system_mean",
    "delta",
    "wilcoxon_stat",
    "wilcoxon_p",
    "ttest_stat",
    "ttest_p",
    "p_holm",
]


def _metrics_dir(label: str) -> str:
    if label == MODEL_LABEL:
        return METRICS_DIR
    return os.path.join(EXTERNAL_SOURCES[label], "metrics")


def _metrics_path(label: str, dataset: str) -> str:
    return os.path.join(_metrics_dir(label), f"{label}_{dataset}_metrics.parquet")


def _evaluate_dataset(dataset: str) -> None:
    ds = DATASET_CLASSES[dataset](split="test")
    limit = system_limit()
    if limit:
        ds.data = ds.data.iloc[:limit].reset_index(drop=True)

    paths.ensure_dirs(RESULTS_DIR, METRICS_DIR)
    print(f"=== Stage 14: {MODEL_LABEL} on {dataset} ({len(ds)} samples) ===")
    evaluate_single(
        MODEL_LABEL,
        FULL_ADAPTER,
        ds,
        dataset,
        MetricsCalculator(include_bertscore=False),
        RESULTS_DIR,
        METRICS_DIR,
        has_mask=True,
        skip_text=True,
        quantize=False,
    )


def run_unit(dataset: str) -> None:
    if dataset not in DATASET_CLASSES:
        raise SystemExit(f"--dataset must be one of {sorted(DATASET_CLASSES)}")
    if not adapter_exists(FULL_ADAPTER):
        raise SystemExit(f"Missing in-house checkpoint: {FULL_ADAPTER}")
    _evaluate_dataset(dataset)


def run_full() -> None:
    for dataset in SYSTEM_COMPARISON_DATASETS:
        run_unit(dataset)
    finalize()


def _sort_long(frame: pd.DataFrame) -> pd.DataFrame:
    model_order = {label: index for index, label in enumerate(MODEL_ORDER)}
    dataset_order = {name: index for index, name in enumerate(SYSTEM_COMPARISON_DATASETS)}
    metric_order = {metric: index for index, metric in enumerate(METRICS)}
    return (
        frame.assign(
            _model=frame["model"].map(model_order),
            _dataset=frame["dataset"].map(dataset_order),
            _metric=frame["metric"].map(metric_order),
        )
        .sort_values(["_model", "_dataset", "_metric"])
        .drop(columns=["_model", "_dataset", "_metric"])
        .reset_index(drop=True)
    )


def _comparison_metrics() -> pd.DataFrame:
    frames = []
    for label in MODEL_ORDER:
        metrics_dir = _metrics_dir(label)
        if not os.path.isdir(metrics_dir):
            continue
        frame = aggregate_to_frame(build_aggregate(metrics_dir))
        if not frame.empty:
            frames.append(frame)

    if not frames:
        return pd.DataFrame(columns=LONG_COLUMNS)

    frame = pd.concat(frames, ignore_index=True)
    frame = frame[
        frame["model"].isin(MODEL_ORDER) & frame["dataset"].isin(SYSTEM_COMPARISON_DATASETS) & frame["metric"].isin(METRICS)
    ]
    return _sort_long(frame.reindex(columns=LONG_COLUMNS))


def _wide_frame(long: pd.DataFrame) -> pd.DataFrame:
    if long.empty:
        return pd.DataFrame(columns=WIDE_COLUMNS)
    wide = long.pivot(index="model", columns=["dataset", "metric"], values="mean")
    wide.columns = [f"{dataset}_{metric}" for dataset, metric in wide.columns]
    present = [label for label in MODEL_ORDER if label in wide.index]
    wide = wide.reindex(index=present, columns=WIDE_COLUMNS[1:]).reset_index()
    return wide.reindex(columns=WIDE_COLUMNS)


def _delta_frame(long: pd.DataFrame) -> pd.DataFrame:
    full = long[long["model"] == MODEL_LABEL][["dataset", "metric", "mean"]].rename(columns={"mean": "full_mean"})
    rows = []
    if not full.empty:
        for system in EXTERNAL_SOURCES:
            other = long[long["model"] == system][["dataset", "metric", "mean"]].rename(
                columns={"mean": "system_mean"}
            )
            if other.empty:
                continue
            frame = other.merge(full, on=["dataset", "metric"], how="inner")
            if frame.empty:
                continue
            frame = frame.assign(
                system=system,
                delta=frame["full_mean"] - frame["system_mean"],
            )
            frame["relative_pct"] = np.where(
                frame["system_mean"] != 0,
                100.0 * frame["delta"] / frame["system_mean"],
                np.nan,
            )
            frame["interpretation"] = np.select(
                [frame["delta"] > 0, frame["delta"] < 0],
                ["full_better", "system_better"],
                default="tie",
            )
            rows.append(frame.reindex(columns=DELTA_COLUMNS))

    if not rows:
        return pd.DataFrame(columns=DELTA_COLUMNS)
    return pd.concat(rows, ignore_index=True).reindex(columns=DELTA_COLUMNS)


def _holm_adjust(pvalues: list[float]) -> list[float]:
    """Holm step-down adjustment; NaNs are preserved."""
    values = np.asarray(pvalues, dtype=float)
    adjusted = np.full_like(values, np.nan)
    finite = np.flatnonzero(np.isfinite(values))
    if len(finite) == 0:
        return adjusted.tolist()

    order = finite[np.argsort(values[finite], kind="stable")]
    running = 0.0
    for position, index in enumerate(order):
        candidate = (len(order) - position) * float(values[index])
        running = max(running, candidate)
        adjusted[index] = min(running, 1.0)
    return adjusted.tolist()


def _paired_rows() -> list[dict]:
    rows = []
    for system in EXTERNAL_SOURCES:
        for dataset in SYSTEM_COMPARISON_DATASETS:
            full_path = _metrics_path(MODEL_LABEL, dataset)
            system_path = _metrics_path(system, dataset)
            if not os.path.isfile(full_path) or not os.path.isfile(system_path):
                continue

            full = pd.read_parquet(full_path).sort_values("id").reset_index(drop=True)
            other = pd.read_parquet(system_path).sort_values("id").reset_index(drop=True)
            tests = paired_tests_by_id(full, other, list(METRICS))

            metric_rows = []
            for metric in METRICS:
                if metric not in tests:
                    continue
                full_values = pd.to_numeric(full[metric], errors="coerce").to_numpy(dtype=float)
                system_values = pd.to_numeric(other[metric], errors="coerce").to_numpy(dtype=float)
                result = tests[metric]
                metric_rows.append(
                    {
                        "system": system,
                        "dataset": dataset,
                        "metric": metric,
                        "n_pairs": len(full_values),
                        "full_mean": float(np.mean(full_values)),
                        "system_mean": float(np.mean(system_values)),
                        "delta": float(np.mean(full_values - system_values)),
                        "wilcoxon_stat": result["wilcoxon"]["statistic"],
                        "wilcoxon_p": result["wilcoxon"]["pvalue"],
                        "ttest_stat": result["paired_ttest"]["statistic"],
                        "ttest_p": result["paired_ttest"]["pvalue"],
                        "p_holm": float("nan"),
                    }
                )

            adjusted = _holm_adjust([row["wilcoxon_p"] for row in metric_rows])
            for row, value in zip(metric_rows, adjusted):
                row["p_holm"] = value
            rows.extend(metric_rows)
    return rows


def _write_csv(frame: pd.DataFrame, path: str, columns: list[str], label: str) -> None:
    frame.reindex(columns=columns).to_csv(path, index=False)
    print(f"Saved {label} to {path}")


def finalize() -> None:
    paths.ensure_dirs(OUTPUTS_DIR, RESULTS_DIR, METRICS_DIR)

    long = _comparison_metrics()
    full = long[long["model"] == MODEL_LABEL].reindex(columns=LONG_COLUMNS)
    wide = _wide_frame(long)
    deltas = _delta_frame(long)
    paired = pd.DataFrame(_paired_rows()).reindex(columns=PAIRED_COLUMNS)

    _write_csv(
        full,
        os.path.join(OUTPUTS_DIR, "aggregate_metrics_full.csv"),
        LONG_COLUMNS,
        "full aggregate",
    )
    _write_csv(
        long,
        os.path.join(OUTPUTS_DIR, "aggregate_metrics_comparison.csv"),
        LONG_COLUMNS,
        "comparison aggregate",
    )
    _write_csv(
        wide,
        os.path.join(OUTPUTS_DIR, "system_level_comparison_wide.csv"),
        WIDE_COLUMNS,
        "wide comparison",
    )
    _write_csv(
        deltas,
        os.path.join(OUTPUTS_DIR, "system_level_deltas.csv"),
        DELTA_COLUMNS,
        "deltas",
    )
    _write_csv(
        paired,
        os.path.join(OUTPUTS_DIR, "paired_tests_full_vs_systems.csv"),
        PAIRED_COLUMNS,
        "paired tests",
    )

    if not wide.empty:
        print("\n=== Comparison ===")
        print(wide.to_string(index=False))


if __name__ == "__main__":
    sharded_main(
        STAGES["14"],
        run_unit=run_unit,
        finalize=finalize,
        run_full=run_full,
    )
