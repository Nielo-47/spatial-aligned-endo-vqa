import json
import os
import subprocess
import random
from contextlib import contextmanager

import numpy as np
import pandas as pd
import torch

from config import MAX_SKIPPED_FRACTION, paths


@contextmanager
def file_lock(path: str):
    """Exclusive advisory lock on ``path`` (cross-process, POSIX ``flock``).

    Used to serialize a stage's one-time preparation when several sharded
    units start at the same time: the first holder does the work, the others
    wait and then observe the finished artifacts.
    """
    import fcntl

    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    handle = open(path, "w")
    try:
        fcntl.flock(handle, fcntl.LOCK_EX)
        yield
    finally:
        fcntl.flock(handle, fcntl.LOCK_UN)
        handle.close()


def script_dirs(base_dir: str, create: bool = False) -> tuple[str, str, str]:
    """outputs / results / metrics layout shared by every eval script."""
    outputs = base_dir
    results = os.path.join(outputs, "results")
    metrics = os.path.join(outputs, "metrics")
    if create:
        for d in (outputs, results, metrics):
            os.makedirs(d, exist_ok=True)
    return outputs, results, metrics


def system_limit() -> int | None:
    """Per-dataset sample cap for smoke runs (``SYSTEM_LIMIT`` env, unset by default)."""
    value = os.environ.get("SYSTEM_LIMIT", "").strip()
    return int(value) if value else None


def unwrap_image_question(messages) -> tuple:
    """Extract the (image, question) pair from a pipeline ``raw_inputs`` payload."""
    content = messages[0]["content"]
    image = next(c["image"] for c in content if c.get("type") == "image")
    question = next(c["text"] for c in content if c.get("type") == "text")
    return image, question


def assert_repo_exists(path: str, sentinel: str, name: str) -> None:
    """Fail with a clear message when a third-party checkout is missing."""
    assert os.path.exists(os.path.join(path, sentinel)), (
        f"{name} repo not found at {path}. Clone it first "
        f"(expected {os.path.join(path, sentinel)})."
    )


def ensure_repo(path: str, url: str, sentinel: str, name: str) -> None:
    """Clone a missing third-party checkout into its expected project path."""
    if os.path.exists(os.path.join(path, sentinel)):
        return
    if os.path.isdir(path) and os.listdir(path):
        assert_repo_exists(path, sentinel, name)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    subprocess.run(["git", "clone", url, path], check=True)
    assert_repo_exists(path, sentinel, name)


def run_eval_unit(
    *,
    wrapper=None,
    wrapper_factory=None,
    dataset_cls,
    ds_name: str,
    model_label: str,
    results_dir: str,
    metrics_dir: str,
    limit: int | None = None,
) -> None:
    """Shared body for the system-comparison ``run_unit``s (spatial-only scoring)."""
    from evaluation.pipeline import (
        compute_metrics_from_parquet,
        evaluate_dataset,
        predictions_complete,
        result_paths,
    )

    paths.ensure_dirs(results_dir, metrics_dir)
    out_path, metrics_path = result_paths(results_dir, metrics_dir, model_label, ds_name)
    if os.path.exists(metrics_path):
        print(f"  {metrics_path} exists, skipping.")
        return

    ds = dataset_cls(split="test")
    if limit:
        ds.data = ds.data.iloc[:limit].reset_index(drop=True)

    if predictions_complete(out_path, len(ds)):
        print(f"  {out_path} complete, skipping inference.")
        print(f"=== Scoring {model_label} on {ds_name} ===")
        from evaluation.text import MetricsCalculator

        compute_metrics_from_parquet(
            out_path, metrics_path, MetricsCalculator(), skip_text=True, skip_spatial=False
        )
        return

    if wrapper is None:
        if wrapper_factory is None:
            raise TypeError("run_eval_unit requires wrapper or wrapper_factory")
        wrapper = wrapper_factory()

    print(f"=== Evaluating {model_label} on {ds_name} ({len(ds)} samples) ===")
    evaluate_dataset(wrapper, ds, ds_name, has_mask=True, output_path=out_path, chunk_size=25)

    print(f"=== Scoring {model_label} on {ds_name} ===")
    from evaluation.text import MetricsCalculator

    compute_metrics_from_parquet(
        out_path, metrics_path, MetricsCalculator(), skip_text=True, skip_spatial=False
    )


def finalize_aggregate(
    *,
    metrics_dir: str,
    results_dir: str,
    outputs_dir: str,
    csv_name: str,
    note: str | None = None,
) -> None:
    """Build and persist the per-stage aggregate CSV (shared finalize head)."""
    from evaluation.aggregate import aggregate_to_frame, build_aggregate

    paths.ensure_dirs(results_dir, metrics_dir)
    aggregate = build_aggregate(metrics_dir, corpus_results_dir=results_dir)
    df = aggregate_to_frame(aggregate)
    df.to_csv(os.path.join(outputs_dir, csv_name), index=False)
    if not df.empty:
        print(df.pivot(index=["model", "dataset"], columns="metric", values="mean").to_string())
    if note:
        print(note)


def diagnostics_path(version_name: str) -> str:
    """Shared diagnostics log location for a training version."""
    return os.path.join(paths.FINETUNED_DIR, version_name, "diagnostics.jsonl")


def health_path(version_name: str) -> str:
    """Shared health record location for a training version."""
    return os.path.join(paths.FINETUNED_DIR, version_name, "health.json")


def write_health(version_name: str, summary: dict) -> dict:
    """Build the health record from a training summary, persist it, and return it.

    The summary must carry the run identity (``seg_weight``, ``recall_weight``,
    ``fold``), its telemetry counters, and the final ``total_loss``.
    """
    optim_steps = int(summary.get("optim_steps", 0))
    skipped_fraction = (
        (summary.get("skipped_steps", 0) + summary.get("nonfinite_loss_steps", 0)) / optim_steps
        if optim_steps > 0
        else 0.0
    )
    total_loss = float(summary["total_loss"])
    final_finite = torch.isfinite(torch.tensor(total_loss)).item()
    invalid = bool((not final_finite) or (skipped_fraction > MAX_SKIPPED_FRACTION))

    health = {
        "seg_weight": summary["seg_weight"],
        "recall_weight": summary["recall_weight"],
        "fold": summary["fold"],
        "optim_steps": optim_steps,
        "skipped_steps": summary.get("skipped_steps", 0),
        "nonfinite_loss_steps": summary.get("nonfinite_loss_steps", 0),
        "skipped_fraction": round(skipped_fraction, 6),
        "clipped_steps": summary.get("clipped_steps", 0),
        "degen_mask_steps": summary.get("degen_mask_steps", 0),
        "max_grad_norm": summary.get("max_grad_norm", 1.0),
        "max_grad_norm_seen": summary.get("max_grad_norm_seen", 0.0),
        "first_nonfinite": summary.get("first_nonfinite"),
        "total_loss": total_loss,
        "final_loss_finite": final_finite,
        "completed": True,
        "invalid": invalid,
    }

    path = health_path(version_name)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(health, f, indent=2, default=str)
    return health


def read_health(version_name: str) -> dict | None:
    """Return the health record for a training version, or None if absent."""
    path = health_path(version_name)
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return None


def read_final_hyperparameters() -> dict:
    """Parse seg_weight, recall_weight, and top_r from the hp_tuning and r_tuning rank CSVs."""
    hp_rank = os.path.join(paths.HP_TUNING_DIR, "rank.csv")
    r_rank = os.path.join(paths.R_TUNING_DIR, "rank.csv")

    if not os.path.isfile(hp_rank):
        raise FileNotFoundError(f"HP tuning rank not found: {hp_rank}")
    if not os.path.isfile(r_rank):
        raise FileNotFoundError(f"R tuning rank not found: {r_rank}")

    hp_df = pd.read_csv(hp_rank)
    r_df = pd.read_csv(r_rank)

    seg_weight = float(hp_df.iloc[0]["seg_weight"])
    recall_weight = float(hp_df.iloc[0]["recall_weight"])

    model_label = str(r_df.iloc[0]["model"])
    top_r = None if model_label == "r_all" else int(model_label.lstrip("r"))

    return {
        "seg_weight": seg_weight,
        "recall_weight": recall_weight,
        "top_r": top_r,
        "hp_source": hp_rank,
        "hp_best_row": (seg_weight, recall_weight),
        "r_source": r_rank,
        "r_best_model": model_label,
    }


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
