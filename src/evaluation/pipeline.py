"""Run inference and write per-row evaluation metrics to parquet."""

import os

import pandas as pd
import pyarrow.parquet as pq
from tqdm import tqdm

from data.serializer import DataSerializer
from evaluation.text import MetricsCalculator
from observability.logging import get_logger

logger = get_logger(__name__)


def evaluate_dataset(model_wrapper, dataset, dataset_name, has_mask, output_path, chunk_size=50):
    """Run inference over a dataset, resuming from and checkpointing to ``output_path``."""
    existing_df = None
    start_idx = 0

    if os.path.exists(output_path):
        existing_df = pd.read_parquet(output_path)
        start_idx = len(existing_df)
        if start_idx >= len(dataset):
            return existing_df
        logger.info("Resuming %s from sample %s/%s", dataset_name, start_idx, len(dataset))
    else:
        logger.info("Evaluating %s (%s samples)", dataset_name, len(dataset))
        os.makedirs(os.path.dirname(output_path), exist_ok=True)

    new_results = []

    def flush():
        chunk = pd.DataFrame(new_results)
        if existing_df is not None:
            chunk = pd.concat([existing_df, chunk], ignore_index=True)
        chunk.to_parquet(output_path, index=False)
        return chunk

    for i in tqdm(range(start_idx, len(dataset)), desc=f"  {dataset_name}", initial=start_idx, total=len(dataset)):
        item = dataset[i]
        row = dataset.data.iloc[i]

        max_new_tokens = getattr(
            model_wrapper,
            "max_new_tokens",
            32 if getattr(model_wrapper, "name", "") == "baseline_qwen" else 128,
        )
        answer, heatmap_2d = model_wrapper.generate_answer(
            item["raw_inputs"], output_attentions=has_mask, max_new_tokens=max_new_tokens
        )

        entry = {
            "id": str(row.get("id", i)),
            "question": str(item["metadata"]["question"]),
            "reference": str(item["metadata"]["reference"]),
            "prediction": str(answer),
            "heatmap": None,
            "heatmap_shape": None,
            "mask": None,
            "mask_shape": None,
        }

        mask_tensor = item.get("mask")
        if has_mask and mask_tensor is not None:
            entry["heatmap"], entry["heatmap_shape"] = DataSerializer.serialize_array(heatmap_2d)
            entry["mask"], entry["mask_shape"] = DataSerializer.serialize_array(mask_tensor.float().cpu().numpy())

        new_results.append(entry)

        if len(new_results) >= chunk_size:
            existing_df = flush()
            new_results = []

    if new_results:
        existing_df = flush()

    return existing_df if existing_df is not None else pd.read_parquet(output_path)


def compute_metrics_from_parquet(inference_path, metrics_path, calculator, skip_text=False, skip_spatial=False):
    """Score an inference parquet in row batches and write the per-row metrics."""
    if os.path.exists(metrics_path):
        logger.info("%s exists, skipping metrics computation", metrics_path)
        return

    all_metrics = []
    for batch in pq.ParquetFile(inference_path).iter_batches(batch_size=100):
        df_chunk = batch.to_pandas()

        heatmaps, masks = [], []
        for _, r in df_chunk.iterrows():
            heatmaps.append(
                None if pd.isna(r["heatmap"]) else DataSerializer.deserialize_array(r["heatmap"], r["heatmap_shape"])
            )
            masks.append(None if pd.isna(r["mask"]) else DataSerializer.deserialize_array(r["mask"], r["mask_shape"]))
        df_chunk["heatmap"] = heatmaps
        df_chunk["mask"] = masks

        all_metrics.append(calculator.compute_row_level(df_chunk, skip_text=skip_text, skip_spatial=skip_spatial))

    metrics_df = pd.concat(all_metrics, ignore_index=True)
    os.makedirs(os.path.dirname(metrics_path), exist_ok=True)
    metrics_df.to_parquet(metrics_path, index=False)


def result_paths(results_dir: str, metrics_dir: str, prefix: str, ds_name: str) -> tuple[str, str]:
    """(results, metrics) parquet paths for one file prefix and dataset."""
    return (
        os.path.join(results_dir, f"{prefix}_{ds_name}.parquet"),
        os.path.join(metrics_dir, f"{prefix}_{ds_name}_metrics.parquet"),
    )


def predictions_complete(inference_path: str, expected_rows: int) -> bool:
    """Whether cached predictions cover the full dataset."""
    if not os.path.exists(inference_path):
        return False
    try:
        return pq.ParquetFile(inference_path).metadata.num_rows >= expected_rows
    except Exception:
        return False


def evaluate_single(
    model_label: str,
    adapter_path: str | None,
    dataset,
    ds_name: str,
    calculator: MetricsCalculator,
    results_dir: str,
    metrics_dir: str,
    *,
    has_mask: bool,
    skip_text: bool = False,
    attn: str = "eager",
    quantize: bool = True,
) -> None:
    """Score one model/dataset pair, inferring first only when predictions are missing."""
    from core.model import model_wrap

    out_path, metrics_path = result_paths(results_dir, metrics_dir, model_label, ds_name)

    if os.path.exists(metrics_path):
        print(f"  {metrics_path} exists, skipping.")
        return

    if not predictions_complete(out_path, len(dataset)):
        if adapter_path is not None and not os.path.isdir(adapter_path):
            print(f"  Incomplete predictions at {out_path} and no adapter at {adapter_path}; skipping.")
            return
        print(f"=== Evaluating {model_label} on {ds_name} ===")
        with model_wrap(
            adapter_path=adapter_path,
            name=model_label,
            attn=attn,
            quantize=quantize,
        ) as wrapper:
            evaluate_dataset(wrapper, dataset, ds_name, has_mask=has_mask, output_path=out_path, chunk_size=50)

    print(f"=== Scoring {model_label} on {ds_name} ===")
    compute_metrics_from_parquet(
        out_path,
        metrics_path,
        calculator,
        skip_text=skip_text,
        skip_spatial=not has_mask,
    )
