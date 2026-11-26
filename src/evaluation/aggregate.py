"""Build corpus-level metric summaries for reporting."""

import os

import pandas as pd

from evaluation.text import MetricsCalculator

NO_TEXT_SENTINEL = "[No text ground truth available"


def _has_real_reference(ref_col, df):
    """Return whether the dataframe contains a real text reference."""
    if ref_col not in df.columns:
        return False
    refs = df[ref_col].dropna().astype(str)
    return not refs.empty and not refs.str.startswith(NO_TEXT_SENTINEL).all()


def build_aggregate(metrics_dir, corpus_results_dir=None):
    """Build nested model/dataset metric summaries from parquet files."""
    aggregate = {}
    metrics_files = sorted(f for f in os.listdir(metrics_dir) if f.endswith("_metrics.parquet"))
    calculator = MetricsCalculator(include_bertscore=False) if corpus_results_dir else None

    for fname in metrics_files:
        base = fname.replace("_metrics.parquet", "")
        sep = base.rfind("_")

        df = pd.read_parquet(os.path.join(metrics_dir, fname))
        metric_cols = [c for c in df.columns if c != "id"]
        stats = {m: {"mean": float(df[m].mean()), "std": float(df[m].std())} for m in metric_cols}

        results_path = os.path.join(corpus_results_dir, base + ".parquet") if corpus_results_dir else None
        if results_path and os.path.exists(results_path):
            res = pd.read_parquet(results_path)
            if not _has_real_reference("reference", res):
                for m in ("BLEU", "ROUGE-L"):
                    stats.pop(m, None)
            elif calculator is not None and "BLEU" in stats:
                corpus = calculator.compute_text_corpus_metrics(res, metrics=["BLEU"])
                if "BLEU_Corpus" in corpus:
                    stats["BLEU"] = {"mean": float(corpus["BLEU_Corpus"]), "std": float("nan")}

        aggregate.setdefault(base[:sep], {})[base[sep + 1 :]] = stats
    return aggregate


def aggregate_to_frame(aggregate: dict, dataset: str | None = None, include_dataset: bool = True) -> pd.DataFrame:
    """Flatten the nested aggregate dict into a long model/metric frame.

    ``dataset`` keeps only that dataset; ``include_dataset=False`` drops the
    column for callers whose CSV schema is model/metric/mean/std.
    """
    rows = []
    for model_label, datasets in aggregate.items():
        for dataset_name, metrics in datasets.items():
            if dataset is not None and dataset_name != dataset:
                continue
            for metric_name, stats in metrics.items():
                row = {"model": model_label, "metric": metric_name, "mean": stats["mean"], "std": stats["std"]}
                if include_dataset:
                    row = {
                        "model": model_label,
                        "dataset": dataset_name,
                        "metric": metric_name,
                        "mean": stats["mean"],
                        "std": stats["std"],
                    }
                rows.append(row)
    return pd.DataFrame(rows)
