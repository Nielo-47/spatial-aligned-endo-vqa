import os

import pandas as pd


def metrics_path(metrics_dir: str, prefix: str, ds_name: str) -> str:
    return os.path.join(metrics_dir, f"{prefix}_{ds_name}_metrics.parquet")


def metrics_exist(metrics_dir: str, prefix: str, ds_names) -> bool:
    return all(os.path.exists(metrics_path(metrics_dir, prefix, ds)) for ds in ds_names)


def read_metric_means(path: str) -> dict:
    """Mean of every metric column (all but ``id``) in a metrics parquet."""
    df = pd.read_parquet(path)
    return {col: float(df[col].mean()) for col in df.columns if col != "id"}


def collect_metric_means(
    metrics_dir: str,
    prefix: str,
    ds_names,
    identity: dict,
    *,
    metric_key_prefix: bool = True,
) -> dict | None:
    """Rebuild one result row from cached metric parquets, or None if missing.

    ``identity`` seeds the row (e.g. grid coordinates); each dataset's metric
    means are merged in, optionally namespaced as ``"<dataset>_<metric>"``.
    """
    if not metrics_exist(metrics_dir, prefix, ds_names):
        return None
    row = dict(identity)
    for ds_name in ds_names:
        means = read_metric_means(metrics_path(metrics_dir, prefix, ds_name))
        for metric, value in means.items():
            key = f"{ds_name}_{metric}" if metric_key_prefix else metric
            row[key] = value
    return row
