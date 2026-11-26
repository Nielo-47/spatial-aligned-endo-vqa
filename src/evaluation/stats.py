"""Statistical testing utilities for evaluation metrics."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import ttest_rel, wilcoxon


def _paired_tests_values(a: np.ndarray, b: np.ndarray) -> dict[str, dict[str, float]]:
    """Compute paired Wilcoxon and paired t-test on arrays of equal length."""
    a_arr = np.asarray(a, dtype=float)
    b_arr = np.asarray(b, dtype=float)
    if a_arr.shape != b_arr.shape:
        raise ValueError(f"Array shapes mismatch: {a_arr.shape} vs {b_arr.shape}")

    diff = a_arr - b_arr
    if np.allclose(diff, 0.0):
        return {
            "wilcoxon": {"statistic": 0.0, "pvalue": 1.0},
            "paired_ttest": {"statistic": 0.0, "pvalue": 1.0},
        }

    try:
        w_stat, w_pval = wilcoxon(a_arr, b_arr, alternative="two-sided")
        wilcoxon_res = {"statistic": float(w_stat), "pvalue": float(w_pval)}
    except ValueError:
        wilcoxon_res = {"statistic": float("nan"), "pvalue": float("nan")}

    try:
        t_stat, t_pval = ttest_rel(a_arr, b_arr)
        ttest_res = {"statistic": float(t_stat), "pvalue": float(t_pval)}
    except Exception:
        ttest_res = {"statistic": float("nan"), "pvalue": float("nan")}

    return {"wilcoxon": wilcoxon_res, "paired_ttest": ttest_res}


def paired_tests_by_id(
    df_a: pd.DataFrame,
    df_b: pd.DataFrame,
    metric_cols: list[str],
    id_col: str = "id",
) -> dict[str, dict[str, dict[str, float]]]:
    """Align two DataFrames by id and run paired tests per metric."""
    a = df_a.sort_values(id_col).reset_index(drop=True)
    b = df_b.sort_values(id_col).reset_index(drop=True)
    if len(a) != len(b):
        raise AssertionError(
            f"Data alignment error: {len(a)} vs {len(b)} rows (id_col={id_col})"
        )
    if id_col in a.columns and id_col in b.columns:
        if not a[id_col].equals(b[id_col]):
            a_ids = a[id_col].tolist()
            b_ids = b[id_col].tolist()
            if a_ids != b_ids:
                raise AssertionError("ID mismatch between DataFrames")

    results: dict[str, dict[str, dict[str, float]]] = {}
    for m in metric_cols:
        if m not in a.columns or m not in b.columns:
            continue
        results[m] = _paired_tests_values(a[m].values, b[m].values)
    return results


def _filter_metrics(metric_cols: list[str], target_metrics: list[str] | None) -> list[str]:
    if target_metrics is None:
        return list(metric_cols)
    if len(target_metrics) == 0:
        return list(metric_cols)
    lower_map = {m.lower(): m for m in metric_cols}
    selected: list[str] = []
    for tm in target_metrics:
        tml = tm.lower()
        if tml in lower_map:
            selected.append(lower_map[tml])
        else:
            for mc in metric_cols:
                if tml in mc.lower():
                    selected.append(mc)
                    break
    return selected or list(metric_cols)


def paired_tests_across_seeds(
    baseline_df: pd.DataFrame,
    seed_dfs: dict[Any, pd.DataFrame] | list[tuple[Any, pd.DataFrame]],
    metric_cols: list[str],
    id_col: str = "id",
    target_metrics: list[str] | None = None,
) -> dict[str, Any]:
    """Run paired tests for each seed vs baseline across metrics."""
    if isinstance(seed_dfs, dict):
        items = list(seed_dfs.items())
    else:
        items = list(seed_dfs)

    selected_metrics = _filter_metrics(metric_cols, target_metrics)

    results: dict[str, Any] = {}
    for m in selected_metrics:
        per_seed_wilcoxon: dict[Any, dict[str, float]] = {}
        per_seed_ttest: dict[Any, dict[str, float]] = {}
        for seed_key, seed_df in items:
            if id_col in baseline_df.columns and id_col in seed_df.columns:
                if len(baseline_df) != len(seed_df):
                    raise AssertionError(
                        f"Data alignment error on metric '{m}' for seed '{seed_key}'. "
                        f"Baseline rows: {len(baseline_df)}, Seed rows: {len(seed_df)}. "
                        "Paired tests require identical splits."
                    )
                if not baseline_df[id_col].equals(seed_df[id_col]):
                    base_ids = baseline_df[id_col].tolist()
                    seed_ids = seed_df[id_col].tolist()
                    if base_ids != seed_ids:
                        raise AssertionError(
                            f"ID mismatch for seed '{seed_key}' on '{m}'"
                        )
            if m not in baseline_df.columns or m not in seed_df.columns:
                continue
            tests = _paired_tests_values(baseline_df[m].values, seed_df[m].values)
            per_seed_wilcoxon[seed_key] = tests["wilcoxon"]
            per_seed_ttest[seed_key] = tests["paired_ttest"]

        wilcoxon_pvals = [
            v["pvalue"]
            for v in per_seed_wilcoxon.values()
            if isinstance(v.get("pvalue"), (int, float)) and not np.isnan(v["pvalue"])
        ]
        ttest_pvals = [
            v["pvalue"]
            for v in per_seed_ttest.values()
            if isinstance(v.get("pvalue"), (int, float)) and not np.isnan(v["pvalue"])
        ]
        results[m] = {
            "wilcoxon": {
                "per_seed": per_seed_wilcoxon,
                "median_pvalue": (
                    float(np.median(wilcoxon_pvals)) if wilcoxon_pvals else float("nan")
                ),
                "significant_seeds": sum(1 for p in wilcoxon_pvals if p < 0.05),
            },
            "paired_ttest": {
                "per_seed": per_seed_ttest,
                "median_pvalue": (
                    float(np.median(ttest_pvals)) if ttest_pvals else float("nan")
                ),
                "significant_seeds": sum(1 for p in ttest_pvals if p < 0.05),
            },
        }
    return results


def fold_averaged_per_id(fold_paths: list[str], id_col: str = "id") -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for p in fold_paths:
        try:
            df = pd.read_parquet(p)
        except Exception:
            continue
        if df is None or df.empty:
            continue
        frames.append(df)
    if not frames:
        return pd.DataFrame()
    stacked = pd.concat(frames, ignore_index=True)
    if id_col not in stacked.columns:
        return pd.DataFrame()
    numeric = [c for c in stacked.columns if c != id_col]
    if not numeric:
        return stacked[[id_col]].drop_duplicates().sort_values(id_col).reset_index(drop=True)
    avg = stacked.groupby(id_col)[numeric].mean()
    return avg.reset_index()


def paired_significance_two_configs(
    paths_a: list[str],
    paths_b: list[str],
    metrics: list[str] | None = None,
    id_col: str = "id",
) -> dict[str, dict[str, float]]:
    avg_a = fold_averaged_per_id(paths_a, id_col=id_col)
    avg_b = fold_averaged_per_id(paths_b, id_col=id_col)
    if avg_a.empty or avg_b.empty:
        return {}
    joined = avg_a.merge(avg_b, on=id_col, how="inner", suffixes=("_a", "_b"))
    if joined.empty:
        return {}
    metric_cols: list[str] = []
    if metrics is None:
        numeric_a = [c for c in avg_a.columns if c != id_col]
        numeric_b = [c for c in avg_b.columns if c != id_col]
        metric_cols = sorted(set(numeric_a) & set(numeric_b))
    else:
        numeric_a = [c for c in avg_a.columns if c != id_col]
        numeric_b = [c for c in avg_b.columns if c != id_col]
        for m in metrics:
            if m in numeric_a and m in numeric_b:
                metric_cols.append(m)
    results: dict[str, dict[str, float]] = {}
    for m in metric_cols:
        col_a = joined[f"{m}_a"].values
        col_b = joined[f"{m}_b"].values
        tests = _paired_tests_values(col_a, col_b)
        delta = col_a - col_b
        results[m] = {
            "mean_a": float(np.mean(col_a)),
            "mean_b": float(np.mean(col_b)),
            "delta_mean": float(np.mean(delta)),
            "pvalue": float(tests["wilcoxon"]["pvalue"]),
            "wilcoxon_statistic": float(tests["wilcoxon"]["statistic"]),
            "n": int(len(joined)),
        }
    return results
