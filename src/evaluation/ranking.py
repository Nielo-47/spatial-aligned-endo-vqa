"""Ranking helpers for tuning and aggregate results."""

import pandas as pd


def _require_numeric_column(df, column):
    """Ensure ``column`` exists and is numeric."""
    if column not in df.columns:
        raise ValueError(f"Ranking metric {column!r} is missing from the result columns.")
    if not pd.api.types.is_numeric_dtype(df[column]):
        raise ValueError(f"Ranking metric {column!r} is not numeric.")


def rank_by_metric(df, score_metric, score_col="score"):
    """Return rows sorted by ``score_metric``, aliased to ``score_col``."""
    df = df.copy()
    _require_numeric_column(df, score_metric)

    missing = df[score_metric].isna()
    if missing.any():
        raise ValueError(
            f"Ranking metric {score_metric!r} has missing values for rows: "
            f"{df.index[missing].tolist()}"
        )

    df[score_col] = df[score_metric]
    return df.sort_values(score_col, ascending=False).reset_index(drop=True)


def _find_incomplete_configs(df, group_idx, fold_col, n_folds):
    """Return a frame describing configs that do not have all folds."""
    all_folds = set(df[fold_col].unique())
    rows = []
    for key, seen in df.groupby(group_idx)[fold_col].agg(set).items():
        if len(seen) < 2:
            reason = "single_fold"
        elif len(seen) != n_folds:
            reason = "incomplete_folds"
        else:
            continue
        rows.append(
            {
                **dict(zip(group_idx, key if isinstance(key, tuple) else (key,))),
                "folds_seen": len(seen),
                "folds_missing": ";".join(str(f) for f in sorted(all_folds - seen)),
                "reason": reason,
            }
        )
    return pd.DataFrame(rows, columns=[*group_idx, "folds_seen", "folds_missing", "reason"])


def _raise_on_nan(df, metric_cols, group_idx, fold_col):
    nan_cells = df[metric_cols].isna()
    bad_rows = nan_cells.any(axis=1)
    if not bad_rows.any():
        return
    report = df.loc[bad_rows, [*group_idx, fold_col]].copy()
    report["nan_metrics"] = nan_cells[bad_rows].apply(lambda r: ";".join(r.index[r]), axis=1)
    raise ValueError(
        "NaN in ranking metric(s) for a config that passed the completeness guard:\n"
        + report.to_string(index=False)
    )


def cross_fold_rank(per_fold_df, score_metric, group_cols, fold_col, n_folds, score_col="score"):
    """Rank cross-fold configurations by the mean of a single metric.

    Every ranked configuration must have all ``n_folds`` folds; anything
    incomplete raises instead of being silently excluded.
    """
    df = per_fold_df.copy()
    group_idx = [c for c in group_cols if c in df.columns]
    reserved = set(group_cols) | {fold_col}

    _require_numeric_column(df, score_metric)

    incomplete = _find_incomplete_configs(df, group_idx, fold_col, n_folds)
    if len(incomplete):
        raise ValueError(
            f"{len(incomplete)} config(s) failed the fold-completeness guard "
            f"(all {n_folds} folds required):\n{incomplete.to_string(index=False)}"
        )
    if df.empty:
        raise ValueError("cross_fold_rank received an empty frame: no configuration has data to rank.")

    _raise_on_nan(df, [score_metric], group_idx, fold_col)

    grouped = df.groupby(group_idx)
    metric_cols = [
        c for c in df.columns if c not in reserved and c != score_col and pd.api.types.is_numeric_dtype(df[c])
    ]
    metric_stats = grouped[metric_cols].agg(["mean", "std"])
    metric_stats.columns = [f"{m}_{stat}" for m, stat in metric_stats.columns]
    score_stats = grouped[score_metric].agg(score_mean="mean", score_std="std")

    summary = (
        metric_stats.join(score_stats).reset_index().sort_values("score_mean", ascending=False).reset_index(drop=True)
    )
    return summary, summary.iloc[0]
