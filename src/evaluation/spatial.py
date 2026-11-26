"""Compute spatial metrics between attention heatmaps and masks."""

import cv2
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from config import IOU_THRESHOLDS

EPS = 1e-12


def _is_absent(value):
    """Return whether a heatmap or mask value is absent."""
    if value is None:
        return True
    if isinstance(value, np.ndarray):
        return False
    return np.isscalar(value) and bool(pd.isna(value))


def _prepare(heatmap, mask, mode):
    """Coerce arrays to matching float shapes and normalize them."""
    heatmap = heatmap.astype(np.float64)
    mask_f = (mask > 0).astype(np.float64)

    if heatmap.shape != mask_f.shape:
        heatmap = cv2.resize(heatmap, (mask_f.shape[1], mask_f.shape[0]), interpolation=cv2.INTER_CUBIC)

    heatmap = np.clip(heatmap, 0, None)

    if mode == "minmax":
        h_min, h_max = heatmap.min(), heatmap.max()
        if h_max - h_min <= 1e-8:
            return np.zeros_like(heatmap), mask_f
        return (heatmap - h_min) / (h_max - h_min), mask_f

    return heatmap / (np.sum(heatmap) + EPS), mask_f / (np.sum(mask_f) + EPS)


def _iou_auc(scaled, mask_f):
    """Exact area under IoU(t) for activation thresholds t in (0, 1].

    IoU(t) is piecewise-constant and only changes at unique positive values of
    the normalized heatmap. Integrating over those intervals avoids an
    arbitrary threshold grid.
    """
    total_mask = np.sum(mask_f)
    if total_mask == 0:
        return 0.0

    positive = scaled[scaled > 0]
    if positive.size == 0:
        return 0.0

    positive_scores = np.sort(positive)
    positive_mask_scores = np.sort(scaled[mask_f > 0])
    positive_mask_scores = positive_mask_scores[positive_mask_scores > 0]

    thresholds = np.unique(positive_scores)
    pred_counts = positive_scores.size - np.searchsorted(positive_scores, thresholds, side="left")
    inter_counts = positive_mask_scores.size - np.searchsorted(positive_mask_scores, thresholds, side="left")

    unions = pred_counts + total_mask - inter_counts
    ious = inter_counts / np.maximum(unions, EPS)

    widths = np.diff(np.concatenate(([0.0], thresholds)))
    return float(np.sum(widths * ious))


def _pixel_ap(scaled, mask_f):
    """Average precision of pixel-level mask labels from heatmap scores."""
    labels = (mask_f > 0).astype(np.int8)
    if labels.sum() == 0:
        return 0.0
    return float(average_precision_score(labels.ravel(), scaled.ravel()))


def compute_spatial_metrics(heatmap, mask):
    """Spatial metrics for one (heatmap, mask) pair."""
    if _is_absent(heatmap) or _is_absent(mask):
        return {}

    scaled, mask_f = _prepare(heatmap, mask, "minmax")
    total_mask = np.sum(mask_f)

    if total_mask == 0:
        iou = {f"IoU@{t}": 0.0 for t in IOU_THRESHOLDS}
    else:
        iou = {}
        for t in IOU_THRESHOLDS:
            pred_mask = (scaled >= t).astype(np.float64)
            intersection = np.sum(pred_mask * mask_f)
            union = np.sum(pred_mask) + total_mask - intersection
            iou[f"IoU@{t}"] = intersection / (union + EPS)

    total_heat = np.sum(scaled) + EPS
    return {
        "Attention_Ratio": np.sum(scaled * mask_f) / total_heat,
        "IoU_AUC": _iou_auc(scaled, mask_f),
        "Pixel_AP": _pixel_ap(scaled, mask_f),
        **iou,
    }
