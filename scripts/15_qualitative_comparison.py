#!/usr/bin/env python3
"""
Generate qualitative overlay images for docs/main.tex from stage-09 ablation results.
"""

import os
import sys
import json

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from data.serializer import DataSerializer
from experiments.registry import STAGES
from experiments.stage import sharded_main
from observability import configure_environment, configure_logging
from utils import script_dirs
from config import paths

configure_environment()
configure_logging()

DEFAULT_SAMPLES = [
    "cju87z6o6nh73085045bzsx6o",
    "cju16ach3m1da0993r1dq3sn2",
    "cju0u82z3cuma0835wlxrnrjv",
    "ck2395w2mb4vu07480otsu6tw",
    "cju33belnbyhm0878yxl42233",
]
PIPELINE_SAMPLE = "cju13cgqmnhwn0988yrainhcp"

OUTPUTS_DIR, RESULTS_DIR, METRICS_DIR = script_dirs(paths.QUALITATIVE_FIGURES_DIR)
COMPARISON_DIR = os.path.join(OUTPUTS_DIR, "comparison")
PIPELINE_DIR = os.path.join(OUTPUTS_DIR, "pipeline")

MODELS = [
    ("baseline_vqa", "vqa_adapter"),
    ("final", "our_model"),
]


def minmax_normalize(arr):
    if arr is None:
        return None
    arr = np.asarray(arr)
    mn, mx = arr.min(), arr.max()
    if mx - mn > 1e-8:
        return (arr - mn) / (mx - mn)
    return np.zeros_like(arr)


def load_parquet_row(parquet_path, sample_id):
    df = pd.read_parquet(parquet_path)
    df = df[df["id"] == sample_id]
    if df.empty:
        raise FileNotFoundError(f"Sample {sample_id} not found in {parquet_path}")
    return df.iloc[0]


def save_single_overlay(img_pil, heatmap_norm, mask_np, out_path, alpha=0.4):
    fig_single, ax_single = plt.subplots(figsize=(img_pil.width / 100, img_pil.height / 100), dpi=100)
    fig_single.subplots_adjust(left=0, right=1, bottom=0, top=1)
    ax_single.imshow(img_pil)
    if heatmap_norm is not None:
        heatmap_resized = cv2.resize(
            heatmap_norm,
            (img_pil.width, img_pil.height),
            interpolation=cv2.INTER_CUBIC,
        )
        ax_single.imshow(heatmap_resized, cmap="jet", alpha=alpha)
    if mask_np is not None:
        mask_resized = cv2.resize(
            mask_np.astype(np.float32),
            (img_pil.width, img_pil.height),
            interpolation=cv2.INTER_NEAREST,
        )
        ax_single.contour((mask_resized > 127).astype(np.float32), levels=[0.5], colors="lime", linewidths=1.5)
    ax_single.axis("off")
    plt.savefig(out_path, bbox_inches="tight", pad_inches=0)
    plt.close(fig_single)


def run_unit(run: str = "all") -> None:
    paths.ensure_dirs(COMPARISON_DIR, PIPELINE_DIR)

    results_dir = os.path.join(paths.ABLATION_EVAL_DIR, "results")
    images_dir = paths.KVASIR_SEG_IMAGES
    masks_dir = paths.KVASIR_SEG_MASKS

    samples = DEFAULT_SAMPLES
    details = {}

    for sid in samples:
        img_path = os.path.join(images_dir, f"{sid}.jpg")
        mask_path = os.path.join(masks_dir, f"{sid}.jpg")
        if not os.path.exists(img_path):
            raise FileNotFoundError(f"Missing image {img_path}")
        if not os.path.exists(mask_path):
            raise FileNotFoundError(f"Missing mask {mask_path}")
        img_pil = Image.open(img_path).convert("RGB")
        mask_np = np.array(Image.open(mask_path).convert("L"))

        details[sid] = {"id": sid, "models": {}}

        for label, slug in MODELS:
            pq = os.path.join(results_dir, f"{label}_Joint.parquet")
            if not os.path.exists(pq):
                raise FileNotFoundError(f"Missing {pq}")
            row = load_parquet_row(pq, sid)
            heatmap = DataSerializer.deserialize_array(row.get("heatmap"), row.get("heatmap_shape"))
            heatmap_norm = minmax_normalize(heatmap)
            out_png = os.path.join(COMPARISON_DIR, f"sample_{sid}_{slug}.png")
            save_single_overlay(img_pil, heatmap_norm, mask_np, out_png, alpha=0.4)
            details[sid]["models"][slug] = {
                "label": label,
                "question": row.get("question"),
                "reference": row.get("reference"),
                "prediction": row.get("prediction"),
            }
            print(f"Saved {out_png}")

        if sid == PIPELINE_SAMPLE:
            img_pil.save(os.path.join(PIPELINE_DIR, f"{sid}_img.jpg"), quality=95)
            mask_bin = (mask_np > 127).astype(np.uint8) * 255
            Image.fromarray(mask_bin).save(os.path.join(PIPELINE_DIR, f"{sid}_mask.png"))
            pq_f = os.path.join(results_dir, "final_Joint.parquet")
            row_f = load_parquet_row(pq_f, sid)
            heatmap_f = DataSerializer.deserialize_array(row_f.get("heatmap"), row_f.get("heatmap_shape"))
            heatmap_f_norm = minmax_normalize(heatmap_f)
            if heatmap_f_norm is not None:
                heatmap_resized = cv2.resize(
                    heatmap_f_norm,
                    (img_pil.width, img_pil.height),
                    interpolation=cv2.INTER_CUBIC,
                )
                heat_rgb = (plt.cm.jet(heatmap_resized)[:, :, :3] * 255).astype(np.uint8)
                Image.fromarray(heat_rgb).save(os.path.join(PIPELINE_DIR, f"{sid}_heat.png"))
            print(f"Saved pipeline images for {sid}")

    details_path = os.path.join(COMPARISON_DIR, "comparison_details.json")
    with open(details_path, "w") as f:
        json.dump(details, f, indent=2)
    print(f"Saved {details_path}")


def finalize() -> None:
    pass


def run_full() -> None:
    run_unit("all")


if __name__ == "__main__":
    sharded_main(STAGES["15"], run_unit=run_unit, finalize=finalize, run_full=run_full)
