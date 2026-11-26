"""VGRefine calibration."""

import json
import os

import numpy as np

from config import paths

from .assets import _coco_root_and_first_image, _coco_jsonl_path
from .backend import build_backend
from .settings import CALIB_DIR, CALIBRATION_JSON, CALIB_MODEL_NAME, Q_TYPE, TOP_K_HEADS
from .upstream import load_upstream_modules
from .wrapper import get_wrapper

def calibrate() -> dict:
    """Run their layer/head attention metrics on COCO; pick layer + top heads."""
    if os.path.exists(CALIBRATION_JSON):
        with open(CALIBRATION_JSON) as handle:
            return json.load(handle)

    measure_attention, measure_attention_head, eval_utils = load_upstream_modules()
    wrapper = get_wrapper()
    backend = build_backend()

    jsonl_path = _coco_jsonl_path()
    root, _ = _coco_root_and_first_image(jsonl_path)
    samples = measure_attention.load_questions(jsonl_path)
    from utils import system_limit

    limit = system_limit()
    if limit:
        samples = samples[:limit]
    layers = list(range(wrapper.model.config.num_hidden_layers))

    layer_ratios, layer_kls, layer_js = [], [], []
    head_ratios, head_kls, head_js = [], [], []
    skipped = 0

    partial_path = os.path.join(CALIB_DIR, f"partial_{Q_TYPE}.npz")
    start_index = 0
    if os.path.exists(partial_path):
        with np.load(partial_path, allow_pickle=True) as cached:
            layer_ratios = list(cached["layer_ratios"])
            layer_kls = list(cached["layer_kls"])
            layer_js = list(cached["layer_js"])
            head_ratios = list(cached["head_ratios"])
            head_kls = list(cached["head_kls"])
            head_js = list(cached["head_js"])
            skipped = int(cached["skipped"][0])
        start_index = len(layer_ratios)
        print(f"  resuming calibration at sample {start_index} (from {partial_path})")

    def _checkpoint():
        os.makedirs(CALIB_DIR, exist_ok=True)
        np.savez(
            partial_path,
            layer_ratios=np.array(layer_ratios),
            layer_kls=np.array(layer_kls),
            layer_js=np.array(layer_js),
            head_ratios=np.array(head_ratios),
            head_kls=np.array(head_kls),
            head_js=np.array(head_js),
            skipped=np.array([skipped]),
        )

    import tqdm

    for index, sample in enumerate(tqdm.tqdm(samples[start_index:], desc=f"  calibrate {Q_TYPE}")):
        try:
            att, gatt, gt_tokens, token_shape = measure_attention.get_sample_attention(
                sample, root, "COCO", backend, layers
            )
            ratio, kl, js = measure_attention.compute_metrics(att, gatt, gt_tokens, token_shape)
            layer_ratios.append(ratio)
            layer_kls.append(kl)
            layer_js.append(js)

            h_att, h_gatt, h_gt, h_shape = measure_attention_head.get_sample_attention(
                sample, root, "COCO", backend, layers
            )
            h_ratio, h_kl, h_js = measure_attention.compute_metrics(h_att, h_gatt, h_gt, h_shape)
            head_ratios.append(h_ratio)
            head_kls.append(h_kl)
            head_js.append(h_js)
        except (ValueError, KeyError, FileNotFoundError) as exc:
            skipped += 1
            print(f"  skip sample {start_index + index} ({sample.get('image')}): {exc}")
        if (start_index + index + 1) % 250 == 0:
            _checkpoint()

    _checkpoint()

    layer_scores = np.nanmean(np.array(layer_ratios), axis=0)
    head_scores = np.nanmean(np.array(head_ratios), axis=0)
    assert layer_scores.ndim == 1, layer_scores.shape
    assert head_scores.ndim == 2, head_scores.shape
    assert head_scores.shape[0] == len(layers), (head_scores.shape, len(layers))
    if not np.any(np.isfinite(layer_scores)):
        raise RuntimeError("calibration produced no finite layer scores")
    masked_layer = [int(np.nanargmax(layer_scores))]
    flat = head_scores.reshape(-1)
    valid = np.flatnonzero(np.isfinite(flat))
    if len(valid) < TOP_K_HEADS:
        raise RuntimeError(
            f"only {len(valid)} finite head scores, need {TOP_K_HEADS}"
        )
    top_idx = valid[np.argsort(-flat[valid])[:TOP_K_HEADS]]
    n_heads = head_scores.shape[1]
    top_heads = [[int(i // n_heads), int(i % n_heads)] for i in top_idx]

    measure_attention.save_metrics(CALIB_DIR, CALIB_MODEL_NAME, "COCO", Q_TYPE,
                                  layer_ratios, layer_kls, layer_js)
    measure_attention_head.save_head_metrics(CALIB_DIR, CALIB_MODEL_NAME, "COCO", Q_TYPE,
                                            head_ratios, head_kls, head_js)

    calibration = {
        "model_label": "baseline_vqa_vgrefine",
        "base_model": paths.BASE_MODEL,
        "adapter": paths.VQA_ADAPTER,
        "host": "baseline_vqa",
        "q_type": Q_TYPE,
        "n_samples": len(samples),
        "n_skipped": skipped,
        "masked_layer": masked_layer,
        "top_sensitive_heads": top_heads,
        "percentile": 80,
        "magnitude_threshold": None,
        "norm": True,
        "Q": False,
        "top_k_heads": TOP_K_HEADS,
        "max_pixels": 50176,
        "min_pixels": 784,
    }
    os.makedirs(CALIB_DIR, exist_ok=True)
    with open(CALIBRATION_JSON, "w") as handle:
        json.dump(calibration, handle, indent=2)
    print(f"Calibration written: {CALIBRATION_JSON}")
    return calibration
