"""VGRefine evaluation wrapper."""

import numpy as np

from utils import unwrap_image_question
from ..stage import get_cached_wrapper

from .settings import CALIBRATION_JSON, HOST_ADAPTER, MODEL_LABEL
from .upstream import load_upstream_modules

_CACHE: dict = {}


def get_wrapper():
    return get_cached_wrapper(_CACHE, VGRefineWrapper)


class VGRefineWrapper:
    """Duck-typed like core.model.Model: generate_answer(messages, output_attentions)."""

    def __init__(self):
        from config import paths
        from core.model import Model

        self.model_wrapper = Model(
            paths.BASE_MODEL,
            adapter_path=HOST_ADAPTER,
            name=MODEL_LABEL,
            attn_implementation="eager",
            quantize=False,
        )
        self.model_wrapper.processor.image_processor.max_pixels = 50176
        self.model_wrapper.processor.image_processor.min_pixels = 784
        _, _, self.eval_utils = load_upstream_modules()

    @staticmethod
    def _load_calibration() -> dict:
        import json
        import os

        if not os.path.exists(CALIBRATION_JSON):
            raise SystemExit("Calibration missing — run calibrate() first.")
        with open(CALIBRATION_JSON) as handle:
            return json.load(handle)

    @property
    def model(self):
        return self.model_wrapper.model

    @property
    def processor(self):
        return self.model_wrapper.processor

    def generate_answer(self, messages, output_attentions=None, max_new_tokens=None):
        image, question = unwrap_image_question(messages)
        cal = self._load_calibration()
        from .backend import build_backend

        backend = build_backend()
        result = self.eval_utils.VGRefine(
            backend="qwen",
            model=self.model,
            processor=self.processor,
            image=image,
            text=question,
            masked_layer=cal["masked_layer"],
            top_sensitive_heads=cal["top_sensitive_heads"],
            att_map_layer=cal["masked_layer"][0],
            percentile=cal["percentile"],
            magnitude_threshold=cal["magnitude_threshold"],
            norm=cal["norm"],
            Q=cal["Q"],
        )
        att_map = self.eval_utils.build_attention_knockout_map(
            result["attention_maps"],
            cal["masked_layer"][0],
            top_sensitive_heads=cal["top_sensitive_heads"],
        )
        measure_attention, _, _ = load_upstream_modules()
        _, _, token_shape, _, _, _ = measure_attention.process_input_image_and_qs_qwen(
            image, question, backend
        )
        heatmap = np.asarray(att_map, dtype=np.float32).reshape(
            int(token_shape[0]), int(token_shape[1])
        )
        return str(result["response"]), heatmap

    def unload(self):
        self.model_wrapper.unload()
        _CACHE.pop("wrapper", None)
