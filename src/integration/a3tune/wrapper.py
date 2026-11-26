import json
import os

import numpy as np

from utils import unwrap_image_question

from ..stage import get_cached_wrapper

from .data import *
from .settings import *
from .training import *

_CACHE = {}

class A3TuneWrapper:
    """Duck-typed like core.model.Model: reads the venv-extracted cache."""

    name = MODEL_LABEL
    max_new_tokens = EXTRACT_MAX_NEW_TOKENS

    def __init__(self):
        _checkpoint_ready() or _fail_missing()
        self.answers_path = os.path.join(CACHE_DIR, "answers.json")
        if not os.path.exists(self.answers_path):
            _fail_missing()
        with open(self.answers_path) as handle:
            self.answers = json.load(handle)

    def generate_answer(self, messages, output_attentions=None, max_new_tokens=None):
        # Cached extraction already generated with EXTRACT_MAX_NEW_TOKENS; make
        # a future mismatch loud instead of silently ignoring it.
        if max_new_tokens not in (None, EXTRACT_MAX_NEW_TOKENS):
            raise ValueError(
                "A3Tune cache was built with "
                f"{EXTRACT_MAX_NEW_TOKENS} new tokens, but {max_new_tokens} was requested."
            )
        image, question = unwrap_image_question(messages)
        key = _sha1(image, question)
        heatmap_path = os.path.join(CACHE_DIR, f"{key}.npy")
        if key not in self.answers or not os.path.exists(heatmap_path):
            raise RuntimeError(
                f"No A³Tune cache for key {key}. Run extraction first: "
                f"python scripts/13_a3tune.py (or --finalize after extraction)."
            )
        heatmap = np.load(heatmap_path).astype(np.float32)
        return str(self.answers[key]), heatmap

    def unload(self):
        _CACHE.pop("wrapper", None)

def _fail_missing():
    raise SystemExit(
        "A³Tune checkpoint/cache missing. Complete setup(), _train(), and _extract() "
        "first (all happen inside run_full())."
    )

def _wrapper():
    return get_cached_wrapper(_CACHE, A3TuneWrapper)

__all__ = [
    "_CACHE",
    "A3TuneWrapper",
    "_fail_missing",
    "_wrapper",
]
