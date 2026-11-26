"""Florence-2 MT model and wrapper."""

import ast
import contextlib
import importlib
import json
import os
import re

import numpy as np

from utils import unwrap_image_question

from .runtime import ensure_upstream_repo
from .settings import (
    ADAPTER_ID,
    ADAPTER_REVISION,
    BASE_MODEL_ID,
    BASE_REVISION,
    FLORENCE_REPO,
)

_CACHE: dict = {}


def _load_their_create_mask():
    ensure_upstream_repo()
    path = os.path.join(FLORENCE_REPO, "evaluation", "evaluation.py")
    with open(path, encoding="utf-8") as handle:
        lines = handle.readlines()
    start = next(
        (i for i, line in enumerate(lines) if re.match(r"^def create_mask\s*\(", line)),
        None,
    )
    if start is None:
        raise SystemExit(f"create_mask not found in {path}")
    end = len(lines)
    for i in range(start + 1, len(lines)):
        line = lines[i]
        if line.strip() and not line[0].isspace() and not line.lstrip().startswith("#"):
            end = i
            break
    tree = ast.parse("".join(lines[start:end]), filename=path)
    function = next(
        (
            node
            for node in tree.body
            if isinstance(node, ast.FunctionDef) and node.name == "create_mask"
        ),
        None,
    )
    if function is None:
        raise SystemExit(f"create_mask not found in {path}")
    namespace: dict = {}
    module = ast.Module(body=[function], type_ignores=[])
    exec(compile(module, path, "exec"), namespace)
    return namespace["create_mask"]


def _check_imports_without_optional_flash_attn(filename):
    from transformers import dynamic_module_utils as dmu

    missing = []
    for imp in dmu.get_imports(filename):
        if imp == "flash_attn":
            continue
        try:
            importlib.import_module(imp)
        except ImportError:
            missing.append(imp)
    if missing:
        raise ImportError(
            "This modeling file requires the following packages that were not "
            f"found in your environment: {', '.join(missing)}. "
            f"Run `pip install {' '.join(missing)}`"
        )
    return dmu.get_relative_imports(filename)


@contextlib.contextmanager
def _optional_flash_attn_guard():
    from transformers import dynamic_module_utils as dmu

    original = dmu.check_imports
    dmu.check_imports = _check_imports_without_optional_flash_attn
    try:
        yield
    finally:
        dmu.check_imports = original


def _load_adapter_config():
    import inspect

    from huggingface_hub import hf_hub_download
    from peft import LoraConfig

    path = hf_hub_download(ADAPTER_ID, "adapter_config.json", revision=ADAPTER_REVISION)
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)
    accepted = set(inspect.signature(LoraConfig.__init__).parameters)
    dropped = sorted(set(raw) - accepted)
    if dropped:
        print(f"[adapter] ignoring newer PEFT fields: {', '.join(dropped)}")
    return LoraConfig(**{k: v for k, v in raw.items() if k in accepted})


def _load_eval_model():
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoProcessor

    with _optional_flash_attn_guard():
        model = AutoModelForCausalLM.from_pretrained(
            BASE_MODEL_ID,
            revision=BASE_REVISION,
            torch_dtype=torch.float32,
            trust_remote_code=True,
        )
        processor = AutoProcessor.from_pretrained(
            BASE_MODEL_ID,
            revision=BASE_REVISION,
            trust_remote_code=True,
        )
    model = PeftModel.from_pretrained(
        model,
        ADAPTER_ID,
        config=_load_adapter_config(),
        revision=ADAPTER_REVISION,
        torch_dtype=torch.float32,
    )
    return model, processor


class FlorenceWrapper:
    """Duck-typed like core.model.Model: generate_answer(messages, output_attentions)."""

    def __init__(self):
        import torch

        self.torch = torch
        self.model, self.processor = _load_eval_model()
        self.create_mask = _load_their_create_mask()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        self.model.eval()

    def _generate(self, prompt: str, image) -> str:
        inputs = self.processor(
            text=prompt, images=[image], return_tensors="pt", padding=True
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        with self.torch.no_grad():
            generated_ids = self.model.generate(
                input_ids=inputs["input_ids"],
                pixel_values=inputs["pixel_values"],
                max_new_tokens=1024,
                do_sample=False,
                num_beams=3,
            )
        return self.processor.batch_decode(generated_ids, skip_special_tokens=False)[0]

    def _vqa(self, image, question: str) -> str:
        raw = self._generate(f"<MedVQA> {question}", image)
        return self.processor.post_process_generation(
            raw, task="<MedVQA>", image_size=(image.width, image.height)
        )["<MedVQA>"]

    def _segment(self, image, answer: str) -> dict:
        raw = self._generate(
            f"<REFERRING_EXPRESSION_SEGMENTATION> {answer}", image
        )
        return self.processor.post_process_generation(
            raw,
            task="<REFERRING_EXPRESSION_SEGMENTATION>",
            image_size=(image.width, image.height),
        )["<REFERRING_EXPRESSION_SEGMENTATION>"]

    def generate_answer(self, messages, output_attentions=None, max_new_tokens=None):
        image, question = unwrap_image_question(messages)
        answer = self._vqa(image, question)
        prediction = self._segment(image, answer)
        mask = self.create_mask(image, prediction)
        heatmap = mask.astype("float32") / 255.0
        unique = np.unique(heatmap)
        assert np.all((unique == 0.0) | (unique == 1.0)), unique
        return str(answer), heatmap

    def unload(self):
        import torch

        del self.model
        del self.processor
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def get_wrapper():
    from ..stage import get_cached_wrapper

    return get_cached_wrapper(_CACHE, FlorenceWrapper)
