import hashlib
import json
import os

from .settings import *
from .setup import *

def _read_json(path: str) -> dict | None:
    if not os.path.exists(path):
        return None
    with open(path) as handle:
        return json.load(handle)

def _write_json(path: str, payload: dict) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
    os.replace(tmp, path)

def _sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()

def _file_fingerprint(path: str) -> dict | None:
    if not os.path.isfile(path):
        return None
    stat = os.stat(path)
    return {
        "path": path,
        "size_bytes": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
        "sha256": _sha256(path),
    }

def _cache_version() -> str | None:
    try:
        with open(EXTRACTION_VERSION_PATH) as handle:
            return handle.read().strip()
    except FileNotFoundError:
        return None

def _extraction_recipe() -> dict:
    """Everything that changes the cached answer/heatmap for a fixed image+question."""
    checkpoint = {
        name: _file_fingerprint(os.path.join(CHECKPOINT_DIR, name))
        for name in (
            "adapter_config.json",
            *ADAPTER_WEIGHT_NAMES,
            "non_lora_trainables.bin",
        )
    }
    return {
        "version": EXTRACTION_VERSION,
        "checkpoint": checkpoint,
        "model_path": _base_model_dir(),
        "conv_mode": EXTRACT_CONV_MODE,
        "lora_r": EXTRACT_LORA_R,
        "lora_alpha": EXTRACT_LORA_ALPHA,
        "q_expert_num": EXTRACT_Q_EXPERTS,
        "k_expert_num": EXTRACT_K_EXPERTS,
        "dense_moe": EXTRACT_DENSE_MOE,
        "top_heads": EXTRACT_TOP_HEADS,
        "grid": EXTRACT_GRID,
        "max_new_tokens": EXTRACT_MAX_NEW_TOKENS,
        "do_sample": EXTRACT_DO_SAMPLE,
        "temperature": EXTRACT_TEMPERATURE,
        "top_p": EXTRACT_TOP_P,
        "num_beams": EXTRACT_NUM_BEAMS,
        "dtype": EXTRACT_DTYPE,
        "image_aspect_ratio": "pad",
    }

def _clear_extraction_cache() -> None:
    """Drop cached answers/heatmaps when the extraction recipe changes."""
    if not os.path.isdir(CACHE_DIR):
        return
    for name in ("answers.json", "extraction_meta.json", "extraction_recipe.json"):
        path = os.path.join(CACHE_DIR, name)
        if os.path.exists(path):
            os.remove(path)
    for name in os.listdir(CACHE_DIR):
        if name.endswith(".npy"):
            os.remove(os.path.join(CACHE_DIR, name))

def _extraction_complete() -> bool:
    """True when the recipe matches and every manifest row has a cached answer/heatmap."""
    if _cache_version() != EXTRACTION_VERSION:
        return False
    if _read_json(EXTRACTION_RECIPE_PATH) != _extraction_recipe():
        return False
    if not os.path.exists(MANIFEST_PATH):
        return False
    answers_path = os.path.join(CACHE_DIR, "answers.json")
    if not os.path.exists(answers_path):
        return False
    with open(answers_path) as handle:
        answers = json.load(handle)
    with open(MANIFEST_PATH) as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    if not rows:
        return False
    for row in rows:
        key = row["id"]
        if key not in answers:
            return False
        if not os.path.exists(os.path.join(CACHE_DIR, f"{key}.npy")):
            return False
    return True

__all__ = [
    "_read_json",
    "_write_json",
    "_sha256",
    "_file_fingerprint",
    "_cache_version",
    "_extraction_recipe",
    "_clear_extraction_cache",
    "_extraction_complete",
]
