import os
import subprocess
from ..stage import prepare_with_lock

from .cache import *
from .data import *
from .extractor import *
from .settings import *
from .setup import *
from .training import *

def setup() -> None:
    """Idempotent: repo, venv, weights, data, model, manifest."""
    _ensure_repo()
    _patch_mistral_decoder()
    _patch_mistral_grounding_loss()
    _patch_optional_deepspeed()
    _bootstrap_venv()
    _download_hf()
    _convert_joint()
    _validate_training_data()


def _extract() -> None:
    _write_manifest()
    recipe = _extraction_recipe()
    cached_version = _cache_version()
    cached_recipe = _read_json(EXTRACTION_RECIPE_PATH)
    if cached_version != EXTRACTION_VERSION or cached_recipe != recipe:
        print(
            "Extraction recipe changed "
            f"(version {cached_version!r} -> {EXTRACTION_VERSION!r}); clearing cache."
        )
        _clear_extraction_cache()
        with open(EXTRACTION_VERSION_PATH, "w") as handle:
            handle.write(EXTRACTION_VERSION + "\n")
        _write_json(EXTRACTION_RECIPE_PATH, recipe)
    if _extraction_complete():
        print("Extraction cache already complete, skipping extractor.")
        return
    python = _venv_python()
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([os.path.join(REPO_ROOT, "src"), LLAVA_DIR])
    env["HF_HOME"] = os.path.join(MODELS_DIR, "hf_cache")
    env["CUDA_VISIBLE_DEVICES"] = "0"
    env["TRANSFORMERS_OFFLINE"] = "1"

    cmd = [
        python, "-m", "integration.a3tune.extractor", "--extract",
        "--manifest", MANIFEST_PATH,
        "--cache-dir", CACHE_DIR,
        "--model-path", _base_model_dir(),
        "--peft-path", CHECKPOINT_DIR,
        "--conv-mode", EXTRACT_CONV_MODE,
        "--lora-r", str(EXTRACT_LORA_R), "--lora-alpha", str(EXTRACT_LORA_ALPHA),
        "--q-expert-num", str(EXTRACT_Q_EXPERTS),
        "--k-expert-num", str(EXTRACT_K_EXPERTS),
        "--dense-moe", str(EXTRACT_DENSE_MOE),
        "--top-heads", str(EXTRACT_TOP_HEADS),
        "--grid", str(EXTRACT_GRID),
        "--max-new-tokens", str(EXTRACT_MAX_NEW_TOKENS),
        "--do-sample", str(EXTRACT_DO_SAMPLE),
        "--temperature", str(EXTRACT_TEMPERATURE),
        "--num-beams", str(EXTRACT_NUM_BEAMS),
        "--dtype", EXTRACT_DTYPE,
    ]
    if EXTRACT_TOP_P is not None:
        cmd.extend(["--top-p", str(EXTRACT_TOP_P)])
    print("Extracting A³Tune answers + grounding:", " ".join(cmd))
    subprocess.run(cmd, cwd=A3TUNE_REPO, env=env, check=True)

def prepare() -> None:
    """One-time preparation: repo/venv/weights/data, training, then extraction.

    Extraction covers every OOD image once and caches (answer, heatmap) per
    sha1, so the sharded units only read from that cache. The lock keeps
    concurrent units (runner starts several at once) from training/extracting
    in parallel: the first holder does the work, the others wait and then
    find the artifacts ready.
    """
    def _prepare():
        setup()
        _train()
        _extract()

    prepare_with_lock(OUTPUTS_DIR, _prepare)

__all__ = [
    "setup",
    "_extract",
    "prepare",
]
