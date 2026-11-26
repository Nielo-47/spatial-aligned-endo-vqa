import os
import subprocess
from .settings import *
from .cache import *
from .setup import *

def _checkpoint_ready() -> bool:
    required = ("adapter_config.json", "non_lora_trainables.bin")
    has_weights = any(
        os.path.isfile(os.path.join(CHECKPOINT_DIR, name))
        for name in ADAPTER_WEIGHT_NAMES
    )
    return has_weights and all(
        os.path.isfile(os.path.join(CHECKPOINT_DIR, name)) for name in required
    )

def _latest_checkpoint() -> str | None:
    if not os.path.isdir(CHECKPOINT_DIR):
        return None
    steps = [
        name for name in os.listdir(CHECKPOINT_DIR)
        if name.startswith("checkpoint-") and name[len("checkpoint-"):].isdigit()
    ]
    if not steps:
        return None
    latest = max(steps, key=lambda name: int(name[len("checkpoint-"):]))
    return os.path.join(CHECKPOINT_DIR, latest)

def _force_retrain() -> bool:
    return os.environ.get("A3TUNE_FORCE_RETRAIN", "").strip().lower() in {
        "1", "true", "yes",
    }

def _train() -> None:
    if _checkpoint_ready() and not _force_retrain():
        print(f"Checkpoint exists at {CHECKPOINT_DIR}, skipping training.")
        return
    if _force_retrain() and os.path.isdir(CHECKPOINT_DIR):
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        backup = f"{CHECKPOINT_DIR}.broken-{stamp}"
        os.replace(CHECKPOINT_DIR, backup)
        print(f"Archived old A3Tune checkpoint to {backup} (forced retrain).")
    if _force_retrain():
        _clear_extraction_cache()
        print("Cleared A3Tune extraction cache (forced retrain).")

    python = _venv_python()
    env = dict(os.environ)
    env["PYTHONPATH"] = LLAVA_DIR
    env["HF_HOME"] = os.path.join(MODELS_DIR, "hf_cache")
    env["CUDA_VISIBLE_DEVICES"] = "0"
    # The vendored transformers 4.37 calls torch.load(rng_state.pth) without
    # `weights_only`; torch >= 2.6 defaults it to True and rejects the numpy
    # globals in HuggingFace RNG state. These checkpoints are produced locally,
    # so opt back into the legacy loader for resuming.
    env["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"

    cmd = [
        python, "llava/train/train_mem.py",
        "--model_name_or_path", _base_model_dir(),
        "--data_path", TRAIN_JSON,
        "--segment_path", SEGMENTS_NPZ,
        "--image_folder", IMGS_DIR,
        "--output_dir", CHECKPOINT_DIR,
        *TRAIN_ARGS,
    ]
    resume = _latest_checkpoint()
    if resume is not None:
        cmd += ["--resume_from_checkpoint", resume]
        print(f"Resuming A³Tune training from {resume}")
    print("Training A³Tune-GT:", " ".join(cmd))
    subprocess.run(cmd, cwd=LLAVA_DIR, env=env, check=True)

__all__ = [
    "_checkpoint_ready",
    "_latest_checkpoint",
    "_force_retrain",
    "_train",
]
