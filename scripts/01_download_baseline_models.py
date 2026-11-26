import os
import sys
from huggingface_hub import snapshot_download
from dotenv import load_dotenv

load_dotenv()

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from config import paths
from experiments.registry import STAGES
from experiments.stage import sharded_main
from observability import configure_logging

configure_logging()


def download_base_model():
    repo_id = "Qwen/Qwen2.5-VL-7B-Instruct"
    target_dir = paths.BASE_MODEL

    os.makedirs(target_dir, exist_ok=True)

    print(f"Downloading base model '{repo_id}'... This will take a while!")

    snapshot_download(
        repo_id=repo_id,
        repo_type="model",
        local_dir=target_dir,
        token=os.getenv("HF_TOKEN"),
    )

    print(f"Base model downloaded successfully to: {target_dir}")


def download_adapter():
    repo_id = "SimulaMet/Qwen2.5-VL-KvasirVQA-x1-ft"
    target_dir = paths.VQA_ADAPTER

    os.makedirs(target_dir, exist_ok=True)

    print(f"Downloading base model '{repo_id}'... This will take a while!")

    snapshot_download(
        repo_id=repo_id,
        repo_type="model",
        local_dir=target_dir,
        token=os.getenv("HF_TOKEN"),
    )

    print(f"Base model downloaded successfully to: {target_dir}")


def run_unit(model: str) -> None:
    if model == "base":
        download_base_model()
    elif model == "adapter":
        download_adapter()
    else:
        raise SystemExit(f"unknown model {model!r}; expected one of {sorted(('base', 'adapter'))}")


def run_full() -> None:
    download_base_model()
    download_adapter()


if __name__ == "__main__":
    sharded_main(STAGES["01"], run_unit=run_unit, run_full=run_full)
