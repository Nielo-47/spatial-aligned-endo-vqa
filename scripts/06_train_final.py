import os
import sys
from typing import Any, cast

import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from utils import diagnostics_path

from training.finetuning import FineTuner
from data.loaders import TuningDataset, JointDataset
from experiments.stage import sharded_main
from experiments.registry import STAGES
from observability import configure_environment, configure_logging, Diagnostics
from config import paths, SPLIT_SEED
from utils import read_final_hyperparameters, set_seed
from core.model import model_wrap

configure_environment()
configure_logging()

VERSION_NAME = "06_train_final/final"
FULL_VERSION_NAME = "06_train_final/full"


def checkpoint_exists(version_name: str) -> bool:
    return FineTuner.latest_checkpoint(version_name) is not None


def _emit_provenance(version_name: str, hparams: dict, split: str, n_samples: int) -> None:
    diag = Diagnostics(diagnostics_path(version_name))
    if diag.enabled:
        diag.config(
            split=split,
            n_train_samples=n_samples,
            split_seed=SPLIT_SEED,
            hp_rank_csv=hparams.get("hp_source"),
            hp_best_row=list(hparams.get("hp_best_row", [])),
            r_rank_csv=hparams.get("r_source"),
            r_best_model=hparams.get("r_best_model"),
            version_name=version_name,
        )
    diag.close()


def train_model(version_name: str, top_r: int | None, hparams: dict, split: str, n_samples: int, *, quantize: bool = True) -> None:
    print("=" * 60)
    print(f"Training {version_name} model on split {split} ({n_samples} images)")
    print(f"  seg_weight={hparams['seg_weight']}")
    print(f"  recall_weight={hparams['recall_weight']}")
    print(f"  top_r={top_r}")
    print(f"  version_name={version_name}")
    print(f"  quantize={quantize}")
    print("=" * 60)

    if checkpoint_exists(version_name):
        checkpoint = FineTuner.latest_checkpoint(version_name)
        print(f"  Checkpoint exists at {checkpoint}, skipping training.")
        return

    set_seed(SPLIT_SEED)

    print("Loading model...")
    with model_wrap(quantize=quantize) as wrapper:
        finetuner = FineTuner(
            cast(Any, wrapper.model),
            wrapper.processor,
            paths.VQA_ADAPTER,
            version_name=version_name,
            seg_weight=hparams["seg_weight"],
            recall_weight=hparams["recall_weight"],
            top_r=top_r,
        )

        print(f"Loading {split} data ({n_samples} images)...")
        dataset = TuningDataset(processor=wrapper.processor, split=split, random_state=SPLIT_SEED)
        generator = torch.Generator().manual_seed(SPLIT_SEED)
        dataloader = DataLoader(dataset, batch_size=1, shuffle=True, generator=generator)

        print(
            f"Training ({len(dataloader)} batches, {finetuner.epochs} epochs, "
            f"accum={finetuner.gradient_accumulation_steps})..."
        )
        finetuner.train(dataloader=dataloader)
        del finetuner


RUNS = {
    "final": (VERSION_NAME, "train", False),
    "full": (FULL_VERSION_NAME, "full", False),
}


def _train_run(key: str, hparams: dict) -> None:
    version_name, split, quantize = RUNS[key]
    n_samples = len(JointDataset(split=split))
    _emit_provenance(version_name, hparams, split, n_samples)
    train_model(version_name, hparams["top_r"], hparams, split, n_samples, quantize=quantize)


def run_unit(model: str) -> None:
    if model not in RUNS:
        raise SystemExit(f"--model must be one of {sorted(RUNS)}")
    _train_run(model, read_final_hyperparameters())


def run_full() -> None:
    hparams = read_final_hyperparameters()
    for key in RUNS:
        _train_run(key, hparams)


if __name__ == "__main__":
    sharded_main(STAGES["06"], run_unit=run_unit, run_full=run_full)
