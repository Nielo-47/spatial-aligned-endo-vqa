"""Registry of pipeline stages: id -> Stage declaration.

The grids live in config so the scripts, the registry, and any external tooling
all read the same values.
"""

import os

from config import (
    ABLATION_DATASETS,
    ABLATION_MODELS,
    ANNOTATION_SHARDS,
    BASE_MODEL_UNITS,
    DOWNLOAD_DATASETS,
    FINAL_RUNS,
    N_FOLDS,
    OOD_DATASETS,
    R_LABELS,
    RECALL_WEIGHT_GRID,
    SEED_GRID,
    SEG_WEIGHT_GRID,
    SYSTEM_COMPARISON_DATASETS,
)
from experiments.stage import Flag, Stage


def _script(name: str) -> str:
    return os.path.join("scripts", name)


STAGES: dict[str, Stage] = {
    "01": Stage(
        id="01_download_baseline_models",
        script=_script("01_download_baseline_models.py"),
        flags=(Flag("model", str, f"model to download: {sorted(BASE_MODEL_UNITS)}"),),
        units=lambda: [{"model": model} for model in BASE_MODEL_UNITS],
        jobs="io",
        finalize=False,
    ),
    "02": Stage(
        id="02_download_datasets",
        script=_script("02_download_datasets.py"),
        flags=(Flag("dataset", str, f"dataset to download/process: {sorted(DOWNLOAD_DATASETS)}"),),
        units=lambda: [{"dataset": dataset} for dataset in DOWNLOAD_DATASETS],
        jobs="io",
        finalize=False,
        prepare=True,
    ),
    "03": Stage(
        id="03_seg_data_annotation",
        script=_script("03_seg_data_annotation.py"),
        flags=(Flag("shard", int, f"annotation shard [0, {ANNOTATION_SHARDS - 1}]"),),
        units=lambda: [{"shard": shard} for shard in range(ANNOTATION_SHARDS)],
        jobs="train",
    ),
    "04": Stage(
        id="04_hp_tuning",
        script=_script("04_hp_tuning.py"),
        flags=(
            Flag("seg_weight", float, "segmentation loss weight"),
            Flag("recall_weight", float, "recall loss weight"),
            Flag("fold", int, f"fold index [0, {N_FOLDS - 1}]"),
        ),
        units=lambda: [
            {"seg_weight": sw, "recall_weight": rw, "fold": fold}
            for sw in SEG_WEIGHT_GRID
            for rw in RECALL_WEIGHT_GRID
            for fold in range(N_FOLDS)
        ],
        jobs="train",
    ),
    "05": Stage(
        id="05_r_parameter_tuning",
        script=_script("05_r_parameter_tuning.py"),
        flags=(
            Flag("label", str, "r label (r_all, r64, ...)"),
            Flag("fold", int, f"fold index [0, {N_FOLDS - 1}]"),
        ),
        units=lambda: [
            {"label": label, "fold": fold}
            for label in R_LABELS.values()
            for fold in range(N_FOLDS)
        ],
        jobs="train",
    ),
    "06": Stage(
        id="06_train_final",
        script=_script("06_train_final.py"),
        flags=(Flag("model", str, f"final model run: {sorted(FINAL_RUNS)}"),),
        units=lambda: [{"model": key} for key in FINAL_RUNS],
        jobs="train",
        finalize=False,
    ),
    "07": Stage(
        id="07_seed_stat_eval",
        script=_script("07_seed_stat_eval.py"),
        flags=(
            Flag("seed", int, "seed to train (if needed) and evaluate"),
            Flag("baseline", bool, "evaluate only the baseline VQA adapter"),
        ),
        units=lambda: [{"seed": seed} for seed in SEED_GRID] + [{"baseline": True}],
        jobs="train",
    ),
    "08": Stage(
        id="08_spatial_loss_impact",
        script=_script("08_spatial_loss_impact.py"),
        flags=(),
        units=lambda: [{"run": "all"}],
        jobs="train",
        finalize=False,
    ),
    "09": Stage(
        id="09_ablation",
        script=_script("09_ablation.py"),
        flags=(
            Flag("model", str, f"model label: {sorted(ABLATION_MODELS)}"),
            Flag("dataset", str, f"dataset name: {sorted(ABLATION_DATASETS)}"),
        ),
        units=lambda: [
            {"model": model, "dataset": dataset}
            for model in ABLATION_MODELS
            for dataset in ABLATION_DATASETS
        ],
        jobs="infer",
    ),
    "10": Stage(
        id="10_ood_eval",
        script=_script("10_ood_eval.py"),
        flags=(Flag("dataset", str, f"dataset name: {sorted(OOD_DATASETS)}"),),
        units=lambda: [{"dataset": dataset} for dataset in OOD_DATASETS],
        jobs="infer",
    ),
    "11": Stage(
        id="11_vgrefine",
        script=_script("11_vgrefine.py"),
        flags=(Flag("dataset", str, f"dataset name: {sorted(SYSTEM_COMPARISON_DATASETS)}"),),
        units=lambda: [{"dataset": dataset} for dataset in SYSTEM_COMPARISON_DATASETS],
        jobs="infer",
        prepare=True,
    ),
    "12": Stage(
        id="12_florence",
        script=_script("12_florence.py"),
        flags=(Flag("dataset", str, f"dataset name: {sorted(SYSTEM_COMPARISON_DATASETS)}"),),
        units=lambda: [{"dataset": dataset} for dataset in SYSTEM_COMPARISON_DATASETS],
        jobs="infer",
        prepare=True,
        # Florence-2's remote code predates the 4.56 attention/cache refactor;
        # the stage setup() bootstraps this env on first run.
        python=os.path.join(".venv-florence", "bin", "python"),
    ),
    "13": Stage(
        id="13_a3tune",
        script=_script("13_a3tune.py"),
        flags=(Flag("dataset", str, f"dataset name: {sorted(SYSTEM_COMPARISON_DATASETS)}"),),
        units=lambda: [{"dataset": dataset} for dataset in SYSTEM_COMPARISON_DATASETS],
        jobs="infer",
        prepare=True,
    ),
    "14": Stage(
        id="14_full_vs_systems",
        script=_script("14_full_vs_systems.py"),
        flags=(Flag("dataset", str, f"dataset name: {sorted(SYSTEM_COMPARISON_DATASETS)}"),),
        units=lambda: [{"dataset": dataset} for dataset in SYSTEM_COMPARISON_DATASETS],
        jobs="infer",
    ),
    "15": Stage(
        id="15_qualitative_comparison",
        script=_script("15_qualitative_comparison.py"),
        flags=(),
        units=lambda: [{"run": "all"}],
        jobs="io",
        finalize=True,
    ),
}


__all__ = ["STAGES"]
