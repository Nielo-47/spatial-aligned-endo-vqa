import os
from dataclasses import dataclass

# ── Paths ──────────────────────────────────────────────────────────


@dataclass
class ProjectPaths:
    ROOT: str = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    DATA_DIR: str = ""
    RAW_DIR: str = ""
    PROCESSED_DIR: str = ""

    KVASIR_SEG_DIR: str = ""
    KVASIR_SEG_IMAGES: str = ""
    KVASIR_SEG_MASKS: str = ""
    KVASIR_SEG_SPLITS: str = ""
    KVASIR_SEG_TRAIN_SPLIT: str = ""
    KVASIR_SEG_VAL_SPLIT: str = ""
    KVASIR_SEG_BBOXES: str = ""
    KVASIR_SEG_DB: str = ""

    KVASIR_INSTRUMENT_DIR: str = ""
    KVASIR_INSTRUMENT_IMAGES: str = ""
    KVASIR_INSTRUMENT_MASKS: str = ""
    KVASIR_INSTRUMENT_SPLITS: str = ""
    KVASIR_INSTRUMENT_TRAIN_SPLIT: str = ""
    KVASIR_INSTRUMENT_VAL_SPLIT: str = ""
    KVASIR_INSTRUMENT_BBOXES: str = ""
    KVASIR_INSTRUMENT_DB: str = ""

    KVASIR_VQA_DIR: str = ""
    KVASIR_VQA_IMAGES: str = ""
    KVASIR_VQA_TRAIN_PARQUET: str = ""
    KVASIR_VQA_TEST_PARQUET: str = ""
    KVASIR_VQA_DB: str = ""

    CVC_CLINICDB_DIR: str = ""
    CVC_CLINICDB_IMAGES: str = ""
    CVC_CLINICDB_MASKS: str = ""
    CVC_CLINICDB_DB: str = ""

    CVC_COLONDB_DIR: str = ""
    CVC_COLONDB_IMAGES: str = ""
    CVC_COLONDB_MASKS: str = ""
    CVC_COLONDB_DB: str = ""

    ETIS_LARIB_DIR: str = ""
    ETIS_LARIB_IMAGES: str = ""
    ETIS_LARIB_MASKS: str = ""
    ETIS_LARIB_DB: str = ""

    CVC_300_DIR: str = ""
    CVC_300_IMAGES: str = ""
    CVC_300_MASKS: str = ""
    CVC_300_DB: str = ""

    JOINT_DB: str = ""
    JOINT_SHARDS_DIR: str = ""

    BASE_MODEL: str = ""
    VQA_ADAPTER: str = ""
    FINETUNED_DIR: str = ""
    LOGS_DIR: str = ""

    # Each training script writes its checkpoints into a subdirectory named after
    # itself, so models/finetuned/ reads in pipeline order. Keep the numbered value
    # in sync with the script filename; the attribute name stays descriptive.
    FINETUNED_HP_TUNING_DIR: str = ""
    FINETUNED_R_TUNING_DIR: str = ""
    FINETUNED_TRAIN_FINAL_DIR: str = ""
    FINETUNED_SEED_EVAL_DIR: str = ""
    FINETUNED_SPATIAL_LOSS_DIR: str = ""
    FINETUNED_R_SEED_CONTROL_DIR: str = ""
    FINETUNED_A3TUNE_DIR: str = ""

    # Output subdirectories follow the same naming convention.
    OUTPUTS_DIR: str = ""
    HP_TUNING_DIR: str = ""
    R_TUNING_DIR: str = ""
    SEED_EVAL_DIR: str = ""
    SPATIAL_LOSS_EVAL_DIR: str = ""
    ABLATION_EVAL_DIR: str = ""
    OOD_EVAL_DIR: str = ""
    R_SHIFT_DECOMP_DIR: str = ""
    R_SEED_CONTROL_DIR: str = ""
    RANK_VS_REPL_DIR: str = ""
    VGREFINE_EVAL_DIR: str = ""
    FLORENCE_EVAL_DIR: str = ""
    A3TUNE_EVAL_DIR: str = ""
    FULL_VS_SYSTEMS_DIR: str = ""

    A3TUNE_ROOT: str = ""

    def __post_init__(self):
        r = self.ROOT

        self.DATA_DIR = os.path.join(r, "data")
        self.RAW_DIR = os.path.join(self.DATA_DIR, "raw")
        self.PROCESSED_DIR = os.path.join(self.DATA_DIR, "processed")

        self.KVASIR_SEG_DIR = os.path.join(self.RAW_DIR, "kvasir_seg")
        self.KVASIR_SEG_IMAGES = os.path.join(self.KVASIR_SEG_DIR, "images")
        self.KVASIR_SEG_MASKS = os.path.join(self.KVASIR_SEG_DIR, "masks")
        self.KVASIR_SEG_SPLITS = os.path.join(self.KVASIR_SEG_DIR, "splits")
        self.KVASIR_SEG_TRAIN_SPLIT = os.path.join(self.KVASIR_SEG_SPLITS, "train.txt")
        self.KVASIR_SEG_VAL_SPLIT = os.path.join(self.KVASIR_SEG_SPLITS, "val.txt")
        self.KVASIR_SEG_BBOXES = os.path.join(self.KVASIR_SEG_DIR, "kavsir_bboxes.json")
        self.KVASIR_SEG_DB = os.path.join(self.PROCESSED_DIR, "kvasir_seg.db")

        self.KVASIR_INSTRUMENT_DIR = os.path.join(self.RAW_DIR, "kvasir_instrument")
        self.KVASIR_INSTRUMENT_IMAGES = os.path.join(self.KVASIR_INSTRUMENT_DIR, "images")
        self.KVASIR_INSTRUMENT_MASKS = os.path.join(self.KVASIR_INSTRUMENT_DIR, "masks")
        self.KVASIR_INSTRUMENT_SPLITS = os.path.join(self.KVASIR_INSTRUMENT_DIR, "splits")
        self.KVASIR_INSTRUMENT_TRAIN_SPLIT = os.path.join(self.KVASIR_INSTRUMENT_SPLITS, "train.txt")
        self.KVASIR_INSTRUMENT_VAL_SPLIT = os.path.join(self.KVASIR_INSTRUMENT_SPLITS, "val.txt")
        self.KVASIR_INSTRUMENT_BBOXES = os.path.join(self.KVASIR_INSTRUMENT_DIR, "instrument_bboxes.json")
        self.KVASIR_INSTRUMENT_DB = os.path.join(self.PROCESSED_DIR, "kvasir_instrument.db")

        self.KVASIR_VQA_DIR = os.path.join(self.RAW_DIR, "kvasir_vqa")
        self.KVASIR_VQA_IMAGES = os.path.join(self.KVASIR_VQA_DIR, "images")
        self.KVASIR_VQA_TRAIN_PARQUET = os.path.join(self.KVASIR_VQA_DIR, "data", "train-00000-of-00001.parquet")
        self.KVASIR_VQA_TEST_PARQUET = os.path.join(self.KVASIR_VQA_DIR, "data", "test-00000-of-00001.parquet")
        self.KVASIR_VQA_DB = os.path.join(self.PROCESSED_DIR, "kvasir_vqa.db")

        self.CVC_CLINICDB_DIR = os.path.join(self.RAW_DIR, "cvc_clinicdb")
        self.CVC_CLINICDB_IMAGES = os.path.join(self.CVC_CLINICDB_DIR, "images")
        self.CVC_CLINICDB_MASKS = os.path.join(self.CVC_CLINICDB_DIR, "masks")
        self.CVC_CLINICDB_DB = os.path.join(self.PROCESSED_DIR, "cvc_clinicdb.db")

        self.CVC_COLONDB_DIR = os.path.join(self.RAW_DIR, "cvc_colondb")
        self.CVC_COLONDB_IMAGES = os.path.join(self.CVC_COLONDB_DIR, "images")
        self.CVC_COLONDB_MASKS = os.path.join(self.CVC_COLONDB_DIR, "masks")
        self.CVC_COLONDB_DB = os.path.join(self.PROCESSED_DIR, "cvc_colondb.db")

        self.ETIS_LARIB_DIR = os.path.join(self.RAW_DIR, "etis_larib")
        self.ETIS_LARIB_IMAGES = os.path.join(self.ETIS_LARIB_DIR, "images")
        self.ETIS_LARIB_MASKS = os.path.join(self.ETIS_LARIB_DIR, "masks")
        self.ETIS_LARIB_DB = os.path.join(self.PROCESSED_DIR, "etis_larib.db")

        self.CVC_300_DIR = os.path.join(self.RAW_DIR, "cvc_300")
        self.CVC_300_IMAGES = os.path.join(self.CVC_300_DIR, "images")
        self.CVC_300_MASKS = os.path.join(self.CVC_300_DIR, "masks")
        self.CVC_300_DB = os.path.join(self.PROCESSED_DIR, "cvc_300.db")

        self.JOINT_DB = os.path.join(self.PROCESSED_DIR, "annotated_seg_data.db")
        self.JOINT_SHARDS_DIR = os.path.join(self.PROCESSED_DIR, "joint_shards")

        self.LOGS_DIR = os.path.join(r, "logs")

        self.MODELS_DIR = os.path.join(r, "models")
        self.BASELINES_DIR = os.path.join(self.MODELS_DIR, "baselines")
        self.BASE_MODEL = os.path.join(self.BASELINES_DIR, "Qwen2.5-VL-7B-Instruct")
        self.VQA_ADAPTER = os.path.join(self.BASELINES_DIR, "Qwen2.5-VL-KvasirVQA-x1-ft")
        self.FINETUNED_DIR = os.path.join(r, "models", "finetuned")
        self.FINETUNED_HP_TUNING_DIR = os.path.join(self.FINETUNED_DIR, "04_hp_tuning")
        self.FINETUNED_R_TUNING_DIR = os.path.join(self.FINETUNED_DIR, "05_r_parameter_tuning")
        self.FINETUNED_TRAIN_FINAL_DIR = os.path.join(self.FINETUNED_DIR, "06_train_final")
        self.FINETUNED_SEED_EVAL_DIR = os.path.join(self.FINETUNED_DIR, "07_seed_stat_eval")
        self.FINETUNED_SPATIAL_LOSS_DIR = os.path.join(self.FINETUNED_DIR, "08_spatial_loss_impact")
        self.FINETUNED_R_SEED_CONTROL_DIR = os.path.join(self.FINETUNED_DIR, "12_r_seed_control")
        self.FINETUNED_A3TUNE_DIR = os.path.join(self.FINETUNED_DIR, "13_a3tune")

        self.OUTPUTS_DIR = os.path.join(r, "outputs")
        self.HP_TUNING_DIR = os.path.join(self.OUTPUTS_DIR, "04_hp_tuning")
        self.R_TUNING_DIR = os.path.join(self.OUTPUTS_DIR, "05_r_parameter_tuning")
        self.SEED_EVAL_DIR = os.path.join(self.OUTPUTS_DIR, "07_seed_stat_eval")
        self.SPATIAL_LOSS_EVAL_DIR = os.path.join(self.OUTPUTS_DIR, "08_spatial_loss_impact")
        self.ABLATION_EVAL_DIR = os.path.join(self.OUTPUTS_DIR, "09_ablation")
        self.OOD_EVAL_DIR = os.path.join(self.OUTPUTS_DIR, "10_ood_eval")
        self.R_SHIFT_DECOMP_DIR = os.path.join(self.OUTPUTS_DIR, "11_r_shift_decomposition")
        self.R_SEED_CONTROL_DIR = os.path.join(self.OUTPUTS_DIR, "12_r_seed_control")
        self.RANK_VS_REPL_DIR = os.path.join(self.OUTPUTS_DIR, "13_rank_vs_replication")
        self.VGREFINE_EVAL_DIR = os.path.join(self.OUTPUTS_DIR, "11_vgrefine")
        self.FLORENCE_EVAL_DIR = os.path.join(self.OUTPUTS_DIR, "12_florence")
        self.A3TUNE_EVAL_DIR = os.path.join(self.OUTPUTS_DIR, "13_a3tune")
        self.FULL_VS_SYSTEMS_DIR = os.path.join(self.OUTPUTS_DIR, "14_full_vs_systems")
        self.QUALITATIVE_FIGURES_DIR = os.path.join(self.OUTPUTS_DIR, "15_qualitative_comparison")

        self.A3TUNE_ROOT = os.path.join(r, "third_party", "A3Tune")

    @classmethod
    def ensure_dirs(cls, *paths):
        for p in paths:
            os.makedirs(p, exist_ok=True)


paths = ProjectPaths()


# ── Constants ──────────────────────────────────────────────────────

INPUT_IMAGE_SIZE = 512

DEFAULT_SEED = 42

SPLIT_SEED = DEFAULT_SEED

N_FOLDS = 5

IOU_THRESHOLDS = (0.3, 0.5, 0.7)
DEFAULT_EPOCHS = 3
DEFAULT_GRAD_ACCUM = 16

# A training run is INVALID if its skipped-step fraction exceeds this or its
# final loss is non-finite.
MAX_SKIPPED_FRACTION = 0.30


# ── Pipeline grids ─────────────────────────────────────────────────
# Single source of truth shared by the stage scripts and experiments.runner.

SEG_WEIGHT_GRID = (0.5, 0.7, 1.0, 1.3, 1.5)

RECALL_WEIGHT_GRID = (0.5, 0.7, 1.0, 1.3, 1.5)

R_GRID = (None, 64, 96, 128, 256)

R_LABELS = {None: "r_all", 64: "r64", 96: "r96", 128: "r128", 256: "r256"}

SEED_GRID = (0, 1, 3, 42, 99)

FINAL_RUNS = ("final", "full")

ABLATION_MODELS = ("final", "baseline_qwen","baseline_vqa", "no_spatial_loss")

ABLATION_DATASETS = ("KvasirVQA", "Joint", "Kvasir-SEG")

OOD_DATASETS = ("KvasirInstrument", "CVCClinicDB", "CVCColonDB", "ETISLarib", "CVC300")

# System-level third-party comparison (stages 11-13): spatial-only, no Kvasir sets.
SYSTEM_COMPARISON_DATASETS = ("CVCClinicDB", "CVCColonDB", "ETISLarib", "CVC300")

BASE_MODEL_UNITS = ("base", "adapter")

DOWNLOAD_DATASETS = (
    "kvasir_vqa",
    "kvasir_seg",
    "kvasir_instrument",
    "cvc_clinicdb",
    "cvc_colondb",
    "etis_larib",
    "cvc_300",
)

ANNOTATION_SHARDS = int(os.environ.get("ANNOTATION_SHARDS", "5"))

# Ordered stage ids executed by experiments.runner. Per-stage worker defaults:
# training stages are GPU-memory heavy, inference stages are dominated by model
# execution.
# Stages 11-13 are the third-party system comparison; each runs a one-time
# `--setup` pass (setup/calibrate/train/extract) before its sharded units.
# Stage 14 evaluates the in-house full model and owns the merged comparison.
PIPELINE_STAGES = ("01", "02", "03", "04", "05", "06", "07", "08", "09", "10", "11", "12", "13", "14", "15")
JOBS_TRAIN = 5
JOBS_INFER = 8
JOBS_IO = 8
