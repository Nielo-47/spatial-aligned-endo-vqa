"""Florence-2 MT integration settings."""

import os

from config import paths

from ..stage import read_requirements

OUTPUTS_DIR = paths.FLORENCE_EVAL_DIR
RESULTS_DIR = os.path.join(OUTPUTS_DIR, "results")
METRICS_DIR = os.path.join(OUTPUTS_DIR, "metrics")

MODEL_LABEL = "florence_mt"

BASE_MODEL_ID = "microsoft/Florence-2-base"
BASE_REVISION = "5ca5edf5bd017b9919c05d08aebef5e4c7ac3bac"
ADAPTER_ID = "peeache/FL2_VQA_MIX_128_256"
ADAPTER_REVISION = "6d2ed5cb23a812676587026c58a0cfdd6ec438d8"

FLORENCE_REPO = os.path.join(paths.ROOT, "third_party", "multi_task_training_gastrointestinal_vqa")
FLORENCE_REPO_URL = "https://github.com/itbaans/multi_task_training_gastrointestinal_vqa.git"

VENV_DIR = os.path.join(paths.ROOT, ".venv-florence")
VENV_TRANSFORMERS_VERSION = "4.41.2"
TORCH_INDEX = "https://download.pytorch.org/whl/cu128"
REQUIREMENTS_FILE = os.path.join(os.path.dirname(__file__), "requirements.txt")
VENV_DEPS = tuple(read_requirements(REQUIREMENTS_FILE))
