"""VGRefine integration settings."""

import os

from config import paths

OUTPUTS_DIR = paths.VGREFINE_EVAL_DIR
RESULTS_DIR = os.path.join(OUTPUTS_DIR, "results")
METRICS_DIR = os.path.join(OUTPUTS_DIR, "metrics")
CALIB_DIR = os.path.join(OUTPUTS_DIR, "calibration")

CALIB_MODEL_NAME = "qwen_final"
CALIBRATION_JSON = os.path.join(CALIB_DIR, "calibration.json")
Q_TYPE = "localization"
TOP_K_HEADS = 20

MODEL_LABEL = "baseline_vqa_vgrefine"
HOST_ADAPTER = paths.VQA_ADAPTER

REPO_ROOT = paths.ROOT
THEIR_REPO = os.path.join(REPO_ROOT, "third_party", "Medical-MLLMs-Fail")
THEIR_REPO_URL = "https://github.com/Guimeng-Leo-Liu/Medical-MLLMs-Fail.git"

COCO_ZIP_URL = "http://images.cocodataset.org/zips/val2014.zip"
COCO_ZIP_BYTES = 6645013297
COCO_DIR = os.path.join(paths.RAW_DIR, "coco")
COCO_ZIP_PATH = os.path.join(COCO_DIR, "val2014.zip")

VGMED_REPO = "guimeng-liu/VGMED"
