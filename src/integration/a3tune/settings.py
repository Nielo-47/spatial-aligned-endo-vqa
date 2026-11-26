"""A3Tune integration settings."""

import os

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))

OUTPUTS_DIR = os.path.join(REPO_ROOT, "outputs", "13_a3tune")
RESULTS_DIR = os.path.join(OUTPUTS_DIR, "results")
METRICS_DIR = os.path.join(OUTPUTS_DIR, "metrics")
MODEL_DIR = os.path.join(REPO_ROOT, "models", "finetuned", "13_a3tune")

PROCESSED_DIR = os.path.join(REPO_ROOT, "data", "processed", "13_a3tune")
DATA_DIR = os.path.join(PROCESSED_DIR, "data")
JOINT_DB = os.path.join(REPO_ROOT, "data", "processed", "annotated_seg_data.db")
IMGS_DIR = os.path.join(DATA_DIR, "imgs")
CACHE_DIR = os.path.join(PROCESSED_DIR, "cache")
CHECKPOINT_DIR = os.path.join(MODEL_DIR, "checkpoints")
MANIFEST_PATH = os.path.join(CACHE_DIR, "manifest.jsonl")

EXTRACTION_VERSION = "5"
EXTRACTION_VERSION_PATH = os.path.join(CACHE_DIR, "extraction_version.txt")
EXTRACTION_RECIPE_PATH = os.path.join(CACHE_DIR, "extraction_recipe.json")

MODEL_LABEL = "a3tune_gt"
BASE_MODEL_ID = "microsoft/llava-med-v1.5-mistral-7b"
BASE_MODEL_REVISION = "91bb16c122001ddc9cf1fd36ce1dae09448943a2"
VISION_TOWER_ID = "openai/clip-vit-large-patch14-336"
VISION_TOWER_REVISION = "ce19dc912ca5cd21c8a653c79e251e808ccabcd1"
ADAPTER_WEIGHT_NAMES = ("adapter_model.safetensors", "adapter_model.bin")

A3TUNE_REPO = os.path.join(REPO_ROOT, "third_party", "A3Tune")
A3TUNE_REPO_URL = "https://github.com/Aofei-Chang/A3Tune.git"
LLAVA_DIR = os.path.join(A3TUNE_REPO, "LVLMs", "llava-med-1.5")
VENV_DIR = os.path.join(REPO_ROOT, ".venv-a3tune")
REQUIREMENTS_FILE = os.path.join(os.path.dirname(__file__), "requirements.txt")

TIMM_VERSION = "0.9.12"
PROTOBUF_VERSION = "5.28.2"

EXTRACT_MAX_NEW_TOKENS = 1024
EXTRACT_DO_SAMPLE = True
EXTRACT_TEMPERATURE = 0.7
EXTRACT_TOP_P = None
EXTRACT_NUM_BEAMS = 1
EXTRACT_DTYPE = "float16"
EXTRACT_DENSE_MOE = True
EXTRACT_CONV_MODE = "vicuna_v1"
EXTRACT_LORA_R = 16
EXTRACT_LORA_ALPHA = 8
EXTRACT_Q_EXPERTS = 8
EXTRACT_K_EXPERTS = 16
EXTRACT_TOP_HEADS = 128
EXTRACT_GRID = 24

VISUALIZER_SPEC = (
    "git+https://github.com/mrwu-mac/Visualizer@"
    "155d550fc82785e27ea8912a3ebd2112871dc232"
)

TRAIN_JSON = os.path.join(DATA_DIR, "training_joint.json")
SEGMENTS_NPZ = os.path.join(DATA_DIR, "joint_segments.npz")
GEOMETRY_JSON = os.path.join(DATA_DIR, "joint_geometry.json")
JOINT_RECIPE_PATH = os.path.join(DATA_DIR, "joint_recipe.json")

TRAIN_ARGS = [
    "--lora_enable", "True", "--lora_r", "64", "--lora_alpha", "16",
    "--mm_projector_lr", "2e-5",
    "--version", "v1",
    "--moe_lora_r", "16", "--moe_lora_alpha", "8",
    "--tune_mm_mlp_adapter", "False",
    "--vision_tower", VISION_TOWER_ID,
    "--mm_projector_type", "mlp2x_gelu",
    "--mm_vision_select_layer", "-2",
    "--mm_use_im_start_end", "False",
    "--mm_use_im_patch_token", "False",
    "--image_aspect_ratio", "pad",
    "--group_by_modality_length", "True",
    "--bf16", "True",
    "--bits", "16",
    "--num_train_epochs", os.environ.get("A3TUNE_EPOCHS", "6"),
    "--per_device_train_batch_size", "1",
    "--per_device_eval_batch_size", "4",
    "--gradient_accumulation_steps", "8",
    "--evaluation_strategy", "no",
    "--save_strategy", "steps",
    "--save_steps", os.environ.get("A3TUNE_SAVE_STEPS", "200"),
    "--save_total_limit", "2",
    "--learning_rate", "2e-4",
    "--weight_decay", "0.0",
    "--warmup_ratio", "0.03",
    "--lr_scheduler_type", "cosine",
    "--logging_steps", "1",
    "--tf32", "True",
    "--model_max_length", "1024",
    "--gradient_checkpointing", "False",
    "--lazy_preprocess", "True",
    "--report_to", "none",
    "--use_bbox", "True",
    "--visual_focus", "False",
    "--visual_enhance_ratio", "0",
    "--bbox_ratio", "0.03",
    "--use_moe", "True",
    "--dense_moe", "True",
    "--use_mask", "True",
    "--query_expert_num", "8",
    "--visual_expert_num", "16",
    "--seed", "4",
    "--top_heads", "128",
]

BASELINES_DIR = os.path.join(REPO_ROOT, "models", "baselines")
MODELS_DIR = os.path.join(REPO_ROOT, "models")
HF_CACHE_DIR = os.path.join(MODELS_DIR, "hf_cache")
REPO_ROOT_PATH = REPO_ROOT
BASE_MODEL_DIR = os.path.join(BASELINES_DIR, os.path.basename(BASE_MODEL_ID))
CLIP_DIR = os.path.join(BASELINES_DIR, os.path.basename(VISION_TOWER_ID))

__all__ = [
    "REPO_ROOT",
    "OUTPUTS_DIR",
    "RESULTS_DIR",
    "METRICS_DIR",
    "MODEL_DIR",
    "DATA_DIR",
    "JOINT_DB",
    "IMGS_DIR",
    "CACHE_DIR",
    "CHECKPOINT_DIR",
    "MANIFEST_PATH",
    "EXTRACTION_VERSION",
    "EXTRACTION_VERSION_PATH",
    "EXTRACTION_RECIPE_PATH",
    "MODEL_LABEL",
    "BASE_MODEL_ID",
    "BASE_MODEL_REVISION",
    "VISION_TOWER_ID",
    "VISION_TOWER_REVISION",
    "ADAPTER_WEIGHT_NAMES",
    "A3TUNE_REPO",
    "A3TUNE_REPO_URL",
    "LLAVA_DIR",
    "VENV_DIR",
    "REQUIREMENTS_FILE",
    "TIMM_VERSION",
    "PROTOBUF_VERSION",
    "EXTRACT_MAX_NEW_TOKENS",
    "EXTRACT_DO_SAMPLE",
    "EXTRACT_TEMPERATURE",
    "EXTRACT_TOP_P",
    "EXTRACT_NUM_BEAMS",
    "EXTRACT_DTYPE",
    "EXTRACT_DENSE_MOE",
    "EXTRACT_CONV_MODE",
    "EXTRACT_LORA_R",
    "EXTRACT_LORA_ALPHA",
    "EXTRACT_Q_EXPERTS",
    "EXTRACT_K_EXPERTS",
    "EXTRACT_TOP_HEADS",
    "EXTRACT_GRID",
    "VISUALIZER_SPEC",
    "TRAIN_JSON",
    "SEGMENTS_NPZ",
    "GEOMETRY_JSON",
    "JOINT_RECIPE_PATH",
    "TRAIN_ARGS",
    "BASELINES_DIR",
    "MODELS_DIR",
    "HF_CACHE_DIR",
    "REPO_ROOT_PATH",
    "BASE_MODEL_DIR",
    "CLIP_DIR",
]
