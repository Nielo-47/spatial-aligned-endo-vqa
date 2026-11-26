import os
import shutil
import subprocess
import sys

from utils import ensure_repo

from ..stage import read_requirements, venv_marker_matches, write_venv_marker

from .settings import *

def _ensure_repo() -> None:
    ensure_repo(A3TUNE_REPO, A3TUNE_REPO_URL, "LVLMs", "A3Tune")

def _patch_source(path: str, buggy: str, fixed: str, label: str) -> None:
    """Idempotently replace one known-buggy block in a vendored source file."""
    with open(path) as handle:
        source = handle.read()
    if fixed in source:
        return
    if buggy not in source:
        raise SystemExit(
            f"Cannot patch {label}: expected code not found in {path}. "
            "The vendored fork changed; update the patch."
        )
    with open(path, "w") as handle:
        handle.write(source.replace(buggy, fixed, 1))
    print(f"Patched {label} in {os.path.relpath(path, REPO_ROOT)}")

def _patch_mistral_decoder() -> None:
    """Restore MoE detection in the vendored Mistral decoder layer.

    ``MistralSdpaAttention.forward`` returns a 4-tuple when it detects MoE
    projections (``q_proj``/``k_proj`` have ``num_experts``), but
    ``MistralDecoderLayer.forward`` hardcodes ``self.use_moe = False`` and so
    always unpacks 3 values. Training therefore dies on the first step with
    ``ValueError: too many values to unpack (expected 3)``. The upstream repo
    has the same bug, so patch the checkout at setup time.
    """
    _patch_source(
        os.path.join(
            A3TUNE_REPO, "transformers_llava_med1_5", "models", "mistral",
            "modeling_mistral.py",
        ),
        buggy=(
            "        self.use_moe = False\n"
            "        # if hasattr(self.self_attn.k_proj, 'num_experts')"
            " or hasattr(self.self_attn.q_proj, 'num_experts'): # using moe module\n"
            "        #     self.use_moe = True\n"
        ),
        fixed=(
            "        self.use_moe = (\n"
            "            hasattr(self.self_attn.k_proj, \"num_experts\")\n"
            "            or hasattr(self.self_attn.q_proj, \"num_experts\")\n"
            "        )  # patched: mirror MistralModel/attention MoE detection\n"
        ),
        label="MistralDecoderLayer MoE detection",
    )

def _patch_mistral_grounding_loss() -> None:
    """Re-enable A³Tune's attention-grounding term for LLaVA-Med-1.5-Mistral.

    The vendored 1.5-Mistral forward computes ``loss_bbox`` but the line that
    adds it to the language-model loss is commented out, so the released 1.5
    path trains only the LM. The 1.0-Llama path adds this term
    (``LVLMs/llava-med/llava/model/llava.py:550``), and the training flags here
    request the same grounding objective. Patch it at setup time, like the
    decoder MoE fix above.
    """
    _patch_source(
        os.path.join(
            A3TUNE_REPO, "transformers_llava_med1_5", "models", "mistral",
            "modeling_mistral.py",
        ),
        buggy=(
            "            # if bboxes is not None:\n"
            "            #     loss += self.bbox_ratio * loss_bbox\n"
        ),
        fixed=(
            "            if bboxes is not None:\n"
            "                loss += self.bbox_ratio * loss_bbox\n"
        ),
        label="Mistral attention-grounding loss",
    )

def _patch_optional_deepspeed() -> None:
    """Import DeepSpeed in ``maybe_zero_3`` only for real ZeRO parameters.

    The vendored trainer imports DeepSpeed unconditionally when saving LoRA
    weights, even though this pipeline trains on one GPU without ZeRO. The
    pinned ``deepspeed==0.12.6`` does not build against our torch 2.7/cu128
    stack, and the import is only meaningful for parameters carrying
    ``ds_id``. Return early for ordinary tensors so training can save its
    final adapter without DeepSpeed installed.
    """
    _patch_source(
        os.path.join(LLAVA_DIR, "llava", "train", "train.py"),
        buggy=(
            "def maybe_zero_3(param, ignore_status=False, name=None):\n"
            "    from deepspeed import zero\n"
            "    from deepspeed.runtime.zero.partition_parameters import ZeroParamStatus\n"
            "    if hasattr(param, \"ds_id\"):\n"
        ),
        fixed=(
            "def maybe_zero_3(param, ignore_status=False, name=None):\n"
            "    if not hasattr(param, \"ds_id\"):\n"
            "        return param.detach().cpu().clone()\n"
            "    from deepspeed import zero\n"
            "    from deepspeed.runtime.zero.partition_parameters import ZeroParamStatus\n"
            "    if hasattr(param, \"ds_id\"):\n"
        ),
        label="optional DeepSpeed in maybe_zero_3",
    )

def _venv_python() -> str:
    return os.path.join(VENV_DIR, "bin", "python")

def _visualizer_ready(python: str) -> bool:
    """True when the fork's attention-grounding hooks import cleanly."""
    result = subprocess.run(
        [
            python, "-c",
            "import bytecode, timm; from visualizer import get_local; "
            f"assert timm.__version__ == '{TIMM_VERSION}', timm.__version__",
        ],
        capture_output=True,
    )
    return result.returncode == 0

def _install_visualizer(uv_command: list[str], python: str) -> None:
    """Install A³Tune's pinned Visualizer commit (provides `get_local`).

    Its setup.py uses ``find_packages()`` and therefore also ships a bundled
    ``timm`` tree, which would shadow our pinned version; restore it after.
    ``get_local`` itself also needs the ``bytecode`` pin from their requirements.
    """
    subprocess.run(
        [
            *uv_command, "pip", "install", "--python", python, "--no-deps",
            "bytecode==0.16.0", VISUALIZER_SPEC,
        ],
        check=True,
    )
    subprocess.run(
        [
            *uv_command, "pip", "install", "--python", python,
            "--reinstall", "--no-deps", f"timm=={TIMM_VERSION}",
        ],
        check=True,
    )

def _module_ready(python: str, module: str) -> bool:
    result = subprocess.run([python, "-c", f"import {module}"], capture_output=True)
    return result.returncode == 0

def _bootstrap_venv() -> None:
    """Create the A³Tune venv (py3.10) with their pinned deps; idempotent."""
    python = _venv_python()
    uv = shutil.which("uv")
    uv_command = [uv] if uv else [sys.executable, "-m", "uv"]

    # Legacy `.bootstrapped` marker migration: preserve existing venvs that were
    # built before the requirements-hash marker was introduced.
    legacy_marker = os.path.join(VENV_DIR, ".bootstrapped")
    if os.path.exists(legacy_marker):
        write_venv_marker(VENV_DIR, REQUIREMENTS_FILE)
        os.remove(legacy_marker)

    if os.path.exists(python) and venv_marker_matches(VENV_DIR, REQUIREMENTS_FILE):
        # Existing venvs may predate the visualizer/bytecode pins, or may have
        # the unrelated PyPI `visualizer` installed; repair them in place.
        if not _visualizer_ready(python):
            _install_visualizer(uv_command, python)
        if not _visualizer_ready(python):
            raise SystemExit(f"A³Tune venv is missing the Visualizer hooks: {VENV_DIR}")
        if not _module_ready(python, "google.protobuf"):
            subprocess.run(
                [
                    *uv_command, "pip", "install", "--python", python,
                    f"protobuf=={PROTOBUF_VERSION}",
                ],
                check=True,
            )
        if not _module_ready(python, "google.protobuf"):
            raise SystemExit(f"A³Tune venv is missing protobuf: {VENV_DIR}")
        return

    os.makedirs(MODEL_DIR, exist_ok=True)
    # The interpreter stays at the repo root next to .venv/.venv-florence; only
    # the training checkpoints belong under models/finetuned/.
    subprocess.run([*uv_command, "venv", "--python", "3.10", "--clear", VENV_DIR], check=True)

    torch_index = "https://download.pytorch.org/whl/cu128"
    subprocess.run(
        [*uv_command, "pip", "install", "--python", python, "torch>=2.7", "--index-url", torch_index],
        check=True,
    )
    subprocess.run(
        [*uv_command, "pip", "install", "--python", python, *read_requirements(REQUIREMENTS_FILE)],
        check=True,
    )
    _install_visualizer(uv_command, python)
    if not _visualizer_ready(python):
        raise SystemExit(f"A³Tune venv is missing the Visualizer hooks: {VENV_DIR}")
    # Their vendored transformers fork has no setup.py/pyproject, so expose it
    # as the `transformers` package via a site-packages symlink.
    site_packages = subprocess.check_output(
        [python, "-c", "import sysconfig; print(sysconfig.get_paths()['purelib'])"],
        text=True,
    ).strip()
    transformers_target = os.path.join(site_packages, "transformers")
    patched = os.path.join(A3TUNE_REPO, "transformers_llava_med1_5")
    if os.path.lexists(transformers_target):
        if os.path.isdir(transformers_target) and not os.path.islink(transformers_target):
            shutil.rmtree(transformers_target)
        else:
            os.remove(transformers_target)
    os.symlink(patched, transformers_target)
    write_venv_marker(VENV_DIR, REQUIREMENTS_FILE)

def _base_model_dir() -> str:
    return os.path.join(BASELINES_DIR, os.path.basename(BASE_MODEL_ID))

def _clip_dir() -> str:
    return os.path.join(BASELINES_DIR, os.path.basename(VISION_TOWER_ID))

def _download_hf() -> None:
    from huggingface_hub import snapshot_download

    token = os.getenv("HF_TOKEN")
    # Keep *.safetensors: dropping the primary weight format is unsafe.
    skip = {"*.h5", "*.msgpack", "*.ot", "*.gguf"}

    base_dir = _base_model_dir()
    if not os.path.isdir(base_dir):
        snapshot_download(BASE_MODEL_ID, local_dir=base_dir, token=token,
                          revision=BASE_MODEL_REVISION,
                          allow_patterns=None, ignore_patterns=skip)
    clip_dir = _clip_dir()
    if not os.path.isdir(clip_dir):
        snapshot_download(VISION_TOWER_ID, local_dir=clip_dir, token=token,
                          revision=VISION_TOWER_REVISION,
                          ignore_patterns=skip)

__all__ = [
    "_ensure_repo",
    "_patch_source",
    "_patch_mistral_decoder",
    "_patch_mistral_grounding_loss",
    "_patch_optional_deepspeed",
    "_venv_python",
    "_visualizer_ready",
    "_install_visualizer",
    "_module_ready",
    "_bootstrap_venv",
    "_base_model_dir",
    "_clip_dir",
    "_download_hf",
]
