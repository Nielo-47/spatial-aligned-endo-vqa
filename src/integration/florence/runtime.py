"""Florence-2 MT runtime and environment handling."""

import os
import shutil
import subprocess
import sys

from utils import ensure_repo

from ..stage import (
    uv_command,
    venv_marker_matches,
    venv_python,
    write_venv_marker,
)

from .settings import (
    ADAPTER_ID,
    ADAPTER_REVISION,
    BASE_MODEL_ID,
    BASE_REVISION,
    FLORENCE_REPO,
    FLORENCE_REPO_URL,
    REQUIREMENTS_FILE,
    TORCH_INDEX,
    VENV_DEPS,
    VENV_DIR,
    VENV_TRANSFORMERS_VERSION,
)


def ensure_upstream_repo() -> None:
    ensure_repo(FLORENCE_REPO, FLORENCE_REPO_URL, "training", "Florence-2 MT")


def _venv_python() -> str:
    return venv_python(VENV_DIR)


def _venv_is_ready() -> bool:
    python = _venv_python()
    if not os.path.exists(python):
        return False
    result = subprocess.run(
        [python, "-c", "import peft, transformers; print(transformers.__version__)"],
        capture_output=True,
        text=True,
    )
    return result.returncode == 0 and result.stdout.strip() == VENV_TRANSFORMERS_VERSION


def _install_venv(uv: list[str] | None, python: str) -> None:
    if uv:
        torch_cmd = [
            *uv, "pip", "install", "--python", python,
            "torch==2.11.0", "torchvision==0.26.0",
            "--index-url", TORCH_INDEX,
            "--extra-index-url", "https://pypi.org/simple",
        ]
        deps_cmd = [*uv, "pip", "install", "--python", python, *VENV_DEPS]
    else:
        torch_cmd = [
            python, "-m", "pip", "install",
            "torch==2.11.0", "torchvision==0.26.0",
            "--index-url", TORCH_INDEX,
            "--extra-index-url", "https://pypi.org/simple",
        ]
        deps_cmd = [python, "-m", "pip", "install", *VENV_DEPS]
    subprocess.run(torch_cmd, check=True)
    subprocess.run(deps_cmd, check=True)


def bootstrap_venv() -> None:
    python = _venv_python()

    if os.path.exists(python) and venv_marker_matches(VENV_DIR, REQUIREMENTS_FILE) and _venv_is_ready():
        return

    # Legacy venvs built before the requirements-hash marker: preserve them if
    # they still import the expected transformers version.
    if os.path.exists(python) and _venv_is_ready():
        write_venv_marker(VENV_DIR, REQUIREMENTS_FILE)
        return

    uv = uv_command()
    if uv:
        subprocess.run(
            [*uv, "venv", "--python", "3.11", "--clear", VENV_DIR], check=True
        )
    else:
        shutil.rmtree(VENV_DIR, ignore_errors=True)
        subprocess.run([sys.executable, "-m", "venv", VENV_DIR], check=True)
        subprocess.run([python, "-m", "pip", "install", "-U", "pip"], check=True)

    _install_venv(uv, python)
    if not _venv_is_ready():
        raise SystemExit(f"Florence venv bootstrap failed: {VENV_DIR}")
    write_venv_marker(VENV_DIR, REQUIREMENTS_FILE)
    print(f"Florence venv ready: {VENV_DIR} (transformers {VENV_TRANSFORMERS_VERSION})")


def reexec_in_venv(script_path: str) -> None:
    python = _venv_python()
    if not os.path.exists(python):
        raise SystemExit(f"Missing Florence interpreter: {python}")
    if os.path.realpath(sys.executable) == os.path.realpath(python):
        return
    os.execv(python, [python, script_path, *sys.argv[1:]])


def setup() -> None:
    from huggingface_hub import snapshot_download

    ensure_upstream_repo()
    bootstrap_venv()
    token = os.getenv("HF_TOKEN")
    snapshot_download(BASE_MODEL_ID, revision=BASE_REVISION, token=token)
    snapshot_download(ADAPTER_ID, revision=ADAPTER_REVISION, token=token)
    print(f"Setup OK: {BASE_MODEL_ID} + {ADAPTER_ID} in HF cache, repo at {FLORENCE_REPO}")


def prepare(outputs_dir: str) -> None:
    from ..stage import prepare_with_lock

    def _prepare():
        setup()

    prepare_with_lock(outputs_dir, _prepare)
