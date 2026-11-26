"""Shared helpers for third-party system integration packages."""

from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
import sys

from utils import file_lock


def prepare_with_lock(outputs_dir: str, prepare_fn) -> None:
    """Run idempotent preparation under the system's prepare lock."""
    with file_lock(os.path.join(outputs_dir, ".prepare.lock")):
        prepare_fn()


def get_cached_wrapper(cache: dict, factory) -> object:
    """Memoize one wrapper per process without each system reimplementing it."""
    if "wrapper" not in cache:
        cache["wrapper"] = factory()
    return cache["wrapper"]


def venv_python(venv_dir: str) -> str:
    return os.path.join(venv_dir, "bin", "python")


def uv_command() -> list[str]:
    uv = shutil.which("uv")
    return [uv] if uv else [sys.executable, "-m", "uv"]


def module_ready(python: str, module: str) -> bool:
    result = subprocess.run([python, "-c", f"import {module}"], capture_output=True)
    return result.returncode == 0


def read_requirements(path: str) -> list[str]:
    """Return non-empty, non-comment lines from a requirements file."""
    lines = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            lines.append(line)
    return lines


def requirements_hash(path: str) -> str:
    """SHA-256 of a requirements file, used for venv invalidation markers."""
    with open(path, "rb") as handle:
        return hashlib.sha256(handle.read()).hexdigest()


def venv_marker_path(venv_dir: str) -> str:
    return os.path.join(venv_dir, ".requirements.sha256")


def read_venv_marker(venv_dir: str) -> str | None:
    marker = venv_marker_path(venv_dir)
    if not os.path.exists(marker):
        return None
    with open(marker, encoding="utf-8") as handle:
        return handle.read().strip()


def write_venv_marker(venv_dir: str, requirements_path: str) -> None:
    marker = venv_marker_path(venv_dir)
    with open(marker, "w", encoding="utf-8") as handle:
        handle.write(requirements_hash(requirements_path) + "\n")


def venv_marker_matches(venv_dir: str, requirements_path: str) -> bool:
    """True when the venv marker matches the current requirements file."""
    recorded = read_venv_marker(venv_dir)
    if recorded is None:
        return False
    return recorded == requirements_hash(requirements_path)
