"""Florence-2 MT integration package."""

from .model import get_wrapper
from .runtime import prepare as _prepare_runtime, reexec_in_venv, setup
from .settings import MODEL_LABEL, OUTPUTS_DIR, RESULTS_DIR, METRICS_DIR


def prepare(limit=None):
    _prepare_runtime(OUTPUTS_DIR)


__all__ = [
    "MODEL_LABEL",
    "OUTPUTS_DIR",
    "RESULTS_DIR",
    "METRICS_DIR",
    "prepare",
    "get_wrapper",
    "setup",
    "reexec_in_venv",
]
