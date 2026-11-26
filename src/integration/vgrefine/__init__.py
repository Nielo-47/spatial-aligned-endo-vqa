"""VGRefine integration package."""

from .assets import setup_assets
from .calibration import calibrate
from .settings import MODEL_LABEL, OUTPUTS_DIR, RESULTS_DIR, METRICS_DIR
from ..stage import prepare_with_lock
from .wrapper import get_wrapper

_CACHE: dict = {}


def prepare(limit=None):
    from utils import system_limit

    if limit is None:
        limit = system_limit()

    def _prepare():
        setup_assets()
        calibrate()

    prepare_with_lock(OUTPUTS_DIR, _prepare)


__all__ = [
    "MODEL_LABEL",
    "OUTPUTS_DIR",
    "RESULTS_DIR",
    "METRICS_DIR",
    "prepare",
    "get_wrapper",
    "setup_assets",
    "calibrate",
]
