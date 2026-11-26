"""Process-wide noise suppression for training and evaluation runs.

Third-party stacks (transformers, torch, BERTScore) are chatty on stderr, which
buries the epoch lines this repo actually cares about. Silencing happens once,
here, rather than being re-derived at each call site.
"""

import os
import warnings

from transformers import logging as transformers_logging

__all__ = ["configure_environment"]


def configure_environment() -> None:
    """Silence third-party noise and set the allocator config.

    Call once per script, before any model work.
    """
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    warnings.filterwarnings("ignore", category=UserWarning)
    warnings.filterwarnings("ignore", category=FutureWarning)
    transformers_logging.set_verbosity_error()
    transformers_logging.disable_progress_bar()