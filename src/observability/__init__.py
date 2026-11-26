"""Observability: structured training diagnostics and process-wide noise control.

Named ``observability`` rather than ``logging`` deliberately. ``src`` sits at
``sys.path[0]`` while the stdlib sits further down the path, so a package called
``src/logging`` would shadow the stdlib module for every ``import logging`` in
the process -- including the several hundred inside torch, transformers and
peft.
"""

from observability.counters import TrainingCounters
from observability.diagnostics import Diagnostics, current_run_id, new_run_id, read_training_metrics
from observability.env import configure_environment
from observability.logging import configure_logging, get_logger

__all__ = [
    "Diagnostics",
    "TrainingCounters",
    "configure_environment",
    "configure_logging",
    "current_run_id",
    "get_logger",
    "new_run_id",
    "read_training_metrics",
]
