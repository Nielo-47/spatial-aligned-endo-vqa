"""Standard-library logging for experiment status and failures."""

from __future__ import annotations

import logging
import os
import sys
import threading
import time
from datetime import datetime, timezone
from typing import TextIO

from config import paths
from observability.diagnostics import current_run_id

__all__ = ["configure_logging", "get_logger"]

_LOGGER_NAME = "endoscopy"
_HANDLER_MARKER = "_endoscopy_handler"

_tee_state: dict | None = None


class _UtcFormatter(logging.Formatter):
    converter = time.gmtime


class _Tee:
    """Duplicate writes to a console stream and a log file."""

    def __init__(self, stream: TextIO, handle: TextIO, lock: threading.Lock):
        self._stream = stream
        self._handle = handle
        self._lock = lock

    def write(self, data: str) -> int:
        if not data:
            return 0
        with self._lock:
            self._stream.write(data)
            self._handle.write(data)
            self._stream.flush()
            self._handle.flush()
        return len(data)

    def writelines(self, lines) -> None:
        for line in lines:
            self.write(line)

    def flush(self) -> None:
        with self._lock:
            self._stream.flush()
            self._handle.flush()

    def __getattr__(self, name: str):
        return getattr(self._stream, name)


def _script_name() -> str:
    argv0 = sys.argv[0] if sys.argv else ""
    stem = os.path.splitext(os.path.basename(argv0))[0]
    return stem or "python"


def _remove_tee() -> None:
    global _tee_state
    if _tee_state is None:
        return
    sys.stdout = _tee_state["stdout"]
    sys.stderr = _tee_state["stderr"]
    _tee_state["handle"].close()
    _tee_state = None


def _install_tee(path: str, script_name: str, run_id: str) -> None:
    global _tee_state
    if _tee_state is not None and _tee_state["path"] == path:
        return
    _remove_tee()

    os.makedirs(os.path.dirname(path), exist_ok=True)
    handle = open(path, "a", encoding="utf-8", buffering=1)
    started = datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")
    handle.write(f"# {script_name} run {run_id} started {started}\n")
    handle.write(f"# argv: {' '.join(sys.argv)}\n\n")
    handle.flush()

    lock = threading.Lock()
    stdout = sys.stdout
    stderr = sys.stderr
    sys.stdout = _Tee(stdout, handle, lock)
    sys.stderr = _Tee(stderr, handle, lock)
    _tee_state = {
        "path": path,
        "stdout": stdout,
        "stderr": stderr,
        "handle": handle,
    }


def get_logger(name: str | None = None) -> logging.Logger:
    """Return a logger in the project namespace."""
    return logging.getLogger(f"{_LOGGER_NAME}.{name}" if name else _LOGGER_NAME)


def configure_logging(
    *,
    log_path: str | None = None,
    level: int | str = logging.INFO,
    console: bool = True,
    stream: TextIO | None = None,
    run_id: str | None = None,
    script_name: str | None = None,
    tee: bool | None = None,
) -> logging.Logger:
    """Configure project logging and return the project logger.

    When ``log_path`` is omitted, output is written to
    ``logs/<script_name>/<run_id>/<script_name>.log`` (unless
    ``ENDOSCOPY_LOG_FILE`` is set by the parallel runner, which already
    redirects the process output).

    Only handlers created by this function are replaced on reconfiguration.
    The root logger and third-party logger settings are left untouched.
    """
    logger = logging.getLogger(_LOGGER_NAME)
    logger.setLevel(level)
    logger.propagate = False

    script = script_name or _script_name()
    resolved_run_id = run_id or current_run_id()
    desired_file = os.path.abspath(log_path) if log_path else None

    if desired_file is None:
        if os.environ.get("ENDOSCOPY_LOG_FILE"):
            tee = False
        else:
            tee = True if tee is None else tee
            if tee:
                log_dir = os.environ.get("ENDOSCOPY_LOG_RUN_DIR") or os.path.join(
                    paths.LOGS_DIR, script, resolved_run_id
                )
                desired_file = os.path.join(log_dir, f"{script}.log")
    elif tee is None:
        tee = False

    for handler in list(logger.handlers):
        destination = getattr(handler, _HANDLER_MARKER, None)
        if destination == "console" or destination == "file":
            logger.removeHandler(handler)
            handler.close()

    formatter = _UtcFormatter(
        fmt=f"%(asctime)s.%(msecs)03dZ [{resolved_run_id}] %(levelname)s %(name)s: %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S",
    )

    if desired_file and tee:
        _install_tee(desired_file, script, resolved_run_id)

    if console:
        console_handler = logging.StreamHandler(stream or sys.stderr)
        setattr(console_handler, _HANDLER_MARKER, "console")
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)

    if desired_file and not tee:
        os.makedirs(os.path.dirname(desired_file), exist_ok=True)
        file_handler = logging.FileHandler(desired_file, encoding="utf-8")
        setattr(file_handler, _HANDLER_MARKER, "file")
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger
