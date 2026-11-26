"""JSONL writer for training diagnostics."""

import json
import os
import secrets
from datetime import datetime, timezone

from observability.counters import TrainingCounters

__all__ = ["Diagnostics", "TrainingCounters", "current_run_id", "new_run_id", "read_training_metrics"]


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def new_run_id() -> str:
    """Return a fresh, sortable, collision-resistant run identifier."""
    return f"{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}-{secrets.token_hex(2)}"


_RUN_ID: str | None = None


def current_run_id() -> str:
    """Return the process-wide run id, creating it on first use."""
    global _RUN_ID
    if _RUN_ID is None:
        _RUN_ID = new_run_id()
    return _RUN_ID


class Diagnostics:
    """Append-only JSONL writer for training events."""

    def __init__(self, path: str | None = None, tags: dict | None = None, run_id: str | None = None):
        self.path = path
        self.tags = dict(tags or {})
        self.run_id = run_id or current_run_id()
        self._f = None
        if path:
            parent = os.path.dirname(os.path.abspath(path))
            os.makedirs(parent, exist_ok=True)
            self._f = open(path, "a", encoding="utf-8")

    @property
    def enabled(self) -> bool:
        """True when records are actually being written to disk."""
        return self._f is not None

    def _emit(self, event: str, *, epoch: int | None = None, step: int | None = None, **fields) -> None:
        if self._f is None:
            return
        record = {
            "ts": _utc_now(),
            "run": self.run_id,
            "event": event,
            "epoch": epoch,
            "step": step,
            "tags": self.tags,
            "fields": fields,
        }
        self._f.write(json.dumps(record, default=str) + "\n")
        self._f.flush()

    def config(self, **fields) -> None:
        """Record the resolved training configuration. Not tied to an epoch or step."""
        self._emit("config", **fields)

    def event(self, kind: str, epoch: int | None = None, step: int | None = None, **fields) -> None:
        """Record a discrete event within an epoch (nonfinite loss/grad, degenerate mask)."""
        self._emit(str(kind).lower(), epoch=epoch, step=step, **fields)

    def epoch_aggregate(self, epoch: int, **fields) -> None:
        """Record the per-epoch aggregate."""
        self._emit("epoch", epoch=epoch, **fields)

    def step_metrics(self, epoch: int, step: int, **fields) -> None:
        """Record optional per-step training metrics."""
        self._emit("step_metrics", epoch=epoch, step=step, **fields)

    def final(self, **fields) -> None:
        """Record end-of-run totals. Not tied to an epoch or step."""
        self._emit("final", **fields)

    def close(self) -> None:
        if self._f is not None:
            self._f.close()
            self._f = None

    def __enter__(self) -> "Diagnostics":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def read_training_metrics(diagnostics_dir: str, tags: dict) -> dict | None:
    """Return the latest ``epoch`` record's fields matching every tag, or None.

    Scans the append-only JSONL files a ``Diagnostics`` writer produced; the
    newest matching record across all files wins.
    """
    if not os.path.isdir(diagnostics_dir):
        return None
    latest = None
    for name in sorted(os.listdir(diagnostics_dir)):
        path = os.path.join(diagnostics_dir, name)
        if not (name.endswith(".jsonl") and os.path.isfile(path)):
            continue
        with open(path, encoding="utf-8") as handle:
            for line in handle:
                record = json.loads(line)
                if record.get("event") != "epoch":
                    continue
                record_tags = record.get("tags", {})
                if all(record_tags.get(key) == value for key, value in tags.items()):
                    latest = record.get("fields", {})
    return latest
