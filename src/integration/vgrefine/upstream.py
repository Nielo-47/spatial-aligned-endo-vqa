"""Upstream VGRefine repository access."""

import sys

from utils import ensure_repo

from .settings import THEIR_REPO, THEIR_REPO_URL


def ensure_upstream_repo() -> None:
    ensure_repo(THEIR_REPO, THEIR_REPO_URL, "measure_attention.py", "Medical-MLLMs-Fail")


def load_upstream_modules():
    ensure_upstream_repo()
    if THEIR_REPO not in sys.path:
        sys.path.insert(0, THEIR_REPO)
    import eval_utils
    import measure_attention
    import measure_attention_head

    return measure_attention, measure_attention_head, eval_utils
