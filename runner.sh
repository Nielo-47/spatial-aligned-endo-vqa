#!/usr/bin/env bash
#
# Thin wrapper around the config-driven Python runner (src/experiments/runner.py).
# All grids, stage ids and worker defaults live in src/config.py; this script
# only locates the interpreter and forwards arguments.
#
# Usage:
#   ./runner                        # all stages 01..15
#   ./runner --stages 04 05         # subset
#   ./runner --dry-run              # print planned commands
#   JOBS_TRAIN=4 JOBS_INFER=6 ./runner
#
# Logs are written to logs/<script_name>/<run_id>/.
#
# Env:
#   PY            python interpreter        (default: .venv/bin/python)
#   JOBS_TRAIN    concurrent train units    (default from config)
#   JOBS_INFER    concurrent inference units (default from config)
#   JOBS_IO       concurrent I/O units      (default from config)
#   CUDA_VISIBLE_DEVICES  exported to workers (default: 0)
#
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

PY="${PY:-$REPO_ROOT/.venv/bin/python}"
[[ -x "$PY" ]] || PY="python"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export PYTHONPATH="$REPO_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"

exec "$PY" -m experiments.runner "$@"
