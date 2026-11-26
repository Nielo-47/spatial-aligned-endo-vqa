"""Config-driven parallel driver for the pipeline stage scripts.

Usage (normally via ./runner):

    python -m experiments.runner [--stages 04 05 ...] [--jobs-train N] [--jobs-infer N]

Each stage contributes a list of units; every unit is a sibling process invoking
its own script with the unit's flags. At most ``jobs`` processes run at once. Any
unit may skip itself (the scripts are resumable), and a non-zero exit is recorded
but does not abort the remaining units. After a stage's units finish, its
``--finalize`` step runs once, serially.

Logs are written to ``logs/<stage>/<run_id>/<unit>.log``; the runner's own
output goes to ``logs/runner/<run_id>/runner.log``.
"""

import argparse
import os
import subprocess
import sys
import time

from config import JOBS_INFER, JOBS_IO, JOBS_TRAIN, PIPELINE_STAGES, paths
from experiments.registry import STAGES
from experiments.stage import Stage, render_unit_args
from observability import configure_logging, current_run_id


def _log_name(unit: dict) -> str:
    suffix = "_".join(f"{k}-{v}" for k, v in unit.items())
    return f"{suffix}.log"


def _child_env(env: dict, log_dir: str, name: str) -> dict:
    child = dict(env)
    child["ENDOSCOPY_LOG_RUN_DIR"] = log_dir
    child["ENDOSCOPY_LOG_FILE"] = os.path.join(log_dir, name)
    return child


def _print_log_tail(path: str, lines: int = 25) -> None:
    try:
        with open(path, encoding="utf-8", errors="replace") as handle:
            tail = handle.readlines()[-lines:]
    except OSError:
        return
    if not tail:
        return
    print(f"      --- tail of {os.path.basename(path)} ---", flush=True)
    for line in tail:
        print(f"      {line.rstrip()}", flush=True)


def _stage_jobs(
    stage: Stage, jobs_train: int | None, jobs_infer: int | None, jobs_io: int | None
) -> int:
    if stage.jobs == "infer":
        return jobs_infer or int(os.environ.get("JOBS_INFER", JOBS_INFER))
    if stage.jobs == "io":
        return jobs_io or int(os.environ.get("JOBS_IO", JOBS_IO))
    return jobs_train or int(os.environ.get("JOBS_TRAIN", JOBS_TRAIN))


def _stage_python(stage: Stage, default: str) -> str:
    """Resolve the interpreter used for a stage's units and finalization."""
    if not stage.python:
        return default
    path = stage.python
    if not os.path.isabs(path):
        path = os.path.join(paths.ROOT, path)
    return path


def _run_pool(commands: list[tuple[list[str], str]], limit: int, log_dir: str, env: dict):
    """Run commands with at most ``limit`` concurrent; return list of failures."""
    pending = list(commands)
    running: list[tuple[subprocess.Popen, object, str]] = []
    failures: list[tuple[str, int]] = []

    while pending or running:
        while pending and len(running) < limit:
            cmd, name = pending.pop(0)
            log_path = os.path.join(log_dir, name)
            handle = open(log_path, "w")
            handle.write(f"$ {' '.join(cmd)}\n\n")
            handle.flush()
            proc = subprocess.Popen(
                cmd,
                stdout=handle,
                stderr=subprocess.STDOUT,
                env=_child_env(env, log_dir, name),
            )
            running.append((proc, handle, name))
            print(f"  [start] {name} (pid {proc.pid})", flush=True)

        time.sleep(1)
        still_running = []
        for proc, handle, name in running:
            code = proc.poll()
            if code is None:
                still_running.append((proc, handle, name))
                continue
            handle.close()
            if code == 0:
                print(f"  [done ] {name}", flush=True)
            else:
                print(f"  [FAIL ] {name} (exit {code})", flush=True)
                failures.append((name, code))
        running = still_running

    return failures


def _run_stage(
    stage: Stage, python: str, jobs: int, log_dir: str, env: dict, dry_run: bool
) -> list[tuple[str, int]]:
    script_path = os.path.join(paths.ROOT, stage.script)
    unit_python = _stage_python(stage, python)
    units = stage.units()
    commands = []
    for unit in units:
        cmd = [unit_python, script_path, *render_unit_args(stage, unit)]
        commands.append((cmd, _log_name(unit)))

    print(f"\n=== Stage {stage.id}: {len(commands)} units, jobs={jobs} ===", flush=True)
    if stage.python:
        print(f"  [python] setup={python} units={unit_python}", flush=True)

    # Setup always runs on the runner's interpreter: that is what lets a stage
    # bootstrap a dedicated venv before its units switch interpreters.
    setup_cmd = [python, script_path, "--setup"]
    if stage.prepare:
        if dry_run:
            print(f"  [dry] {stage.id} setup: {' '.join(setup_cmd)}")
        else:
            print(f"  [setup] {stage.id}", flush=True)
            paths.ensure_dirs(log_dir)
            log_name = "setup.log"
            log_path = os.path.join(log_dir, log_name)
            with open(log_path, "w") as handle:
                handle.write(f"$ {' '.join(setup_cmd)}\n\n")
                handle.flush()
                result = subprocess.run(
                    setup_cmd,
                    stdout=handle,
                    stderr=subprocess.STDOUT,
                    env=_child_env(env, log_dir, log_name),
                )
            if result.returncode != 0:
                print(f"  [FAIL ] {stage.id} setup (exit {result.returncode})", flush=True)
                _print_log_tail(log_path)
                return [("setup.log", result.returncode)]

    if not dry_run and stage.python and not os.access(unit_python, os.X_OK):
        print(
            f"  [FAIL ] {stage.id} unit interpreter missing after setup: {unit_python}",
            flush=True,
        )
        return [(f"{stage.id}_python", 1)]

    if dry_run:
        for cmd, name in commands:
            print(f"  [dry] {name}: {' '.join(cmd)}")
        return []

    paths.ensure_dirs(log_dir)
    failures = _run_pool(commands, jobs, log_dir, env)
    if failures:
        print(f"  {len(failures)} unit(s) failed in stage {stage.id}:", flush=True)
        for name, code in failures:
            print(f"    {name} -> exit {code}")
            _print_log_tail(os.path.join(log_dir, name))

    if stage.finalize:
        print(f"  [finalize] {stage.id}", flush=True)
        finalize_cmd = [unit_python, script_path, "--finalize"]
        log_name = "finalize.log"
        log_path = os.path.join(log_dir, log_name)
        with open(log_path, "w") as handle:
            handle.write(f"$ {' '.join(finalize_cmd)}\n\n")
            handle.flush()
            result = subprocess.run(
                finalize_cmd,
                stdout=handle,
                stderr=subprocess.STDOUT,
                env=_child_env(env, log_dir, log_name),
            )
        if result.returncode != 0:
            print(f"  [FAIL ] {stage.id} finalize (exit {result.returncode})")
        else:
            print(f"  [done ] {stage.id} finalize")

    return failures


def _parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the pipeline stages in parallel.")
    parser.add_argument(
        "--stages",
        nargs="+",
        default=None,
        help=f"stage ids to run (default: {list(PIPELINE_STAGES)})",
    )
    parser.add_argument("--jobs-train", type=int, default=None, help=f"train stage worker count (default {JOBS_TRAIN})")
    parser.add_argument("--jobs-infer", type=int, default=None, help=f"inference stage worker count (default {JOBS_INFER})")
    parser.add_argument("--jobs-io", type=int, default=None, help=f"I/O stage worker count (default {JOBS_IO})")
    parser.add_argument("--log-dir", default=paths.LOGS_DIR, help="root directory for per-script run logs")
    parser.add_argument("--run-id", default=None, help="run identifier (default: generated)")
    parser.add_argument("--dry-run", action="store_true", help="print the planned commands and exit")
    return parser.parse_args(argv)


def main(argv=None) -> None:
    args = _parse_args(argv)

    stage_ids = args.stages or list(PIPELINE_STAGES)
    unknown = [sid for sid in stage_ids if sid not in STAGES]
    if unknown:
        raise SystemExit(f"unknown stage id(s): {unknown}; known: {sorted(STAGES)}")

    run_id = args.run_id or current_run_id()
    runner_log_dir = os.path.join(args.log_dir, "runner", run_id)
    configure_logging(
        log_path=os.path.join(runner_log_dir, "runner.log"),
        tee=True,
        script_name="runner",
        run_id=run_id,
    )

    env = dict(os.environ)
    env.setdefault("CUDA_VISIBLE_DEVICES", "0")
    env.setdefault("PYTHONUNBUFFERED", "1")
    env.setdefault("PYTHONFAULTHANDLER", "1")
    python = sys.executable

    print(f"Runner: stages={stage_ids} python={python} cuda={env['CUDA_VISIBLE_DEVICES']}")
    print(f"Logs: {args.log_dir}/<script_name>/{run_id}/")
    start = time.time()
    all_failures: list[tuple[str, int]] = []
    for sid in stage_ids:
        stage = STAGES[sid]
        stage_log_dir = os.path.join(args.log_dir, stage.id, run_id)
        jobs = _stage_jobs(stage, args.jobs_train, args.jobs_infer, args.jobs_io)
        for name, code in _run_stage(stage, python, jobs, stage_log_dir, env, args.dry_run):
            all_failures.append((f"{stage.id}/{name}", code))

    if all_failures:
        print(f"\n{len(all_failures)} unit(s) failed:", flush=True)
        for name, code in all_failures:
            print(f"  {name} -> exit {code}")
        paths.ensure_dirs(runner_log_dir)
        failures_path = os.path.join(runner_log_dir, "failures.txt")
        with open(failures_path, "w", encoding="utf-8") as handle:
            for name, code in all_failures:
                handle.write(f"{name}\texit={code}\n")
        print(f"Failure summary written to {failures_path}")

    print(f"\nRunner finished in {time.time() - start:.1f}s")


if __name__ == "__main__":
    main()
