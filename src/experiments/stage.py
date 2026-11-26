"""Shared sharding plumbing for the pipeline stage scripts.

A :class:`Stage` declares the CLI flags that identify a single unit of work.
``sharded_main`` uses that declaration to parse args and dispatch either to one
unit (when flags are supplied) or to a serial ``run_full`` fallback.
"""

import argparse
from dataclasses import dataclass
from typing import Callable


@dataclass(frozen=True)
class Flag:
    dest: str
    type: type = str
    help: str = ""


@dataclass(frozen=True)
class Stage:
    id: str
    script: str
    flags: tuple[Flag, ...]
    units: Callable[[], list[dict]]
    jobs: str = "train"
    finalize: bool = True
    # True when the script exposes a one-time `--setup` step (setup/calibrate/
    # train/extract). The runner runs it serially before the unit pool so
    # parallel units never race on shared artifacts.
    prepare: bool = False
    # Optional interpreter for units/finalization, relative to paths.ROOT (or
    # absolute). The runner keeps running `--setup` with its own interpreter so
    # the stage can bootstrap the environment, then validates this interpreter
    # before launching the unit pool.
    python: str | None = None


def cli_name(dest: str) -> str:
    return "--" + dest.replace("_", "-")


def render_unit_args(stage: Stage, unit: dict) -> list[str]:
    """Render one unit dict as CLI args for ``stage.script``."""
    out: list[str] = []
    for flag in stage.flags:
        if flag.dest not in unit:
            continue
        value = unit[flag.dest]
        if flag.type is bool:
            if value:
                out.append(cli_name(flag.dest))
        else:
            out += [cli_name(flag.dest), str(value)]
    return out


def _is_set(value: object) -> bool:
    if isinstance(value, bool):
        return value
    return value is not None


def _validate_selection(stage: Stage, args: argparse.Namespace) -> None:
    required = [f.dest for f in stage.flags if f.type is not bool]
    missing = [d for d in required if getattr(args, d) is None]
    if missing and len(missing) != len(required):
        raise SystemExit(
            "these flags must be provided together: "
            + ", ".join(cli_name(d) for d in required)
        )


def sharded_main(
    stage: Stage,
    *,
    run_unit: Callable[..., None],
    finalize: Callable[[], None] | None = None,
    run_full: Callable[[], None] | None = None,
    prepare: Callable[[], None] | None = None,
) -> None:
    parser = argparse.ArgumentParser(description=f"{stage.id} stage — shardable.")
    for flag in stage.flags:
        name = cli_name(flag.dest)
        if flag.type is bool:
            parser.add_argument(name, dest=flag.dest, action="store_true", help=flag.help)
        else:
            parser.add_argument(name, dest=flag.dest, type=flag.type, default=None, help=flag.help)
    if finalize is not None:
        parser.add_argument(
            "--finalize",
            action="store_true",
            help="rebuild aggregates from disk without running units",
        )
    if prepare is not None:
        parser.add_argument(
            "--setup",
            action="store_true",
            help="run this stage's one-time preparation (setup/calibrate/train/extract) and exit",
        )

    args = parser.parse_args()

    if finalize is not None and args.finalize:
        finalize()
        return

    if prepare is not None and args.setup:
        prepare()
        return

    if any(_is_set(getattr(args, f.dest)) for f in stage.flags):
        _validate_selection(stage, args)
        run_unit(**{f.dest: getattr(args, f.dest) for f in stage.flags})
        return

    if run_full is None:
        parser.error("no unit flags were provided")
    run_full()
