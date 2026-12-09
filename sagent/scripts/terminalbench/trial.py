"""One trial: an agent solves a task in its sandbox, then the task's verifier grades it.

A trial's directory holds everything it made:

- ``logs/agent/``: the agent's own logs (``/logs/agent`` in the sandbox).
- ``overlay/upper/``: every file the agent changed in the image.
- ``artifacts/``: the task's declared artifacts, at their absolute paths, and
  ``logs/artifacts`` (``/logs/artifacts``), as Harbor collects them.
- ``logs/verifier/``: what the verifier wrote, ``reward.txt`` or ``reward.json``.
- ``solve.json`` and ``grade.json``: what each step measured. A step whose
  file exists is done, so rerunning resumes; a solve cut short starts over.

Grading follows Harbor's separate-verifier mode: a fresh sandbox over the
verifier image, with the artifacts laid over it, runs ``/tests/test.sh``.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING

import math
import os
import shlex
import time

from treekle import json_dumps, json_loads, to_plain

from sagent.scripts.terminalbench.image import config, image_files
from sagent.scripts.terminalbench.process import Exit, Runner
from sagent.scripts.terminalbench.sandbox import (
    Bind,
    Launcher,
    Spec,
    command,
    mounted,
    owned_dir,
    remove,
)


if TYPE_CHECKING:
    from collections.abc import Callable

    from sagent.scripts.terminalbench.agents import Agent
    from sagent.scripts.terminalbench.task import Task


__all__ = ["Grade", "Host", "Solve", "grade", "graded", "solve", "solved"]


@dataclass(frozen=True, slots=True, kw_only=True)
class Host:
    """Where trials run: the images, the launcher, and how commands are run."""

    images: Path
    using: Launcher
    run: Runner
    nice: int = 0


@dataclass(frozen=True, slots=True, kw_only=True)
class Solve:
    """What one solve measured."""

    exit_code: int
    timed_out: bool
    wall_sec: float
    """The agent's own run, its setup excluded."""

    setup_exit_code: int = 0


@dataclass(frozen=True, slots=True, kw_only=True)
class Grade:
    """What the verifier gave one trial."""

    rewards: dict[str, float] = field(default_factory=dict[str, float])
    exit_code: int
    wall_sec: float
    error: str = ""


def solve(
    task: Task,
    agent: Callable[[Path], Agent],
    *,
    trial: Path,
    host: Host,
    cap_sec: float,
) -> Solve:
    """Have an agent solve ``task`` in a fresh sandbox; keep what it changed.

    Args:
      task: What is solved.
      agent: Makes the agent, given a private directory for its inputs.
      trial: The trial's directory; anything there from an unfinished solve
        is removed first.
      host: Where the images are and how the sandbox is launched.
      cap_sec: The most agent time any task gets; a task's own limit below it
        stands. Running out of either is the same timeout.

    Returns:
      solve: What it measured, also written to ``solve.json``; a trial that
        already has one is not run again.

    """
    done = solved(trial)
    if done is not None:
        return done
    remove(trial, using=host.using, run=host.run)
    _ = owned_dir(trial)
    logs = trial / "logs" / "agent"
    for directory in (logs, trial / "logs" / "artifacts", trial / "artifacts"):
        directory.mkdir(parents=True)
    made = agent(_scratch(trial))
    squashfs, kept = image_files(task, "environment", root=host.images)
    image = config(kept)
    with mounted(squashfs, run=host.run) as lower:
        base = Spec(
            layers=(*made.layers, lower),
            upper=trial / "overlay" / "upper",
            work=trial / "overlay" / "work",
            argv=_shell(made.run),
            workdir=image.workdir,
            env={**image.env, **made.env},
            binds=(
                Bind(source=logs, target="/logs/agent", writable=True),
                Bind(
                    source=trial / "logs" / "artifacts",
                    target="/logs/artifacts",
                    writable=True,
                ),
                *made.binds,
            ),
            network=task.agent_network,
            entrypoint=image.entrypoint,
            cpus=task.agent_cpus,
        )
        setup = Exit(code=0)
        if made.setup:
            setup = _sandboxed(
                replace(
                    base,
                    argv=_shell(made.setup),
                    output=logs / "setup.txt",
                    timeout_sec=1800.0,
                ),
                host=host,
                trial=trial,
            )
        started = time.monotonic()
        ended = _sandboxed(
            replace(
                base,
                output=logs / "stdout.txt",
                timeout_sec=min(task.agent_timeout_sec, cap_sec),
                stdin=task.instruction,
            ),
            host=host,
            trial=trial,
        )
        wall_sec = time.monotonic() - started
        _collect(task, base, host=host, trial=trial)
    result = Solve(
        exit_code=ended.code,
        timed_out=ended.timed_out,
        wall_sec=wall_sec,
        setup_exit_code=setup.code,
    )
    _ = (trial / "solve.json").write_bytes(
        json_dumps(to_plain(result, target=Solve)).encode(),
    )
    return result


def grade(task: Task, *, trial: Path, host: Host) -> Grade:
    """Run ``task``'s verifier over the trial's artifacts; return its rewards.

    Args:
      task: Whose verifier.
      trial: A solved trial's directory.
      host: Where the images are and how the sandbox is launched.

    Returns:
      grade: The rewards and how the verifier ended, also written to
        ``grade.json``; a trial already graded is not graded again.

    Raises:
      FileNotFoundError: The trial was never solved.

    """
    done = graded(trial)
    if done is not None:
        return done
    if solved(trial) is None:
        raise FileNotFoundError(f"{trial} has no solve.json")
    verifier = trial / "logs" / "verifier"
    for made in (verifier, trial / "grade"):
        remove(made, using=host.using, run=host.run)
    verifier.mkdir()
    squashfs, kept = image_files(task, "verifier", root=host.images)
    image = config(kept)
    started = time.monotonic()
    with mounted(squashfs, run=host.run) as lower:
        spec = Spec(
            layers=(trial / "artifacts", lower),
            upper=trial / "grade" / "upper",
            work=trial / "grade" / "work",
            # As Harbor's verifier runs it: chmod as root, then the script.
            argv=(
                "/bin/bash",
                "-c",
                (
                    "chmod +x /tests/test.sh;"
                    " (/tests/test.sh) > /logs/verifier/test-stdout.txt 2>&1"
                ),
            ),
            workdir=image.workdir,
            env={**image.env, **task.verifier_env},
            binds=(Bind(source=verifier, target="/logs/verifier", writable=True),),
            network=task.verifier_network,
            entrypoint=image.entrypoint,
            cpus=task.verifier_cpus,
            timeout_sec=task.verifier_timeout_sec,
            output=trial / "grade.log",
        )
        ended = _sandboxed(spec, host=host, trial=trial)
    rewards, error = _rewards(verifier)
    result = Grade(
        rewards=rewards,
        exit_code=ended.code,
        wall_sec=time.monotonic() - started,
        error="verifier timed out" if ended.timed_out else error,
    )
    _ = (trial / "grade.json").write_bytes(
        json_dumps(to_plain(result, target=Grade)).encode(),
    )
    return result


def solved(trial: Path) -> Solve | None:
    """Return the trial's solve, or ``None`` before it finished."""
    path = trial / "solve.json"
    return json_loads(path.read_bytes().decode(), Solve) if path.exists() else None


def graded(trial: Path) -> Grade | None:
    """Return the trial's grade, or ``None`` before it was graded."""
    path = trial / "grade.json"
    return json_loads(path.read_bytes().decode(), Grade) if path.exists() else None


# Bash runs a script that lacks a ``#!`` line as bash; sh would run it as sh.
def _shell(script: str) -> tuple[str, ...]:
    """Return argv running ``script`` in bash, as Harbor's ``exec`` does, else in sh."""
    choose = 'command -v bash >/dev/null && exec bash -c "$1"; exec sh -c "$1"'
    return ("/bin/sh", "-c", choose, "sh", script)


def _sandboxed(spec: Spec, *, host: Host, trial: Path) -> Exit:
    scratch = _scratch(trial)
    return host.run(command(spec, using=host.using, scratch=scratch, nice=host.nice))


def _scratch(trial: Path) -> Path:
    scratch = trial / "scratch"
    scratch.mkdir(parents=True, exist_ok=True)
    return scratch


# Harbor copies each artifact into the verifier's filesystem at its own path, owned
# by root; here the copies form a tree laid over the verifier image. A directory
# artifact replaces the image's directory, so it is marked opaque to the overlay.
def _collect(task: Task, base: Spec, *, host: Host, trial: Path) -> None:
    """Copy the declared artifacts out of the agent's filesystem into ``artifacts/``."""
    tree = trial / "artifacts"
    copy = " ".join(
        f'if [ -e {q} ]; then mkdir -p "/collect$(dirname {q})"'
        f' && cp -a {q} "/collect"{q} && chown -R 0:0 "/collect"{q}; fi;'
        for q in map(shlex.quote, [*task.artifacts, "/logs/artifacts"])
    )
    spec = replace(
        base,
        argv=("/bin/sh", "-c", copy),
        binds=(*base.binds, Bind(source=tree, target="/collect", writable=True)),
        network=False,
        entrypoint=(),
        output=trial / "logs" / "agent" / "collect.txt",
        timeout_sec=600.0,
    )
    _ = _sandboxed(spec, host=host, trial=trial)
    for path in [*task.artifacts, "/logs/artifacts"]:
        target = tree / path.lstrip("/")
        if target.is_dir() and not target.is_symlink():
            os.setxattr(target, "user.overlay.opaque", b"y")


def _rewards(verifier: Path) -> tuple[dict[str, float], str]:
    """Return the verifier's rewards, as Harbor reads them, and an error if none."""
    as_json, as_text = verifier / "reward.json", verifier / "reward.txt"
    try:
        if as_json.exists():
            found = json_loads(as_json.read_bytes().decode(), dict[str, float])
        elif as_text.exists():
            found = {"reward": float(as_text.read_bytes().decode())}
        else:
            return {}, "no reward file"
    except ValueError as error:
        return {}, f"unreadable reward: {error}"
    if not all(math.isfinite(v) for v in found.values()):
        return {}, "non-finite reward"
    return found, ""
