"""One trial: an agent solves a task in its services' pod, then the task's verifier grades it.

The task's services start in one pod (``pod``), ``main`` among them, and live
until the trial's artifacts are collected; the agent's setup and run are
commands in ``main``, as Harbor's ``docker exec`` runs them. A trial's
directory holds everything it made:

- ``logs/agent/``: the agent's own logs (``/logs/agent`` in ``main``).
- ``overlay/upper/``: every file the agent changed in ``main``'s image;
  ``services/<name>/upper/`` the same for another service.
- ``artifacts/``: the task's declared artifacts, at their absolute paths, and
  ``logs/artifacts`` (``/logs/artifacts``), as Harbor collects them.
- ``logs/verifier/``: what the verifier wrote, ``reward.txt`` or ``reward.json``.
- ``scratch/pod/<service>/output.txt``: each service's own output.
- ``solve.json`` and ``grade.json``: what each step measured. A step whose
  file exists is done, so rerunning resumes; a solve cut short starts over.

Grading follows Harbor's separate-verifier mode: a fresh pod runs the verifier
image, the artifacts are put in it as Harbor uploads them, then it runs
``/tests/test.sh``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

import math
import time

from treekle import json_dumps, json_loads, to_plain

from sagent.scripts.terminalbench.image import config, image_files
from sagent.scripts.terminalbench.pod import running
from sagent.scripts.terminalbench.process import Exit
from sagent.scripts.terminalbench.sandbox import Bind, Spec, owned_dir, remove
from sagent.scripts.terminalbench.task import Artifact, Service


if TYPE_CHECKING:
    from collections.abc import Callable

    from sagent.scripts.terminalbench.agents import Agent
    from sagent.scripts.terminalbench.pod import Host, Pod
    from sagent.scripts.terminalbench.task import Task


__all__ = ["Grade", "Solve", "grade", "graded", "pods", "solve", "solved"]


@dataclass(frozen=True, slots=True, kw_only=True)
class Solve:
    """What one solve measured."""

    exit_code: int
    timed_out: bool
    wall_sec: float
    """The agent's own run, its setup excluded."""

    setup_exit_code: int = 0
    patches: tuple[str, ...] = ()
    """The build patches of the task's images: deviations from upstream."""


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
    """Have an agent solve ``task`` in a fresh pod; keep what it changed.

    Args:
      task: What is solved.
      agent: Makes the agent, given a private directory for its inputs.
      trial: The trial's directory; anything there from an unfinished solve
        is removed first.
      host: Where the images are and how commands run.
      cap_sec: The most agent time any task gets; a task's own limit below it
        stands. Running out of either is the same timeout.

    Returns:
      solve: What it measured, also written to ``solve.json``; a trial that
        already has one is not run again.

    Raises:
      RuntimeError: A service failed to start, or to become healthy.

    """
    done = solved(trial)
    if done is not None:
        return done
    remove(trial, run=host.run)
    _ = owned_dir(trial)
    logs = trial / "logs" / "agent"
    for directory in (logs, trial / "logs" / "artifacts", trial / "artifacts"):
        directory.mkdir(parents=True)
    made = agent(_scratch(trial))
    services = [
        (s, _solving(task, s, made=made, trial=trial, host=host)) for s in task.services
    ]
    with running(
        services,
        host=host,
        scratch=pods(trial)[0],
        network=task.agent_network,
    ) as pod:
        if task.healthcheck is not None:
            pod.healthy("main", task.healthcheck, since=host.clock())
        env = {**services[0][1].env, **made.env}
        setup = Exit(code=0)
        if made.setup:
            setup = pod.exec(
                "main",
                _shell(made.setup),
                env=env,
                output=logs / "setup.txt",
                timeout_sec=1800.0,
            )
        started = time.monotonic()
        ended = pod.exec(
            "main",
            _shell(made.run),
            env=env,
            stdin=task.instruction if made.reads_task else "",
            output=logs / "stdout.txt",
            timeout_sec=min(task.agent_timeout_sec, cap_sec),
        )
        wall_sec = time.monotonic() - started
        _collect(task, pod, trial=trial)
    result = Solve(
        exit_code=ended.code,
        timed_out=ended.timed_out,
        wall_sec=wall_sec,
        setup_exit_code=setup.code,
        patches=tuple(p.name for p in task.patches),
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
      host: Where the images are and how commands run.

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
        remove(made, run=host.run)
    verifier.mkdir()
    # Harbor empties the verifier's log directory and makes it everyone's.
    verifier.chmod(0o777)
    # Harbor's verifier environment is a compose project of one service, main.
    service = Service(
        name="main",
        image=task.verifier,
        command=("sh", "-c", "sleep infinity"),
        env=task.verifier_env,
        cpus=task.verifier_cpus,
    )
    started = time.monotonic()
    spec = _spec(
        task,
        service,
        work=trial / "grade",
        host=host,
        image="verifier",
        binds=(Bind(source=verifier, target="/logs/verifier", writable=True),),
    )
    with running(
        [(service, spec)],
        host=host,
        scratch=pods(trial)[1],
        network=task.verifier_network,
    ) as pod:
        for artifact in _declared(task):
            found = trial / "artifacts" / artifact.source.strip("/")
            if found.exists() or found.is_symlink():
                _ = pod.place(
                    "main",
                    found,
                    target=artifact.source,
                    output=trial / "grade.log",
                )
        # As Harbor's verifier runs it: chmod as root, then the script.
        ended = pod.exec(
            "main",
            (
                "/bin/bash",
                "-c",
                (
                    "chmod +x /tests/test.sh;"
                    " (/tests/test.sh) > /logs/verifier/test-stdout.txt 2>&1"
                ),
            ),
            output=trial / "grade.log",
            timeout_sec=task.verifier_timeout_sec,
        )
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


def pods(trial: Path) -> tuple[Path, Path]:
    """Return the directories of the trial's two pods: the solve's, then the grade's."""
    return trial / "scratch" / "pod", trial / "grade" / "pod"


def _scratch(trial: Path) -> Path:
    scratch = trial / "scratch"
    scratch.mkdir(parents=True, exist_ok=True)
    return scratch


def _declared(task: Task) -> list[Artifact]:
    """Return the task's artifacts and, unless it declares it, ``/logs/artifacts``."""
    convention = Artifact(source="/logs/artifacts")
    given = any(
        Path(a.source) == Path(convention.source)
        for a in task.artifacts
        if a.service == "main"
    )
    return [*(() if given else (convention,)), *task.artifacts]


# As Harbor does: ``main``'s hooks and artifacts first, then, with ``main`` stopped so
# nothing the agent left running interferes, the other services'.
def _collect(task: Task, pod: Pod, *, trial: Path) -> None:
    """Run the collect hooks and copy the declared artifacts into ``artifacts/``."""
    tree = trial / "artifacts"
    log = trial / "logs" / "agent" / "collect.txt"
    declared = _declared(task)
    sidecars = {a.service for a in declared} | {h.service for h in task.hooks}
    for phase in ("main", "other"):
        if phase == "other":
            if sidecars <= {"main"}:
                return
            pod.stop("main")
        for hook in task.hooks:
            if (hook.service == "main") == (phase == "main"):
                # Harbor runs main's commands in bash, a sidecar's in sh.
                shell = "bash" if hook.service == "main" else "sh"
                _ = pod.exec(
                    hook.service,
                    (shell, "-c", hook.command),
                    output=log,
                    timeout_sec=hook.timeout_sec,
                )
        for artifact in declared:
            if (artifact.service == "main") == (phase == "main"):
                _ = pod.copy(
                    artifact.service,
                    artifact.source,
                    tree=tree,
                    exclude=artifact.exclude,
                    output=log,
                )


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


def _solving(
    task: Task,
    service: Service,
    *,
    made: Agent,
    trial: Path,
    host: Host,
) -> Spec:
    """Return a service's sandbox for the solve; ``main`` gets the agent's and its logs."""
    if service.name != "main":
        return _spec(task, service, work=trial / "services" / service.name, host=host)
    logs = (
        Bind(source=trial / "logs" / "agent", target="/logs/agent", writable=True),
        Bind(
            source=trial / "logs" / "artifacts",
            target="/logs/artifacts",
            writable=True,
        ),
    )
    return _spec(
        task,
        service,
        work=trial / "overlay",
        host=host,
        layers=made.layers,
        binds=(*logs, *made.binds),
    )


def _spec(
    task: Task,
    service: Service,
    *,
    work: Path,
    host: Host,
    image: str = "",
    layers: tuple[Path, ...] = (),
    binds: tuple[Bind, ...] = (),
) -> Spec:
    """Return ``service``'s sandbox over its image, or the one ``image`` names."""
    squashfs, kept = image_files(task, image or service.name, root=host.images)
    found = config(kept)
    return Spec(
        name=service.name,
        layers=layers,
        images=(squashfs,),
        upper=work / "upper",
        work=work / "work",
        # Docker runs the entrypoint with the command, the service's or the image's.
        argv=(*found.entrypoint, *(service.command or found.cmd)),
        workdir=service.workdir or found.workdir,
        env={**found.env, **service.env},
        binds=binds,
        cpus=service.cpus,
    )


# Bash runs a script that lacks a ``#!`` line as bash; sh would run it as sh.
def _shell(script: str) -> tuple[str, ...]:
    """Return argv running ``script`` in bash, as Harbor's ``exec`` does, else in sh."""
    choose = 'command -v bash >/dev/null && exec bash -c "$1"; exec sh -c "$1"'
    return ("/bin/sh", "-c", choose, "sh", script)
