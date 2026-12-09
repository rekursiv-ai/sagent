"""Read a Harbor task package: its images, limits, network, and what it grades."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, TypedDict

import math
import tomllib

from treekle import from_plain


__all__ = ["Image", "Task", "load", "tasks"]


@dataclass(frozen=True, slots=True, kw_only=True)
class Image:
    """Where an image comes from: a Dockerfile's directory, or a registry reference."""

    context: Path | None = None
    reference: str = ""


@dataclass(frozen=True, slots=True, kw_only=True)
class Task:
    """One Harbor task, as the sandbox runs and grades it."""

    suite: str
    name: str
    digest: str
    """The package's content digest: the directory Harbor caches it under."""

    root: Path
    instruction: str
    environment: Image
    verifier: Image
    """The separate image the verifier runs in; it carries ``/tests``."""

    agent_timeout_sec: float
    agent_network: bool
    verifier_timeout_sec: float
    verifier_network: bool
    verifier_env: Mapping[str, str]
    artifacts: tuple[str, ...]
    """Absolute paths copied from the agent's filesystem into the verifier's."""

    unsupported: str
    """Why the sandbox cannot run this task; empty when it can."""

    agent_cpus: int = 0
    verifier_cpus: int = 0
    """The CPUs each side's image declares; 0 when it declares none."""


def load(package: Path, *, suite: str) -> Task:
    """Return the task in ``package``, a Harbor ``<name>/<digest>`` directory.

    Args:
      package: The directory holding ``task.toml``.
      suite: The benchmark the task belongs to, e.g. ``terminal-bench-science``.

    Returns:
      task: Its images, limits and grading; ``unsupported`` says why the
        sandbox cannot run it, as Harbor would, when it cannot.

    """
    config = from_plain(
        tomllib.loads((package / "task.toml").read_bytes().decode()),
        _TaskToml,
    )
    environment = config.get("environment", {})
    verifier = config.get("verifier", {})
    separate = verifier.get("environment", environment)
    artifacts = config.get("artifacts", [])
    return Task(
        suite=suite,
        name=package.parent.name,
        digest=package.name,
        root=package,
        instruction=(package / "instruction.md").read_bytes().decode(),
        environment=_image(environment, context=package / "environment"),
        verifier=_image(separate, context=package / "tests"),
        agent_timeout_sec=config.get("agent", {}).get("timeout_sec", float("inf")),
        agent_network=_network(config.get("agent", {}), environment),
        verifier_timeout_sec=verifier.get("timeout_sec", 600.0),
        verifier_network=_network(verifier, separate),
        verifier_env=verifier.get("env", {}),
        artifacts=tuple(a for a in artifacts if isinstance(a, str)),
        unsupported=_unsupported(config, package=package),
        agent_cpus=math.ceil(environment.get("cpus", 0)),
        verifier_cpus=math.ceil(separate.get("cpus", 0)),
    )


def tasks(root: Path, *, suite: str) -> list[Task]:
    """Return every task under ``root`` (``<name>/<digest>/task.toml``), by name.

    Args:
      root: A suite's directory of Harbor packages.
      suite: The suite's name.

    Returns:
      tasks: One per task directory holding a package, in name order; one
        still being copied in holds none yet.

    Raises:
      ValueError: A task has more than one package, so which one runs is unclear.

    """
    found: list[Task] = []
    for directory in sorted(p for p in root.iterdir() if p.is_dir()):
        packages = sorted(
            p.parent
            for p in directory.glob("*/task.toml")
            if p.parent.suffix != ".partial"
        )
        if len(packages) > 1:
            raise ValueError(f"{directory.name} has {len(packages)} packages")
        found.extend(load(p, suite=suite) for p in packages)
    return found


class _Phase(TypedDict, total=False):
    timeout_sec: float
    user: str | int
    network_mode: Literal["public", "no-network"]


class _Environment(TypedDict, total=False):
    docker_image: str
    network_mode: Literal["public", "no-network"]
    allow_internet: bool
    gpus: int
    cpus: float
    healthcheck: dict[str, object]


class _Verifier(_Phase, total=False):
    environment_mode: Literal["shared", "separate"]
    environment: _Environment
    env: dict[str, str]


class _TaskToml(TypedDict, total=False):
    agent: _Phase
    verifier: _Verifier
    environment: _Environment
    artifacts: list[str | dict[str, object]]
    steps: list[dict[str, object]]


def _image(environment: _Environment, *, context: Path) -> Image:
    reference = environment.get("docker_image", "")
    return Image(reference=reference) if reference else Image(context=context)


def _network(phase: _Phase, environment: _Environment) -> bool:
    """Return whether a phase reaches the internet: its own mode, else its image's."""
    if "network_mode" in phase:
        return phase["network_mode"] == "public"
    if "network_mode" in environment:
        return environment["network_mode"] == "public"
    return environment.get("allow_internet", True)


def _unsupported(config: _TaskToml, *, package: Path) -> str:
    """Return why the sandbox cannot run the task as Harbor would; empty if it can."""
    environment = config.get("environment", {})
    verifier = config.get("verifier", {})
    users = {config.get("agent", {}).get("user", "root"), verifier.get("user", "root")}
    reasons = [
        "multi-container (docker-compose)"
        if any(package.glob("*/docker-compose.y*ml"))
        else "",
        "multi-step" if config.get("steps", []) else "",
        "needs a GPU" if environment.get("gpus", 0) else "",
        f"runs as {', '.join(sorted(map(str, users - {'root', 0})))}"
        if users - {"root", 0}
        else "",
        "waits on a healthcheck"
        if "healthcheck" in environment
        or "healthcheck" in verifier.get("environment", {})
        else "",
        ""
        if "environment" in verifier or verifier.get("environment_mode") == "separate"
        else "shared verifier",
        ""
        if "docker_image" in verifier.get("environment", {})
        or (package / "tests" / "Dockerfile").is_file()
        else "verifier image without tests/Dockerfile",
        "artifact with options"
        if any(not isinstance(a, str) for a in config.get("artifacts", []))
        else "",
    ]
    return "; ".join(r for r in reasons if r)
