"""Read a Harbor task package: its images, services, limits, network, and what it grades.

A task runs as services: ``main``, where the agent works, and, for a task with
``environment/docker-compose.yaml``, the compose file's other services. Of the
compose keys, the sandbox honours ``image``, ``build``, ``command``,
``environment``, ``working_dir``, ``healthcheck``, ``depends_on`` and ``cpus``.
The rest only isolate or limit a container (``cap_add``, ``cap_drop``,
``security_opt``, ``read_only``, ``tmpfs``, ``mem_limit``, ``pids_limit``,
``shm_size``, ``init``) or name its networks and ports (``networks``,
``expose``), and are left out: every service shares one network namespace, and
a service name resolves to ``127.0.0.1``. A task using any other key is
unsupported.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Final, Literal, NotRequired, TypedDict, cast

import math
import re
import shlex
import tomllib

from treekle import from_plain

from sagent.lib.yaml import parse


_THIS: Final[Path] = Path(__file__).resolve()
_CWD: Final[Path] = _THIS.parent

__all__ = [
    "Artifact",
    "Condition",
    "Healthcheck",
    "Hook",
    "Image",
    "Patch",
    "Service",
    "Task",
    "load",
    "tasks",
]

type Condition = Literal[
    "service_started",
    "service_healthy",
    "service_completed_successfully",
]


@dataclass(frozen=True, slots=True, kw_only=True)
class Image:
    """Where an image comes from: a Dockerfile's directory, or a registry reference."""

    context: Path | None = None
    dockerfile: str = ""
    """The Dockerfile's path in ``context``; empty for ``Dockerfile``."""

    reference: str = ""


@dataclass(frozen=True, slots=True, kw_only=True)
class Healthcheck:
    """A probe run in a service until it passes, as Docker's HEALTHCHECK runs it."""

    argv: tuple[str, ...]
    interval_sec: float = 30.0
    timeout_sec: float = 30.0
    retries: int = 3
    """Failures in a row, after the start period, that make the service unhealthy."""

    start_period_sec: float = 0.0
    start_interval_sec: float = 5.0


@dataclass(frozen=True, slots=True, kw_only=True)
class Service:
    """One long-lived process of a task, in its own sandbox over its own image."""

    name: str
    image: Image
    command: tuple[str, ...] = ()
    """What replaces the image's CMD; empty keeps it."""

    env: Mapping[str, str] = field(default_factory=dict[str, str])
    """Added to the image's environment."""

    workdir: str = ""
    """Replaces the image's working directory when set."""

    healthcheck: Healthcheck | None = None
    after: Mapping[str, Condition] = field(default_factory=dict[str, Condition])
    """The services that must reach a condition before this one starts."""

    cpus: int = 0
    """The CPUs it may run on; 0 for all."""


@dataclass(frozen=True, slots=True, kw_only=True)
class Artifact:
    """A path the verifier gets from a service's filesystem, at the same path."""

    source: str
    service: str = "main"
    exclude: tuple[str, ...] = ()
    """``tar --exclude`` patterns, for a directory."""


@dataclass(frozen=True, slots=True, kw_only=True)
class Hook:
    """A command run in a service after the agent, before artifacts are collected."""

    command: str
    service: str = "main"
    timeout_sec: float = 60.0


@dataclass(frozen=True, slots=True, kw_only=True)
class Patch:
    """An edit to a task's build context, made on a copy before its images build."""

    name: str
    file: str
    """The edited file's path in the package."""

    old: str
    new: str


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
    """The image ``main`` runs."""

    verifier: Image
    """The separate image the verifier runs in; it carries ``/tests``."""

    agent_timeout_sec: float
    agent_network: bool
    verifier_timeout_sec: float
    verifier_network: bool
    verifier_env: Mapping[str, str]
    artifacts: tuple[Artifact, ...]
    unsupported: str
    """Why the sandbox cannot run this task; empty when it can."""

    services: tuple[Service, ...] = ()
    """Every service, ``main`` first; the rest are started before what needs them."""

    healthcheck: Healthcheck | None = None
    """Run in ``main`` once every service is up, before the agent's setup."""

    hooks: tuple[Hook, ...] = ()
    patches: tuple[Patch, ...] = ()
    verifier_cpus: int = 0
    """The CPUs the verifier's image declares; 0 when it declares none."""

    def service(self, name: str) -> Service:
        """Return the service ``name``."""
        return next(s for s in self.services if s.name == name)


def load(package: Path, *, suite: str, patches: Path = _CWD / "patches.toml") -> Task:
    """Return the task in ``package``, a Harbor ``<name>/<digest>`` directory.

    Args:
      package: The directory holding ``task.toml``.
      suite: The benchmark the task belongs to, e.g. ``terminal-bench-science``.
      patches: The build patches, by task name.

    Returns:
      task: Its images, services, limits and grading; ``unsupported`` says why
        the sandbox cannot run it, as Harbor would, when it cannot.

    """
    config = from_plain(
        tomllib.loads((package / "task.toml").read_bytes().decode()),
        _TaskToml,
    )
    environment = config.get("environment", {})
    verifier = config.get("verifier", {})
    separate = verifier.get("environment", environment)
    services, problem = _services(package, environment)
    artifacts = tuple(
        Artifact(source=a)
        if isinstance(a, str)
        else Artifact(
            source=a["source"],
            service=a.get("service", "main"),
            exclude=tuple(a.get("exclude", [])),
        )
        for a in config.get("artifacts", [])
    )
    hooks = tuple(
        Hook(
            command=h["command"],
            service=h.get("service", "main"),
            timeout_sec=h.get("timeout_sec", 60.0),
        )
        for h in verifier.get("collect", [])
    )
    named = from_plain(
        tomllib.loads(patches.read_bytes().decode()),
        dict[str, list[_PatchToml]],
    )
    probe = environment.get("healthcheck")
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
        artifacts=artifacts,
        unsupported="; ".join(
            r
            for r in (
                problem,
                _unsupported(config, package=package),
                *(
                    f"artifact from unknown service {a.service}"
                    for a in artifacts
                    if a.service not in {s.name for s in services}
                ),
            )
            if r
        ),
        services=services,
        healthcheck=None
        if probe is None
        else Healthcheck(
            argv=("bash", "-c", probe["command"]),
            interval_sec=probe.get("interval_sec", 5.0),
            timeout_sec=probe.get("timeout_sec", 30.0),
            retries=probe.get("retries", 3),
            start_period_sec=probe.get("start_period_sec", 0.0),
            start_interval_sec=probe.get("start_interval_sec", 5.0),
        ),
        hooks=hooks,
        patches=tuple(
            Patch(name=p["name"], file=p["file"], old=p["old"], new=p["new"])
            for p in named.get(package.parent.name, [])
        ),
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


class _Probe(TypedDict):
    command: str
    interval_sec: NotRequired[float]
    timeout_sec: NotRequired[float]
    start_period_sec: NotRequired[float]
    start_interval_sec: NotRequired[float]
    retries: NotRequired[int]


class _Environment(TypedDict, total=False):
    docker_image: str
    network_mode: Literal["public", "no-network"]
    allow_internet: bool
    gpus: int
    cpus: float
    memory_mb: int
    healthcheck: _Probe
    env: dict[str, str]


class _Hook(TypedDict):
    command: str
    service: NotRequired[str]
    timeout_sec: NotRequired[float]
    user: NotRequired[str | int]


class _Verifier(_Phase, total=False):
    environment_mode: Literal["shared", "separate"]
    environment: _Environment
    env: dict[str, str]
    collect: list[_Hook]


class _ArtifactToml(TypedDict):
    source: str
    destination: NotRequired[str]
    """Where Harbor keeps it on the host; the verifier sees it at ``source``."""

    exclude: NotRequired[list[str]]
    service: NotRequired[str]


class _TaskToml(TypedDict, total=False):
    agent: _Phase
    verifier: _Verifier
    environment: _Environment
    artifacts: list[str | _ArtifactToml]
    steps: list[dict[str, object]]


class _PatchToml(TypedDict):
    name: str
    file: str
    old: str
    new: str


class _Build(TypedDict, total=False):
    context: str
    dockerfile: str


class _ComposeHealthcheck(TypedDict, total=False):
    test: list[str] | str
    interval: str
    timeout: str
    retries: int
    start_period: str
    start_interval: str
    disable: bool


class _After(TypedDict, total=False):
    condition: Condition


class _ComposeService(TypedDict, total=False):
    image: str
    build: _Build | str
    command: list[str] | str
    environment: dict[str, str | int | float | bool | None] | list[str]
    working_dir: str
    healthcheck: _ComposeHealthcheck
    depends_on: dict[str, _After] | list[str]
    cpus: int | float | str


class _Compose(TypedDict, total=False):
    services: dict[str, _ComposeService]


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


# Keys that only isolate, limit, or network a container; the sandbox runs without them.
_IGNORED = frozenset(
    {
        "cap_add",
        "cap_drop",
        "expose",
        "init",
        "mem_limit",
        "networks",
        "pids_limit",
        "pull_policy",
        "read_only",
        "security_opt",
        "shm_size",
        "tmpfs",
    },
)


def _services(
    package: Path,
    environment: _Environment,
) -> tuple[tuple[Service, ...], str]:
    """Return the task's services, ``main`` first, and why they cannot run, if so."""
    main = Service(
        name="main",
        image=_image(environment, context=package / "environment"),
        # Harbor's base compose file gives main this command.
        command=("sh", "-c", "sleep infinity"),
        env=environment.get("env", {}),
        cpus=math.ceil(environment.get("cpus", 0)),
    )
    found = sorted((package / "environment").glob("docker-compose.y*ml"))
    if not found:
        return (main,), ""
    cpus = environment.get("cpus", 0)
    names = {
        "CONTEXT_DIR": str(package / "environment"),
        "CPUS": str(int(cpus) if cpus == int(cpus) else cpus),
        "MEMORY": f"{environment.get('memory_mb', 0)}M",
    }
    parsed = parse(found[0].read_bytes().decode(), source=str(found[0]))
    if not isinstance(parsed, dict):
        return (main,), "compose file holds no services"
    # `parse` refuses a key that is no string.
    plain = cast("dict[str, object]", parsed)
    if set(plain) - {"services", "networks"}:
        return (main,), f"compose keys {sorted(set(plain) - {'services', 'networks'})}"
    try:
        compose = from_plain(_interpolated(plain, names=names), _Compose)
    except KeyError as unset:
        return (main,), f"compose names an unset variable {unset}"
    known = _IGNORED | set(_ComposeService.__annotations__)
    raw = from_plain(plain.get("services", {}), dict[str, dict[str, object]])
    problems = [
        f"compose {name} uses {sorted(set(keys) - known)}"
        for name, keys in raw.items()
        if set(keys) - known
    ]
    if "verifier" in raw:
        problems.append("a service named verifier")
    services = [main]
    for name, given in compose.get("services", {}).items():
        try:
            made = _service(name, given, base=found[0].parent)
        except ValueError as unread:
            return (main,), f"compose {name}: {unread}"
        if name == "main":
            # Harbor builds or pulls main from the task's environment, whatever
            # the compose file names, and gives it its own command.
            made = Service(
                name="main",
                image=main.image,
                command=made.command or main.command,
                env={**made.env, **main.env},
                workdir=made.workdir,
                healthcheck=made.healthcheck,
                after=made.after,
                cpus=main.cpus,
            )
            services[0] = made
        else:
            services.append(made)
    return tuple(services), "; ".join(problems)


def _service(name: str, given: _ComposeService, *, base: Path) -> Service:
    """Return the compose service ``given``, its build context relative to ``base``."""
    build = given.get("build")
    if isinstance(build, str):
        build = _Build(context=build)
    image = (
        Image(reference=given.get("image", ""))
        if build is None
        else Image(
            context=base / build.get("context", "."),
            dockerfile=build.get("dockerfile", ""),
        )
    )
    command = given.get("command", [])
    environment = given.get("environment", {})
    pairs = (
        ((e.partition("=")[0], e.partition("=")[2]) for e in environment)
        if isinstance(environment, list)
        else (
            (k, "" if v is None else str(v).lower() if isinstance(v, bool) else str(v))
            for k, v in environment.items()
        )
    )
    after = given.get("depends_on", {})
    return Service(
        name=name,
        image=image,
        command=tuple(shlex.split(command) if isinstance(command, str) else command),
        env=dict(pairs),
        workdir=given.get("working_dir", ""),
        healthcheck=_healthcheck(given.get("healthcheck")),
        after=dict.fromkeys(after, "service_started")
        if isinstance(after, list)
        else {a: c.get("condition", "service_started") for a, c in after.items()},
        cpus=math.ceil(float(given.get("cpus", 0))),
    )


# ``None`` when it has none.
def _healthcheck(probe: _ComposeHealthcheck | None) -> Healthcheck | None:
    """Return a compose healthcheck, with Docker's defaults."""
    if probe is None or "test" not in probe or probe.get("disable") is True:
        return None
    test = probe["test"]
    if isinstance(test, str):
        test = ["CMD-SHELL", test]
    if test[0] == "NONE":
        return None
    return Healthcheck(
        argv=("/bin/sh", "-c", test[1]) if test[0] == "CMD-SHELL" else tuple(test[1:]),
        interval_sec=_seconds(probe.get("interval", "30s")),
        timeout_sec=_seconds(probe.get("timeout", "30s")),
        retries=probe.get("retries", 3),
        start_period_sec=_seconds(probe.get("start_period", "0s")),
        start_interval_sec=_seconds(probe.get("start_interval", "5s")),
    )


def _seconds(duration: str) -> float:
    """Return a compose duration, e.g. ``1m30s`` or ``500ms``, in seconds."""
    unit = r"(\d+(?:\.\d+)?)(h|ms|m|s|us)"
    if re.fullmatch(f"(?:{unit})+", duration) is None:
        raise ValueError(f"not a compose duration: {duration!r}")
    seconds = {"h": 3600.0, "m": 60.0, "s": 1.0, "ms": 0.001, "us": 1e-6}
    parts = cast("list[tuple[str, str]]", re.findall(unit, duration))
    return sum(float(n) * seconds[u] for n, u in parts)


def _interpolated(node: object, *, names: Mapping[str, str]) -> object:
    """Return ``node`` with compose's ``${NAME}``, ``${NAME:-x}`` and ``$$`` resolved."""
    if isinstance(node, str):
        pattern = r"\$(?:\$|\{(\w+)(?:(:?-)([^}]*))?\})"
        return re.sub(pattern, lambda found: _resolved(found, names=names), node)
    if isinstance(node, list):
        return [_interpolated(item, names=names) for item in cast("list[object]", node)]
    if isinstance(node, dict):
        items = cast("dict[str, object]", node).items()
        return {k: _interpolated(v, names=names) for k, v in items}
    return node


def _resolved(found: re.Match[str], *, names: Mapping[str, str]) -> str:
    """Return what one ``$$`` or ``${...}`` stands for."""
    name, dash, default = cast(
        "tuple[str | None, str | None, str | None]",
        found.group(1, 2, 3),
    )
    if name is None:
        return "$"
    # `${NAME:-x}` takes the default when NAME is empty too; `${NAME-x}` only unset.
    if name in names and (names[name] or dash != ":-"):
        return names[name]
    if dash is not None:
        return default or ""
    raise KeyError(name)


def _unsupported(config: _TaskToml, *, package: Path) -> str:
    """Return why the sandbox cannot run the task as Harbor would; empty if it can."""
    environment = config.get("environment", {})
    verifier = config.get("verifier", {})
    users = {config.get("agent", {}).get("user", "root"), verifier.get("user", "root")}
    reasons = [
        "multi-step" if config.get("steps", []) else "",
        "needs a GPU" if environment.get("gpus", 0) else "",
        f"runs as {', '.join(sorted(map(str, users - {'root', 0})))}"
        if users - {"root", 0}
        else "",
        "collect hook with a user"
        if any("user" in h for h in verifier.get("collect", []))
        else "",
        ""
        if "environment" in verifier or verifier.get("environment_mode") == "separate"
        else "shared verifier",
        ""
        if "docker_image" in verifier.get("environment", {})
        or (package / "tests" / "Dockerfile").is_file()
        else "verifier image without tests/Dockerfile",
    ]
    return "; ".join(r for r in reasons if r)
