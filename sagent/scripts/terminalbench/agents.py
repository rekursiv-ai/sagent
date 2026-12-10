"""Who solves a task in the sandbox: the oracle, sagent, or a provider's CLI.

Each agent runs inside the task's sandbox as root, the task on stdin (the
oracle excepted), its logs in ``/logs/agent``. ``setup`` (an install) runs first and is not timed.
An agent reaches its provider by an API key, read from the environment variable
it names or else from ``config_dir()/rekursiv-ai/secrets/<vendor>`` (a
``NAME=value`` line, or the bare key); the key reaches the sandbox only through
its environment.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, NotRequired, TypedDict

import os
import platform
import shlex
import shutil
import tomllib

from treekle import from_plain

from sagent.lib.userdirs import config_dir
from sagent.scripts.terminalbench.process import Command
from sagent.scripts.terminalbench.sandbox import Bind


if TYPE_CHECKING:
    from sagent.scripts.terminalbench.process import Runner
    from sagent.scripts.terminalbench.task import Task


__all__ = [
    "Agent",
    "SagentConfig",
    "api_key",
    "cli",
    "oracle",
    "sagent",
    "sagent_config",
    "sagent_venv",
]


@dataclass(frozen=True, slots=True, kw_only=True)
class Agent:
    """How one agent solves one task inside its sandbox."""

    name: str
    run: str
    """Shell run in the task's working directory, timed."""

    reads_task: bool = True
    """Whether ``run`` gets the task on stdin; else stdin is empty."""

    setup: str = ""
    """Shell run first, untimed: an install."""

    env: Mapping[str, str] = field(default_factory=dict[str, str])
    binds: tuple[Bind, ...] = ()
    layers: tuple[Path, ...] = ()
    """Read-only trees laid over the image, each mirroring absolute paths."""


@dataclass(frozen=True, slots=True, kw_only=True)
class SagentConfig:
    """A sagent setup to benchmark, as a TOML file states it.

    Example (every key optional but ``model``)::

        model = "deepseek/deepseek-flash-4.1"
        effort = "high"
        args = ["--append-system-prompt", "Plan, then spawn one helper per file."]
        tools = []        # empty: the wheel's built-ins less web and Paper
        keys = ["kimi-code"]  # other vendors' keys, for helpers on their models
        [binds]           # host path = sandbox path, read-only
        "/home/dan/swarm" = "/opt/swarm"
    """

    model: str
    effort: str = ""
    args: tuple[str, ...] = ()
    tools: tuple[str, ...] = ()
    keys: tuple[str, ...] = ()
    """Vendors besides the model's whose API keys the sandbox gets, as ``api_key``."""

    binds: Mapping[str, str] = field(default_factory=dict[str, str])


def oracle(task: Task, *, scratch: Path) -> Agent:
    """Return the task's reference solution as an agent: ``/solution/solve.sh``.

    Args:
      task: Whose ``solution/`` is laid over its image at ``/solution``.
      scratch: Where the tree holding a copy of ``solution/`` is made.

    Returns:
      agent: ``solve.sh``, its output in ``/logs/agent/oracle.txt``, run as
        Harbor's oracle runs it: with nothing on stdin, which a program that
        reads keys there, as ffmpeg does, would take as commands.

    """
    tree = scratch / "solution-tree"
    _ = shutil.copytree(task.root / "solution", tree / "solution")
    return Agent(
        name="oracle",
        run="chmod +x /solution/solve.sh; /solution/solve.sh > /logs/agent/oracle.txt 2>&1",
        reads_task=False,
        env={"DEBIAN_FRONTEND": "noninteractive"},
        layers=(tree,),
    )


def sagent(config: SagentConfig, *, venv: Path) -> Agent:
    """Return sagent from ``venv``, headless, on ``config``'s model and flags.

    Args:
      config: The model, effort, extra flags, tools and binds.
      venv: A virtual environment holding the sagent wheel (``sagent_venv``);
        it and its Python are bound read-only at their own paths.

    Returns:
      agent: ``sagent`` with its journal at ``/logs/agent/session.jsonl`` and
        its events in ``stdout.txt``, as the Harbor ``sagent-native`` arm ran it:
        ``SSL_CERT_FILE`` names the venv's certifi bundle when it has one.

    """
    tools = config.tools or tuple(
        (venv.parent / "tools.txt").read_bytes().decode().split(),
    )
    argv = [
        f"{venv}/bin/sagent",
        *("--session", "/logs/agent/session.jsonl"),
        *("--output-format", "stream-json"),
        *(("--effort", config.effort) if config.effort else ()),
        *("--model", config.model),
        *config.args,
        *("--tools", *tools),
    ]
    python = Path(_pyvenv(venv)["home"]).parent
    vendors = [config.model.partition("/")[0], *config.keys]
    # `sagent` trusts only the system's CA bundle, which slim images (oven/bun) lack;
    # the Harbor arm pointed it at certifi's, as here.
    bundle = next(venv.glob("lib/python*/site-packages/certifi/cacert.pem"), None)
    return Agent(
        name="sagent",
        run=f"exec {shlex.join(argv)}",
        env={
            **{name: key for v in vendors for name, key in api_key(v).items()},
            **({"SSL_CERT_FILE": str(bundle)} if bundle is not None else {}),
        },
        binds=(
            Bind(source=venv, target=str(venv)),
            Bind(source=python, target=str(python)),
            *(Bind(source=Path(s), target=t) for s, t in config.binds.items()),
        ),
    )


def cli(name: str, *, model: str = "", effort: str = "") -> Agent:
    """Return a provider's CLI, installed in setup and run headless.

    Args:
      name: ``dsh`` (DeepSeek) or ``kiro`` (Kiro).
      model: Kiro's ``--model``; dsh's headless profile names its own.
      effort: Kiro's ``--effort``.

    Returns:
      agent: Its install as ``setup``, its headless run as ``run``.

    Raises:
      KeyError: Another name.

    """
    setup, run, vendor = _cli_scripts(name)
    flags = [
        *(("--model", model) if model else ()),
        *(("--effort", effort) if effort else ()),
    ]
    return Agent(
        name=name,
        setup=setup,
        run=run.format(flags=shlex.join(flags)),
        env=api_key(vendor),
    )


def api_key(vendor: str) -> dict[str, str]:
    """Return the vendor's API key: from the environment, else the secrets file.

    Args:
      vendor: sagent's provider name, e.g. ``deepseek`` or ``kimi-code``.

    Returns:
      env: ``{<VENDOR>_API_KEY: key}``, for the sandbox's environment.

    Raises:
      ValueError: Neither holds a key.

    """
    name = f"{vendor.upper().replace('-', '_')}_API_KEY"
    given = os.environ.get(name, "")
    if given:
        return {name: given}
    secrets = config_dir() / "rekursiv-ai" / "secrets" / vendor
    lines = secrets.read_bytes().decode().splitlines() if secrets.exists() else []
    named = [
        value for key, _, value in (s.partition("=") for s in lines) if key == name
    ]
    bare = [s.strip() for s in lines if "=" not in s and s.strip()]
    key = next(iter(named + bare), "")
    if not key:
        raise ValueError(f"Set {name}, or put the key in {secrets}.")
    return {name: key}


def sagent_config(path: Path) -> SagentConfig:
    """Return the sagent setup the TOML file at ``path`` states.

    Args:
      path: A file of ``SagentConfig``'s keys.

    Returns:
      config: Its model, effort, extra flags, tools and binds.

    """
    found = from_plain(tomllib.loads(path.read_bytes().decode()), _ConfigToml)
    return SagentConfig(
        model=found["model"],
        effort=found.get("effort", ""),
        args=tuple(found.get("args", [])),
        tools=tuple(found.get("tools", [])),
        keys=tuple(found.get("keys", [])),
        binds=found.get("binds", {}),
    )


def sagent_venv(wheel: Path, *, root: Path, run: Runner) -> Path:
    """Return a virtual environment with ``wheel`` installed, made once per wheel.

    Its directory also holds ``tools.txt``: the wheel's built-in tools less the
    web and Paper ones, which a benchmark run leaves out.

    Args:
      wheel: The sagent wheel.
      root: Where each wheel's environment is made, in a directory named for it.
      run: What runs uv and the environment's Python.

    Returns:
      venv: The environment, for any image with glibc 2.28 or later: a uv-managed
        Python and manylinux_2_28 wheels, as built inside the oldest image would be.

    Raises:
      RuntimeError: uv or the tool listing failed; the log is in ``root``.

    """
    # The oldest task image has glibc 2.31; tiktoken ships no cp314 wheel below 2_28.
    target = "manylinux_2_28"
    home = root / wheel.stem / target
    venv = home / "venv"
    listed = home / "tools.txt"
    if listed.exists():
        return venv
    home.mkdir(parents=True, exist_ok=True)
    log = home / "install.log"
    python = venv / "bin" / "python"
    wheels = ["--python-platform", f"{platform.machine()}-{target}"]
    for argv in (
        ["uv", "venv", "--quiet", "--managed-python", "--python", "3.14", str(venv)],
        [
            "uv",
            "pip",
            "install",
            "--quiet",
            *wheels,
            "--python",
            str(python),
            str(wheel),
        ],
        [str(python), "-c", "from sagent.tools.builtin import TOOLS; print(*TOOLS)"],
    ):
        output = home / "tools.all" if argv[0] == str(python) else log
        if run(Command(argv=argv, cwd=home, output=output)).code != 0:
            raise RuntimeError(f"{argv[0]} failed making {venv}; see {output}")
    left_out = {"WebSearch", "WebFetch", "WebBrowser", "PaperSearch", "PaperDetails"}
    left_out |= {"PaperAuthor", "PaperFetch"}
    tools = (home / "tools.all").read_bytes().decode().split()
    _ = listed.write_bytes(" ".join(t for t in tools if t not in left_out).encode())
    return venv


class _ConfigToml(TypedDict):
    model: str
    effort: NotRequired[str]
    args: NotRequired[list[str]]
    tools: NotRequired[list[str]]
    keys: NotRequired[list[str]]
    binds: NotRequired[dict[str, str]]


def _pyvenv(venv: Path) -> dict[str, str]:
    lines = (venv / "pyvenv.cfg").read_bytes().decode().splitlines()
    return {k.strip(): v.strip() for k, _, v in (s.partition("=") for s in lines)}


# Ported from the Harbor adapters on bench-pairs (agents/installed/dsh.py, kiro.py).
def _cli_scripts(name: str, *, node: str = "v24.23.0") -> tuple[str, str, str]:
    """Return ``name``'s ``(setup, run, vendor)``; ``run`` takes ``{flags}``."""
    if name == "dsh":
        node_url = f"https://nodejs.org/dist/{node}/node-{node}-linux-$a.tar.xz"
        setup = (
            f"{_packages('curl', 'git', 'xz-utils', 'ca-certificates')}"
            " mkdir -p /opt/dsh; case $(uname -m) in x86_64) a=x64;; aarch64) a=arm64;; esac;"
            f" curl -fsSL {node_url} | tar -xJ -C /opt/dsh --strip-components=1;"
            " export PATH=/opt/dsh/bin:$PATH; npm install --global --prefix /opt/dsh"
            " --allow-scripts=@deepseek-ai/dsh-subprocess-local,koffi,node-pty,protobufjs"
            " @deepseek-ai/dsh@0.2.2-rc.5; dsh --version"
        )
        # dsh's headless profile takes no --model or effort: the profile names both.
        run = (
            "PATH=/opt/dsh/bin:$PATH exec dsh --profile headless --json --permission-mode"
            ' workspace-write --approval-policy never "$(cat)"'
        )
        return setup, run, "deepseek"
    if name == "kiro":
        setup = (
            f"{_packages('curl', 'unzip', 'bash')}"
            ' curl -fsSL https://cli.kiro.dev/install | bash; "$HOME/.local/bin/kiro-cli" --version'
        )
        # A fresh HOME: a stored login there would outrank the key, billing another account.
        run = (
            'PATH="$HOME/.local/bin:$PATH" HOME="$(mktemp -d)" exec kiro-cli chat --v3'
            " --no-interactive --trust-all-tools {flags} --output-format stream-json"
            ' "$(cat)"'
        )
        return setup, run, "kiro"
    raise KeyError(name)


def _packages(*names: str) -> str:
    """Return shell that installs Debian ``names`` with the image's package manager."""
    listed = " ".join(names)
    others = listed.replace("xz-utils", "xz")
    return (
        "set -e; if command -v apt-get >/dev/null; then apt-get update -q &&"
        f" DEBIAN_FRONTEND=noninteractive apt-get install -y -q {listed};"
        f" elif command -v dnf >/dev/null; then dnf install -y {others};"
        f" elif command -v apk >/dev/null; then apk add --no-cache {others}; fi;"
    )
