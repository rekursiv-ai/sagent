"""Who solves a task in the sandbox: the oracle, sagent, or a provider's CLI.

Each agent runs inside the task's sandbox as root, the task on stdin (the
oracle excepted), its logs in ``/logs/agent``. ``setup`` (an install) runs first and is not timed.
API-key agents read a named environment variable or
``config_dir()/rekursiv-ai/secrets/<vendor>`` (a ``NAME=value`` line or a bare
key). The other provider CLIs use their own login files.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, NotRequired, TypedDict

import os
import platform
import shlex
import shutil
import tomllib

from treekle import from_plain

from sagent.lib.userdirs import config_dir, relocated_base_dir_variables
from sagent.providers.anthropic.cli import AnthropicCLI
from sagent.providers.openai.login import CodexLogin
from sagent.scripts.provider_cli import PROVIDER_CLIS, provider_command
from sagent.scripts.terminalbench.process import Command
from sagent.scripts.terminalbench.sandbox import Bind


if TYPE_CHECKING:
    from sagent.scripts.provider_cli import ProviderCLI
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
        env = ["SEARXNG_URL"]  # named runner variables for tools such as WebSearch
        [binds]           # host path = sandbox path, read-only
        "/home/dan/swarm" = "/opt/swarm"

    For a ``kiro-cli/`` model, set ``kiro_login`` to a dedicated host copy of
    Kiro CLI's data directory. Trials share that copy, writable, because Kiro
    rotates the refresh token.
    """

    model: str
    effort: str = ""
    args: tuple[str, ...] = ()
    tools: tuple[str, ...] = ()
    keys: tuple[str, ...] = ()
    """Vendors besides the model's whose API keys the sandbox gets, as ``api_key``."""

    env: tuple[str, ...] = ()
    """Host variables the sandbox gets by name; each must be set."""

    kiro_login: str = ""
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
        A ``kiro-cli/`` model uses ``config.kiro_login`` instead of a key.

    Raises:
      ValueError: A required key, named host variable, or Kiro login is missing.

    """
    if missing := [name for name in config.env if name not in os.environ]:
        raise ValueError(f"Set {', '.join(missing)} for the sandbox.")
    provider = config.model.partition("/")[0]
    kiro = provider == "kiro-cli"
    if kiro and not config.kiro_login:
        raise ValueError(f"{config.model} signs in with kiro_login; set it.")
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
    vendors = [*(() if kiro else (provider,)), *config.keys]
    # `sagent` trusts only the system's CA bundle, which slim images (oven/bun) lack;
    # the Harbor arm pointed it at certifi's, as here.
    bundle = next(venv.glob("lib/python*/site-packages/certifi/cacert.pem"), None)
    agent = Agent(
        name="sagent",
        run=f"exec {shlex.join(argv)}",
        env={
            **{name: key for v in vendors for name, key in api_key(v).items()},
            **{name: os.environ[name] for name in config.env},
            **({"SSL_CERT_FILE": str(bundle)} if bundle is not None else {}),
        },
        binds=(
            Bind(source=venv, target=str(venv)),
            Bind(source=python, target=str(python)),
            *(Bind(source=Path(s), target=t) for s, t in config.binds.items()),
        ),
    )
    return _kiro_sagent(agent, login=Path(config.kiro_login)) if kiro else agent


def cli(name: str, *, model: str = "", effort: str = "") -> Agent:
    """Return a provider's CLI, installed in setup and run headless.

    Args:
      name: One of ``claude``, ``codex``, ``agy``, ``dsh``, ``kimi``, ``kiro``.
      model: Model override; dsh's headless profile names its own.
      effort: Reasoning effort override when supported by the CLI.

    Returns:
      agent: Its untimed install, headless command and authentication.

    Raises:
      KeyError: Unknown CLI name.
      ValueError: Missing login or API key.

    """
    names: dict[str, ProviderCLI] = {n: n for n in PROVIDER_CLIS}
    chosen = names[name]
    argv = provider_command(
        chosen,
        prompt=None,
        log=Path("/logs/agent"),
        model=model or None,
        effort=effort,
    )
    env, binds, prepared = _cli_auth(chosen)
    prefix = {
        "claude": "PATH=/opt/claude-home/.local/bin:$PATH",
        # A stored login outranks the API key; give the native CLI a fresh home.
        "kiro": 'PATH="$HOME/.local/bin:$PATH" HOME="$(mktemp -d)"',
    }.get(chosen, f"PATH=/opt/{chosen}/bin:$PATH")
    shell = " ".join('"$(cat)"' if word is None else shlex.quote(word) for word in argv)
    return Agent(
        name=name,
        setup=_cli_install(chosen),
        run=f"{prepared}{prefix} exec {shell}",
        env=env,
        binds=binds,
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
        env=tuple(found.get("env", [])),
        kiro_login=found.get("kiro_login", ""),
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
        # The installed runtime is mounted into sandboxes with other uid mappings.
        command = Command(
            argv=["/bin/sh", "-c", 'umask 022; exec "$@"', "sh", *argv],
            cwd=home,
            output=output,
        )
        if run(command).code != 0:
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
    env: NotRequired[list[str]]
    kiro_login: NotRequired[str]
    binds: NotRequired[dict[str, str]]


def _pyvenv(venv: Path) -> dict[str, str]:
    lines = (venv / "pyvenv.cfg").read_bytes().decode().splitlines()
    return {k.strip(): v.strip() for k, _, v in (s.partition("=") for s in lines)}


def _cli_auth(name: ProviderCLI) -> tuple[dict[str, str], tuple[Bind, ...], str]:
    if name == "dsh":
        return api_key("deepseek"), (), ""
    if name == "kimi":
        return api_key("kimi-model"), (), ""
    if name == "kiro":
        return {**api_key("kiro"), "KIRO_NO_AUTO_UPDATE": "1"}, (), ""
    # The service has its own tmpfs here, so refreshed logins don't persist in its overlay.
    home = Path("/dev") / "shm" / "tb-cli-home"
    env = {"HOME": str(home)}
    if name == "claude":
        default = AnthropicCLI.default_login_path()
        configured = os.environ.get("CLAUDE_CONFIG_DIR")
        source = default
        if configured is not None and configured != "":
            source = Path(configured).expanduser() / default.name
        relative = Path(default.parent.name) / default.name
        env |= {
            "IS_SANDBOX": "1",
            "DISABLE_AUTOUPDATER": "1",
            "CLAUDE_CONFIG_DIR": str(home / relative.parent),
        }
    elif name == "codex":
        source = CodexLogin.default_path()
        relative = Path(source.name)
        env["CODEX_HOME"] = str(home)
    else:
        relative = Path(".gemini/antigravity-cli/antigravity-oauth-token")
        source = Path.home() / relative
    if not source.is_file():
        raise ValueError(
            f"Sign in with {name} first; its login file is missing: {source}",
        )
    seed = "/opt/tb-cli-login"
    prepared = (
        f'install -d -m 700 "$HOME" && install -D -m 600 {seed}'
        f' "$HOME"/{shlex.quote(str(relative))} && '
    )
    return env, (Bind(source=source, target=seed),), prepared


def _kiro_sagent(agent: Agent, *, login: Path) -> Agent:
    if not login.is_dir():
        raise ValueError(f"kiro_login must be a Kiro data directory: {login}")
    [(variable, own)] = relocated_base_dir_variables(
        Path("/opt/kiro-cli-home"),
        bases=("data",),
    ).items()
    # `kiro-cli --version` can create an empty store in setup. Redirect only the run.
    shared = "/opt/kiro-cli-login"
    run = (
        f"mkdir -p {own} && rm -rf {own}/kiro-cli && ln -s {shared} {own}/kiro-cli"
        f' && export {variable}={own} && PATH="$HOME/.local/bin:$PATH" {agent.run}'
    )
    return replace(
        agent,
        run=run,
        setup=_cli_install("kiro"),
        env={**agent.env, "KIRO_NO_AUTO_UPDATE": "1"},
        binds=(*agent.binds, Bind(source=login, target=shared, writable=True)),
    )


def _cli_install(name: ProviderCLI) -> str:
    if name in ("dsh", "codex"):
        return _node_install(name)
    if name == "kiro":
        return (
            f"{_packages('curl', 'unzip', 'bash')}"
            " curl -fsSL https://cli.kiro.dev/install | bash -s -- --version 3.10.2;"
            ' "$HOME/.local/bin/kiro-cli" --version'
        )
    if name == "kimi":
        # The version in the trial that ran Kimi as SWE-bench does.
        return (
            f"{_packages('curl', 'ca-certificates', 'bash')}"
            " curl -fsSL https://code.kimi.com/kimi-code/install.sh |"
            " KIMI_VERSION=2.9.0 KIMI_INSTALL_DIR=/opt/kimi KIMI_NO_MODIFY_PATH=1 bash;"
            " /opt/kimi/bin/kimi --version > /logs/agent/cli-version.txt"
        )
    if name == "claude":
        return (
            f"{_packages('curl', 'ca-certificates', 'bash')}"
            ' export HOME=/opt/claude-home; mkdir -p "$HOME";'
            " curl -fsSL https://claude.ai/install.sh | CLAUDE_INSTALL_ALLOW_SUDO=1 bash;"
            ' "$HOME/.local/bin/claude" --version'
        )
    return (
        f"{_packages('curl', 'ca-certificates', 'bash', 'tar')}"
        " mkdir -p /opt/agy/bin; curl -fsSL https://antigravity.google/cli/install.sh"
        " | bash -s -- --dir /opt/agy/bin; /opt/agy/bin/agy --version"
    )


def _node_install(name: str) -> str:
    node = "v24.23.0"
    dest = f"/opt/{name}"
    node_url = f"https://nodejs.org/dist/{node}/node-{node}-linux-$a.tar.xz"
    package = (
        "--allow-scripts=@deepseek-ai/dsh-subprocess-local,koffi,node-pty,protobufjs"
        " @deepseek-ai/dsh@0.2.2-rc.5"
        if name == "dsh"
        else "@openai/codex"
    )
    return (
        f"{_packages('curl', 'git', 'xz-utils', 'ca-certificates')}"
        f" mkdir -p {dest}; case $(uname -m) in x86_64) a=x64;; aarch64) a=arm64;; esac;"
        f" curl -fsSL {node_url} | tar -xJ -C {dest} --strip-components=1;"
        f" export PATH={dest}/bin:$PATH; npm install --global --prefix {dest}"
        f" {package}; {name} --version"
    )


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
