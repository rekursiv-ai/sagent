"""Tests for the agents a sandboxed trial runs."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Final

import platform
import shlex

import pytest

from sagent.lib.userdirs import config_dir
from sagent.scripts.terminalbench.agents import (
    SagentConfig,
    api_key,
    cli,
    oracle,
    sagent,
    sagent_config,
    sagent_venv,
)
from sagent.scripts.terminalbench.process import Command, Exit
from sagent.scripts.terminalbench.sandbox import Bind
from sagent.scripts.terminalbench.task import Image, Task


_THIS: Final[Path] = Path(__file__).resolve()
_CWD: Final[Path] = _THIS.parent


@dataclass(slots=True, kw_only=True)
class _Uv:
    fail: str = ""
    tools: str = "Bash Read WebFetch PaperSearch Edit"
    calls: list[list[str]] = field(default_factory=list[list[str]])
    commands: list[Command] = field(default_factory=list[Command])

    def __call__(self, command: Command) -> Exit:
        self.calls.append(list(command.argv))
        self.commands.append(command)
        if self.fail and self.fail in command.argv[1]:
            return Exit(code=1)
        if command.argv[1] == "-c" and command.output is not None:
            _ = command.output.write_text(f"{self.tools}\n")
        return Exit(code=0)


def _task(root: Path) -> Task:
    return Task(
        suite="tbs",
        name="demo",
        digest="d",
        root=root,
        instruction="",
        environment=Image(),
        verifier=Image(),
        agent_timeout_sec=1.0,
        agent_network=True,
        verifier_timeout_sec=1.0,
        verifier_network=False,
        verifier_env={},
        artifacts=(),
        unsupported="",
    )


@pytest.fixture
def deepseek_key(monkeypatch: pytest.MonkeyPatch) -> str:
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-test")
    return "sk-test"


def test_oracle_lays_a_copy_of_the_solution_over_the_image(tmp_path: Path) -> None:
    (tmp_path / "pkg" / "solution").mkdir(parents=True)
    _ = (tmp_path / "pkg" / "solution" / "solve.sh").write_text("echo hi\n")
    agent = oracle(_task(tmp_path / "pkg"), scratch=tmp_path / "scratch")
    tree = tmp_path / "scratch" / "solution-tree"
    assert agent.layers == (tree,)
    assert (tree / "solution" / "solve.sh").read_text() == "echo hi\n"
    assert not (tree / "solution").is_symlink()
    assert agent.run == (
        "chmod +x /solution/solve.sh; /solution/solve.sh > /logs/agent/oracle.txt 2>&1"
    )
    # Harbor's oracle gets no stdin; the task there reads to ffmpeg as keystrokes.
    assert (agent.name, agent.reads_task) == ("oracle", False)
    assert (agent.setup, dict(agent.env), agent.binds) == (
        "",
        {"DEBIAN_FRONTEND": "noninteractive"},
        (),
    )


def test_sagent_runs_the_venv_headless_with_its_key(
    tmp_path: Path,
    deepseek_key: str,
) -> None:
    venv = tmp_path / "w" / "venv"
    venv.mkdir(parents=True)
    _ = (venv / "pyvenv.cfg").write_text(
        "home = /py/cpython-3.14/bin\nversion = 3.14\n",
    )
    _ = (tmp_path / "w" / "tools.txt").write_text("Bash Read")
    config = SagentConfig(
        model="deepseek/deepseek-flash-4.1",
        effort="high",
        args=("--max-tool-call-rounds", "9"),
        binds={"/home/dan/swarm": "/opt/swarm"},
    )
    agent = sagent(config, venv=venv)
    assert (agent.name, agent.reads_task) == ("sagent", True)
    assert shlex.split(agent.run) == [
        "exec",
        f"{venv}/bin/sagent",
        "--session",
        "/logs/agent/session.jsonl",
        "--output-format",
        "stream-json",
        "--effort",
        "high",
        "--model",
        "deepseek/deepseek-flash-4.1",
        "--max-tool-call-rounds",
        "9",
        "--tools",
        "Bash",
        "Read",
    ]
    assert dict(agent.env) == {"DEEPSEEK_API_KEY": deepseek_key}
    assert agent.binds == (
        Bind(source=venv, target=str(venv)),
        Bind(source=Path("/py/cpython-3.14"), target="/py/cpython-3.14"),
        Bind(source=Path("/home/dan/swarm"), target="/opt/swarm"),
    )


def test_sagent_takes_named_tools_and_no_effort(
    tmp_path: Path,
    deepseek_key: str,
) -> None:
    del deepseek_key
    venv = tmp_path / "venv"
    venv.mkdir()
    _ = (venv / "pyvenv.cfg").write_text("home = /py/bin\n")
    # The provider is the model's first segment, whatever its model name holds.
    agent = sagent(SagentConfig(model="deepseek/x/y", tools=("Bash",)), venv=venv)
    assert shlex.split(agent.run)[-4:] == ["--model", "deepseek/x/y", "--tools", "Bash"]
    assert "--effort" not in agent.run
    assert list(agent.env) == ["DEEPSEEK_API_KEY"]


def test_sagent_trusts_the_venvs_certifi_bundle(
    tmp_path: Path,
    deepseek_key: str,
) -> None:
    venv = tmp_path / "venv"
    bundle = venv / "lib" / "python3.14" / "site-packages" / "certifi" / "cacert.pem"
    bundle.parent.mkdir(parents=True)
    _ = bundle.write_text("certs\n")
    _ = (venv / "pyvenv.cfg").write_text("home = /py/bin\n")
    # An image without a CA bundle (oven/bun) still reaches the provider over TLS,
    # as the Harbor adapter's run_script made sure.
    agent = sagent(SagentConfig(model="deepseek/x", tools=("Bash",)), venv=venv)
    assert dict(agent.env) == {
        "DEEPSEEK_API_KEY": deepseek_key,
        "SSL_CERT_FILE": str(bundle),
    }


def test_sagent_gets_the_keys_of_the_vendors_it_lists(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("DEEPSEEK_API_KEY", "ds")
    monkeypatch.setenv("OPENAI_API_KEY", "unlisted")
    monkeypatch.delenv("KIMI_CODE_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    secrets = config_dir() / "rekursiv-ai" / "secrets"
    secrets.mkdir(parents=True)
    _ = (secrets / "kimi-code").write_text("KIMI_CODE_API_KEY=kc\n")
    venv = tmp_path / "venv"
    venv.mkdir()
    _ = (venv / "pyvenv.cfg").write_text("home = /py/bin\n")
    config = SagentConfig(model="deepseek/x", tools=("Bash",), keys=("kimi-code",))
    agent = sagent(config, venv=venv)
    assert dict(agent.env) == {"DEEPSEEK_API_KEY": "ds", "KIMI_CODE_API_KEY": "kc"}
    assert "kc" not in agent.run
    with pytest.raises(ValueError, match="Set ANTHROPIC_API_KEY"):
        _ = sagent(replace(config, keys=("anthropic",)), venv=venv)


@pytest.mark.parametrize(
    ("name", "vendor", "installs", "runs"),
    [
        (
            "dsh",
            "DEEPSEEK_API_KEY",
            "@deepseek-ai/dsh@0.2.2-rc.5",
            "dsh --profile headless",
        ),
        ("kiro", "KIRO_API_KEY", "https://cli.kiro.dev/install", "kiro-cli chat --v3"),
    ],
)
def test_cli_installs_in_setup_and_runs_headless(
    monkeypatch: pytest.MonkeyPatch,
    name: str,
    vendor: str,
    installs: str,
    runs: str,
) -> None:
    monkeypatch.setenv(vendor, "k")
    agent = cli(name, model="m1", effort="low")
    assert (agent.name, agent.reads_task) == (name, True)
    assert installs in agent.setup
    assert agent.setup.startswith("set -e; if command -v apt-get")
    assert runs in agent.run
    assert agent.run.endswith('"$(cat)"')
    assert dict(agent.env) == {vendor: "k"}


def test_cli_passes_kiro_its_model_and_effort(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("KIRO_API_KEY", "k")
    assert (
        "--model m1 --effort low --output-format"
        in cli("kiro", model="m1", effort="low").run
    )
    assert "--trust-all-tools  --output-format" in cli("kiro").run


def test_cli_installs_xz_by_each_manager_name(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DEEPSEEK_API_KEY", "k")
    setup = cli("dsh").setup
    assert "apt-get install -y -q curl git xz-utils ca-certificates;" in setup
    assert "dnf install -y curl git xz ca-certificates;" in setup
    assert "apk add --no-cache curl git xz ca-certificates; fi;" in setup


def test_cli_refuses_an_unknown_name() -> None:
    with pytest.raises(KeyError):
        _ = cli("codex")


def test_api_key_reads_the_environment_first(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("KIMI_CODE_API_KEY", "from-env")
    assert api_key("kimi-code") == {"KIMI_CODE_API_KEY": "from-env"}


@pytest.mark.parametrize(
    ("text", "key"),
    [
        ("OTHER=x\nDEEPSEEK_API_KEY=named\n", "named"),
        ("\n  bare-key  \n", "bare-key"),
        ("DEEPSEEK_API_KEY=named\nbare\n", "named"),
    ],
)
def test_api_key_reads_the_secrets_file(
    monkeypatch: pytest.MonkeyPatch,
    text: str,
    key: str,
) -> None:
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    secrets = config_dir() / "rekursiv-ai" / "secrets"
    secrets.mkdir(parents=True)
    _ = (secrets / "deepseek").write_text(text)
    assert api_key("deepseek") == {"DEEPSEEK_API_KEY": key}


def test_api_key_without_one_says_where_to_put_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    with pytest.raises(ValueError, match="Set DEEPSEEK_API_KEY"):
        _ = api_key("deepseek")


def test_the_sample_swarm_setup_reads() -> None:
    config = sagent_config(_THIS.with_name("swarm.toml"))
    assert (config.model, config.effort, config.tools, dict(config.binds)) == (
        "deepseek/deepseek-flash-4.1",
        "high",
        (),
        {},
    )
    assert config.args[0] == "--append-system-prompt"
    assert "AgentSpawn" in config.args[1]


def test_sagent_config_reads_every_key(tmp_path: Path) -> None:
    path = tmp_path / "swarm.toml"
    _ = path.write_text(
        'model = "deepseek/x"\neffort = "high"\nargs = ["--a"]\ntools = ["Bash"]\n'
        'keys = ["kimi-code"]\n[binds]\n"/h" = "/s"\n',
    )
    assert sagent_config(path) == SagentConfig(
        model="deepseek/x",
        effort="high",
        args=("--a",),
        tools=("Bash",),
        keys=("kimi-code",),
        binds={"/h": "/s"},
    )
    _ = path.write_text('model = "deepseek/x"\n')
    assert sagent_config(path) == SagentConfig(model="deepseek/x")


def test_sagent_venv_installs_once_and_lists_offline_tools(tmp_path: Path) -> None:
    uv = _Uv()
    venv = sagent_venv(tmp_path / "sagent-1.whl", root=tmp_path / "root", run=uv)
    assert venv.parent.parent == tmp_path / "root" / "sagent-1"
    assert [c[:2] for c in uv.calls] == [
        ["uv", "venv"],
        ["uv", "pip"],
        [f"{venv}/bin/python", "-c"],
    ]
    assert (venv.parent / "tools.txt").read_text() == "Bash Read Edit"
    assert (
        sagent_venv(tmp_path / "sagent-1.whl", root=tmp_path / "root", run=uv) == venv
    )
    assert len(uv.calls) == 3


def test_sagent_venv_runs_on_the_oldest_glibc_an_image_has(tmp_path: Path) -> None:
    # An Ubuntu 20.04 image (glibc 2.31, wdm-design) cannot load a wheel built for
    # the host's newer glibc, so the wheels and Python must be for manylinux_2_28.
    uv = _Uv()
    wheel = tmp_path / "sagent-1.whl"
    venv = sagent_venv(wheel, root=tmp_path / "root", run=uv)
    # A venv made before for the host's glibc is not taken for this one.
    assert venv == tmp_path / "root" / "sagent-1" / "manylinux_2_28" / "venv"
    python = f"{venv}/bin/python"
    platform_ = f"{platform.machine()}-manylinux_2_28"
    assert uv.calls == [
        ["uv", "venv", "--quiet", "--managed-python", "--python", "3.14", str(venv)],
        [
            *("uv", "pip", "install", "--quiet", "--python-platform", platform_),
            *("--python", python, str(wheel)),
        ],
        [python, "-c", "from sagent.tools.builtin import TOOLS; print(*TOOLS)"],
    ]
    home = venv.parent
    assert [(c.cwd, c.output) for c in uv.commands] == [
        (home, home / "install.log"),
        (home, home / "install.log"),
        (home, home / "tools.all"),
    ]


def test_sagent_venv_lists_every_tool_but_the_web_and_paper_ones(
    tmp_path: Path,
) -> None:
    web = (
        "WebSearch WebFetch WebBrowser PaperSearch PaperDetails PaperAuthor PaperFetch"
    )
    venv = sagent_venv(
        tmp_path / "s.whl",
        root=tmp_path,
        run=_Uv(tools=f"Bash {web} Read"),
    )
    assert (venv.parent / "tools.txt").read_text() == "Bash Read"


def test_sagent_venv_raises_when_a_step_fails(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError, match="uv failed"):
        _ = sagent_venv(tmp_path / "s.whl", root=tmp_path, run=_Uv(fail="pip"))
    assert not list(tmp_path.glob("s/**/tools.txt"))
    # The next run makes it over what the failed one left.
    venv = sagent_venv(tmp_path / "s.whl", root=tmp_path, run=_Uv())
    assert (venv.parent / "tools.txt").exists()


if __name__ == "__main__":
    from sagent.lib.testing.runner import test_main

    test_main(__file__)
