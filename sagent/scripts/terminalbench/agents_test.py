"""Tests for the agents a sandboxed trial runs."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Final

import platform
import shlex

import pytest

from sagent.lib.userdirs import config_dir
from sagent.providers.anthropic.cli import AnthropicCLI
from sagent.scripts.terminalbench.agents import (
    SagentConfig,
    api_key,
    cli,
    oracle,
    sagent,
    sagent_config,
    sagent_venv,
)
from sagent.scripts.terminalbench.process import Command, Exit, run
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
        argv = list(command.argv[4:])
        self.calls.append(argv)
        self.commands.append(command)
        if self.fail and self.fail in argv[1]:
            return Exit(code=1)
        if argv[1] == "-c" and command.output is not None:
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


def _setup(packages: str, install: str) -> str:
    other = packages.replace("xz-utils", "xz")
    return (
        "set -e; if command -v apt-get >/dev/null; then apt-get update -q &&"
        f" DEBIAN_FRONTEND=noninteractive apt-get install -y -q {packages};"
        f" elif command -v dnf >/dev/null; then dnf install -y {other};"
        f" elif command -v apk >/dev/null; then apk add --no-cache {other}; fi; {install}"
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
    # An executable path can contain the same letters as the fake key.
    venv = tmp_path / "kc" / "venv"
    venv.mkdir(parents=True)
    _ = (venv / "pyvenv.cfg").write_text("home = /py/bin\n")
    config = SagentConfig(model="deepseek/x", tools=("Bash",), keys=("kimi-code",))
    agent = sagent(config, venv=venv)
    assert dict(agent.env) == {"DEEPSEEK_API_KEY": "ds", "KIMI_CODE_API_KEY": "kc"}
    assert shlex.split(agent.run) == [
        "exec",
        f"{venv}/bin/sagent",
        "--session",
        "/logs/agent/session.jsonl",
        "--output-format",
        "stream-json",
        "--model",
        "deepseek/x",
        "--tools",
        "Bash",
    ]
    with pytest.raises(ValueError, match="Set ANTHROPIC_API_KEY"):
        _ = sagent(replace(config, keys=("anthropic",)), venv=venv)


@pytest.mark.parametrize(
    ("name", "variable", "vendor", "runs"),
    [
        (
            "dsh",
            "DEEPSEEK_API_KEY",
            "deepseek",
            "PATH=/opt/dsh/bin:$PATH exec dsh --profile headless",
        ),
        (
            "kiro",
            "KIRO_API_KEY",
            "kiro",
            'PATH="$HOME/.local/bin:$PATH" HOME="$(mktemp -d)" exec env -u KIRO_HOME kiro-cli chat --v3',
        ),
    ],
)
def test_cli_installs_in_setup_and_runs_headless(
    monkeypatch: pytest.MonkeyPatch,
    name: str,
    variable: str,
    vendor: str,
    runs: str,
) -> None:
    monkeypatch.delenv(variable, raising=False)
    secrets = config_dir() / "rekursiv-ai" / "secrets"
    secrets.mkdir(parents=True)
    _ = (secrets / vendor).write_text(f"{variable}=k\n")
    agent = cli(name, model="m1", effort="low")
    assert (agent.name, agent.reads_task) == (name, True)
    assert agent.setup.startswith("set -e; if command -v apt-get")
    assert agent.run.startswith(runs)
    assert agent.run.endswith('"$(cat)"')
    expected = {variable: "k"}
    if name == "kiro":
        expected["KIRO_NO_AUTO_UPDATE"] = "1"
    assert dict(agent.env) == expected


def test_cli_passes_kiro_its_model_and_effort(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("KIRO_API_KEY", "k")
    assert (
        "--model m1 --effort low --output-format"
        in cli("kiro", model="m1", effort="low").run
    )
    default = cli("kiro")
    assert "--trust-all-tools --output-format" in default.run
    assert "--effort" not in cli("kiro", effort="none").run
    assert default.setup == _setup(
        "curl unzip bash",
        "curl -fsSL https://cli.kiro.dev/install | bash -s -- --version 3.10.2;"
        ' "$HOME/.local/bin/kiro-cli" --version',
    )
    assert default.env["KIRO_NO_AUTO_UPDATE"] == "1"
    assert default.run == (
        'PATH="$HOME/.local/bin:$PATH" HOME="$(mktemp -d)" exec env -u KIRO_HOME'
        " kiro-cli chat --v3 --no-interactive --trust-all-tools --output-format"
        ' stream-json "$(cat)"'
    )


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        (
            "claude",
            (
                _setup(
                    "curl ca-certificates bash",
                    'export HOME=/opt/claude-home; mkdir -p "$HOME";'
                    " curl -fsSL https://claude.ai/install.sh | CLAUDE_INSTALL_ALLOW_SUDO=1 bash;"
                    ' "$HOME/.local/bin/claude" --version',
                ),
                "",
                (
                    'PATH=/opt/claude-home/.local/bin:$PATH exec claude -p "$(cat)"'
                    " --dangerously-skip-permissions --output-format json"
                ),
                {
                    "IS_SANDBOX": "1",
                    "DISABLE_AUTOUPDATER": "1",
                    "CLAUDE_CONFIG_DIR": "{home}/.claude",
                },
            ),
        ),
        (
            "codex",
            (
                _setup(
                    "curl git xz-utils ca-certificates",
                    "mkdir -p /opt/codex; case $(uname -m) in x86_64) a=x64;; aarch64) a=arm64;; esac;"
                    " curl -fsSL https://nodejs.org/dist/v24.23.0/node-v24.23.0-linux-$a.tar.xz"
                    " | tar -xJ -C /opt/codex --strip-components=1;"
                    " export PATH=/opt/codex/bin:$PATH; npm install --global --prefix /opt/codex"
                    " @openai/codex; codex --version",
                ),
                ".codex/auth.json",
                (
                    "PATH=/opt/codex/bin:$PATH exec codex exec --dangerously-bypass-approvals-and-sandbox"
                    " --skip-git-repo-check --json"
                ),
                {"CODEX_HOME": "{home}"},
            ),
        ),
        (
            "agy",
            (
                _setup(
                    "curl ca-certificates bash tar",
                    "mkdir -p /opt/agy/bin; curl -fsSL https://antigravity.google/cli/install.sh"
                    " | bash -s -- --dir /opt/agy/bin; /opt/agy/bin/agy --version",
                ),
                ".gemini/antigravity-cli/antigravity-oauth-token",
                (
                    'PATH=/opt/agy/bin:$PATH exec agy -p "$(cat)" --new-project'
                    " --dangerously-skip-permissions --disable-slash-commands --output-format stream-json"
                ),
                dict[str, str](),
            ),
        ),
    ],
)
def test_cli_uses_the_local_login_without_inheriting_keys(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    name: str,
    expected: tuple[str, str, str, dict[str, str]],
) -> None:
    installed, login, headless, env = expected
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("CODEX_HOME", raising=False)
    monkeypatch.delenv("CLAUDE_CONFIG_DIR", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "unrelated-key")
    source = tmp_path / login if login else AnthropicCLI.default_login_path()
    with pytest.raises(ValueError, match=f"Sign in with {name}.*login file.*{source}"):
        _ = cli(name)
    relative = source.name if name == "codex" else str(source.relative_to(tmp_path))
    target = "/opt/tb-cli-login"
    source.parent.mkdir(parents=True)
    _ = source.write_text("fake-login")
    source.chmod(0o400)

    agent = cli(name, model="model with spaces", effort="high")
    home = Path("/dev") / "shm" / "tb-cli-home"
    assert agent.env == {
        "HOME": str(home),
        **{k: v.format(home=home) for k, v in env.items()},
    }
    assert agent.binds == (Bind(source=source, target=target),)
    _assert_cli_can_replace_login(
        agent.run,
        local=tmp_path / "volatile-home",
        expected=relative,
        source=source,
    )

    assert (agent.name, agent.reads_task) == (name, True)
    assert agent.setup == installed
    assert headless in agent.run
    assert "--model 'model with spaces'" in agent.run
    assert (
        "model_reasoning_effort=high" if name == "codex" else "--effort high"
    ) in agent.run
    assert "$(cat)" in agent.run
    assert not any(
        x in cli(name).run for x in ("--model", "--effort", "model_reasoning_effort")
    )
    if name != "agy":
        variable = "CLAUDE_CONFIG_DIR" if name == "claude" else "CODEX_HOME"
        monkeypatch.setenv(variable, "")
        assert cli(name).binds == (Bind(source=source, target=target),)
        selected = tmp_path / "selected" / source.name
        selected.parent.mkdir()
        _ = selected.write_text("another-fake-login")
        monkeypatch.setenv(variable, "~/selected")
        assert cli(name).binds == (Bind(source=selected, target=target),)


def _assert_cli_can_replace_login(
    script: str,
    *,
    local: Path,
    expected: str,
    source: Path,
) -> None:
    # Exercise just the prelude and replace the provider with an atomic rewrite.
    prelude, marker, _ = script.partition(" && PATH=")
    assert marker
    fake = prelude.replace("/opt/tb-cli-login", shlex.quote(str(source)))
    copied = local / expected
    quoted = shlex.quote(str(copied))
    fake += (
        f" && test -w {quoted} && test -s {quoted}"
        f" && printf renewed > {quoted}.new && mv {quoted}.new {quoted}"
    )
    assert (
        run(
            Command(
                argv=["/bin/sh", "-c", fake],
                cwd=local.parent,
                env={"HOME": str(local), "PATH": "/usr/bin:/bin"},
            ),
        ).code
        == 0
    )
    assert copied.read_text() == "renewed"
    assert source.read_text() == "fake-login"


def test_cli_kimi_uses_only_the_console_key_and_keeps_its_journal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("KIMI_MODEL_API_KEY", "fake-console-key")
    monkeypatch.setenv("KIMI_CODE_API_KEY", "unrelated-key")
    agent = cli("kimi", model="k3.1-pro", effort="high")
    assert (agent.name, agent.reads_task) == ("kimi", True)
    assert agent.binds == ()
    assert agent.env == {"KIMI_MODEL_API_KEY": "fake-console-key"}
    assert agent.setup == _setup(
        "curl ca-certificates bash",
        "curl -fsSL https://code.kimi.com/kimi-code/install.sh |"
        " KIMI_VERSION=2.9.0 KIMI_INSTALL_DIR=/opt/kimi KIMI_NO_MODIFY_PATH=1 bash;"
        " /opt/kimi/bin/kimi --version > /logs/agent/cli-version.txt",
    )
    assert shlex.split(agent.run) == [
        "PATH=/opt/kimi/bin:$PATH",
        "exec",
        "env",
        "-u",
        "KIMI_CODE_API_KEY",
        "KIMI_CODE_HOME=/logs/agent/.kimi-code",
        "KIMI_MODEL_PROVIDER_TYPE=kimi",
        "KIMI_MODEL_BASE_URL=https://api.kimi.ai/coding/v1",
        "KIMI_MODEL_NAME=k3.1-pro",
        "KIMI_MODEL_THINKING_EFFORT=high",
        "KIMI_DISABLE_TELEMETRY=true",
        "KIMI_CODE_NO_AUTO_UPDATE=true",
        "kimi",
        "--prompt",
        "$(cat)",
        "--output-format",
        "stream-json",
    ]
    assert '"$(cat)"' in agent.run
    monkeypatch.delenv("KIMI_MODEL_API_KEY")
    secrets = config_dir() / "rekursiv-ai" / "secrets"
    secrets.mkdir(parents=True)
    _ = (secrets / "kimi-model").write_text("fake-console-key-from-file\n")
    default = cli("kimi")
    assert default.env == {"KIMI_MODEL_API_KEY": "fake-console-key-from-file"}
    assert "KIMI_MODEL_NAME=" not in default.run
    assert "KIMI_MODEL_THINKING_EFFORT=" not in default.run


def test_sagent_passes_only_named_runner_variables(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    deepseek_key: str,
) -> None:
    path = tmp_path / "agent.toml"
    _ = path.write_text(
        'model = "deepseek/x"\ntools = ["Bash"]\nenv = ["SEARXNG_URL"]\n',
    )
    _ = (tmp_path / "pyvenv.cfg").write_text("home = /py/bin\n")
    monkeypatch.setenv("OPENAI_API_KEY", "unrelated-key")
    monkeypatch.delenv("SEARXNG_URL", raising=False)
    config = sagent_config(path)
    with pytest.raises(ValueError, match="SEARXNG_URL"):
        _ = sagent(config, venv=tmp_path)
    monkeypatch.setenv("SEARXNG_URL", "https://search.invalid")
    agent = sagent(config, venv=tmp_path)
    assert agent.env == {
        "DEEPSEEK_API_KEY": deepseek_key,
        "SEARXNG_URL": "https://search.invalid",
    }


def test_sagent_links_kiro_login_only_after_setup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "agent.toml"
    login = tmp_path / "account"
    login.mkdir()
    _ = path.write_text(
        f'model = "kiro-cli/ergo-1.0"\ntools = ["Bash"]\nkiro_login = "{login}"\n',
    )
    _ = (tmp_path / "pyvenv.cfg").write_text("home = /py/bin\n")
    monkeypatch.setenv("KIRO_CLI_API_KEY", "not-used")
    monkeypatch.setenv("KIRO_API_KEY", "also-not-used")
    agent = sagent(sagent_config(path), venv=tmp_path)
    assert agent.env == {"KIRO_NO_AUTO_UPDATE": "1"}
    assert agent.binds[-1] == Bind(
        source=login,
        target="/opt/kiro-cli-login",
        writable=True,
    )
    assert "--version 3.10.2" in agent.setup
    assert "/opt/kiro-cli-login" not in agent.setup
    assert "rm -rf /opt/kiro-cli-home/.local/share/kiro-cli" in agent.run
    assert (
        "ln -s /opt/kiro-cli-login /opt/kiro-cli-home/.local/share/kiro-cli"
        in agent.run
    )
    assert "export XDG_DATA_HOME=/opt/kiro-cli-home/.local/share" in agent.run
    config = sagent_config(path)
    with pytest.raises(ValueError, match="signs in with kiro_login"):
        _ = sagent(replace(config, kiro_login=""), venv=tmp_path)
    with pytest.raises(ValueError, match="kiro_login must be a Kiro data directory"):
        _ = sagent(replace(config, kiro_login=str(tmp_path / "absent")), venv=tmp_path)


def test_cli_installs_xz_by_each_manager_name(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DEEPSEEK_API_KEY", "k")
    setup = cli("dsh").setup
    assert "apt-get install -y -q curl git xz-utils ca-certificates;" in setup
    assert "dnf install -y curl git xz ca-certificates;" in setup
    assert "apk add --no-cache curl git xz ca-certificates; fi;" in setup


def test_cli_refuses_an_unknown_name() -> None:
    with pytest.raises(KeyError):
        _ = cli("bogus")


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
    assert [tuple(c.argv[:4]) for c in uv.commands] == [
        ("/bin/sh", "-c", 'umask 022; exec "$@"', "sh"),
    ] * 3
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
