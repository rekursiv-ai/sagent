"""Test the Harbor launcher at its process boundary."""

from __future__ import annotations

from importlib.machinery import ModuleSpec
from typing import TYPE_CHECKING
from unittest.mock import Mock

import subprocess
import sys

import pytest

from sagent.scripts.terminalbench import cli


if TYPE_CHECKING:
    from pathlib import Path


@pytest.mark.parametrize(
    ("pair", "arm", "agent", "model", "surface"),
    [
        (
            "opus",
            "cli",
            "claude-code",
            "anthropic/claude-opus-5-5",
            "CLAUDE_CODE_OAUTH_TOKEN",
        ),
        ("sol", "cli", "codex", "openai/gpt-6.2-sol", "OPENAI_API_KEY"),
        ("neon", "cli", "antigravity-cli", "gemini/gemini-4-neon", "GEMINI_API_KEY"),
        (
            "opus",
            "sagent",
            "sagent.scripts.terminalbench.agent:Sagent",
            "anthropic-cli/opus-5.5",
            "container Bash",
        ),
        (
            "sol",
            "sagent",
            "sagent.scripts.terminalbench.agent:Sagent",
            "openai-sub/sol-6.2",
            "container Bash",
        ),
        (
            "neon",
            "sagent",
            "sagent.scripts.terminalbench.agent:Sagent",
            "google-cli/gemini-neon-4.0",
            "container Bash",
        ),
    ],
)
def test_main_passes_every_pair_arm_to_harbor(
    *,
    pair: str,
    arm: str,
    agent: str,
    model: str,
    surface: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    calls: list[list[str]] = []

    def run(argv: list[str], *, check: bool) -> subprocess.CompletedProcess[str]:
        assert check is False
        calls.append(argv)
        return subprocess.CompletedProcess(argv, 3)

    monkeypatch.setattr(cli, "find_spec", _harbor_spec)
    monkeypatch.delenv("CODEX_AUTH_JSON_PATH", raising=False)
    monkeypatch.delenv("CODEX_FORCE_AUTH_JSON", raising=False)
    monkeypatch.setattr(subprocess, "run", run)
    bench = "terminal-bench" if (pair, arm) == ("sol", "sagent") else "swe-bench"
    code = cli.main(
        [
            "--bench",
            bench,
            "--pair",
            pair,
            "--arm",
            arm,
            "--effort",
            "low",
            "--jobs-dir",
            str(tmp_path),
            "--n-tasks",
            "2",
        ],
    )
    assert code == 3
    dataset = (
        "terminal-bench/terminal-bench@5"
        if bench == "terminal-bench"
        else "swe-bench/swe-bench-verified@sha256:235d6032d549851a936db3b5fe08807c4d385c12ee10e7be9c9786a1ff60563c"
    )
    assert calls == [
        [
            sys.executable,
            "-m",
            "harbor.cli.main",
            "run",
            "--dataset",
            dataset,
            "--agent",
            agent,
            "--model",
            model,
            "--effort",
            "low",
            "--jobs-dir",
            str(tmp_path / bench / pair / arm / "low"),
            "--n-concurrent",
            "1",
            "--n-tasks",
            "2",
        ],
    ]
    assert surface in capsys.readouterr().out


def test_main_uses_defaults_and_omits_task_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(cli, "find_spec", _harbor_spec)
    run = Mock(return_value=subprocess.CompletedProcess([], 0))
    monkeypatch.setattr(subprocess, "run", run)
    assert (
        cli.main(
            [
                "--bench",
                "terminal-bench-science",
                "--pair",
                "neon",
                "--arm",
                "sagent",
                "--concurrency",
                "4",
            ],
        )
        == 0
    )
    run.assert_called_once_with(
        [
            sys.executable,
            "-m",
            "harbor.cli.main",
            "run",
            "--dataset",
            "terminal-bench-science/terminal-bench-science@10",
            "--agent",
            "sagent.scripts.terminalbench.agent:Sagent",
            "--model",
            "google-cli/gemini-neon-4.0",
            "--effort",
            "medium",
            "--jobs-dir",
            "/opt/scratch/artifacts/bench/harbor/terminal-bench-science/neon/sagent/medium",
            "--n-concurrent",
            "4",
        ],
        check=False,
    )


def test_run_requires_harbor(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(cli, "find_spec", Mock(return_value=None))
    run = Mock()
    monkeypatch.setattr(subprocess, "run", run)
    with pytest.raises(SystemExit, match="2"):
        cli.main(["--bench", "terminal-bench", "--pair", "sol", "--arm", "sagent"])
    run.assert_not_called()
    assert "sagent[terminalbench]" in capsys.readouterr().err


@pytest.mark.parametrize("missing", ["--bench", "--pair", "--arm"])
def test_required_options_have_no_defaults(
    missing: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    lookup = Mock()
    monkeypatch.setattr(cli, "find_spec", lookup)
    with pytest.raises(SystemExit, match="2"):
        cli.main(
            [
                word
                for flag, value in (
                    ("--bench", "terminal-bench"),
                    ("--pair", "sol"),
                    ("--arm", "sagent"),
                )
                if flag != missing
                for word in (flag, value)
            ],
        )
    lookup.assert_not_called()
    assert f"required: {missing}" in capsys.readouterr().err


@pytest.mark.parametrize("flag", ["--n-tasks", "--concurrency"])
def test_trial_counts_require_integers(
    flag: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    lookup = Mock()
    monkeypatch.setattr(cli, "find_spec", lookup)
    with pytest.raises(SystemExit, match="2"):
        cli.main(
            [
                "--bench",
                "terminal-bench",
                "--pair",
                "sol",
                "--arm",
                "sagent",
                flag,
                "all",
            ],
        )
    lookup.assert_not_called()
    assert f"{flag}: invalid int value" in capsys.readouterr().err


@pytest.mark.parametrize("variable", ["CODEX_AUTH_JSON_PATH", "CODEX_FORCE_AUTH_JSON"])
def test_cli_refuses_to_copy_codex_logins(
    variable: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(cli, "find_spec", _harbor_spec)
    monkeypatch.setenv(variable, "set")
    with pytest.raises(SystemExit, match="2"):
        cli.main(["--bench", "terminal-bench", "--pair", "sol", "--arm", "cli"])
    assert "use OPENAI_API_KEY" in capsys.readouterr().err


def test_help_documents_both_arms(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit, match="0"):
        cli.main(["--help"])
    help_text = capsys.readouterr().out
    for text in ("container Bash", "subscription", "native", "ADC", "swe-bench"):
        assert text in help_text
    _, _, options = help_text.partition("options:\n")
    options = " ".join(options.split())
    for text in (
        "--bench {terminal-bench,terminal-bench-science,swe-bench} Harbor dataset to run (required; no default).",
        "--pair {opus,sol,neon} Model pair to compare (required; no default).",
        "--arm {sagent,cli} Agent to run from the pair (required; no default).",
        "--effort {low,medium,high} Reasoning effort for the selected arm (default: medium).",
        "--jobs-dir JOBS_DIR Output root for Harbor results (default: /opt/scratch/artifacts/bench/harbor).",
        "--n-tasks N_TASKS Run the first N tasks in Harbor's order (default: all tasks).",
        "--concurrency CONCURRENCY Trials to run at once (default: 1).",
    ):
        assert text in options


def _harbor_spec(name: str) -> ModuleSpec:
    assert name == "harbor"
    return ModuleSpec(name, loader=None)


if __name__ == "__main__":
    from sagent.lib.testing.runner import test_main

    test_main(__file__)
