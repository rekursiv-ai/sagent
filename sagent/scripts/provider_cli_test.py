"""Tests for the benchmark runners' shared provider argv."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from sagent.scripts.provider_cli import provider_command


if TYPE_CHECKING:
    from pathlib import Path

    from sagent.scripts.provider_cli import ProviderCLI


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        (
            "claude",
            [
                "claude",
                "-p",
                None,
                "--dangerously-skip-permissions",
                "--output-format",
                "json",
            ],
        ),
        (
            "codex",
            [
                "codex",
                "exec",
                "--dangerously-bypass-approvals-and-sandbox",
                "--skip-git-repo-check",
                "--json",
                None,
            ],
        ),
        (
            "agy",
            [
                "agy",
                "-p",
                None,
                "--new-project",
                "--dangerously-skip-permissions",
                "--disable-slash-commands",
                "--output-format",
                "stream-json",
            ],
        ),
        (
            "dsh",
            [
                "dsh",
                "--profile",
                "headless",
                "--json",
                "--permission-mode",
                "workspace-write",
                "--approval-policy",
                "never",
                None,
            ],
        ),
        (
            "kiro",
            [
                "env",
                "-u",
                "KIRO_HOME",
                "kiro-cli",
                "chat",
                "--v3",
                "--no-interactive",
                "--trust-all-tools",
                "--output-format",
                "stream-json",
                None,
            ],
        ),
    ],
)
def test_provider_command_keeps_the_cli_default(
    name: ProviderCLI,
    expected: list[str | None],
    tmp_path: Path,
) -> None:
    assert (
        provider_command(name, prompt=None, log=tmp_path, model=None, effort="")
        == expected
    )


def test_kimi_command_uses_a_trial_home_and_console_model(tmp_path: Path) -> None:
    prompt = 'Fix $file "as stated"'
    assert provider_command(
        "kimi",
        prompt=prompt,
        log=tmp_path,
        model="k3.1-pro",
        effort="high",
    ) == [
        "env",
        "-u",
        "KIMI_CODE_API_KEY",
        f"KIMI_CODE_HOME={tmp_path / '.kimi-code'}",
        "KIMI_MODEL_PROVIDER_TYPE=kimi",
        "KIMI_MODEL_BASE_URL=https://api.kimi.ai/coding/v1",
        "KIMI_MODEL_NAME=k3.1-pro",
        "KIMI_MODEL_THINKING_EFFORT=high",
        "KIMI_DISABLE_TELEMETRY=true",
        "KIMI_CODE_NO_AUTO_UPDATE=true",
        "kimi",
        "--prompt",
        prompt,
        "--output-format",
        "stream-json",
    ]


if __name__ == "__main__":
    from sagent.lib.testing.runner import test_main

    test_main(__file__)
