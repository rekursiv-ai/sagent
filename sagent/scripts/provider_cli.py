"""Headless provider commands shared by SWE-bench and Terminal-Bench."""

from __future__ import annotations

from typing import TYPE_CHECKING, Final, Literal

from sagent.providers.moonshot.sub import KimiCode


if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path


__all__ = ["PROVIDER_CLIS", "ProviderCLI", "provider_command"]

type ProviderCLI = Literal["claude", "codex", "agy", "dsh", "kimi", "kiro"]
PROVIDER_CLIS: Final[tuple[ProviderCLI, ...]] = (
    "claude",
    "codex",
    "agy",
    "dsh",
    "kimi",
    "kiro",
)


def provider_command[Prompt](
    agent: ProviderCLI,
    *,
    prompt: Prompt,
    log: Path,
    model: str | None,
    effort: str,
    kiro_env: Sequence[str] = (),
) -> list[str | Prompt]:
    """Build argv with the caller's literal prompt or shell-expansion marker.

    Args:
      agent: The installed provider CLI.
      prompt: The task instruction or the shell runner's marker for it.
      log: The per-trial log directory, also where Kimi keeps its journal.
      model: A model override, or ``None`` for the CLI's own default.
      effort: An effort override, or empty for the CLI's own default.
      kiro_env: Kiro's fresh home and runtime assignments, when not set by the shell.

    Returns:
      argv: The CLI's headless invocation, with ``prompt`` as one argument.

    """
    chosen = ["--model", model] if model is not None else []
    thinking = ["--effort", effort] if effort else []
    if agent == "claude":
        return [
            "claude",
            "-p",
            prompt,
            "--dangerously-skip-permissions",
            "--output-format",
            "json",
            *thinking,
            *chosen,
        ]
    if agent == "agy":
        return [
            "agy",
            "-p",
            prompt,
            # Do not share the conversation with another solve.
            "--new-project",
            "--dangerously-skip-permissions",
            "--disable-slash-commands",
            "--output-format",
            "stream-json",
            *thinking,
            *chosen,
        ]
    if agent == "dsh":
        # The headless profile names the model and effort and takes neither flag.
        return [
            "dsh",
            "--profile",
            "headless",
            "--json",
            "--permission-mode",
            "workspace-write",
            "--approval-policy",
            "never",
            prompt,
        ]
    if agent == "kimi":
        return [
            "env",
            "-u",
            "KIMI_CODE_API_KEY",
            f"KIMI_CODE_HOME={log / '.kimi-code'}",
            "KIMI_MODEL_PROVIDER_TYPE=kimi",
            f"KIMI_MODEL_BASE_URL={KimiCode.url}",
            *([f"KIMI_MODEL_NAME={model}"] if model is not None else []),
            *([f"KIMI_MODEL_THINKING_EFFORT={effort}"] if effort else []),
            "KIMI_DISABLE_TELEMETRY=true",
            "KIMI_CODE_NO_AUTO_UPDATE=true",
            "kimi",
            "--prompt",
            prompt,
            "--output-format",
            "stream-json",
        ]
    if agent == "kiro":
        return [
            "env",
            "-u",
            "KIRO_HOME",
            *kiro_env,
            "kiro-cli",
            "chat",
            "--v3",
            "--no-interactive",
            "--trust-all-tools",
            *chosen,
            # Ergo takes no effort level.
            *([] if effort == "none" else thinking),
            "--output-format",
            "stream-json",
            prompt,
        ]
    return [
        "codex",
        "exec",
        "--dangerously-bypass-approvals-and-sandbox",
        "--skip-git-repo-check",
        "--json",
        *(["-c", f"model_reasoning_effort={effort}"] if effort else []),
        *chosen,
        prompt,
    ]
