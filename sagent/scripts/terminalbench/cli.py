"""Compare sagent and a provider CLI on the same Harbor dataset.

Install the ``terminalbench`` extra (``pip install 'sagent[terminalbench]'``)
or, in the source checkout, install the optional ``bench`` dependency group.
Run one arm at a time with the same dataset, task count and effort. Harbor
writes the scores and per-trial results under --jobs-dir. Use only tasks and
images you trust; the native tools can read credentials in their container.

  sagent: host subscription login (anthropic-cli, openai-sub, or google-cli);
    container Bash only.
  cli: native in-container tools; configure short-lived benchmark credentials:
    opus: Claude Code with ANTHROPIC_API_KEY or CLAUDE_CODE_OAUTH_TOKEN.
      Set CLAUDE_FORCE_OAUTH=1 to select the token when both are configured.
    sol: Codex with OPENAI_API_KEY; do not enable auth.json copying.
    neon: Antigravity CLI with GEMINI_API_KEY or enterprise ADC (AGY_ADC_AUTH=true
      and an existing environment-side ADC identity).

These compare distinct tool and authentication surfaces, not identical setups.

Examples:
  python -m sagent.scripts.terminalbench --bench terminal-bench --pair sol --arm sagent
  python -m sagent.scripts.terminalbench --bench terminal-bench --pair sol --arm cli
  python -m sagent.scripts.terminalbench --bench terminal-bench-science --pair opus --arm cli
  python -m sagent.scripts.terminalbench --bench swe-bench --pair opus --arm sagent

"""

from __future__ import annotations

from importlib.util import find_spec
from pathlib import Path
from typing import TYPE_CHECKING, Final, Protocol, cast

import argparse
import os
import subprocess
import sys


if TYPE_CHECKING:
    from collections.abc import Sequence


_DATASETS: Final = {
    "terminal-bench": "terminal-bench/terminal-bench@5",
    "terminal-bench-science": "terminal-bench-science/terminal-bench-science@10",
    "swe-bench": "swe-bench/swe-bench-verified@sha256:235d6032d549851a936db3b5fe08807c4d385c12ee10e7be9c9786a1ff60563c",
}
_PAIRS: Final = {
    "opus": (
        "anthropic-cli/opus-5.5",
        "claude-code",
        "anthropic/claude-opus-5-5",
        "ANTHROPIC_API_KEY or CLAUDE_CODE_OAUTH_TOKEN",
    ),
    "sol": ("openai-sub/sol-6.2", "codex", "openai/gpt-6.2-sol", "OPENAI_API_KEY"),
    "neon": (
        "google-cli/gemini-neon-4.0",
        "antigravity-cli",
        "gemini/gemini-4-neon",
        "GEMINI_API_KEY or enterprise ADC",
    ),
}


class Flags(Protocol):
    """Parsed command-line flags."""

    bench: str
    pair: str
    arm: str
    effort: str
    jobs_dir: Path
    n_tasks: int | None
    concurrency: int


def main(argv: Sequence[str] | None = None) -> int:
    """Run one arm through Harbor and return its exit code.

    Args:
      argv: Arguments after the program name; sys.argv when omitted.

    Returns:
      code: Harbor's exit code.

    """
    parser = argparse.ArgumentParser(
        description=(__doc__ or "").strip(),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    _add_arguments(parser)
    flags = cast(Flags, parser.parse_args(argv))
    if find_spec("harbor") is None:
        parser.error(
            "Install Harbor with pip install 'sagent[terminalbench]' or, "
            "in the source checkout, uv sync --group bench.",
        )
    host_model, agent, model, auth = _PAIRS[flags.pair]
    tools = "native in-container CLI tools"
    if flags.arm == "sagent":
        agent, model = "sagent.scripts.terminalbench.agent:Sagent", host_model
        tools, auth = "host sagent with container Bash only", "host subscription login"
    elif agent == "codex" and (
        "CODEX_AUTH_JSON_PATH" in os.environ or "CODEX_FORCE_AUTH_JSON" in os.environ
    ):
        parser.error(
            "Unset CODEX_AUTH_JSON_PATH and CODEX_FORCE_AUTH_JSON; use OPENAI_API_KEY.",
        )
    jobs_dir = flags.jobs_dir / flags.bench / flags.pair / flags.arm / flags.effort
    sys.stdout.write(
        f"{agent} {model} ({flags.effort}): {tools}; {auth}\nResults: {jobs_dir}\n",
    )
    sys.stdout.flush()
    return subprocess.run(  # noqa: S603 -- Built here.
        [
            sys.executable,
            "-m",
            "harbor.cli.main",
            "run",
            "--dataset",
            _DATASETS[flags.bench],
            "--agent",
            agent,
            "--model",
            model,
            "--effort",
            flags.effort,
            "--jobs-dir",
            str(jobs_dir),
            "--n-concurrent",
            str(flags.concurrency),
            *(("--n-tasks", str(flags.n_tasks)) if flags.n_tasks is not None else ()),
        ],
        check=False,
    ).returncode


def _add_arguments(parser: argparse.ArgumentParser) -> None:
    """Register benchmark selection and run options."""
    parser.add_argument(
        "--bench",
        choices=_DATASETS,
        required=True,
        help="Harbor dataset to run (required; no default).",
    )
    parser.add_argument(
        "--pair",
        choices=_PAIRS,
        required=True,
        help="Model pair to compare (required; no default).",
    )
    parser.add_argument(
        "--arm",
        choices=("sagent", "cli"),
        required=True,
        help="Agent to run from the pair (required; no default).",
    )
    parser.add_argument(
        "--effort",
        choices=("low", "medium", "high"),
        default="medium",
        help="Reasoning effort for the selected arm (default: %(default)s).",
    )
    parser.add_argument(
        "--jobs-dir",
        type=Path,
        default=Path("/opt/scratch/artifacts/bench/harbor"),
        help="Output root for Harbor results (default: %(default)s).",
    )
    parser.add_argument(
        "--n-tasks",
        type=int,
        help="Run the first N tasks in Harbor's order (default: all tasks).",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=1,
        help="Trials to run at once (default: %(default)s).",
    )
