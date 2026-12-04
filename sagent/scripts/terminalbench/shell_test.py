"""Test the Bash boundary without a model, a container, or Harbor installed."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import pytest

from sagent.scripts.terminalbench import shell
from sagent.tools.types import ToolContext


if TYPE_CHECKING:
    from pathlib import Path


@dataclass(frozen=True, slots=True, kw_only=True)
class _Result:
    stdout: str | None = "inside\n"
    stderr: str | None = "notice\n"
    return_code: int = 7


@dataclass(slots=True, kw_only=True)
class _Environment:
    result: _Result = _Result()
    argument: str = ""
    timeout: int | None = None

    async def exec(self, command: str, *, timeout_sec: int | None = None) -> _Result:
        self.argument = command
        self.timeout = timeout_sec
        return self.result


@pytest.mark.asyncio
async def test_bash_uses_the_trial_environment(tmp_path: Path) -> None:
    environment = _Environment()
    bash = shell.ContainerBash(environment=environment)
    context = ToolContext(cwd=tmp_path)
    call = bash.call(
        context,
        {"command": "pwd", "description": "Print path", "timeout": 1001},
    )
    result = await call.result
    assert result.exit_code == 7
    assert result.command == ("/bin/bash", "-c", "pwd")
    assert environment.argument == "/bin/bash -c pwd"
    assert environment.timeout == 2
    assert context.cwd == tmp_path
    assert [line async for line in call.stdout] == ["inside\n"]
    assert [line async for line in call.stderr] == ["notice\n"]
    assert call.shown is not None
    assert await call.shown is None


@pytest.mark.asyncio
async def test_bash_reports_truncation_and_missing_output(tmp_path: Path) -> None:
    text = "start " + "x" * 100 + " end"
    environment = _Environment(result=_Result(stdout=text, stderr=None))
    bash = shell.ContainerBash(environment=environment, max_result_chars=20)
    call = bash.call(
        ToolContext(cwd=tmp_path),
        {"command": "cd /app && pwd", "description": "Print path"},
    )
    result = await call.result
    assert result.exit_code == 7
    assert environment.argument == "/bin/bash -c 'cd /app && pwd'"
    assert environment.timeout is None
    assert [line async for line in call.stdout] == [text]
    assert [line async for line in call.stderr] == [""]
    assert call.shown is not None
    shown = await call.shown
    assert shown is not None
    assert shown.endswith("\n[exit 7]")
    assert text not in shown


@pytest.mark.asyncio
async def test_bash_preserves_error_only_output(tmp_path: Path) -> None:
    environment = _Environment(result=_Result(stdout=None))
    bash = shell.ContainerBash(environment=environment)
    call = bash.call(
        ToolContext(cwd=tmp_path),
        {"command": "false", "description": "Fail"},
    )
    assert [line async for line in call.stdout] == [""]
    assert [line async for line in call.stderr] == ["notice\n"]
    assert (await call.result).exit_code == 7


if __name__ == "__main__":
    from sagent.lib.testing.runner import test_main

    test_main(__file__)
