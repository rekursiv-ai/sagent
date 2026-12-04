"""Send sagent's Bash calls through the trial environment, never the host shell."""

from __future__ import annotations

from dataclasses import dataclass
from math import ceil
from typing import TYPE_CHECKING, Protocol, override

import shlex

from sagent.journal.types import BashResult
from sagent.tools.bash import Bash
from sagent.tools.types import ToolOutput, parse, whole_output


if TYPE_CHECKING:
    from collections.abc import Mapping

    from treekle import PlainTree

    from sagent.tools.types import ToolContext, ToolStreamingResult


class ExecResult(Protocol):
    """Output from the environment's command transport."""

    @property
    def stdout(self) -> str | None:
        """Return standard output, if any."""
        ...

    @property
    def stderr(self) -> str | None:
        """Return standard error, if any."""
        ...

    @property
    def return_code(self) -> int:
        """Return the process exit code."""
        ...


class Environment(Protocol):
    """The execution surface shared by Harbor trial environments."""

    async def exec(self, command: str, *, timeout_sec: int | None = None) -> ExecResult:
        """Run a command in the environment, as its configured user."""
        ...


@dataclass(frozen=True, slots=True, kw_only=True)
class ContainerBash(Bash):
    """Run Bash without streaming; use an explicit directory in each command."""

    environment: Environment
    description = (
        "Run Bash in the task container, starting at its default working directory. "
        "Directory changes last only for this call; combine cd and commands as needed."
    )

    @override
    def call(
        self,
        context: ToolContext,
        arguments: Mapping[str, PlainTree],
    ) -> ToolStreamingResult[BashResult, str, str]:
        """Pass the command to Harbor and publish its output on completion."""
        return whole_output(
            self._exec(parse(arguments, Bash.Arguments), context=context),
        )

    async def _exec(
        self,
        args: Bash.Arguments,
        *,
        context: ToolContext,
    ) -> ToolOutput[BashResult, str, str]:
        timeout = ceil(args.timeout / 1000) if args.timeout is not None else None
        argv = ("/bin/bash", "-c", args.command)
        result = await self.environment.exec(shlex.join(argv), timeout_sec=timeout)
        lines = (result.stdout or "", result.stderr or "")
        shown, truncated = context.view(lines, cap=self.max_result_chars)
        return ToolOutput(
            result=BashResult(command=argv, exit_code=result.return_code),
            stdout=lines[:1],
            stderr=lines[1:],
            shown=f"{shown}\n[exit {result.return_code}]" if truncated else None,
        )
