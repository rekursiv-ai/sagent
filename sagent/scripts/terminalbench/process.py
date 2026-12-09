"""Run one host command to its end or its time limit, its whole process group with it."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from contextlib import nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

import os
import signal
import subprocess


if TYPE_CHECKING:
    from collections.abc import Callable


__all__ = ["Command", "Exit", "Runner", "host_env", "run"]


@dataclass(frozen=True, slots=True, kw_only=True)
class Command:
    """A host command, where it runs, and where its output goes."""

    argv: Sequence[str]
    cwd: Path
    env: Mapping[str, str] = field(default_factory=dict[str, str])
    """Its whole environment; ``host_env()`` when empty."""

    stdin: str = ""
    output: Path | None = None
    """The file its stdout and stderr are appended to; inherited when ``None``."""

    timeout_sec: float = float("inf")


@dataclass(frozen=True, slots=True, kw_only=True)
class Exit:
    """How a command ended."""

    code: int
    timed_out: bool = False
    """Killed at its time limit; ``code`` is then -9."""


type Runner = Callable[[Command], Exit]


def run(command: Command) -> Exit:
    """Run ``command`` in a session of its own; kill the session at its time limit.

    Args:
      command: What runs, where, for how long.

    Returns:
      exit: Its exit code, and whether its time ran out.

    """
    with command.output.open("ab") if command.output else nullcontext() as sink:
        process = subprocess.Popen(  # noqa: S603 -- Every argv is built by this package.
            list(command.argv),
            cwd=command.cwd,
            env=dict(command.env) or host_env(),
            stdin=subprocess.PIPE,
            stdout=sink,
            stderr=subprocess.STDOUT if sink else None,
            text=True,
            start_new_session=True,
        )
        limit = None if command.timeout_sec == float("inf") else command.timeout_sec
        timed_out = False
        try:
            _ = process.communicate(command.stdin, timeout=limit)
        except subprocess.TimeoutExpired:
            timed_out = True
        finally:
            # The sandbox's processes share the session: one kill reaches them all.
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGKILL)
                _ = process.wait()
    return Exit(code=process.returncode, timed_out=timed_out)


def host_env(
    tools: Path = Path("/opt/scratch/caches/tb-sandbox/tools/root"),
) -> dict[str, str]:
    """Return this process's environment, with ``tools`` first on the paths when present.

    Args:
      tools: A tree of ``dpkg -x``-extracted packages, for a host that lacks
        squashfuse or squashfs-tools and has no root to install them.

    Returns:
      env: For the host-side commands: mounts, packing, the sandbox launcher.

    """
    env = dict(os.environ)
    if (tools / "usr" / "bin").is_dir():
        env["PATH"] = f"{tools}/usr/bin:{env.get('PATH', '/usr/bin:/bin')}"
        libraries = [
            str(p) for p in sorted((tools / "usr" / "lib").glob("*-linux-gnu"))
        ]
        env["LD_LIBRARY_PATH"] = ":".join(
            [*libraries, *filter(None, [env.get("LD_LIBRARY_PATH", "")])],
        )
    return env
