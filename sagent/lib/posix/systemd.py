"""Run a command in a systemd scope of its own, where systemd's user manager runs.

A process started in a session of its own still sits in its launcher's cgroup. When
the service manager stops that cgroup -- a terminal window closing stops its scope, a
daemon's unit stopping stops its own -- it kills every process left there. A scope of
its own takes the process out of reach; a computer with no user manager to ask (macOS,
or Linux outside a user session) runs the command as it is.

Typical usage example:

  argv = Scoping().argv(["chrome", "--headless=new"])
  subprocess.Popen(argv, start_new_session=True)
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Final, Protocol

import os
import re
import shutil
import subprocess

from sagent.lib.userdirs import runtime_dir_variables


if TYPE_CHECKING:
    from collections.abc import Sequence


__all__ = ["Run", "Scoping", "run", "scope_argv"]

_EXPANDS_SINCE: Final = 254
"""The first systemd whose ``systemd-run`` rewrites ``$`` in the command it runs unless
told ``--expand-environment=no``, a switch older ones refuse."""


class Run(Protocol):
    """Runs one argv list and returns its exit code and standard output."""

    def __call__(self, argv: Sequence[str]) -> tuple[int, str]:
        """Run ``argv`` to its end; a program that is missing exits 127."""
        ...


# A login without PAM (sshd's ``UsePAM no``) sets no ``XDG_RUNTIME_DIR``, and
# ``systemctl --user`` and ``systemd-run --user`` then find no manager, though linger
# keeps one running at logind's folder.
def run(argv: Sequence[str], *, logind: Path = Path("/run/user")) -> tuple[int, str]:
    """Run ``argv`` with no input, for at most 30 seconds.

    Args:
      argv: The program and its arguments.
      logind: Where logind keeps each user's runtime folder, given to ``argv`` when
        the environment names none.

    Returns:
      code: Its exit code; 127 when the program is not on ``PATH``, and 124 when it
        ran out of time.
      out: Its standard output.

    """
    program = shutil.which(argv[0])
    if program is None:
        return 127, ""
    try:
        done = subprocess.run(  # noqa: S603 -- fixed argv.
            [program, *argv[1:]],
            env={**os.environ, **runtime_dir_variables(logind=logind)},
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            check=False,
            timeout=30,
        )
    except subprocess.TimeoutExpired:
        return 124, ""
    return done.returncode, done.stdout


# Asked once, with a scope that runs nothing: a service manager stops the children in
# its own group with it, unless each has a scope.
class Scoping:
    """Puts a process it starts in a scope of its own where systemd can.

    Args:
      run: Runs ``systemd-run`` once, to learn whether a process can have a scope.

    """

    def __init__(self, run: Run = run) -> None:
        self._run = run
        self._scoped: bool | None = None
        """Whether a process gets a scope of its own; ``None`` until first asked."""

    def argv(self, argv: list[str], *, unit: str = "") -> list[str]:
        """Return ``argv`` run in the scope ``unit`` where ``systemd-run`` works.

        Args:
          argv: The command.
          unit: The scope's name, ``NAME.scope``; empty lets systemd choose one.

        Returns:
          argv: The whole command: ``argv`` itself where no scope can be had.

        """
        if self._scoped is None:
            probe = scope_argv(memory_mb=None, argv=["true"])
            self._scoped = self._run(probe)[0] == 0
        if not self._scoped:
            return argv
        return scope_argv(unit=unit, memory_mb=None, argv=argv, run=self._run)


def scope_argv(
    *,
    unit: str = "",
    memory_mb: int | None,
    argv: Sequence[str],
    runtime_sec: float | None = None,
    run: Run = run,
) -> list[str]:
    """Return the ``systemd-run`` command that runs ``argv`` in a scope of its own.

    Args:
      unit: The scope's name, ``NAME.scope``; empty lets systemd choose one.
      memory_mb: The cap, in MiB, with no swap beside it; ``None`` for no cap, which
        leaves swap as systemd's default too.
      argv: The command to run in it, which reaches it as written.
      runtime_sec: Kill the entire scope at this deadline, even without its daemon.
      run: Runs ``systemd-run --version`` when ``argv`` holds a ``$``.

    Returns:
      argv: The whole command.

    """
    return [
        "systemd-run",
        "--user",
        "--scope",
        "--quiet",
        *(["--expand-environment=no"] if _expands(argv, run=run) else []),
        *(["--unit", unit] if unit else []),
        *(
            []
            if memory_mb is None
            else ["-p", f"MemoryMax={memory_mb}M", "-p", "MemorySwapMax=0"]
        ),
        *(
            []
            if runtime_sec is None
            else ["-p", f"RuntimeMaxSec={runtime_sec:g}", "-p", "KillSignal=SIGKILL"]
        ),
        "--",
        *argv,
    ]


# Only a ``$`` is rewritten, so a command without one runs alike on every systemd and
# needs no question asked.
def _expands(argv: Sequence[str], *, run: Run) -> bool:
    """Whether ``systemd-run`` would rewrite a ``$`` of ``argv`` (``$$`` becomes ``$``)."""
    if not any("$" in arg for arg in argv):
        return False
    code, out = run(["systemd-run", "--version"])
    found = re.match(r"systemd (\d+)", out)
    return code == 0 and found is not None and int(found[1]) >= _EXPANDS_SINCE
