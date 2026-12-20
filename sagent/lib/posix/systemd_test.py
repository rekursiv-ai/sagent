"""Running a command in a systemd scope of its own, and the runner that asks systemd."""

from __future__ import annotations

from typing import TYPE_CHECKING

import os
import shutil
import subprocess

import pytest

from sagent.lib.posix.systemd import Scoping, run, scope_argv


if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path


class _Run:
    """Answers ``systemd-run`` and ``systemd-run --version``, recording every argv."""

    def __init__(
        self,
        *,
        systemd_run: tuple[int, str] = (127, ""),
        version: tuple[int, str] = (127, ""),
    ) -> None:
        self.systemd_run = systemd_run
        self.version = version
        self.seen: list[list[str]] = []

    def __call__(self, argv: Sequence[str]) -> tuple[int, str]:
        self.seen.append(list(argv))
        return self.version if "--version" in argv else self.systemd_run


def test_a_scope_caps_memory_with_no_swap_and_runs_the_command() -> None:
    argv = scope_argv(unit="demo-job-ab-7", memory_mb=2_048, argv=["python", "-m", "x"])

    assert argv == [
        "systemd-run",
        "--user",
        "--scope",
        "--quiet",
        "--unit",
        "demo-job-ab-7",
        "-p",
        "MemoryMax=2048M",
        "-p",
        "MemorySwapMax=0",
        "--",
        "python",
        "-m",
        "x",
    ]


def test_a_scope_with_no_cap_sets_no_memory_property_and_runs_the_command() -> None:
    argv = scope_argv(unit="demo-process-1", memory_mb=None, argv=["python", "-V"])

    assert argv == [
        "systemd-run",
        "--user",
        "--scope",
        "--quiet",
        "--unit",
        "demo-process-1",
        "--",
        "python",
        "-V",
    ]


def test_a_scope_with_no_unit_lets_systemd_name_it() -> None:
    assert scope_argv(memory_mb=None, argv=["true"]) == [
        "systemd-run",
        "--user",
        "--scope",
        "--quiet",
        "--",
        "true",
    ]


@pytest.mark.parametrize(
    ("version", "verbatim"),
    [
        ((0, "systemd 255 (255.4-1ubuntu8.6)\n+PAM +AUDIT\n"), True),
        ((0, "systemd 254 (254.5-1)\n"), True),
        ((0, "systemd 249 (249.11-0ubuntu3.12)\n"), False),
        ((127, ""), False),
    ],
)
def test_a_dollar_reaches_the_command_as_written(
    version: tuple[int, str],
    verbatim: bool,
) -> None:
    """From 254, systemd-run expands ``$`` unless told not to; older ones refuse that."""
    fake = _Run(version=version)
    command = ["sh", "-c", 'printf "%s\\n" "$$"']

    argv = scope_argv(unit="u", memory_mb=64, argv=command, run=fake)

    assert ("--expand-environment=no" in argv) is verbatim
    assert argv[argv.index("--") + 1 :] == command
    assert fake.seen == [["systemd-run", "--version"]]


def test_a_command_without_a_dollar_asks_systemd_nothing() -> None:
    fake = _Run(version=(0, "systemd 255 (255.4)\n"))

    argv = scope_argv(unit="u", memory_mb=64, argv=["true"], run=fake)

    assert "--expand-environment=no" not in argv
    assert fake.seen == []


@pytest.mark.parametrize(
    ("runtime_sec", "runtime_property"),
    [(70, "RuntimeMaxSec=70"), (0.5, "RuntimeMaxSec=0.5")],
)
def test_a_scope_deadline_kills_the_scope_at_its_runtime_limit(
    runtime_sec: float,
    runtime_property: str,
) -> None:
    argv = scope_argv(
        unit="demo-job-test",
        memory_mb=128,
        runtime_sec=runtime_sec,
        argv=["true"],
    )

    assert argv[argv.index("MemorySwapMax=0") + 1 : argv.index("--")] == [
        "-p",
        runtime_property,
        "-p",
        "KillSignal=SIGKILL",
    ]


def test_scoping_asks_systemd_once_and_scopes_each_command_where_it_can() -> None:
    fake = _Run(systemd_run=(0, ""))
    scoping = Scoping(fake)

    first = scoping.argv(["a"], unit="demo-terminal-1")
    second = scoping.argv(["b"], unit="demo-terminal-2")
    unnamed = scoping.argv(["c"])

    assert fake.seen == [scope_argv(memory_mb=None, argv=["true"])]
    assert first == scope_argv(unit="demo-terminal-1", memory_mb=None, argv=["a"])
    assert second[-2:] == ["--", "b"]
    assert unnamed == ["systemd-run", "--user", "--scope", "--quiet", "--", "c"]


def test_scoping_asks_its_own_systemd_whether_a_dollar_must_be_kept() -> None:
    fake = _Run(systemd_run=(0, ""), version=(0, "systemd 255 (255.4)\n"))

    argv = Scoping(fake).argv(["echo", "$HOME"], unit="u")

    assert "--expand-environment=no" in argv
    assert ["systemd-run", "--version"] in fake.seen


def test_scoping_without_systemd_runs_each_command_as_it_is() -> None:
    fake = _Run()
    scoping = Scoping(fake)

    assert scoping.argv(["a"], unit="u") == ["a"]
    assert scoping.argv(["b"], unit="u") == ["b"]
    assert len(fake.seen) == 1


def test_run_returns_the_programs_exit_code_and_output(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: list[list[str]] = []
    options: list[dict[str, object]] = []

    def finished(
        argv: list[str],
        *,
        env: dict[str, str],
        **kwargs: object,
    ) -> subprocess.CompletedProcess[str]:
        del env
        seen.append(argv)
        options.append(kwargs)
        return subprocess.CompletedProcess(argv, 3, stdout="hi\n", stderr="")

    monkeypatch.setattr(subprocess, "run", finished)

    assert run(["sh", "-c", "exit 3"]) == (3, "hi\n")
    assert run(["no-such-program-anywhere"]) == (127, "")
    assert seen == [[shutil.which("sh"), "-c", "exit 3"]]
    assert options == [
        {
            "stdin": subprocess.DEVNULL,
            "capture_output": True,
            "text": True,
            "check": False,
            "timeout": 30,
        },
    ]


@pytest.mark.parametrize(
    ("set_runtime", "lingers", "expected"),
    [(False, True, "logind"), (True, True, "/run/user/7"), (False, False, None)],
    ids=["unset, lingering", "set", "unset, no manager"],
)
def test_run_gives_a_login_without_pam_the_runtime_folder_logind_keeps(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    set_runtime: bool,
    lingers: bool,
    expected: str | None,
) -> None:
    seen: list[str | None] = []

    def finished(
        argv: list[str],
        *,
        env: dict[str, str],
        **kwargs: object,
    ) -> subprocess.CompletedProcess[str]:
        del kwargs
        seen.append(env.get("XDG_RUNTIME_DIR"))
        return subprocess.CompletedProcess(argv, 0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", finished)
    if set_runtime:
        monkeypatch.setenv("XDG_RUNTIME_DIR", "/run/user/7")
    else:
        monkeypatch.delenv("XDG_RUNTIME_DIR", raising=False)
    if lingers:
        (tmp_path / str(os.getuid())).mkdir()

    run(["sh", "-c", "true"], logind=tmp_path)

    assert seen == [
        str(tmp_path / str(os.getuid())) if expected == "logind" else expected,
    ]


def test_run_says_124_for_a_program_that_runs_out_of_time(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def too_slow(*args: object, **kwargs: object) -> None:
        del args, kwargs
        raise subprocess.TimeoutExpired(cmd="sleep", timeout=30)

    monkeypatch.setattr(subprocess, "run", too_slow)

    assert run(["sh"]) == (124, "")


if __name__ == "__main__":
    from sagent.lib.testing.runner import test_main

    test_main(__file__)
