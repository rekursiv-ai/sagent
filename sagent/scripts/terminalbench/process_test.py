"""Tests for running host commands."""

from __future__ import annotations

from typing import TYPE_CHECKING

import time

from sagent.scripts.terminalbench.process import Command, Exit, host_env, run


if TYPE_CHECKING:
    from pathlib import Path

    import pytest


def test_run_writes_output_and_returns_the_exit_code(tmp_path: Path) -> None:
    output = tmp_path / "out.txt"
    code = run(
        Command(
            argv=["sh", "-c", 'read line; echo "$line $X" >&2; exit 3'],
            cwd=tmp_path,
            env={"X": "there", "PATH": "/usr/bin:/bin"},
            stdin="hi\n",
            output=output,
        ),
    )
    assert (code, output.read_text()) == (Exit(code=3), "hi there\n")


def test_run_kills_the_whole_group_at_its_limit(tmp_path: Path) -> None:
    started = time.monotonic()
    ended = run(
        Command(
            argv=["sh", "-c", "sleep 30 & wait"],
            cwd=tmp_path,
            output=tmp_path / "out.txt",
            timeout_sec=0.02,
        ),
    )
    assert ended == Exit(code=-9, timed_out=True)
    assert time.monotonic() - started < 1


def test_host_env_puts_extracted_tools_first(tmp_path: Path) -> None:
    (tmp_path / "usr" / "bin").mkdir(parents=True)
    (tmp_path / "usr" / "lib" / "x86_64-linux-gnu").mkdir(parents=True)
    env = host_env(tmp_path)
    assert env["PATH"].startswith(f"{tmp_path}/usr/bin:")
    assert env["LD_LIBRARY_PATH"].startswith(f"{tmp_path}/usr/lib/x86_64-linux-gnu")


def test_host_env_leaves_the_environment_without_tools(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("PATH", "/a")
    monkeypatch.delenv("LD_LIBRARY_PATH", raising=False)
    env = host_env(tmp_path / "absent")
    assert (env["PATH"], "LD_LIBRARY_PATH" in env) == ("/a", False)


if __name__ == "__main__":
    from sagent.lib.testing.runner import test_main

    test_main(__file__)
