"""Tests for the SWE-bench driver: solving, grading, and the report, no network or Docker."""

from __future__ import annotations

from collections.abc import Callable, Generator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, TextIO, cast
from unittest.mock import Mock, patch

import argparse
import inspect
import logging
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import threading

from treekle import PlainTree, ReadError, json_dumps, json_loads

import pytest

from sagent.journal.jsonl import record_line
from sagent.journal.types import SessionContext, TokenUsage, UserMessage
from sagent.lib.userdirs import cache_dir
from sagent.scripts.swebench import cli
from sagent.scripts.swebench.cli import (
    Agent,
    Lockstep,
    Mirrors,
    Task,
    Usage,
    command,
    prompt,
    report,
    run,
    solve,
    usage,
)


if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from sagent.journal.types import SessionRecord


_TASK = Task(
    instance_id="o__r-1",
    repo="o/r",
    base_commit="abc",
    problem_statement="  The bug.\n",
)


@dataclass(slots=True, kw_only=True)
class _Git:
    """Plays git, the agents, and the harness: inits make a directory, a diff a patch."""

    calls: list[tuple[list[str], Path, str, float, Path | None]] = field(
        default_factory=list,
    )
    patch: bytes = b"diff --git a/x b/x\n"
    fail: str = ""
    """A command word that makes the call fail."""

    code: int = 7
    """What every agent exits with."""

    printed: str = ""
    """What every agent prints."""

    attempts: list[tuple[int, str]] = field(default_factory=list)
    """The first agent calls' exit codes and output, in turn; then ``code``, ``printed``."""

    meet: threading.Barrier | None = None
    """When set, every agent call waits here until as many have started."""

    meet_sec: float = 5.0
    """How long an agent call waits at ``meet`` before the barrier breaks."""

    crash: str = ""
    """A command word that makes the call raise, as a killed or broken run would."""

    lock: threading.Lock = field(default_factory=threading.Lock)

    def __call__(
        self,
        argv: Sequence[str],
        cwd: Path,
        stdin: str,
        timeout_sec: float,
        output: Path | None,
    ) -> int:
        with self.lock:
            self.calls.append((list(argv), cwd, stdin, timeout_sec, output))
        if self.crash and self.crash in argv:
            raise OSError(self.crash)
        if self.fail and self.fail in argv:
            return 1
        if argv[:2] in (["git", "clone"], ["git", "init"]):
            Path(argv[-1]).mkdir(parents=True)
        if output is not None and argv[0] == "git":
            _ = output.write_text("")
        for arg in argv:
            if arg.startswith("--output="):
                _ = Path(arg.removeprefix("--output=")).write_bytes(self.patch)
        if argv[0] in ("nice", "env"):
            with self.lock:
                code, printed = (
                    self.attempts.pop(0) if self.attempts else (self.code, self.printed)
                )
            if output is not None:
                _ = output.write_text(printed)
            if self.meet is not None:
                _ = self.meet.wait(timeout=self.meet_sec)
            return code
        return 0

    def argvs(self) -> list[list[str]]:
        return [call[0] for call in self.calls]


def _solve(
    tmp_path: Path,
    git: cli.Runner,
    *tasks: Task,
    model: str | None = None,
    jobs: int = 1,
    agent: Agent = "sagent",
    hold_sec: float = 0.0,
    lockstep: Lockstep | None = None,
) -> int:
    return solve(
        agent,
        tasks or (_TASK,),
        out=tmp_path / "out",
        mirrors=Mirrors(root=tmp_path / "mirrors"),
        work=tmp_path / "work",
        model=model,
        effort="medium",
        timeout_sec=5.0,
        jobs=jobs,
        hide=[tmp_path / "hidden"],
        hold_sec=hold_sec,
        lockstep=lockstep,
        run=git,
    )


def _sized_tasks(**sizes: int) -> list[Task]:
    return [
        Task(
            instance_id=f"{repo}-{n}",
            repo=repo,
            base_commit="c",
            problem_statement="p",
        )
        for repo, size in sizes.items()
        for n in range(size)
    ]


def _graded(out: Path, agent: str, **resolved: bool) -> None:
    for instance, ok in resolved.items():
        root = out / agent / "logs" / "run_evaluation" / agent / agent / instance
        root.mkdir(parents=True)
        _ = (root / "report.json").write_text(
            json_dumps({instance: {"resolved": ok, "tests_status": {}}}),
        )


def _logged(out: Path, agent: str, instance: str, name: str, *lines: PlainTree) -> None:
    log = out / agent / "logs" / instance
    log.mkdir(parents=True, exist_ok=True)
    _ = (log / name).write_text("".join(json_dumps(line) + "\n" for line in lines))


def _session(out: Path, instance: str, *records: SessionRecord) -> None:
    log = out / "sagent" / "logs" / instance
    log.mkdir(parents=True, exist_ok=True)
    _ = (log / "session.jsonl").write_bytes(b"".join(record_line(r) for r in records))


def _sagent_usage(spend: float, prompt_tokens: int, response: int) -> TokenUsage:
    return TokenUsage(
        info={
            "request": prompt_tokens - 3,
            "response": response,
            "cache_write": 1,
            "cache_write_1h": 1,
            "cache_read": 1,
            "spend_usd": spend,
        },
    )


def _claude_result(cost: float, prompt_tokens: int, output: int) -> PlainTree:
    return {
        "type": "result",
        "total_cost_usd": cost,
        "usage": {
            "input_tokens": prompt_tokens - 2,
            "cache_creation_input_tokens": 1,
            "cache_read_input_tokens": 1,
            "output_tokens": output,
        },
    }


def test_every_agent_is_asked_the_same() -> None:
    assert prompt(_TASK) == (
        "The bug.\n\nResolve the issue above by editing the repository in the current"
        " directory. Change only what the fix needs. Do not commit."
    )


def test_each_agent_runs_headless_with_its_permission_prompts_off(
    tmp_path: Path,
) -> None:
    main_py = Path(cli.__file__).resolve().parents[2] / "__main__.py"
    assert command("sagent", _TASK, log=tmp_path, model=None, effort="low") == [
        "env",
        f"XDG_STATE_HOME={tmp_path / '.local' / 'state'}",
        "sh",
        str(main_py),
        "--session",
        str(tmp_path / "session.jsonl"),
        "--effort",
        "low",
    ]
    assert command("claude", _TASK, log=tmp_path, model="opus", effort="low") == [
        "claude",
        "-p",
        prompt(_TASK),
        "--dangerously-skip-permissions",
        "--output-format",
        "json",
        "--effort",
        "low",
        "--model",
        "opus",
    ]
    assert command("codex", _TASK, log=tmp_path, model=None, effort="low") == [
        "codex",
        "exec",
        "--dangerously-bypass-approvals-and-sandbox",
        "--skip-git-repo-check",
        "--json",
        "-c",
        "model_reasoning_effort=low",
        prompt(_TASK),
    ]
    assert command("agy", _TASK, log=tmp_path, model="neon", effort="low") == [
        "agy",
        "-p",
        prompt(_TASK),
        "--new-project",
        "--dangerously-skip-permissions",
        "--disable-slash-commands",
        "--output-format",
        "stream-json",
        "--effort",
        "low",
        "--model",
        "neon",
    ]
    bare = command("sagent-noskills", _TASK, log=tmp_path, model=None, effort="high")
    assert bare[:9] == [
        "env",
        f"XDG_STATE_HOME={tmp_path / '.local' / 'state'}",
        "sh",
        str(main_py),
        "--session",
        str(tmp_path / "session.jsonl"),
        "--effort",
        "high",
        "--tools",
    ]
    assert bare[9:] == [
        "Bash",
        "Read",
        "Write",
        "Edit",
        "Grep",
        "Glob",
        "List",
        "WebSearch",
        "WebFetch",
        "PaperSearch",
        "PaperDetails",
        "PaperAuthor",
        "PaperFetch",
        "Memory",
        "PlayAudio",
        "AgentSpawn",
        "AgentSend",
        "AgentSelf",
        "AgentSession",
        "BackgroundTask",
    ]


def test_sagent_tasks_never_share_the_state_their_peers_are_found_in(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Each task's sagent sees only its own team: no other task is a peer to message.

    sagent finds peers through the daemon under its state dir; a shared one let
    one task's agent message another's.
    """
    said = tmp_path / "said"
    script = tmp_path / "bin" / "sh"
    script.parent.mkdir()
    # Stands in for ``sh __main__.py``: records the state dir sagent would read.
    script.write_text(f'#!/bin/sh\necho "$XDG_STATE_HOME" >> {said}\n')
    script.chmod(0o700)
    monkeypatch.setenv("PATH", f"{script.parent}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "shared"))
    logs = [tmp_path / "logs" / n for n in ("a", "b")]
    for log in logs:
        log.mkdir(parents=True)
        argv = command("sagent", _TASK, log=log, model=None, effort="low")
        assert cli._run(argv, log, "", 5.0, None) == 0
    assert said.read_text().splitlines() == [
        str(log / ".local" / "state") for log in logs
    ]


@pytest.mark.parametrize("agent", ["sagent-noskills", "claude"])
def test_a_task_is_solved_in_a_fresh_checkout_and_its_patch_kept(
    tmp_path: Path,
    agent: Agent,
) -> None:
    git = _Git()

    assert _solve(tmp_path, git, model="m", agent=agent) == 1

    mirror = tmp_path / "mirrors" / "o__r.git"
    checkout = tmp_path / "work" / "o__r-1"
    log = tmp_path / "out" / agent / "logs" / "o__r-1"
    argv = command(agent, _TASK, log=log, model="m", effort="medium")
    url = "https://github.com/o/r.git"
    diff = f"--output={log / 'patch.diff'}"
    preflight = tmp_path / "work" / "o__r-1.preflight"
    installs = tmp_path / "work" / "o__r-1.installs"
    assert git.calls == [
        (
            ["git", "clone", "--quiet", "--mirror", url, str(mirror)],
            tmp_path / "mirrors",
            "",
            3600.0,
            None,
        ),
        (["git", "init", "--quiet", str(checkout)], tmp_path / "work", "", 600.0, None),
        (
            [
                "git",
                "fetch",
                "--quiet",
                "--no-tags",
                "--no-write-fetch-head",
                str(mirror),
                "abc",
            ],
            checkout,
            "",
            600.0,
            None,
        ),
        (["git", "checkout", "--quiet", "--detach", "abc"], checkout, "", 600.0, None),
        (
            ["git", "reflog", "expire", "--expire=now", "--all"],
            checkout,
            "",
            600.0,
            None,
        ),
        (["git", "for-each-ref"], checkout, "", 600.0, preflight),
        (["git", "log", "--all", "--oneline", "abc.."], checkout, "", 600.0, preflight),
        (
            [
                "nice",
                "-n",
                "19",
                "bwrap",
                # A run out of time kills bwrap; all the agent started dies with it.
                "--die-with-parent",
                "--unshare-pid",
                "--dev-bind",
                "/",
                "/",
                "--proc",
                "/proc",
                # A /tmp of its own: no task finds what another left there.
                "--tmpfs",
                tempfile.gettempdir(),
                "--tmpfs",
                str(tmp_path / "hidden"),
                # The runner's python stays on the agent's PATH, but no install
                # lands in it, or in the interpreter it is made from, for the next
                # task to import.
                "--ro-bind",
                str(Path(sys.prefix).resolve()),
                str(Path(sys.prefix).resolve()),
                "--ro-bind",
                str(Path(sys.base_prefix).resolve()),
                str(Path(sys.base_prefix).resolve()),
                "--bind",
                str(checkout),
                str(checkout),
                "--bind",
                str(log),
                str(log),
                "--bind",
                str(installs),
                str(installs),
                "--setenv",
                "PYTHONUSERBASE",
                str(installs),
                "--setenv",
                "PIP_CACHE_DIR",
                str(installs / "pip-cache"),
                "--chdir",
                str(checkout),
                "--",
                *argv,
            ],
            checkout,
            prompt(_TASK) if agent == "sagent-noskills" else "",
            5.0,
            log / "stdout.txt",
        ),
        (["git", "add", "--all"], checkout, "", 600.0, None),
        (["git", "diff", "--cached", "--binary", diff], checkout, "", 600.0, None),
    ]
    (line,) = (tmp_path / "out" / agent / "predictions.jsonl").read_text().splitlines()
    predicted = json_loads(line, dict[str, object])
    wall_sec = predicted.pop("wall_sec")
    assert isinstance(wall_sec, float)
    assert 0.0 <= wall_sec < 5.0
    assert predicted == {
        "instance_id": "o__r-1",
        "model_name_or_path": agent,
        "model_patch": "diff --git a/x b/x\n",
        "exit_code": 7,
    }
    assert not checkout.exists()
    assert sorted(p.name for p in (tmp_path / "work").iterdir()) == []


def test_a_runner_on_its_base_python_binds_it_read_only_once(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Run outside a venv, the runner's python is its own base."""
    monkeypatch.setattr(sys, "base_prefix", sys.prefix)

    argv = cli._confined(
        ["true"],
        hide=[],
        own=(tmp_path,),
        installs=tmp_path / "installs",
    )

    assert argv.count("--ro-bind") == 1


def test_an_install_the_task_cannot_remove_neither_fails_it_nor_the_next_try(
    tmp_path: Path,
) -> None:
    """As a Go module cache leaves it: a directory its owner may not write."""
    git = _Git(code=0)
    locked: list[Path] = []

    def installing(
        argv: Sequence[str],
        cwd: Path,
        stdin: str,
        timeout_sec: float,
        output: Path | None,
    ) -> int:
        if argv[0] == "nice":
            where = Path(argv[argv.index("PYTHONUSERBASE") + 1]) / "mod"
            (where / "pkg").mkdir(parents=True, exist_ok=True)
            where.chmod(0o500)
            locked.append(where)
        return git(argv, cwd, stdin, timeout_sec, output)

    try:
        assert _solve(tmp_path, installing) == 1
        (tmp_path / "out" / "sagent" / "predictions.jsonl").unlink()
        assert _solve(tmp_path, installing) == 1
    finally:
        for where in locked:
            where.chmod(0o700)
    assert locked == [tmp_path / "work" / "o__r-1.installs" / "mod"] * 2


@pytest.mark.parametrize(
    ("leaks", "named"),
    [("for-each-ref", "git for-each-ref"), ("log", "git log --all --oneline abc..")],
)
def test_a_checkout_holding_a_ref_or_later_history_never_reaches_the_agent(
    tmp_path: Path,
    leaks: str,
    named: str,
) -> None:
    """An agent must not reach the fix through a later branch, tag, or commit."""
    with pytest.raises(RuntimeError, match=named):
        cli._require_base_only(tmp_path / "o__r-1", "abc", run=_Leaking(leaks=leaks))
    assert list(tmp_path.iterdir()) == []


@dataclass(frozen=True, slots=True, kw_only=True)
class _Leaking:
    """Plays git in a checkout where one command prints what it holds past the base."""

    leaks: str

    def __call__(
        self,
        argv: Sequence[str],
        cwd: Path,
        stdin: str,
        timeout_sec: float,
        output: Path | None,
    ) -> int:
        del cwd, stdin, timeout_sec
        assert output is not None
        _ = output.write_text("fix\n" if argv[1] == self.leaks else "")
        return 0


_AGY_ERROR = json_dumps({"event": "result", "result": {"status": "ERROR", "usage": {}}})
_AGY_DONE = json_dumps(
    {
        "event": "result",
        "result": {
            "status": "SUCCESS",
            "usage": {
                "input_tokens": 100,
                "output_tokens": 10,
                "thinking_tokens": 5,
                "cache_read_tokens": 900,
            },
        },
    },
)


@pytest.mark.parametrize(
    ("agent", "code", "printed"),
    [
        ("sagent", 1, ""),
        ("claude", 1, ""),
        ("agy", 0, f"{_AGY_ERROR}\n"),
        ("agy", 0, ""),
    ],
    ids=["sagent-exit-1", "claude-exit-1", "agy-error", "agy-no-result"],
)
def test_a_run_that_failed_with_no_patch_is_left_for_a_rerun(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    agent: Agent,
    code: int,
    printed: str,
) -> None:
    """A login or crash that never let the agent try is no attempt to grade."""
    git = _Git(patch=b"", code=code, printed=printed)

    with caplog.at_level(logging.WARNING, logger=cli.__name__):
        assert _solve(tmp_path, git, agent=agent) == 0

    assert not (tmp_path / "out" / agent / "predictions.jsonl").exists()
    assert caplog.messages == [
        f"{agent}: o__r-1 failed with exit {code}, no patch kept",
    ]
    assert _solve(tmp_path, _Git(), agent=agent) == 1


_LIMITED = "sagent.model.exceptions.RateLimitedError: 5-hour usage limit\n"


@pytest.mark.parametrize(
    ("agent", "printed"),
    [
        ("sagent", _LIMITED),
        (
            "kiro",
            json_dumps(
                {"type": "runError", "data": {"errorType": "ThrottlingException"}},
            )
            + "\n",
        ),
        (
            "kiro",
            json_dumps({"type": "runError", "data": {"retryErrorType": "THROTTLING"}})
            + "\n",
        ),
    ],
    ids=["sagent", "kiro-throttling-exception", "kiro-retry-throttling"],
)
def test_a_run_ended_by_a_rate_limit_is_held_then_tried_afresh(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    clock: _Clock,
    agent: Agent,
    printed: str,
) -> None:
    """A run cut short by its account's limit is no attempt, even if it left a patch."""
    git = _Git(attempts=[(1, printed)], code=0, printed="done\n")

    with caplog.at_level(logging.WARNING, logger=cli.__name__):
        assert _solve(tmp_path, git, agent=agent, hold_sec=900.0) == 1

    assert clock.now == 900.0
    logs = tmp_path / "out" / agent / "logs"
    (line,) = (tmp_path / "out" / agent / "predictions.jsonl").read_text().splitlines()
    assert json_loads(line, dict[str, object])["exit_code"] == 0
    assert (logs / "o__r-1" / "stdout.txt").read_text() == "done\n"
    # The cut-short attempt's log is kept beside the one that counts.
    assert (logs / "o__r-1.attempt-1" / "stdout.txt").read_text() == printed
    assert caplog.messages == [
        f"{agent}: o__r-1 ended on a rate limit; held 900 s before it runs again",
    ]


def test_an_agy_run_ended_on_its_quota_is_held_then_tried_afresh(
    tmp_path: Path,
    clock: _Clock,
) -> None:
    """Agy prints its quota error as text before its result, not as an event."""
    quota = (
        'AGY_ERROR: {"short_error":"RESOURCE_EXHAUSTED (code 429): Individual quota'
        ' reached. Resets in 4h8m33s.","status":"RESOURCE_EXHAUSTED",'
        '"error_code":429,"code_kind":"http","retryable":true}\n'
        + json_dumps({"event": "result", "result": {"status": "ERROR"}})
        + "\n"
    )
    done = json_dumps({"event": "result", "result": {"status": "SUCCESS"}}) + "\n"
    # Agy exits 3 when its quota runs out.
    git = _Git(attempts=[(3, quota)], code=0, printed=done)

    assert _solve(tmp_path, git, agent="agy", hold_sec=900.0) == 1

    assert clock.now == 900.0
    logs = tmp_path / "out" / "agy" / "logs"
    assert (logs / "o__r-1" / "stdout.txt").read_text() == done
    assert (logs / "o__r-1.attempt-1" / "stdout.txt").read_text() == quota


def test_a_held_agent_waits_out_its_hold_before_the_next_try(
    tmp_path: Path,
    clock: _Clock,
) -> None:
    git = _Git(attempts=[(1, _LIMITED)], code=0)
    starts: list[float] = []

    def timed(
        argv: Sequence[str],
        cwd: Path,
        stdin: str,
        timeout_sec: float,
        output: Path | None,
    ) -> int:
        if argv[0] == "nice":
            starts.append(clock.now)
        return git(argv, cwd, stdin, timeout_sec, output)

    assert (
        solve(
            "sagent",
            [_TASK],
            out=tmp_path / "out",
            mirrors=Mirrors(root=tmp_path / "mirrors"),
            work=tmp_path / "work",
            model=None,
            effort="low",
            timeout_sec=5.0,
            jobs=1,
            hide=[],
            hold_sec=0.2,
            lockstep=None,
            run=timed,
        )
        == 1
    )
    assert starts == [0.0, 0.2]


def test_a_shorter_hold_ends_no_hold_sooner() -> None:
    clock = _Clock()
    hold = cli._Hold(clock=clock.monotonic, sleep=clock.sleep)

    hold.extend(5.0)
    hold.extend(1.0)
    hold.wait()

    assert clock.now == 5.0


@dataclass(slots=True, kw_only=True)
class _Clock:
    """A monotonic clock that moves only when a hold sleeps on it."""

    now: float = 0.0

    def monotonic(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> _Clock:
    """Hold every agent on a fake clock, so no test waits a hold out."""
    fake = _Clock()
    monkeypatch.setattr(
        cli,
        "_Hold",
        partial(cli._Hold, clock=fake.monotonic, sleep=fake.sleep),
    )
    return fake


@pytest.mark.parametrize(
    "where",
    [
        "logs/kimi-code.log",
        # Kimi Code 2.9.0 logs each session's model calls in that session's own log.
        (
            "sessions/wd_o__r-1_c72f667ff45a/"
            "session_1f93bed3-9b19-4524-9f37-434b6a193d17/logs/kimi-code.log"
        ),
    ],
    ids=["home-log", "session-log"],
)
def test_a_kimi_run_ended_on_its_quota_is_read_from_kimi_s_own_log(
    tmp_path: Path,
    where: str,
) -> None:
    """Kimi prints only that its turn failed; its own log says the quota ran out."""
    git = _Git(code=0)
    calls = [0]

    def quota_once(
        argv: Sequence[str],
        cwd: Path,
        stdin: str,
        timeout_sec: float,
        output: Path | None,
    ) -> int:
        if argv[0] != "nice":
            return git(argv, cwd, stdin, timeout_sec, output)
        calls[0] += 1
        if calls[0] > 1:
            return git(argv, cwd, stdin, timeout_sec, output)
        assert output is not None
        kimi_log = output.parent / ".kimi-code" / where
        kimi_log.parent.mkdir(parents=True)
        _ = kimi_log.write_text(
            "2026-12-09T20:53:44.545Z WARN  llm request failed  turnStep=0.1"
            " errorName=quota_exhausted statusCode=429\n",
        )
        _ = output.write_text("error: failed to run prompt\n")
        return 1

    assert (
        solve(
            "kimi",
            [_TASK],
            out=tmp_path / "out",
            mirrors=Mirrors(root=tmp_path / "mirrors"),
            work=tmp_path / "work",
            model=None,
            effort="high",
            timeout_sec=5.0,
            jobs=1,
            hide=[],
            hold_sec=0.0,
            lockstep=None,
            run=quota_once,
        )
        == 1
    )
    assert calls == [2]


@pytest.mark.parametrize(
    ("code", "printed"),
    [(0, _LIMITED), (1, "some other failure\n"), (124, "no limit met\n")],
    ids=["finished-after-a-limit", "failed-otherwise", "timed-out-unlimited"],
)
def test_only_a_run_that_ended_on_a_limit_is_tried_again(
    tmp_path: Path,
    code: int,
    printed: str,
) -> None:
    """A limit the agent rode out to the end is its own; so is a plain timeout."""
    git = _Git(code=code, printed=printed)

    assert _solve(tmp_path, git, hold_sec=0.0) == 1

    assert sum(a[0] == "nice" for a in git.argvs()) == 1


def test_a_run_out_of_time_after_a_kiro_429_is_tried_again(tmp_path: Path) -> None:
    """Kiro retries a 429 on its own for minutes; the time it waits is the limit's."""
    git = _Git(code=0)
    calls = [0]

    def throttled_once(
        argv: Sequence[str],
        cwd: Path,
        stdin: str,
        timeout_sec: float,
        output: Path | None,
    ) -> int:
        if argv[0] != "nice":
            return git(argv, cwd, stdin, timeout_sec, output)
        calls[0] += 1
        if calls[0] > 1:
            return git(argv, cwd, stdin, timeout_sec, output)
        assert output is not None
        kiro_log = output.parent / ".kiro" / "logs" / "20261209T1" / "kiro.log"
        kiro_log.parent.mkdir(parents=True)
        _ = kiro_log.write_text(
            json_dumps({"message": 'q.create_response.http_error {"statusCode":429}'})
            + "\n",
        )
        _ = output.write_text("")
        return 124

    assert _solve(tmp_path, throttled_once, agent="kiro") == 1

    assert calls == [2]
    (line,) = (tmp_path / "out" / "kiro" / "predictions.jsonl").read_text().splitlines()
    assert json_loads(line, dict[str, object])["exit_code"] == 0


def test_a_rerun_sets_an_earlier_attempt_s_log_aside(tmp_path: Path) -> None:
    """A fresh session file: sagent never resumes the conversation a dead run began."""
    logs = tmp_path / "out" / "sagent" / "logs"
    for name in ("o__r-1", "o__r-1.attempt-1"):
        (logs / name).mkdir(parents=True)
        _ = (logs / name / "session.jsonl").write_text(name)

    assert _solve(tmp_path, _Git()) == 1

    assert not (logs / "o__r-1" / "session.jsonl").exists()
    assert (logs / "o__r-1.attempt-1" / "session.jsonl").read_text() == (
        "o__r-1.attempt-1"
    )
    assert (logs / "o__r-1.attempt-2" / "session.jsonl").read_text() == "o__r-1"


def test_no_agent_starts_a_task_before_the_other_has_started_the_one_before() -> None:
    step = Lockstep(agents=("kimi", "sagent"), tasks=("t0", "t1", "t2"))
    started = threading.Event()

    def ahead() -> None:
        step.start("kimi", "t1")
        started.set()

    step.start("kimi", "t0")
    worker = threading.Thread(target=ahead)
    worker.start()
    assert not started.wait(timeout=0.05)
    step.start("sagent", "t0")
    worker.join(timeout=5.0)
    assert started.is_set()


def test_a_task_an_agent_already_solved_counts_as_started() -> None:
    step = Lockstep(agents=("kimi", "sagent"), tasks=("t0", "t1"))
    step.skip("sagent", {"t0", "elsewhere"})
    step.start("kimi", "t0")
    step.start("kimi", "t1")


def test_an_agent_that_stopped_stops_the_ones_waiting_on_it() -> None:
    step = Lockstep(agents=("kimi", "sagent"), tasks=("t0", "t1"))
    raised: list[BaseException] = []

    def ahead() -> None:
        try:
            step.start("kimi", "t1")
        except RuntimeError as error:
            raised.append(error)

    worker = threading.Thread(target=ahead)
    worker.start()
    step.abandon("sagent")
    worker.join(timeout=5.0)
    assert [str(e) for e in raised] == ["sagent stopped; kimi keeps step with it"]


def test_an_agent_in_lockstep_claims_each_task_before_it_runs(tmp_path: Path) -> None:
    """With its partner stopped, an agent runs the first task and starts no second."""
    step = Lockstep(agents=("kimi", "sagent"), tasks=("a-0", "a-1"))
    step.abandon("sagent")
    git = _Git()

    with pytest.raises(RuntimeError, match="sagent stopped"):
        _ = _solve(tmp_path, git, *_sized_tasks(a=2), agent="kimi", lockstep=step)

    assert sum(a[0] == "nice" for a in git.argvs()) == 1


def test_a_task_an_agent_starts_lets_its_partner_start_the_next(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    step = Lockstep(agents=("kimi", "sagent"), tasks=("a-0", "a-1"))

    with caplog.at_level(logging.INFO, logger=cli.__name__):
        assert (
            _solve(tmp_path, _Git(), _sized_tasks(a=1)[0], agent="kimi", lockstep=step)
            == 1
        )

    started = threading.Event()

    def partner() -> None:
        step.start("sagent", "a-1")
        started.set()

    # A daemon: were kimi's a-0 unclaimed, the partner would wait forever.
    threading.Thread(target=partner, daemon=True).start()
    assert started.wait(timeout=5.0)
    assert caplog.messages == ["kimi: a-0 exit 7, 19-byte patch"]


def test_a_task_solved_before_lets_the_partner_past_it(tmp_path: Path) -> None:
    step = Lockstep(agents=("kimi", "sagent"), tasks=("a-0", "a-1"))
    root = tmp_path / "out" / "sagent"
    root.mkdir(parents=True)
    _ = (root / "predictions.jsonl").write_text(
        json_dumps({"instance_id": "a-0"}) + "\n",
    )
    tasks = _sized_tasks(a=2)
    with ThreadPoolExecutor(max_workers=1) as pool:
        # sagent's solve records its earlier a-0, then waits on kimi for a-1.
        sagent = pool.submit(_solve, tmp_path, _Git(), *tasks, lockstep=step)
        step.start("kimi", "a-0")
        step.start("kimi", "a-1")
        assert sagent.result(timeout=5.0) == 1


@pytest.mark.parametrize("lockstep", [True, False])
def test_a_run_keeps_its_agents_in_step_only_when_asked(
    tmp_path: Path,
    lockstep: bool,
) -> None:
    with patch.object(cli, "solve", return_value=0) as solve_tasks:
        _ = _run_all(
            tmp_path,
            _Git(),
            _sized_tasks(a=2),
            agents=["sagent", "kimi"],
            lockstep=lockstep,
        )
    given = [
        cast(Lockstep | None, c.kwargs["lockstep"]) for c in solve_tasks.call_args_list
    ]
    steps = {id(s) for s in given}
    step = given[-1]
    if not lockstep:
        assert step is None
        return
    assert isinstance(step, Lockstep)
    assert len(steps) == 1
    assert (list(step.agents), list(step.tasks)) == (["sagent", "kimi"], ["a-0", "a-1"])


def test_an_agent_that_crashes_stops_its_partner_in_a_run(tmp_path: Path) -> None:
    def solving(agent: Agent, *args: object, **kwargs: object) -> int:
        del args
        step = kwargs["lockstep"]
        assert isinstance(step, Lockstep)
        if agent == "kimi":
            raise OSError("kimi crashed")
        step.start("sagent", "a-0")
        step.start("sagent", "a-1")
        return 2

    with (
        patch.object(cli, "solve", side_effect=solving),
        pytest.raises((OSError, RuntimeError)),
    ):
        _ = _run_all(
            tmp_path,
            _Git(),
            _sized_tasks(a=2),
            agents=["sagent", "kimi"],
            lockstep=True,
        )


def test_no_predictions_do_not_launch_the_grader(tmp_path: Path) -> None:
    git = _Git()
    assert (
        cli._grade(
            "agy",
            [_TASK.instance_id],
            out=tmp_path,
            dataset="d",
            workers=1,
            run=git,
        )
        == 0
    )
    assert git.calls == []


@pytest.mark.parametrize(
    ("agent", "code", "printed", "patch"),
    [
        ("sagent", 0, "", b""),
        ("codex", 124, "", b""),
        ("agy", 0, f"{_AGY_DONE}\n", b""),
        ("agy", 124, "", b""),
        ("claude", 1, "", b"diff --git a/x b/x\n"),
        ("agy", 0, f"{_AGY_ERROR}\n", b"diff --git a/x b/x\n"),
    ],
    ids=[
        "gave-up",
        "timed-out",
        "agy-gave-up",
        "agy-timed-out",
        "failed-after-editing",
        "agy-failed-after-editing",
    ],
)
def test_a_run_that_tried_is_kept_with_whatever_patch_it_left(
    tmp_path: Path,
    agent: Agent,
    code: int,
    printed: str,
    patch: bytes,
) -> None:
    assert (
        _solve(tmp_path, _Git(patch=patch, code=code, printed=printed), agent=agent)
        == 1
    )

    (line,) = (tmp_path / "out" / agent / "predictions.jsonl").read_text().splitlines()
    assert json_loads(line, dict[str, object])["model_patch"] == patch.decode()


def test_an_empty_patch_is_graded_unresolved(tmp_path: Path) -> None:
    """The harness writes no report for an empty patch; the attempt still failed."""
    _graded(tmp_path, "sagent", a=True)
    root = tmp_path / "sagent"
    _ = (root / "predictions.jsonl").write_text(
        "".join(
            json_dumps({"instance_id": i, "model_patch": p}) + "\n"
            for i, p in (("a", "diff"), ("b", ""), ("c", "diff"))
        ),
    )

    rows = report(tmp_path, agents=("sagent",)).splitlines()[2:]

    assert [c.strip() for c in rows[0].split("|")[2:5]] == ["1", "2", "50%"]


def test_a_task_already_predicted_is_skipped_and_a_mirror_fetched_once(
    tmp_path: Path,
) -> None:
    root = tmp_path / "out" / "sagent"
    root.mkdir(parents=True)
    _ = (root / "predictions.jsonl").write_text(
        json_dumps({"instance_id": "o__r-1"}) + "\n\n",
    )
    (tmp_path / "mirrors" / "o__r.git").mkdir(parents=True)
    more = [
        Task(
            instance_id=f"o__r-{n}",
            repo="o/r",
            base_commit="d",
            problem_statement="x",
        )
        for n in (2, 3)
    ]
    git = _Git()

    assert _solve(tmp_path, git, _TASK, *more) == 2

    fetch = ["git", "-C", str(tmp_path / "mirrors" / "o__r.git"), "fetch", "--quiet"]
    assert git.argvs().count(fetch) == 1
    assert git.calls[0] == (fetch, tmp_path / "mirrors", "", 600.0, None)
    assert len((root / "predictions.jsonl").read_text().splitlines()) == 4


def test_an_agent_solves_jobs_tasks_at_once(tmp_path: Path) -> None:
    git = _Git(meet=threading.Barrier(3))

    assert _solve(tmp_path, git, *_sized_tasks(a=2, b=1), jobs=3) == 3

    lines = (tmp_path / "out" / "sagent" / "predictions.jsonl").read_text().splitlines()
    assert sorted(
        str(json_loads(s, dict[str, object])["instance_id"]) for s in lines
    ) == ["a-0", "a-1", "b-0"]


def test_tasks_solved_one_at_a_time_never_meet(tmp_path: Path) -> None:
    """The barrier above proves concurrency: serially it breaks."""
    git = _Git(meet=threading.Barrier(2), meet_sec=0.01)
    with pytest.raises(threading.BrokenBarrierError):
        _ = _solve(tmp_path, git, *_sized_tasks(a=2), jobs=1)


@pytest.mark.parametrize("line", ["[]", "{}", '{"instance_id": 1}'])
def test_a_predictions_file_with_a_line_that_is_none_stops_the_run(
    tmp_path: Path,
    line: str,
) -> None:
    root = tmp_path / "out" / "sagent"
    root.mkdir(parents=True)
    _ = (root / "predictions.jsonl").write_text(f"{line}\n")
    with pytest.raises(ReadError):
        _ = _solve(tmp_path, _Git())


def test_a_task_logged_by_a_run_that_died_is_solved_again(tmp_path: Path) -> None:
    (tmp_path / "out" / "sagent" / "logs" / "o__r-1").mkdir(parents=True)
    assert _solve(tmp_path, _Git()) == 1


def test_a_checkout_its_agent_removed_is_no_error(tmp_path: Path) -> None:
    git = _Git()

    def removing(
        argv: Sequence[str],
        cwd: Path,
        stdin: str,
        timeout_sec: float,
        output: Path | None,
    ) -> int:
        code = git(argv, cwd, stdin, timeout_sec, output)
        if argv[1] == "diff":
            shutil.rmtree(cwd)
        return code

    assert (
        solve(
            "sagent",
            [_TASK],
            out=tmp_path / "out",
            mirrors=Mirrors(root=tmp_path / "mirrors"),
            work=tmp_path / "work",
            model=None,
            effort="low",
            timeout_sec=5.0,
            jobs=1,
            hide=[],
            hold_sec=0.0,
            lockstep=None,
            run=removing,
        )
        == 1
    )


def test_a_patch_that_is_not_utf_8_is_kept_as_far_as_it_reads(tmp_path: Path) -> None:
    assert _solve(tmp_path, _Git(patch=b"+calf\xe9\n")) == 1

    line = (tmp_path / "out" / "sagent" / "predictions.jsonl").read_bytes()
    assert json_loads(line, dict[str, object])["model_patch"] == "+calf\ufffd\n"


def test_a_mirror_root_is_made_with_its_parents(tmp_path: Path) -> None:
    root = tmp_path / "cache" / "mirrors"
    assert Mirrors(root=root).get("o/r", _Git()) == root / "o__r.git"


def test_two_repositories_are_mirrored_at_once(tmp_path: Path) -> None:
    meet = threading.Barrier(2)
    git = _Git()

    def meeting(
        argv: Sequence[str],
        cwd: Path,
        stdin: str,
        timeout_sec: float,
        output: Path | None,
    ) -> int:
        _ = meet.wait(timeout=5.0)
        return git(argv, cwd, stdin, timeout_sec, output)

    mirrors = Mirrors(root=tmp_path)

    def mirror(repo: str) -> Path:
        return mirrors.get(repo, meeting)

    with ThreadPoolExecutor(max_workers=2) as pool:
        got = list(pool.map(mirror, ["a/x", "b/y"]))

    assert got == [tmp_path / "a__x.git", tmp_path / "b__y.git"]


def test_a_failed_setup_stops_the_run(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError, match="exit code 1"):
        _ = _solve(tmp_path, _Git(fail="checkout"))


def test_every_agent_solves_at_once_then_is_graded(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(cli, "_DOCKER_SOCKET", tmp_path)
    git = _Git()
    monkeypatch.setattr(cli, "_kiro_warm", Mock(return_value=0.0))
    out = tmp_path / "out"
    meet = threading.Barrier(len(cli.AGENTS))

    def solving(*args: object, **kwargs: object) -> int:
        del args, kwargs
        return meet.wait(timeout=5.0)

    with patch.object(cli, "solve", side_effect=solving) as solve_tasks:
        codes = _run_all(tmp_path, git, [_TASK], agents=cli.AGENTS)

    assert codes == dict.fromkeys(cli.AGENTS, 0)
    assert solve_tasks.call_count == len(cli.AGENTS)
    calls = {cast(Agent, call.args[0]): call for call in solve_tasks.call_args_list}
    assert set(calls) == set(cli.AGENTS)
    for agent in cli.AGENTS:
        invocation = calls[agent]
        assert invocation.args == (agent, [_TASK])
        configuration = cast(dict[str, object], invocation.kwargs)
        mirrors = configuration["mirrors"]
        assert isinstance(mirrors, Mirrors)
        assert mirrors.root == tmp_path / "mirrors"
        assert configuration == {
            "out": out,
            "mirrors": mirrors,
            "work": tmp_path / "work" / agent,
            "model": None,
            "effort": "high",
            "timeout_sec": 5.0,
            "jobs": 1,
            # Another agent's checkout, log, or mirror is out of every agent's reach.
            "hide": [tmp_path / "hidden", tmp_path / "mirrors", tmp_path / "work", out],
            "hold_sec": 0.0,
            "lockstep": None,
            "run": git,
        }
    grades = {c[0][13]: c for c in git.calls if "--run_id" in c[0]}
    assert sorted(grades) == sorted(cli.AGENTS)
    argv, cwd, stdin, timeout_sec, output = grades["codex"]
    assert (stdin, timeout_sec) == ("", 24 * 3600.0)
    assert argv == [
        "uvx",
        "--from",
        "swebench",
        "python",
        "-m",
        "swebench.harness.run_evaluation",
        "--dataset_name",
        "d",
        "--predictions_path",
        str(out / "codex" / "predictions.jsonl"),
        "--max_workers",
        "2",
        "--run_id",
        "codex",
        "--instance_ids",
        "o__r-1",
    ]
    assert (cwd, output) == (out / "codex", out / "codex" / "grade.log")


def _run_all(
    tmp_path: Path,
    git: cli.Runner,
    tasks: Sequence[Task],
    *,
    agents: Sequence[cli.Agent] = cli.DEFAULT_AGENTS,
    models: Mapping[cli.Agent, str] | None = None,
    jobs: int = 1,
    lockstep: bool = False,
    grade: bool = True,
) -> dict[cli.Agent, int]:
    for agent in agents:
        root = tmp_path / "out" / agent
        root.mkdir(parents=True)
        (root / "predictions.jsonl").touch()
    return run(
        agents,
        tasks,
        out=tmp_path / "out",
        mirrors=Mirrors(root=tmp_path / "mirrors"),
        work=tmp_path / "work",
        models=models or {},
        effort="high",
        timeout_sec=5.0,
        jobs=jobs,
        hide=[tmp_path / "hidden"],
        hold_sec=0.0,
        lockstep=lockstep,
        grade=grade,
        dataset="d",
        workers=2,
        runner=git,
    )


def test_a_run_told_not_to_grade_solves_and_grades_nothing(tmp_path: Path) -> None:
    """Solving waits on no grader; a later run grades what is solved."""
    git = _Git()
    with patch.object(cli, "solve", return_value=1) as solve_tasks:
        codes = _run_all(tmp_path, git, [_TASK], agents=["sagent"], grade=False)
    assert codes == {"sagent": 0}
    assert solve_tasks.call_count == 1
    assert git.calls == []


def test_each_batch_is_graded_for_every_agent_and_no_image_is_removed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An image pulled once stays: pulling it again is what Docker Hub rate-limits."""
    monkeypatch.setattr(cli, "_DOCKER_SOCKET", tmp_path)
    git = _Git()

    with patch.object(cli, "solve", return_value=0):
        _ = _run_all(tmp_path, git, _sized_tasks(a=3))

    assert [a[a.index("--run_id") + 1 :] for a in git.argvs()] == [
        ["sagent", "--instance_ids", "a-0", "a-1"],
        ["claude", "--instance_ids", "a-0", "a-1"],
        ["codex", "--instance_ids", "a-0", "a-1"],
        ["sagent", "--instance_ids", "a-2"],
        ["claude", "--instance_ids", "a-2"],
        ["codex", "--instance_ids", "a-2"],
    ]


def test_an_agent_given_no_tasks_has_graded_cleanly(tmp_path: Path) -> None:
    git = _Git()
    with patch.object(cli, "solve", return_value=0) as solve_tasks:
        assert _run_all(tmp_path, git, [], agents=["codex"]) == {"codex": 0}
    assert solve_tasks.call_count == 1
    assert solve_tasks.call_args.args == ("codex", [])
    assert git.calls == []


def test_a_harness_that_fails_is_each_agents_code_and_progress_is_logged(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setattr(cli, "_DOCKER_SOCKET", tmp_path)

    with (
        patch.object(cli, "solve", return_value=1),
        caplog.at_level(logging.INFO, logger=cli.__name__),
    ):
        codes = _run_all(tmp_path, _Git(fail="--run_id"), [_TASK], agents=["sagent"])

    assert codes == {"sagent": 1}
    assert caplog.messages == ["sagent: 1 solved", "graded 1 of 1 tasks"]


def test_each_agent_runs_with_the_model_and_time_it_is_given(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(cli, "_DOCKER_SOCKET", tmp_path)
    git = _Git()

    with patch.object(cli, "solve", return_value=1) as solve_tasks:
        _ = _run_all(
            tmp_path,
            git,
            [_TASK],
            agents=["claude", "sagent"],
            models={"claude": "c", "codex": "x"},
        )

    assert solve_tasks.call_count == 2
    calls = {cast(Agent, call.args[0]): call for call in solve_tasks.call_args_list}
    assert calls["claude"].kwargs["model"] == "c"
    assert calls["sagent"].kwargs["model"] is None
    assert calls["claude"].kwargs["timeout_sec"] == 5.0
    assert calls["claude"].kwargs["work"] == tmp_path / "work" / "claude"


def test_a_run_passes_the_job_limit_to_each_solver(tmp_path: Path) -> None:
    with patch.object(cli, "solve", return_value=2) as solve_tasks:
        _ = _run_all(tmp_path, _Git(), _sized_tasks(a=2), agents=["sagent"], jobs=2)
    assert solve_tasks.call_count == 1
    assert solve_tasks.call_args.kwargs["jobs"] == 2


def test_a_checkout_is_removed_when_its_agent_crashes(tmp_path: Path) -> None:
    with pytest.raises(OSError, match="sh"):
        _ = _solve(tmp_path, _Git(crash="sh"))
    assert not (tmp_path / "work" / "o__r-1").exists()


def test_grading_joins_the_docker_group_only_when_it_must(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(cli, "_DOCKER_SOCKET", tmp_path / "absent.sock")
    assert cli._docker(["uvx", "a b"]) == ["/usr/bin/sg", "docker", "-c", "uvx 'a b'"]
    monkeypatch.setattr(cli, "_DOCKER_SOCKET", tmp_path)
    assert cli._docker(["uvx", "a b"]) == ["uvx", "a b"]


def test_what_each_agent_spent_is_read_from_its_own_log(tmp_path: Path) -> None:
    _session(
        tmp_path,
        "i",
        UserMessage(content="x"),
        _sagent_usage(0.25, 100, 10),
        _sagent_usage(0.5, 200, 20),
    )
    _logged(
        tmp_path,
        "claude",
        "i",
        "stdout.txt",
        {"type": "system"},
        _claude_result(0.75, 300, 30),
    )
    _logged(
        tmp_path,
        "codex",
        "i",
        "stdout.txt",
        {"type": "thread.started"},
        {"type": "turn.completed", "usage": {"input_tokens": 400, "output_tokens": 40}},
        {"type": "turn.completed", "usage": {"input_tokens": 5, "output_tokens": 1}},
    )

    assert usage("sagent", tmp_path / "sagent" / "logs" / "i") == Usage(
        cost_usd=0.75,
        input_tokens=300,
        output_tokens=30,
        cache_read_tokens=2,
        turns=2,
        # Calls that name no model are kept, under "".
        by_model={"": cli.ModelTokens(input_tokens=300, output_tokens=30)},
    )
    assert usage("claude", tmp_path / "claude" / "logs" / "i") == Usage(
        cost_usd=0.75,
        input_tokens=300,
        output_tokens=30,
    )
    assert usage("codex", tmp_path / "codex" / "logs" / "i") == Usage(
        cost_usd=None,
        input_tokens=405,
        output_tokens=41,
    )
    log = tmp_path / "agy" / "logs" / "i"
    log.mkdir(parents=True)
    not_a_result = _AGY_ERROR.replace('"event": "result"', '"event": "step"')
    _ = (log / "stdout.txt").write_text(f"{_AGY_ERROR}\n{_AGY_DONE}\n{not_a_result}\n")
    assert usage("agy", log) == Usage(
        cost_usd=None,
        input_tokens=1000,
        output_tokens=10,
    )
    _ = (log / "stdout.txt").write_text(f"{_AGY_DONE}\n{_AGY_ERROR}\n")
    assert usage("agy", log) is None
    assert usage("sagent-noskills", tmp_path / "sagent" / "logs" / "i") == usage(
        "sagent",
        tmp_path / "sagent" / "logs" / "i",
    )
    for agent in cli.AGENTS:
        assert usage(agent, tmp_path / "none") is None


@pytest.mark.parametrize("agent", ["claude", "codex", "agy"])
def test_a_log_that_never_says_what_it_spent_is_no_usage(
    tmp_path: Path,
    agent: Agent,
) -> None:
    _logged(tmp_path, agent, "i", "stdout.txt", {"type": "thread.started"})
    assert usage(agent, tmp_path / agent / "logs" / "i") is None


@pytest.mark.parametrize(
    ("agent", "cut"),
    [
        ("claude", '{"type": "result", "total_cost_usd": 0.5, "usage": {'),
        ("codex", '{"type": "turn.completed", "usage": {"input_tok'),
    ],
)
def test_a_log_cut_short_reads_what_it_finished(
    tmp_path: Path,
    agent: Agent,
    cut: str,
) -> None:
    """A run killed mid-write leaves a torn last line; the report still reads the rest."""
    whole = (
        _claude_result(0.25, 9, 1)
        if agent == "claude"
        else {
            "type": "turn.completed",
            "usage": {"input_tokens": 9, "output_tokens": 1},
        }
    )
    _logged(tmp_path, agent, "i", "stdout.txt", whole)
    with (tmp_path / agent / "logs" / "i" / "stdout.txt").open("a") as log:
        _ = log.write(cut + "\n")

    found = usage(agent, tmp_path / agent / "logs" / "i")

    assert found is not None
    assert (found.input_tokens, found.output_tokens) == (9, 1)


@pytest.mark.parametrize("text", ["{cut short", '{"a": {"resolved": "yes"}}'])
def test_a_report_the_harness_left_unreadable_is_ungraded(
    tmp_path: Path,
    text: str,
) -> None:
    _graded(tmp_path, "sagent", a=True, b=True)
    root = tmp_path / "sagent" / "logs" / "run_evaluation" / "sagent" / "sagent"
    _ = (root / "a" / "report.json").write_text(text)

    rows = report(tmp_path, agents=("sagent",)).splitlines()[2:]

    assert [r.split("|")[2:4] for r in rows] == [["        1 ", "      1 "]]


def test_a_result_line_of_the_wrong_shape_is_no_usage(tmp_path: Path) -> None:
    _logged(
        tmp_path,
        "claude",
        "i",
        "stdout.txt",
        _claude_result(0.25, 9, 1),
        {"type": "result", "total_cost_usd": 0.5},
    )
    assert usage("claude", tmp_path / "claude" / "logs" / "i") == Usage(
        cost_usd=0.25,
        input_tokens=9,
        output_tokens=1,
    )


def test_sigterm_exits_as_ctrl_c_would_with_its_signal_s_code() -> None:
    with pytest.raises(SystemExit) as exited:
        cli._exit_on_term(signal.SIGTERM, None)
    assert exited.value.code == 128 + signal.SIGTERM


def test_the_report_is_a_row_per_agent(tmp_path: Path) -> None:
    _graded(tmp_path, "sagent", a=True, b=False, c=True)
    _graded(tmp_path, "claude", a=True)
    for instance in ("a", "b", "c"):
        _session(tmp_path, instance, _sagent_usage(1.0, 1_000_000, 1000))
    _logged(tmp_path, "claude", "a", "stdout.txt", _claude_result(0.5, 500_000, 1051))
    _graded(tmp_path, "sagent-noskills", a=False)

    text = report(tmp_path, agents=("sagent", "claude", "codex", "sagent-noskills"))

    rows = [[c.strip() for c in r.split("|")[1:8]] for r in text.splitlines()]
    assert rows[0] == [
        "agent",
        "resolved",
        "graded",
        "rate",
        "$/task",
        "in/task",
        "out/task",
    ]
    assert rows[2:] == [
        ["sagent", "2", "3", "67%", "$1.000", "1000k", "1.0k"],
        ["claude", "1", "1", "100%", "$0.500", "500k", "1.1k"],
        ["codex", "-", "0", "-", "-", "-", "-"],
        ["sagent-noskills", "0", "1", "0%", "?", "?", "?"],
    ]
    # Every row is as wide as the header, however many columns follow.
    assert len({len(r.split("|")) for r in text.splitlines()}) == 1


@pytest.mark.parametrize("logged", [False, True], ids=["no-log", "no-price"])
def test_a_cost_not_known_for_every_task_is_not_summed(
    tmp_path: Path,
    logged: bool,
) -> None:
    _graded(tmp_path, "codex", a=True, b=True)
    turn = {"type": "turn.completed", "usage": {"input_tokens": 9, "output_tokens": 9}}
    _logged(tmp_path, "codex", "a", "stdout.txt", turn)
    _graded(tmp_path, "claude", a=True, b=True)
    _logged(tmp_path, "claude", "a", "stdout.txt", _claude_result(0.5, 9, 9))
    if logged:
        _logged(tmp_path, "claude", "b", "stdout.txt", {"type": "result"})

    rows = report(tmp_path, agents=("codex", "claude")).splitlines()[2:]

    assert [r.split("|")[5].strip() for r in rows] == ["?", "?"]


def test_a_sample_keeps_each_repositorys_share() -> None:
    tasks = _sized_tasks(big=6, mid=3, small=2, tiny=1)

    drawn = cli.stratified(tasks, 5, seed=0)

    counts = {
        r: sum(t.repo == r for t in drawn) for r in ("big", "mid", "small", "tiny")
    }
    # The two spare draws go to small (5/6) and big (1/2).
    assert counts == {"big": 3, "mid": 1, "small": 1, "tiny": 0}
    assert drawn == [t for t in tasks if t in drawn]


def test_a_remainder_is_added_to_a_repositorys_floor() -> None:
    drawn = cli.stratified(_sized_tasks(a=3, b=1), 2, seed=0)

    # Shares 1.5 and 0.5 tie; the one left over goes to the first.
    assert [sum(t.repo == r for t in drawn) for r in ("a", "b")] == [2, 0]


def test_a_sample_is_the_same_for_a_seed_and_differs_across_seeds() -> None:
    tasks = _sized_tasks(a=3, b=3)

    first = cli.stratified(tasks, 2, seed=2)

    assert first == cli.stratified(tasks, 2, seed=2)
    assert first != cli.stratified(tasks, 2, seed=1)
    assert first != [tasks[0], tasks[3]]


def test_a_sample_as_large_as_the_tasks_is_all_of_them() -> None:
    tasks = _sized_tasks(a=2, b=1)
    assert cli.stratified(tasks, 5, seed=0) == tasks


def test_tasks_are_read_from_the_dataset_named_and_sampled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    asked: list[tuple[str, str]] = []

    def load(name: str, *, split: str) -> list[dict[str, object]]:
        asked.append((name, split))
        return [
            {
                "instance_id": f"i{n}",
                "repo": "o/r",
                "base_commit": "c",
                "problem_statement": "p",
            }
            for n in range(3)
        ]

    monkeypatch.setattr(cli, "load_dataset", load)

    every = cli._tasks("d", instances=(), sample=50, seed=0)
    named = cli._tasks("d", instances=("i2", "i0"), sample=50, seed=0)
    drawn = cli._tasks("d", instances=(), sample=2, seed=0)

    assert asked == [("d", "test")] * 3
    listed = [
        Task(instance_id=f"i{n}", repo="o/r", base_commit="c", problem_statement="p")
        for n in range(3)
    ]
    # Run in the seed's order, the same for every agent and every rerun.
    assert every == cli.shuffled(listed, seed=0)
    assert named == cli.shuffled([listed[0], listed[2]], seed=0)
    assert drawn == cli.shuffled(cli.stratified(listed, 2, seed=0), seed=0)


def test_a_shuffle_is_the_same_for_a_seed_and_differs_across_seeds() -> None:
    tasks = _sized_tasks(a=8)

    first = cli.shuffled(tasks, seed=3)

    assert first == cli.shuffled(tasks, seed=3)
    assert first == cli.shuffled(list(reversed(tasks)), seed=3)
    assert first != cli.shuffled(tasks, seed=4)
    assert first != tasks
    assert sorted(first, key=tasks.index) == tasks


def test_the_order_command_prints_each_task_in_the_order_a_run_takes(
    scratch: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    del scratch
    tasks = _sized_tasks(a=2, b=1)
    with (
        patch.object(cli, "_tasks", return_value=tasks) as read,
        patch.object(cli, "run") as execute,
    ):
        assert cli.main(["order", "--sample=500", "--seed=7"]) == 0
    read.assert_called_once_with(
        "SWE-bench/SWE-bench_Verified",
        instances=[],
        sample=500,
        seed=7,
    )
    execute.assert_not_called()
    assert capsys.readouterr().out == "a-0\na-1\nb-0\n"


def test_a_command_says_how_it_ended_and_keeps_what_it_printed(tmp_path: Path) -> None:
    script = ["agent", "solve"]
    output = tmp_path / "output.txt"
    output.write_text("stale")
    with patch.object(
        subprocess,
        "run",
        return_value=subprocess.CompletedProcess(script, 7),
    ) as execute:
        assert cli._run(script, tmp_path, "question\n", 5.0, output) == 7
    sink = cast(TextIO, execute.call_args.kwargs["stdout"])
    assert sink.closed
    assert sink.encoding == "utf-8"
    assert output.read_text() == ""
    execute.assert_called_once_with(
        script,
        cwd=tmp_path,
        input="question\n",
        stdout=sink,
        stderr=subprocess.STDOUT,
        text=True,
        timeout=5.0,
        check=False,
    )


def test_a_command_out_of_time_returns_124_and_closes_output(tmp_path: Path) -> None:
    output = tmp_path / "output.txt"
    with patch.object(
        subprocess,
        "run",
        side_effect=subprocess.TimeoutExpired("agent", 0.01),
    ) as execute:
        assert cli._run(["agent"], tmp_path, "", 0.01, output) == 124
    sink = cast(TextIO, execute.call_args.kwargs["stdout"])
    assert sink.closed
    execute.assert_called_once_with(
        ["agent"],
        cwd=tmp_path,
        input="",
        stdout=sink,
        stderr=subprocess.STDOUT,
        text=True,
        timeout=0.01,
        check=False,
    )


def test_a_command_without_an_output_file_prints_where_this_process_does(
    tmp_path: Path,
) -> None:
    script = ["agent"]
    with patch.object(
        subprocess,
        "run",
        side_effect=[
            subprocess.CompletedProcess(script, 0),
            subprocess.CompletedProcess(script, 1),
        ],
    ) as execute:
        assert cli._run(script, tmp_path, "", 5.0, None) == 0
        assert cli._run(script, tmp_path, "", 5.0, None) == 1
    assert execute.call_count == 2
    execute.assert_called_with(
        script,
        cwd=tmp_path,
        input="",
        stdout=None,
        stderr=None,
        text=True,
        timeout=5.0,
        check=False,
    )


@pytest.fixture
def scratch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> Generator[Path, None, None]:
    """Isolate CLI paths, signal handling, and logging configuration."""
    monkeypatch.setattr(cli, "_OUT", tmp_path / "out")

    def basic_config(**kwargs: object) -> None:
        del kwargs

    monkeypatch.setattr(cli, "_WORK", tmp_path / "work")
    monkeypatch.setattr(cli, "_DOCKER_SOCKET", tmp_path)
    monkeypatch.setattr(logging, "basicConfig", basic_config)
    previous = signal.getsignal(signal.SIGTERM)
    loggers = [
        logging.getLogger(name) for name in ("httpx", "huggingface_hub", "datasets")
    ]
    levels = [logger.level for logger in loggers]
    try:
        yield tmp_path
    finally:
        _ = signal.signal(signal.SIGTERM, previous)
        for logger, level in zip(loggers, levels, strict=True):
            logger.setLevel(level)


def test_cli_fixture_restores_signal_and_logging_after_a_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    levels = [logging.DEBUG, logging.ERROR, logging.CRITICAL]
    setters = [Mock() for _ in levels]
    loggers = [
        Mock(spec=logging.Logger, level=level, setLevel=setter)
        for level, setter in zip(levels, setters, strict=True)
    ]
    unwrapped = cast(
        Callable[[Path, pytest.MonkeyPatch], Generator[Path, None, None]],
        inspect.unwrap(scratch),
    )
    error = RuntimeError("interrupted test")
    with (
        monkeypatch.context() as local,
        patch.object(signal, "getsignal", return_value=signal.SIG_IGN),
        patch.object(signal, "signal") as restore_signal,
        patch.object(logging, "getLogger", side_effect=loggers),
    ):
        lifecycle = unwrapped(tmp_path, local)
        assert next(lifecycle) == tmp_path
        restore_signal.assert_not_called()
        for logger in loggers:
            logger.level = logging.WARNING
        with pytest.raises(RuntimeError, match="interrupted test") as raised:
            lifecycle.throw(error)
    assert raised.value is error
    restore_signal.assert_called_once_with(signal.SIGTERM, signal.SIG_IGN)
    for setter, level in zip(setters, levels, strict=True):
        setter.assert_called_once_with(level)


def test_an_experiment_is_named_by_its_flags() -> None:
    def name(
        *,
        dataset: str = "SWE-bench/SWE-bench_Verified",
        instances: Sequence[str] = (),
        sample: int = 50,
        seed: int = 0,
        effort: str = "medium",
        model: str | None = None,
        pair: str | None = None,
    ) -> str:
        return cli.experiment(
            dataset=dataset,
            instances=instances,
            sample=sample,
            seed=seed,
            effort=effort,
            model=model,
            pair=pair,
        )

    assert name() == "n50-seed0-medium"
    assert name(sample=500, seed=2, effort="high") == "n500-seed2-high"
    assert name(model="oaisub/gpt") == "n50-seed0-medium-oaisub_gpt"
    assert name(pair="sol") == "n50-seed0-medium-pair-sol"
    assert name(dataset="o/lite") == "o_lite-n50-seed0-medium"
    assert name(instances=("b", "a")) == "ids7e18f737-n50-seed0-medium"
    assert name(instances=("b", "a")) == name(instances=("a", "b"))
    assert name(instances=("a",)).startswith("ids")
    assert name(instances=("a",)) != name(instances=("b",))


def test_the_bare_command_runs_the_default_agents_where_report_finds_them(
    scratch: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    out = scratch / "out" / "n50-seed0-medium"
    for agent in cli.AGENTS:
        (out / agent).mkdir(parents=True)
        (out / agent / "predictions.jsonl").touch()
    with (
        patch.object(cli, "_tasks", return_value=[_TASK]) as tasks,
        patch.object(cli, "run", return_value={}) as execute,
        patch.object(cli, "report", return_value="the report") as describe,
    ):
        mirrors = ["--mirrors", str(scratch / "m")]
        assert cli.main(mirrors) == 0
        assert cli.main(["--agent", "sagent-noskills", *mirrors]) == 0
        assert cli.main(["report"]) == 0
    assert tasks.call_count == 2
    tasks.assert_called_with(
        "SWE-bench/SWE-bench_Verified",
        instances=[],
        sample=50,
        seed=0,
    )
    assert execute.call_count == 2
    first, second = execute.call_args_list
    assert first.args == (["sagent", "claude", "codex"], [_TASK])
    assert second.args == (["sagent-noskills"], [_TASK])
    configuration = cast(dict[str, object], first.kwargs)
    mirror = configuration["mirrors"]
    assert isinstance(mirror, Mirrors)
    assert mirror.root == scratch / "m"
    assert configuration == {
        "out": out,
        "mirrors": mirror,
        "work": scratch / "work" / "n50-seed0-medium",
        "models": {},
        "effort": "medium",
        "timeout_sec": 1800.0,
        "jobs": 2,
        "hide": [],
        "hold_sec": 900.0,
        "lockstep": False,
        "grade": True,
        "dataset": "SWE-bench/SWE-bench_Verified",
        "workers": 2,
        "runner": cli._run,
    }
    assert describe.call_count == 3
    assert describe.call_args_list == [((out,), {"agents": list(cli.AGENTS)})] * 3
    assert capsys.readouterr().out == f"{out}\nthe report\n" * 3


def test_the_solve_command_runs_as_run_does_but_grades_nothing(
    scratch: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    with (
        patch.object(cli, "_tasks", return_value=[_TASK]),
        patch.object(cli, "run", return_value={}) as execute,
        patch.object(cli, "report", return_value="the report"),
    ):
        assert cli.main(["solve", "--pair=kimi", f"--mirrors={scratch}"]) == 0
    (call,) = execute.call_args_list
    assert call.args == (["sagent", "kimi"], [_TASK])
    assert call.kwargs["grade"] is False
    assert capsys.readouterr().out.endswith("the report\n")


def test_a_report_names_only_the_agents_asked(
    scratch: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    out = scratch / "out" / "n50-seed0-medium"
    for agent in ("sagent", "codex"):
        (out / agent).mkdir(parents=True)
        _ = (out / agent / "predictions.jsonl").write_text("")
    assert cli.main(["report", "--agent", "codex"]) == 0
    shown = capsys.readouterr().out.splitlines()
    assert shown[0] == str(out)
    assert [r.split("|")[1].strip() for r in shown[3:]] == ["codex"]


def test_a_run_passes_every_flag_on_and_says_where_it_runs(
    scratch: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    ran: list[dict[str, object]] = []
    configured: list[dict[str, object]] = []

    def recorded(
        agents: Sequence[Agent],
        tasks: Sequence[Task],
        **kwargs: object,
    ) -> int:
        ran.append({"agents": list(agents), "tasks": list(tasks), **kwargs})
        return 0

    def basic_config(**kwargs: object) -> None:
        configured.append(kwargs)

    monkeypatch.setattr(cli, "run", recorded)

    def tasks(dataset: str, **flags: object) -> list[Task]:
        del dataset, flags
        return [_TASK]

    monkeypatch.setattr(cli, "_tasks", tasks)
    monkeypatch.setattr(logging, "basicConfig", basic_config)
    # An earlier main may have quieted these and set the handler already.
    for noisy in ("httpx", "huggingface_hub", "datasets"):
        monkeypatch.setattr(logging.getLogger(noisy), "level", logging.NOTSET)
    previous = signal.signal(signal.SIGTERM, signal.SIG_DFL)
    try:
        with caplog.at_level(logging.INFO, logger=cli.__name__):
            assert (
                cli.main(
                    [
                        "--agent=codex",
                        "--agent=sagent",
                        "--instance=x",
                        "--model=m/1",
                        "--timeout-sec=9",
                        "--jobs=3",
                        "--workers=4",
                        f"--mirrors={scratch / 'm'}",
                        f"--hide={scratch}",
                        "--hold-sec=60",
                        "--lockstep",
                    ],
                )
                == 0
            )
        handler = signal.getsignal(signal.SIGTERM)
    finally:
        _ = signal.signal(signal.SIGTERM, previous)

    name = cli.experiment(
        dataset="SWE-bench/SWE-bench_Verified",
        instances=["x"],
        sample=50,
        seed=0,
        effort="medium",
        model="m/1",
        pair=None,
    )
    assert "m_1" in name
    (call,) = ran
    mirrors = call.pop("mirrors")
    assert isinstance(mirrors, Mirrors)
    assert mirrors.root == scratch / "m"
    assert call == {
        "agents": ["sagent", "codex"],
        "tasks": [_TASK],
        "out": scratch / "out" / name,
        "work": scratch / "work" / name,
        "models": {"sagent": "m/1", "codex": "m/1"},
        "effort": "medium",
        "timeout_sec": 9.0,
        "jobs": 3,
        "hide": [scratch],
        "hold_sec": 60.0,
        "lockstep": True,
        "grade": True,
        "dataset": "SWE-bench/SWE-bench_Verified",
        "workers": 4,
        "runner": cli._run,
    }
    assert handler is cli._exit_on_term
    assert configured == [{"level": logging.INFO, "format": "%(asctime)s %(message)s"}]
    for noisy in ("httpx", "huggingface_hub", "datasets"):
        assert logging.getLogger(noisy).level == logging.WARNING
    assert caplog.messages == [f"experiment {scratch / 'out' / name}: sagent, codex"]


def test_each_pair_is_a_provider_cli_and_sagent_on_that_provider_s_model() -> None:
    assert cli.PAIRS == {
        "neon": {"sagent": "google-cli/gemini-neon-4.0", "agy": "gemini-4-neon"},
        "opus": {"sagent": "anthropic-cli/opus-5.5", "claude": "claude-opus-5-5"},
        "sol": {"sagent": "openai-sub/sol-6.2", "codex": "gpt-6.2-sol"},
        "deepseek": {"sagent": "deepseek/deepseek-flash-4.1", "dsh": "deepseek-flash"},
        "kimi": {"sagent": "kimi-code/kimi-pro-3.1", "kimi": "k3.1-pro"},
        "ergo": {"sagent": "kiro-cli/ergo-1.0", "kiro": "amazon-ergo"},
    }
    # DeepSeek's catalog refuses medium, so a pair names its own effort; Ergo
    # offers none, which is the one effort that sends no flag at all.
    assert cli.PAIR_EFFORTS == {"deepseek": "high", "kimi": "high", "ergo": "none"}


@pytest.mark.parametrize(
    ("pair", "effort"),
    [("deepseek", "high"), ("kimi", "high"), ("ergo", "none"), ("sol", "low")],
)
def test_a_pair_s_own_effort_replaces_the_shared_one(
    scratch: Path,
    pair: str,
    effort: str,
) -> None:
    with (
        patch.object(cli, "_tasks", return_value=[_TASK]),
        patch.object(cli, "run", return_value={}) as execute,
        patch.object(cli, "report", return_value=""),
    ):
        assert cli.main([f"--pair={pair}", "--effort=low", f"--mirrors={scratch}"]) == 0
    (call,) = execute.call_args_list
    assert call.kwargs["effort"] == effort
    out = cast(Path, call.kwargs["out"])
    assert out.name == f"n50-seed0-{effort}-pair-{pair}"


def test_the_new_clis_run_headless_each_signed_in_apart(tmp_path: Path) -> None:
    assert command(
        "dsh",
        _TASK,
        log=tmp_path,
        model="deepseek-flash",
        effort="high",
    ) == [
        "dsh",
        "--profile",
        "headless",
        # dsh's headless profile takes no --model: its profile names the model.
        "--json",
        "--permission-mode",
        "workspace-write",
        "--approval-policy",
        "never",
        prompt(_TASK),
    ]
    # With no model named, the CLI's own default stands.
    unnamed = command("kimi", _TASK, log=tmp_path, model=None, effort="high")
    assert not any(word.startswith("KIMI_MODEL_NAME=") for word in unnamed)
    # Key mode, account B's key inherited; a home of its own per task.
    assert command("kimi", _TASK, log=tmp_path, model="k3.1-pro", effort="high") == [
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
        prompt(_TASK),
        "--output-format",
        "stream-json",
    ]
    # A HOME with no stored login, so account B's KIRO_API_KEY bills; Ergo takes
    # no effort, so none is sent.
    assert command("kiro", _TASK, log=tmp_path, model="amazon-ergo", effort="none") == [
        "env",
        "-u",
        "KIRO_HOME",
        f"HOME={tmp_path}",
        f"KIRO_RUNTIME_DIR={cache_dir() / 'kiro-cli'}",
        "kiro-cli",
        "chat",
        "--v3",
        "--no-interactive",
        "--trust-all-tools",
        "--model",
        "amazon-ergo",
        "--output-format",
        "stream-json",
        prompt(_TASK),
    ]


def test_kiro_is_given_an_effort_only_when_there_is_one(tmp_path: Path) -> None:
    high = command("kiro", _TASK, log=tmp_path, model="m", effort="high")
    none = command("kiro", _TASK, log=tmp_path, model="m", effort="none")
    assert high[high.index("--effort") : high.index("--effort") + 2] == [
        "--effort",
        "high",
    ]
    assert "--effort" not in none


def test_the_kiro_arm_shares_the_warmed_runtime(tmp_path: Path) -> None:
    argv = command("kiro", _TASK, log=tmp_path, model="m", effort="none")
    assert f"KIRO_RUNTIME_DIR={cache_dir() / 'kiro-cli'}" in argv
    assert argv.index(f"KIRO_RUNTIME_DIR={cache_dir() / 'kiro-cli'}") < argv.index(
        "kiro-cli",
    )


@pytest.mark.parametrize(
    ("agents", "models", "warmed"),
    [
        (["kiro"], {}, True),
        (["sagent"], {"sagent": "kiro-cli/ergo-1.0"}, True),
        (["sagent", "codex"], {"sagent": "openai-sub/sol-6.2"}, False),
    ],
    ids=["kiro-arm", "sagent-on-kiro", "no-kiro"],
)
def test_a_run_with_kiro_warms_its_runtime_once_before_any_solve(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    agents: list[Agent],
    models: dict[Agent, str],
    warmed: bool,
) -> None:
    """The runtime's extraction is no task's: a timed turn never pays for it."""
    order: list[str] = []
    git = _Git()

    def warm(out: Path, *, run: cli.Runner) -> float:
        assert run is git
        order.append(f"warm {out}")
        return 3.5

    def solving(agent: Agent, *args: object, **kwargs: object) -> int:
        del args, kwargs
        order.append(f"solve {agent}")
        return 0

    monkeypatch.setattr(cli, "_kiro_warm", warm)
    with patch.object(cli, "solve", side_effect=solving):
        _ = _run_all(tmp_path, git, [], agents=agents, models=models)
    warm_line = f"warm {tmp_path / 'out'}"
    assert order[:1] == ([warm_line] if warmed else [f"solve {agents[0]}"])
    assert order.count(warm_line) == int(warmed)
    kept = tmp_path / "out" / "kiro-warm.json"
    assert kept.exists() is warmed
    if warmed:
        assert json_loads(kept.read_text(), dict[str, float]) == {"kiro_warm_sec": 3.5}


def test_kiro_is_warmed_by_an_acp_initialize_into_the_shared_runtime(
    tmp_path: Path,
) -> None:
    """An ``initialize`` extracts the runtime and starts no session, so spends nothing."""
    git = _Git()

    assert 0.0 <= cli._kiro_warm(tmp_path, run=git) < 5.0

    initialize: dict[str, PlainTree] = {
        "jsonrpc": "2.0",
        "id": 0,
        "method": "initialize",
        "params": {"protocolVersion": 1, "clientCapabilities": {}},
    }
    assert git.calls == [
        (
            ["env", f"KIRO_RUNTIME_DIR={cache_dir() / 'kiro-cli'}", "kiro-cli", "acp"],
            tmp_path,
            json_dumps(initialize) + "\n",
            30.0,
            Path(os.devnull),
        ),
    ]


def test_the_kiro_warm_up_is_kept_where_no_output_exists_yet(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def warm(out: Path, *, run: cli.Runner) -> float:
        del run
        assert out.is_dir()
        return 1.0

    monkeypatch.setattr(cli, "_kiro_warm", warm)
    out = tmp_path / "deep" / "out"
    with patch.object(cli, "solve", return_value=0):
        codes = run(
            ["kiro"],
            [],
            out=out,
            mirrors=Mirrors(root=tmp_path / "mirrors"),
            work=tmp_path / "work",
            models={},
            effort="medium",
            timeout_sec=5.0,
            jobs=1,
            hide=[],
            hold_sec=0.0,
            lockstep=False,
            grade=True,
            dataset="d",
            workers=2,
            runner=_Git(),
        )
    assert codes == {"kiro": 0}
    assert json_loads((out / "kiro-warm.json").read_text(), dict[str, float]) == {
        "kiro_warm_sec": 1.0,
    }


def test_every_agent_starts_at_once_however_many_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(cli, "_kiro_warm", Mock(return_value=0.0))
    # More than ThreadPoolExecutor's default cap of 32 workers.
    agents: list[Agent] = [*cli.AGENTS] * (33 // len(cli.AGENTS) + 1)
    meet = threading.Barrier(len(agents))

    def solving(*args: object, **kwargs: object) -> int:
        del args, kwargs
        return meet.wait(timeout=5.0)

    with patch.object(cli, "solve", side_effect=solving) as solve_tasks:
        _ = run(
            agents,
            [],
            out=tmp_path / "out",
            mirrors=Mirrors(root=tmp_path / "mirrors"),
            work=tmp_path / "work",
            models={},
            effort="high",
            timeout_sec=5.0,
            jobs=1,
            hide=[],
            hold_sec=0.0,
            lockstep=False,
            grade=True,
            dataset="d",
            workers=2,
            runner=_Git(),
        )
    assert solve_tasks.call_count == len(agents)


def test_a_fake_kiro_cli_sees_its_own_home_and_account_b_s_key(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    said = tmp_path / "said"
    script = tmp_path / "bin" / "kiro-cli"
    script.parent.mkdir()
    script.write_text(
        f'#!/bin/sh\necho "$HOME|$KIRO_API_KEY|${{KIRO_HOME:-unset}}" > {said}\n',
    )
    script.chmod(0o700)
    monkeypatch.setenv("PATH", f"{script.parent}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("KIRO_API_KEY", "key-b")
    monkeypatch.setenv("KIRO_HOME", str(tmp_path / "account-a"))
    log = tmp_path / "log"
    log.mkdir()
    argv = command("kiro", _TASK, log=log, model="m", effort="medium")
    assert cli._run(argv, tmp_path, "", 5.0, None) == 0
    assert said.read_text().strip() == f"{log}|key-b|unset"


def test_a_fake_kimi_sees_its_own_key_and_never_sagent_s(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Each arm bills its own Kimi account; sagent's key in the run never reaches kimi."""
    said = tmp_path / "said"
    script = tmp_path / "bin" / "kimi"
    script.parent.mkdir()
    script.write_text(
        f'#!/bin/sh\necho "$KIMI_MODEL_API_KEY|${{KIMI_CODE_API_KEY:-unset}}" > {said}\n',
    )
    script.chmod(0o700)
    monkeypatch.setenv("PATH", f"{script.parent}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("KIMI_MODEL_API_KEY", "key-a")
    monkeypatch.setenv("KIMI_CODE_API_KEY", "key-b")
    argv = command("kimi", _TASK, log=tmp_path, model="m", effort="high")
    assert cli._run(argv, tmp_path, "", 5.0, None) == 0
    assert said.read_text().strip() == "key-a|unset"


def test_the_new_clis_say_what_they_spent_served_and_met(tmp_path: Path) -> None:
    # Dsh 0.2.2-rc.5's --json output, as tb-run's first DeepSeek pass printed it: each
    # model call ends a step whose usage leaves cache reads out of its inputTokens; a
    # step a refused call ended carries none.
    session = "session-1e2d763e-52d3-49c3-afdb-61c9907e4738"
    _logged(
        tmp_path,
        "dsh",
        "i",
        "stdout.txt",
        {"type": "session", "sessionId": session, "cwd": "/app"},
        {"type": "status", "phase": "turn_start", "turn": 1},
        {"type": "status", "phase": "step_start", "turn": 1, "step": 1},
        {
            "type": "status",
            "phase": "step_end",
            "turn": 1,
            "step": 1,
            "usage": {
                "inputTokens": 1243,
                "outputTokens": 214,
                "cacheReadTokens": 5632,
                "cacheWriteTokens": 0,
                "totalTokens": 7089,
            },
        },
        {
            "type": "status",
            "phase": "step_end",
            "turn": 1,
            "step": 2,
            "usage": {
                "inputTokens": 57,
                "outputTokens": 9,
                "cacheReadTokens": 6912,
                "cacheWriteTokens": 3,
                "totalTokens": 6981,
            },
        },
        {"type": "status", "phase": "step_end", "turn": 1, "step": 3},
        {"type": "final", "sessionId": session, "reason": {"kind": "completed"}},
    )
    assert usage("dsh", tmp_path / "dsh" / "logs" / "i") == Usage(
        cost_usd=None,
        input_tokens=1243 + 5632 + 57 + 6912 + 3,
        output_tokens=214 + 9,
        cache_read_tokens=5632 + 6912,
        turns=2,
        model="",
        throttles=0,
    )
    wire = tmp_path / "kimi" / "logs" / "i" / ".kimi-code" / "sessions" / "w"
    wire = wire / "session_1" / "agents" / "main" / "wire.jsonl"
    wire.parent.mkdir(parents=True)
    wire.write_text(
        "".join(
            json_dumps(line) + "\n"
            for line in (
                {"type": "llm.request", "model": "k3.1-pro"},
                # Kimi Code writes all four counts on every record, a zero too.
                {
                    "type": "usage.record",
                    "usage": {
                        "inputOther": 10,
                        "inputCacheRead": 30,
                        "inputCacheCreation": 0,
                        "output": 5,
                    },
                },
                {"type": "llm.request", "model": "k3.1-pro"},
                {
                    "type": "usage.record",
                    "usage": {
                        "inputOther": 2,
                        "inputCacheRead": 40,
                        "inputCacheCreation": 0,
                        "output": 1,
                    },
                },
            )
        ),
    )
    assert usage("kimi", tmp_path / "kimi" / "logs" / "i") == Usage(
        cost_usd=None,
        input_tokens=82,
        output_tokens=6,
        cache_read_tokens=70,
        turns=2,
        model="k3.1-pro",
        throttles=None,
    )
    _logged(
        tmp_path,
        "kiro",
        "i",
        "stdout.txt",
        {
            "type": "usage",
            "model": "amazon-ergo-1",
            "usage": {"inputTokens": 50, "outputTokens": 4},
        },
        {
            "type": "runError",
            "data": {"errorType": "ThrottlingException", "message": "slow"},
        },
        {"type": "usage", "usage": {"inputTokens": 7, "outputTokens": 1}},
    )
    assert usage("kiro", tmp_path / "kiro" / "logs" / "i") == Usage(
        cost_usd=None,
        input_tokens=57,
        output_tokens=5,
        cache_read_tokens=None,
        turns=2,
        model="amazon-ergo-1",
        throttles=1,
    )
    for agent in ("dsh", "kimi", "kiro"):
        assert usage(agent, tmp_path / "none") is None


def test_kiro_and_sagent_on_kiro_say_the_credits_each_task_charged(
    tmp_path: Path,
) -> None:
    """Kiro bills plan credits and counts no tokens; each side's credits compare."""
    _logged(
        tmp_path,
        "kiro",
        "i",
        "stdout.txt",
        {"type": "runStarted", "data": {}},
        {
            "type": "metadata",
            "data": {"meteringUsage": [{"value": 0.25, "unit": "credit"}]},
        },
        {
            "type": "metadata",
            "data": {
                "meteringUsage": [
                    {"value": 0.5, "unit": "credit"},
                    {"value": 9.0, "unit": "token"},
                ],
            },
        },
    )
    found = usage("kiro", tmp_path / "kiro" / "logs" / "i")
    assert found is not None
    assert found.credits == 0.75
    _session(
        tmp_path,
        "i",
        TokenUsage(info={"request": 1, "spend_usd": 0.1, "credits": 0.5}),
        TokenUsage(info={"request": 1, "spend_usd": 0.1, "credits": 1.0}),
    )
    on_kiro = usage("sagent", tmp_path / "sagent" / "logs" / "i")
    assert on_kiro is not None
    assert on_kiro.credits == 1.5
    _session(tmp_path, "j", TokenUsage(info={"request": 1, "spend_usd": 0.1}))
    elsewhere = usage("sagent", tmp_path / "sagent" / "logs" / "j")
    assert elsewhere is not None
    assert elsewhere.credits is None


def test_a_kiro_log_that_leaves_a_count_unsaid_counts_it_none(tmp_path: Path) -> None:
    _logged(
        tmp_path,
        "kiro",
        "i",
        "stdout.txt",
        {"type": "usage", "usage": {}},
        {"type": "metadata", "data": {}},
    )
    assert usage("kiro", tmp_path / "kiro" / "logs" / "i") == Usage(
        cost_usd=None,
        input_tokens=None,
        output_tokens=None,
        cache_read_tokens=None,
        turns=1,
        model="",
        throttles=0,
        credits=None,
    )
    # Credits alone: Kiro said what it charged, and no token count at all.
    _logged(
        tmp_path,
        "kiro",
        "j",
        "stdout.txt",
        {
            "type": "metadata",
            "data": {"meteringUsage": [{"value": 2.0, "unit": "credit"}]},
        },
    )
    charged = usage("kiro", tmp_path / "kiro" / "logs" / "j")
    assert charged is not None
    assert (charged.input_tokens, charged.output_tokens, charged.credits) == (
        None,
        None,
        2.0,
    )


def test_the_report_is_a_markdown_table_its_columns_aligned(tmp_path: Path) -> None:
    _graded(tmp_path, "kiro", a=True)
    assert report(tmp_path, agents=("kiro", "codex")).splitlines() == [
        (
            "| agent | resolved | graded | rate | $/task | in/task | out/task | wall p50 |"
            " turns/task | model | cache hit | throttles | timeouts | credits/task |"
        ),
        (
            "|-------|----------|--------|------|--------|---------|----------|----------|"
            "------------|-------|-----------|-----------|----------|--------------|"
        ),
        (
            "| kiro  |        1 |      1 | 100% |      ? |       ? |        ? |        ? |"
            "          ? |     ? |         ? |         ? |        ? |            ? |"
        ),
        (
            "| codex |        - |      0 |    - |      - |       - |        - |        - |"
            "          - |     - |         - |         - |        - |            - |"
        ),
    ]


def test_the_report_gives_credits_a_task_only_when_every_task_says(
    tmp_path: Path,
) -> None:
    _graded(tmp_path, "kiro", a=True, b=False)
    for instance, value in (("a", 1.0), ("b", 2.0)):
        _logged(
            tmp_path,
            "kiro",
            instance,
            "stdout.txt",
            {
                "type": "metadata",
                "data": {"meteringUsage": [{"value": value, "unit": "credit"}]},
            },
        )
    _graded(tmp_path, "sagent", a=True, b=False)
    _session(
        tmp_path,
        "a",
        TokenUsage(info={"request": 1, "spend_usd": 0.1, "credits": 1.0}),
    )
    _session(tmp_path, "b", TokenUsage(info={"request": 1, "spend_usd": 0.1}))

    header, _, kiro, sagent = report(tmp_path, agents=("kiro", "sagent")).splitlines()

    assert header.split("|")[-2].strip() == "credits/task"
    assert [kiro.split("|")[-2].strip(), sagent.split("|")[-2].strip()] == ["1.50", "?"]


def test_sagent_says_the_model_its_session_stated_and_what_its_cache_read(
    tmp_path: Path,
) -> None:
    """Anthropic journals no model of the server's, OpenAI its own name for it."""
    _session(
        tmp_path,
        "i",
        SessionContext(model="fable-5.2+fullcontext"),
        TokenUsage(
            info={
                "request": 10,
                "response": 1,
                "cache_write": 0,
                "cache_write_1h": 0,
                "cache_read": 30,
                "spend_usd": 0.1,
                "stop_reason": "tool_use",
                "stop_details": "",
            },
        ),
        SessionContext(model="luna-6.0+fullcontext"),
        TokenUsage(
            info={
                "request": 5,
                "response": 1,
                "cache_write": 0,
                "cache_write_1h": 0,
                "cache_read": 5,
                "spend_usd": 0.1,
                "model": "gpt-6-luna",
            },
        ),
    )
    assert usage("sagent", tmp_path / "sagent" / "logs" / "i") == Usage(
        cost_usd=0.2,
        input_tokens=50,
        output_tokens=2,
        cache_read_tokens=35,
        turns=2,
        model="luna-6.0+fullcontext",
        throttles=None,
        by_model={
            "fable-5.2+fullcontext": cli.ModelTokens(input_tokens=40, output_tokens=1),
            "luna-6.0+fullcontext": cli.ModelTokens(input_tokens=10, output_tokens=1),
        },
    )
    # A meter a provider left unreported makes the cache read unknown.
    _session(
        tmp_path,
        "j",
        TokenUsage(
            info={
                "response": 1,
                "spend_usd": 0.0,
                "unreported": ["request", "cache_read"],
            },
        ),
    )
    found = usage("sagent", tmp_path / "sagent" / "logs" / "j")
    assert found is not None
    assert (found.input_tokens, found.output_tokens, found.cache_read_tokens) == (
        None,
        1,
        None,
    )


def _called(
    model: str,
    *,
    request: int,
    response: int,
    spend: float,
) -> tuple[SessionContext, TokenUsage]:
    """One model call as the journal records it: the model stated, then every meter."""
    return SessionContext(model=model), TokenUsage(
        info={
            "request": request,
            "response": response,
            "cache_write": 0,
            "cache_write_1h": 0,
            "cache_read": 0,
            "spend_usd": spend,
        },
    )


def _child(journal: Path, *records: SessionRecord) -> Path:
    """Write a journal where sagent puts a spawned agent's: beside its spawner's."""
    child = journal.parent / f"child-{len(list(journal.parent.iterdir()))}"
    child.mkdir()
    _ = (child / "session.jsonl").write_bytes(b"".join(record_line(r) for r in records))
    return child / "session.jsonl"


def test_sagent_tokens_count_every_journal_the_session_spawned_by_model(
    tmp_path: Path,
) -> None:
    """A child's calls are in its own journal; its spawner holds only their price."""
    _session(
        tmp_path,
        "i",
        *_called("a", request=100, response=10, spend=1.0),
        # Two children's spend, charged to the driver: a price, never a token.
        TokenUsage(info={"spend_usd": 2.0, "agent": "w1"}),
        TokenUsage(info={"spend_usd": 3.0, "agent": "w2"}),
    )
    driver = tmp_path / "sagent" / "logs" / "i" / "session.jsonl"
    first = _child(driver, *_called("b", request=200, response=20, spend=2.0))
    # A grandchild sits beside its own spawner's journal, one folder deeper.
    _ = _child(first, *_called("a", request=1, response=1, spend=0.5))
    _ = _child(driver, *_called("b", request=300, response=30, spend=2.5))

    found = usage("sagent", tmp_path / "sagent" / "logs" / "i")

    assert found == Usage(
        cost_usd=6.0,
        input_tokens=601,
        output_tokens=61,
        cache_read_tokens=0,
        turns=4,
        model="a",
        by_model={
            "a": cli.ModelTokens(input_tokens=101, output_tokens=11),
            "b": cli.ModelTokens(input_tokens=500, output_tokens=50),
        },
    )


# Kimi sagent on Dec 8, rate limited before its first call: its journal holds its
# prompt and context and no usage record. A log that records no call says nothing of
# spend, as dsh's, Kiro's and Codex's do; it never reads as nothing spent.
def test_a_log_that_records_no_call_says_no_spend(tmp_path: Path) -> None:
    _session(
        tmp_path,
        "i",
        SessionContext(model="kimi-code/kimi-pro-3.1"),
        UserMessage(content="Repair `/app/evalbench/evaluate.py`"),
    )
    _ = _child(tmp_path / "sagent" / "logs" / "i" / "session.jsonl")
    home = tmp_path / "kimi" / "logs" / "i" / ".kimi-code"
    wire = home / "sessions" / "wd_app_f53b52ad6d21" / "session_541b3c33"
    wire = wire / "agents" / "main" / "wire.jsonl"
    wire.parent.mkdir(parents=True)
    _ = wire.write_text(
        "".join(
            json_dumps(line) + "\n"
            for line in (
                {"type": "metadata", "protocol_version": "1.5"},
                {"type": "turn.prompt", "agentId": "main", "input": [{"type": "text"}]},
                {
                    "type": "context.append_loop_event",
                    "agentId": "main",
                    "event": {"type": "step.begin", "turnId": "0", "step": 1},
                },
            )
        ),
    )

    assert usage("sagent", tmp_path / "sagent" / "logs" / "i") is None
    assert usage("kimi", tmp_path / "kimi" / "logs" / "i") is None


# The session's model is its own last call's: a charge for a child's spend names none,
# and a session that only charged children named none.
def test_sagent_names_the_model_of_its_own_last_call(tmp_path: Path) -> None:
    _session(
        tmp_path,
        "i",
        *_called("a", request=1, response=1, spend=0.1),
        SessionContext(model="b"),
        TokenUsage(info={"spend_usd": 0.2, "agent": "w1"}),
    )
    _session(tmp_path, "j", TokenUsage(info={"spend_usd": 0.2, "agent": "w1"}))
    _ = _child(
        tmp_path / "sagent" / "logs" / "j" / "session.jsonl",
        *_called("b", request=1, response=1, spend=0.2),
    )

    own = usage("sagent", tmp_path / "sagent" / "logs" / "i")
    spawned = usage("sagent", tmp_path / "sagent" / "logs" / "j")

    assert own is not None
    assert own.model == "a"
    assert spawned is not None
    assert (spawned.model, spawned.turns) == ("", 1)


# A torn multibyte write reads past; the model is the last request's that named one.
def test_kimi_reads_past_bad_bytes_and_names_the_last_model_requested(
    tmp_path: Path,
) -> None:
    def wire(instance: str, *lines: PlainTree) -> None:
        path = tmp_path / "kimi" / "logs" / instance / ".kimi-code" / "sessions" / "w"
        path = path / "session_1" / "agents" / "main" / "wire.jsonl"
        path.parent.mkdir(parents=True)
        _ = path.write_bytes(
            b"\xff\xfe torn\n"
            + b"".join(json_dumps(s).encode() + b"\n" for s in lines),
        )

    meters = {
        "inputOther": 1,
        "output": 1,
        "inputCacheRead": 0,
        "inputCacheCreation": 0,
    }
    call = {"type": "usage.record", "usage": meters}
    wire(
        "i",
        {"type": "llm.request", "model": "k3.1-pro"},
        call,
        {"type": "llm.request", "model": "k3.1-flash"},
        {"type": "llm.request", "model": "k3.1-max"},
        {"type": "llm.request", "model": None},
        call,
    )
    wire("j", call)

    named = usage("kimi", tmp_path / "kimi" / "logs" / "i")
    unnamed = usage("kimi", tmp_path / "kimi" / "logs" / "j")

    assert named is not None
    assert (named.model, named.turns, named.input_tokens) == ("k3.1-max", 2, 2)
    assert unnamed is not None
    assert unnamed.model == ""


def test_a_child_call_with_a_meter_unsaid_leaves_its_model_and_the_total_unknown(
    tmp_path: Path,
) -> None:
    _session(tmp_path, "i", *_called("a", request=100, response=10, spend=1.0))
    driver = tmp_path / "sagent" / "logs" / "i" / "session.jsonl"
    _ = _child(
        driver,
        SessionContext(model="b"),
        TokenUsage(
            info={
                "response": 1,
                "cache_write": 0,
                "cache_read": 0,
                "cache_write_1h": 0,
                "unreported": ["request"],
                "spend_usd": 0.1,
            },
        ),
    )

    found = usage("sagent", tmp_path / "sagent" / "logs" / "i")

    assert found is not None
    assert (found.input_tokens, found.output_tokens) == (None, 11)
    assert found.by_model == {
        "a": cli.ModelTokens(input_tokens=100, output_tokens=10),
        "b": cli.ModelTokens(input_tokens=None, output_tokens=1),
    }


def test_a_meter_the_provider_left_unreported_leaves_its_total_unknown(
    tmp_path: Path,
) -> None:
    """A meter the journal leaves out is a count unknown, never a zero."""
    _session(
        tmp_path,
        "i",
        SessionContext(model="sol-6.2"),
        TokenUsage(
            info={
                "response": 260,
                "cache_write": 10_543,
                "cache_write_1h": 0,
                "cache_read": 0,
                "unreported": ["request"],
                "spend_usd": 0.0358415,
                "stop_reason": "tool_use",
                "stop_details": "",
            },
        ),
    )
    assert usage("sagent", tmp_path / "sagent" / "logs" / "i") == Usage(
        cost_usd=0.0358415,
        input_tokens=None,
        output_tokens=260,
        cache_read_tokens=0,
        turns=1,
        model="sol-6.2",
        by_model={"sol-6.2": cli.ModelTokens(input_tokens=None, output_tokens=260)},
    )


@pytest.mark.parametrize(
    "spent",
    [
        {"inputOther": 10, "inputCacheRead": 30, "output": 5},
        {"inputOther": 10, "inputCacheRead": 30, "inputCacheCreation": 0},
    ],
    ids=["no-cache-write", "no-output"],
)
def test_a_kimi_record_that_leaves_a_count_unsaid_leaves_its_total_unknown(
    tmp_path: Path,
    spent: dict[str, int],
) -> None:
    wire = tmp_path / ".kimi-code" / "sessions" / "w" / "session_1" / "agents" / "main"
    wire.mkdir(parents=True)
    _ = (wire / "wire.jsonl").write_text(
        json_dumps({"type": "usage.record", "usage": spent}) + "\n",
    )
    found = usage("kimi", tmp_path)
    assert found is not None
    assert (found.input_tokens is None, found.output_tokens is None) == (
        "inputCacheCreation" not in spent,
        "output" not in spent,
    )


def test_a_report_gives_tokens_a_task_only_when_every_task_says(tmp_path: Path) -> None:
    _graded(tmp_path, "sagent", a=True, b=False)
    said = {
        "request": 1000,
        "response": 100,
        "cache_write": 0,
        "cache_write_1h": 0,
        "cache_read": 0,
        "spend_usd": 0.1,
    }
    _session(tmp_path, "a", TokenUsage(info=said))
    _session(
        tmp_path,
        "b",
        TokenUsage(
            info={
                **{k: v for k, v in said.items() if k != "cache_write_1h"},
                "unreported": ["cache_write_1h"],
            },
        ),
    )

    header, _, row = report(tmp_path, agents=("sagent",)).splitlines()
    cells = dict(
        zip(
            (c.strip() for c in header.split("|")[1:-1]),
            (c.strip() for c in row.split("|")[1:-1]),
            strict=True,
        ),
    )
    assert [cells[k] for k in ("in/task", "out/task", "cache hit")] == [
        "?",
        "0.1k",
        "?",
    ]


@pytest.mark.parametrize(("read", "rate"), [(0, "?"), (1, "100%")])
def test_a_cache_rate_needs_a_prompt_token(
    tmp_path: Path,
    read: int,
    rate: str,
) -> None:
    _graded(tmp_path, "sagent", a=True)
    meters = {"request": 0, "response": 1, "cache_write": 0, "cache_write_1h": 0}
    _session(
        tmp_path,
        "a",
        TokenUsage(info={**meters, "cache_read": read, "spend_usd": 0.1}),
    )

    header, _, row = report(tmp_path, agents=("sagent",)).splitlines()

    cells = dict(
        zip(
            (c.strip() for c in header.split("|")[1:-1]),
            (c.strip() for c in row.split("|")[1:-1]),
            strict=True,
        ),
    )
    assert cells["cache hit"] == rate


def test_a_dsh_log_counts_only_rate_limit_errors_and_reads_what_it_names(
    tmp_path: Path,
) -> None:
    _logged(
        tmp_path,
        "dsh",
        "i",
        "stdout.txt",
        {"type": "error", "message": "Rate limit reached"},
        {"type": "error", "message": "rate limit again"},
        {"type": "error", "message": "bad request"},
        {"type": "turn", "message": "rate limit talk is no error"},
        {"type": "status", "phase": "step_end", "usage": "none"},
    )
    assert usage("dsh", tmp_path / "dsh" / "logs" / "i") == Usage(
        cost_usd=None,
        input_tokens=None,
        output_tokens=None,
        cache_read_tokens=None,
        turns=1,
        model="",
        throttles=2,
    )
    _logged(tmp_path, "dsh", "j", "stdout.txt", {"type": "turn"})
    assert usage("dsh", tmp_path / "dsh" / "logs" / "j") is None
    _logged(tmp_path, "kiro", "j", "stdout.txt", {"type": "turn"})
    assert usage("kiro", tmp_path / "kiro" / "logs" / "j") is None


def test_a_report_says_unknown_where_no_log_says_and_names_every_model(
    tmp_path: Path,
) -> None:
    _graded(tmp_path, "codex", a=True, b=False)
    _ = (tmp_path / "codex" / "predictions.jsonl").write_text(
        "".join(
            json_dumps({"instance_id": i, "model_patch": "d"}) + "\n" for i in "ab"
        ),
    )
    _graded(tmp_path, "kiro", a=True, b=True)
    for instance, model in (("a", "m-2"), ("b", "m-1")):
        _logged(
            tmp_path,
            "kiro",
            instance,
            "stdout.txt",
            {"type": "usage", "model": model, "usage": {"inputTokens": 1}},
        )
    rows = report(tmp_path, agents=("codex", "kiro")).splitlines()
    header = [c.strip() for c in rows[0].split("|")[1:-1]]
    codex, kiro = (
        dict(zip(header, (c.strip() for c in r.split("|")[1:-1]), strict=True))
        for r in rows[2:]
    )
    tail = ("wall p50", "turns/task", "model", "cache hit", "throttles", "timeouts")
    # Codex logs nothing here; its predictions say no wall time or exit code.
    assert [codex[k] for k in tail] == ["?", "?", "?", "?", "?", "0"]
    assert kiro["model"] == "m-1,m-2"
    assert kiro["timeouts"] == "?"


def test_the_report_adds_time_turns_model_cache_throttles_and_timeouts(
    tmp_path: Path,
) -> None:
    _graded(tmp_path, "kiro", a=True, b=False, c=False)
    _ = (tmp_path / "kiro" / "predictions.jsonl").write_text(
        "".join(
            json_dumps(
                {"instance_id": i, "model_patch": "d", "exit_code": c, "wall_sec": w},
            )
            + "\n"
            for i, c, w in (("a", 0, 10.0), ("b", 124, 30.0), ("c", 0, 20.0))
        ),
    )
    throttled = {"type": "runError", "data": {"retryErrorType": "THROTTLING"}}
    for instance, cached in (("a", 25), ("b", 75), ("c", 0)):
        _logged(
            tmp_path,
            "kiro",
            instance,
            "stdout.txt",
            {
                "type": "usage",
                "model": "ergo",
                "usage": {
                    "inputTokens": 100,
                    "outputTokens": 1,
                    "cacheReadInputTokens": cached,
                },
            },
            *((throttled,) if instance == "c" else ()),
        )

    header, _, row = report(tmp_path, agents=("kiro",)).splitlines()
    cells = dict(
        zip(
            (c.strip() for c in header.split("|")[1:-1]),
            (c.strip() for c in row.split("|")[1:-1]),
            strict=True,
        ),
    )
    assert {
        k: cells[k]
        for k in (
            "wall p50",
            "turns/task",
            "model",
            "cache hit",
            "throttles",
            "timeouts",
        )
    } == {
        "wall p50": "20s",
        "turns/task": "1.0",
        "model": "ergo",
        "cache hit": "33%",
        "throttles": "1",
        "timeouts": "1",
    }


@pytest.mark.parametrize(
    ("argv", "agents"),
    [
        (["--pair=sol"], ["sagent", "codex"]),
        (["--pair=neon"], ["sagent", "agy"]),
        (["--pair=opus", "--agent=claude"], ["claude"]),
    ],
)
def test_a_pair_runs_its_agents_each_on_its_model_where_report_finds_them(
    scratch: Path,
    capsys: pytest.CaptureFixture[str],
    argv: list[str],
    agents: list[Agent],
) -> None:
    pair = argv[0].removeprefix("--pair=")
    out = scratch / "out" / f"n50-seed0-medium-pair-{pair}"
    with (
        patch.object(cli, "_tasks", return_value=[_TASK]),
        patch.object(cli, "run", return_value={}) as execute,
        patch.object(cli, "report", return_value="the report") as describe,
    ):
        assert cli.main([*argv, f"--mirrors={scratch / 'm'}"]) == 0
        assert cli.main(["report", argv[0]]) == 0

    (call,) = execute.call_args_list
    assert call.args == (agents, [_TASK])
    assert call.kwargs["models"] == cli.PAIRS[pair]
    assert call.kwargs["out"] == out
    assert describe.call_args_list == [
        ((out,), {"agents": agents}),
        ((out,), {"agents": list(cli.PAIRS[pair])}),
    ]
    assert capsys.readouterr().out == f"{out}\nthe report\n" * 2


@pytest.mark.parametrize(
    "argv",
    [
        ["--pair=sol", "--agent=claude"],
        ["report", "--pair=sol", "--agent=claude"],
        ["--pair=sol", "--model=m"],
        ["--pair=gpt"],
    ],
)
def test_a_pair_refuses_an_agent_or_model_it_does_not_name(
    scratch: Path,
    argv: list[str],
) -> None:
    del scratch
    with patch.object(cli, "run") as execute, pytest.raises(SystemExit) as exited:
        cli.main(argv)
    assert exited.value.code == 2
    execute.assert_not_called()


def test_help_says_what_the_driver_does(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        cli.main(["--help"])

    out = capsys.readouterr().out
    assert out.split("\n\n")[1] == (
        "Run SWE-bench Verified with sagent and provider CLIs; grade and compare them."
    )
    assert "  run:    (the default) every agent at once" in out


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="swebench")
    cli._add_arguments(parser)
    return parser


def test_each_flag_defaults_as_its_help_says() -> None:
    assert vars(_parser().parse_args([])) == {
        "command": "run",
        "agent": [],
        "dataset": "SWE-bench/SWE-bench_Verified",
        "instance": [],
        "sample": 50,
        "seed": 0,
        "model": None,
        "pair": None,
        "effort": "medium",
        "timeout_sec": 1800.0,
        "jobs": 2,
        "workers": 2,
        "out": None,
        "mirrors": Path("/opt/scratch/caches/swebench/repos"),
        "work": None,
        "hide": [],
        "hold_sec": 900.0,
        "lockstep": False,
    }


def test_each_flag_reads_its_own_type() -> None:
    flags = _parser().parse_args(
        [
            "report",
            "--agent=sagent",
            "--agent=sagent-noskills",
            "--dataset=d/x",
            "--instance=a",
            "--instance=b",
            "--sample=3",
            "--seed=4",
            "--model=m",
            "--effort=high",
            "--timeout-sec=2.5",
            "--jobs=5",
            "--workers=6",
            "--out=/o",
            "--mirrors=/m",
            "--work=/w",
            "--hide=/h",
            "--hide=/i",
            "--hold-sec=1.5",
            "--lockstep",
        ],
    )

    assert vars(flags) == {
        "command": "report",
        "agent": ["sagent", "sagent-noskills"],
        "dataset": "d/x",
        "instance": ["a", "b"],
        "sample": 3,
        "seed": 4,
        "model": "m",
        "pair": None,
        "effort": "high",
        "timeout_sec": 2.5,
        "jobs": 5,
        "workers": 6,
        "out": Path("/o"),
        "mirrors": Path("/m"),
        "work": Path("/w"),
        "hide": [Path("/h"), Path("/i")],
        "hold_sec": 1.5,
        "lockstep": True,
    }


@pytest.mark.parametrize("effort", ["none", "low", "medium", "high"])
def test_each_effort_is_taken(effort: str) -> None:
    flags = cast(cli.Flags, _parser().parse_args([f"--effort={effort}"]))
    assert flags.effort == effort


@pytest.mark.parametrize("pair", ["neon", "opus", "sol"])
def test_each_pair_is_taken(pair: str) -> None:
    flags = cast(cli.Flags, _parser().parse_args([f"--pair={pair}"]))
    assert flags.pair == pair


@pytest.mark.parametrize(
    "argv",
    [["bogus"], ["--agent=nobody"], ["--effort=max"], ["--sample=x"]],
)
def test_a_value_no_flag_takes_is_refused(argv: list[str]) -> None:
    with pytest.raises(SystemExit):
        _parser().parse_args(argv)


def test_the_help_says_what_each_flag_does(monkeypatch: pytest.MonkeyPatch) -> None:
    # Wide enough that no help line wraps.
    monkeypatch.setenv("COLUMNS", "1000")
    shown = _parser().format_help()

    for said in (
        "--agent {sagent,claude,codex,agy,dsh,kimi,kiro,sagent-noskills}",
        "--pair {neon,opus,sol,deepseek,kimi,ergo}",
        (
            "A provider's CLI against sagent on that provider's model, each its own"
            " (neon: agy; opus: claude; sol: codex; deepseek: dsh; kimi: kimi;"
            " ergo: kiro). Not with --model."
        ),
        "{run,solve,report,order}",
        "--instance ID",
        "--hide PATH",
        (
            "A path no agent may read, beside the mirrors, the checkouts, and the"
            " experiment's directory; repeat for more."
        ),
        (
            "How long an agent waits after a task ends on a rate limit or quota"
            " before it tries that task again (default: 900)."
        ),
        (
            "Start no agent's next task until every other agent has started the one"
            " before it."
        ),
        "--effort {none,low,medium,high}",
        (
            "Who solves; repeat for more (default: sagent, claude, codex; with --pair,"
            " its two). For report, whose results (default: every agent in the"
            " experiment)."
        ),
        "The Hugging Face dataset of tasks (default: SWE-bench Verified).",
        "A task to solve; repeat for more. Every task when none is given.",
        (
            "Solve this many tasks, each repository's share as in the dataset; 500 is"
            " all of Verified (default: 50)."
        ),
        "Which sample --sample draws (default: 0).",
        "Every agent's model; its default when omitted.",
        "Every agent's reasoning effort (default: medium).",
        "How long an agent may take on one task (default: 1800).",
        "Tasks each agent solves at once (default: 2).",
        "Tasks graded at once (default: 2).",
        (
            "The experiment's directory"
            " (default: /opt/scratch/artifacts/sagent/swebench/<named by the flags>)."
        ),
        "Where each repository is mirrored once.",
        (
            "Where tasks are checked out while solved"
            " (default: /opt/scratch/runs/swebench/<experiment>)."
        ),
    ):
        assert said in shown, said


if __name__ == "__main__":
    from sagent.lib.testing.runner import test_main

    test_main(__file__)
