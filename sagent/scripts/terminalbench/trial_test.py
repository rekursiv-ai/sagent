"""Tests for solving and grading one trial, with the sandbox faked."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path

import os
import shutil
import time

import pytest

from sagent.scripts.terminalbench import sandbox as sandbox_module
from sagent.scripts.terminalbench.agents import Agent
from sagent.scripts.terminalbench.image import image_files
from sagent.scripts.terminalbench.process import Command, Exit
from sagent.scripts.terminalbench.sandbox import Bind
from sagent.scripts.terminalbench.task import Image, Task
from sagent.scripts.terminalbench.trial import (
    Grade,
    Host,
    Solve,
    grade,
    graded,
    solve,
    solved,
)


_CONFIG = (
    '{"Env":["PATH=/usr/bin"],"WorkingDir":"/app","Entrypoint":["/init"],"User":""}'
)

# Bash where the image has it, as Harbor runs agents; sh otherwise.
_SHELL = [
    "/bin/sh",
    "-c",
    'command -v bash >/dev/null && exec bash -c "$1"; exec sh -c "$1"',
    "sh",
]


@dataclass(slots=True, kw_only=True)
class _Sandbox:
    """Stand in for squashfuse and the sandbox; act as each step would."""

    trial: Path
    reward: tuple[str, str] = ("reward.txt", "1\n")
    timed_out: bool = False
    setup_code: int = 0
    seen: list[Command] = field(default_factory=list[Command])

    def __call__(self, command: Command) -> Exit:
        self.seen.append(command)
        step = command.output.name if command.output is not None else command.argv[0]
        # As bwrap does, refuse a bind whose source is missing.
        for i, word in enumerate(command.argv):
            if word in {"--bind", "--ro-bind"}:
                assert Path(command.argv[i + 1]).exists()
        if step == "setup.txt":
            return Exit(code=self.setup_code)
        if step == "/bin/sh":  # A removal: its script ends in ``rm -rf PATH``.
            last = Path(command.argv[1]).read_text().splitlines()[-1]
            shutil.rmtree(last.rpartition(" rm -rf ")[2])
        if step == "collect.txt":
            copied = self.trial / "artifacts" / "logs" / "artifacts"
            copied.mkdir(parents=True)
            for found in (self.trial / "logs" / "artifacts").iterdir():
                _ = (copied / found.name).write_bytes(found.read_bytes())
            (self.trial / "artifacts" / "root" / "out").mkdir(parents=True)
            _ = (self.trial / "artifacts" / "root" / "out" / "a.csv").write_text("1")
        if step == "stdout.txt":
            _ = (self.trial / "logs" / "artifacts" / "note.txt").write_text("n")
        if step == "grade.log":
            name, text = self.reward
            _ = (self.trial / "logs" / "verifier" / name).write_text(text)
        timed_out = self.timed_out and step in {"stdout.txt", "grade.log"}
        return Exit(code=-9 if timed_out else 0, timed_out=timed_out)

    def steps(self) -> list[str]:
        return [c.output.name if c.output is not None else c.argv[0] for c in self.seen]


def _eight(pid: int) -> set[int]:
    del pid
    return set(range(8))


@pytest.fixture(autouse=True)
def eight_cpus(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(os, "sched_getaffinity", _eight)


def _pinned_to(command: Command) -> int:
    """Return how many CPUs ``command``'s taskset prefix allows; 0 without one."""
    argv = list(command.argv)
    tasksets = [i for i, a in enumerate(argv) if a.endswith("taskset")]
    return len(argv[tasksets[0] + 2].split(",")) if tasksets else 0


def _task(tmp_path: Path) -> Task:
    return Task(
        suite="tbs",
        name="demo",
        digest="d",
        root=tmp_path / "pkg",
        instruction="Do it.",
        environment=Image(),
        verifier=Image(),
        agent_timeout_sec=28_800.0,
        agent_network=True,
        verifier_timeout_sec=60.0,
        verifier_network=False,
        verifier_env={"V": "1"},
        agent_cpus=3,
        verifier_cpus=2,
        artifacts=("/root/out", "/root/missing.json"),
        unsupported="",
    )


def _host(tmp_path: Path, sandbox: _Sandbox) -> Host:
    task = _task(tmp_path)
    for side in ("environment", "verifier"):
        squashfs, kept = image_files(task, side, root=tmp_path / "images")
        kept.parent.mkdir(parents=True, exist_ok=True)
        _ = squashfs.write_text("")
        _ = kept.write_text(_CONFIG)
    return Host(images=tmp_path / "images", using="bwrap", run=sandbox)


def _agent(scratch: Path) -> Agent:
    return Agent(
        name="a",
        run="go",
        setup="install",
        env={"KEY": "k"},
        binds=(Bind(source=scratch, target="/opt/x"),),
    )


def test_solve_lays_out_the_trial_as_documented(tmp_path: Path) -> None:
    trial = tmp_path / "trial"
    sandbox = _Sandbox(trial=trial, setup_code=3)
    host = _host(tmp_path, sandbox)
    started = time.monotonic()
    done = solve(_task(tmp_path), _agent, trial=trial, host=host, cap_sec=6000.0)
    assert 0 <= done.wall_sec <= time.monotonic() - started
    assert done.setup_exit_code == 3
    squashfuse, setup, agent = sandbox.seen[:3]
    image = image_files(_task(tmp_path), "environment", root=tmp_path / "images")[0]
    assert squashfuse.argv[3] == str(image)
    assert list(setup.argv[-5:]) == [*_SHELL, "install"]
    argv = " ".join(agent.argv)
    for part in (
        f"--overlay {trial}/overlay/upper {trial}/overlay/work /",
        f"--bind {trial}/logs/agent /logs/agent",
        f"--bind {trial}/logs/artifacts /logs/artifacts",
        f"--ro-bind {trial}/scratch /opt/x",
        "--chdir /app",
    ):
        assert part in argv
    assert (setup.output, agent.output) == (
        trial / "logs" / "agent" / "setup.txt",
        trial / "logs" / "agent" / "stdout.txt",
    )
    assert (trial / "artifacts").is_dir()


def test_solve_without_setup_runs_only_the_agent(tmp_path: Path) -> None:
    trial = tmp_path / "trial"
    sandbox = _Sandbox(trial=trial)
    done = solve(
        _task(tmp_path),
        lambda scratch: Agent(name="a", run=f"go {scratch}"),
        trial=trial,
        host=_host(tmp_path, sandbox),
        cap_sec=6000.0,
    )
    assert done.setup_exit_code == 0
    assert sandbox.steps() == ["squashfuse", "stdout.txt", "collect.txt", "fusermount3"]
    assert sandbox.seen[1].argv[-1] == f"go {trial / 'scratch'}"


def test_solve_runs_setup_then_the_timed_agent_then_collects(tmp_path: Path) -> None:
    shared = tmp_path / "shared"
    shared.mkdir()
    shared.chmod(0o2775)
    trial = shared / "trial"
    sandbox = _Sandbox(trial=trial)
    done = solve(
        _task(tmp_path),
        _agent,
        trial=trial,
        host=_host(tmp_path, sandbox),
        cap_sec=600.0,
    )
    assert done == solved(trial)
    assert (done.exit_code, done.timed_out, done.setup_exit_code) == (0, False, 0)
    assert (trial.stat().st_gid, trial.stat().st_mode & 0o7777) == (os.getgid(), 0o755)
    assert sandbox.steps() == [
        "squashfuse",
        "setup.txt",
        "stdout.txt",
        "collect.txt",
        "fusermount3",
    ]
    setup, agent, collect = sandbox.seen[1:4]
    assert (setup.timeout_sec, setup.stdin) == (1800.0, "")
    assert (agent.timeout_sec, agent.stdin) == (600.0, "Do it.")
    assert agent.env == {"HOME": "/root", "PATH": "/usr/bin", "KEY": "k"}
    assert agent.argv[-5:] == [*_SHELL, "go"]
    assert _pinned_to(agent) == 3
    assert any(a.startswith("/init sh -c") for a in agent.argv)
    assert not any("/init" in a for a in collect.argv)
    assert "--unshare-net" in collect.argv
    assert "--unshare-net" not in agent.argv
    tree = trial / "artifacts"
    assert (tree / "root" / "out" / "a.csv").read_text() == "1"
    assert (tree / "logs" / "artifacts" / "note.txt").read_text() == "n"
    assert os.getxattr(tree / "root" / "out", "user.overlay.opaque") == b"y"
    assert os.getxattr(tree / "logs" / "artifacts", "user.overlay.opaque") == b"y"


def test_solve_keeps_a_finished_trial_and_restarts_an_unfinished_one(
    tmp_path: Path,
) -> None:
    trial = tmp_path / "trial"
    sandbox = _Sandbox(trial=trial)
    host = _host(tmp_path, sandbox)
    trial.mkdir()
    _ = (trial / "stale").write_text("")
    first = solve(_task(tmp_path), _agent, trial=trial, host=host, cap_sec=6000.0)
    assert not (trial / "stale").exists()
    # Under bwrap the caller owns every file, so it deletes them itself.
    assert "/bin/sh" not in sandbox.steps()
    sandbox.seen.clear()
    assert (
        solve(_task(tmp_path), _agent, trial=trial, host=host, cap_sec=6000.0) == first
    )
    assert sandbox.seen == []


def test_solve_clears_an_unfinished_trial_through_the_namespace(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def ranges(path: Path) -> tuple[int, int]:
        del path
        return (100_000, 65_536)

    monkeypatch.setattr(sandbox_module, "subordinate_ids", ranges)
    trial = tmp_path / "trial"
    sandbox = _Sandbox(trial=trial)
    host = replace(_host(tmp_path, sandbox), using="nsenter")
    trial.mkdir()
    _ = (trial / "stale").write_text("")
    _ = solve(_task(tmp_path), _agent, trial=trial, host=host, cap_sec=6000.0)
    assert not (trial / "stale").exists()
    assert sandbox.steps()[0] == "/bin/sh"


def test_solve_records_a_timeout_and_the_task_limit(tmp_path: Path) -> None:
    trial = tmp_path / "trial"
    sandbox = _Sandbox(trial=trial, timed_out=True)
    host = replace(_host(tmp_path, sandbox), nice=7)
    done = solve(_task(tmp_path), _agent, trial=trial, host=host, cap_sec=6000.0)
    assert (done.exit_code, done.timed_out) == (-9, True)
    assert sandbox.seen[2].timeout_sec == 6000.0
    # Every sandboxed step runs at the host's niceness.
    for step in sandbox.seen[1:4]:
        assert list(step.argv[1:3]) == ["-n", "7"]


def _solved(tmp_path: Path, sandbox: _Sandbox) -> Host:
    host = _host(tmp_path, sandbox)
    _ = solve(_task(tmp_path), _agent, trial=sandbox.trial, host=host, cap_sec=6000.0)
    sandbox.seen.clear()
    return host


@pytest.mark.parametrize(
    ("reward", "rewards", "error"),
    [
        (("reward.txt", "1\n"), {"reward": 1.0}, ""),
        (
            ("reward.json", '{"reward": 0.5, "parts": 2}'),
            {"reward": 0.5, "parts": 2.0},
            "",
        ),
        (("reward.txt", "nan"), {}, "non-finite reward"),
        (("reward.txt", "yes"), {}, "unreadable reward"),
        (("other.txt", ""), {}, "no reward file"),
    ],
)
def test_grade_reads_the_reward_as_harbor_does(
    tmp_path: Path,
    reward: tuple[str, str],
    rewards: dict[str, float],
    error: str,
) -> None:
    sandbox = _Sandbox(trial=tmp_path / "trial", reward=reward)
    host = _solved(tmp_path, sandbox)
    done = grade(_task(tmp_path), trial=sandbox.trial, host=host)
    assert done == graded(sandbox.trial)
    assert done.rewards == rewards
    assert done.error.startswith(error)
    assert bool(done.error) == bool(error)
    assert sandbox.steps() == ["squashfuse", "grade.log", "fusermount3"]
    verify = sandbox.seen[1]
    assert verify.timeout_sec == 60.0
    assert verify.env == {"HOME": "/root", "PATH": "/usr/bin", "V": "1"}
    assert "--unshare-net" in verify.argv
    assert verify.argv[-3:] == [
        "/bin/bash",
        "-c",
        "chmod +x /tests/test.sh; (/tests/test.sh) > /logs/verifier/test-stdout.txt 2>&1",
    ]
    layers = verify.argv[verify.argv.index("--overlay-src") + 1]
    assert layers == str(sandbox.trial / "artifacts")


def test_grade_lays_out_a_fresh_verifier_sandbox(tmp_path: Path) -> None:
    sandbox = _Sandbox(trial=tmp_path / "trial")
    host = _solved(tmp_path, sandbox)
    trial = sandbox.trial
    for stale in (trial / "grade" / "upper" / "x", trial / "logs" / "verifier" / "x"):
        stale.parent.mkdir(parents=True, exist_ok=True)
        _ = stale.write_text("")
    started = time.monotonic()
    networked = replace(_task(tmp_path), verifier_network=True)
    done = grade(networked, trial=trial, host=host)
    assert 0 <= done.wall_sec <= time.monotonic() - started
    assert not (trial / "grade" / "upper" / "x").exists()
    assert not (trial / "logs" / "verifier" / "x").exists()
    squashfuse, verify = sandbox.seen[:2]
    image = image_files(_task(tmp_path), "verifier", root=tmp_path / "images")[0]
    assert squashfuse.argv[3] == str(image)
    argv = " ".join(verify.argv)
    for part in (
        f"--overlay {trial}/grade/upper {trial}/grade/work /",
        f"--bind {trial}/logs/verifier /logs/verifier",
        "--chdir /app",
        "/init sh -c",
    ):
        assert part in argv
    assert _pinned_to(verify) == 2
    assert "--unshare-net" not in verify.argv


def test_grade_clears_an_unfinished_grade_through_the_namespace(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def ranges(path: Path) -> tuple[int, int]:
        del path
        return (100_000, 65_536)

    monkeypatch.setattr(sandbox_module, "subordinate_ids", ranges)
    sandbox = _Sandbox(trial=tmp_path / "trial")
    _ = _solved(tmp_path, sandbox)
    for left in ("grade", "logs/verifier"):
        (sandbox.trial / left).mkdir()
    host = Host(images=tmp_path / "images", using="nsenter", run=sandbox)
    _ = grade(_task(tmp_path), trial=sandbox.trial, host=host)
    removals = [Path(c.argv[1]).name for c in sandbox.seen if c.argv[0] == "/bin/sh"]
    assert removals == [".verifier.remove.sh", ".grade.remove.sh"]


def test_grade_names_a_verifier_timeout(tmp_path: Path) -> None:
    sandbox = _Sandbox(trial=tmp_path / "trial")
    host = _solved(tmp_path, sandbox)
    sandbox.timed_out = True
    done = grade(_task(tmp_path), trial=sandbox.trial, host=host)
    assert (done.exit_code, done.error) == (-9, "verifier timed out")


def test_grade_runs_once_and_only_after_a_solve(tmp_path: Path) -> None:
    sandbox = _Sandbox(trial=tmp_path / "trial")
    host = _host(tmp_path, sandbox)
    with pytest.raises(FileNotFoundError, match=r"no solve\.json"):
        _ = grade(_task(tmp_path), trial=sandbox.trial, host=host)
    host = _solved(tmp_path, sandbox)
    first = grade(_task(tmp_path), trial=sandbox.trial, host=host)
    sandbox.seen.clear()
    assert grade(_task(tmp_path), trial=sandbox.trial, host=host) == first
    assert sandbox.seen == []


def test_solved_and_graded_are_none_before_their_step(tmp_path: Path) -> None:
    assert (solved(tmp_path), graded(tmp_path)) == (None, None)
    assert Solve(exit_code=0, timed_out=False, wall_sec=1.0).setup_exit_code == 0
    assert Grade(exit_code=0, wall_sec=1.0) == Grade(
        rewards={},
        exit_code=0,
        wall_sec=1.0,
        error="",
    )


if __name__ == "__main__":
    from sagent.lib.testing.runner import test_main

    test_main(__file__)
