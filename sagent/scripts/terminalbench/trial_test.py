"""Tests for solving and grading one trial, with the pod faked."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING

import os
import shutil
import time

import pytest

from sagent.scripts.terminalbench import (
    sandbox,
    trial as trial_module,
)
from sagent.scripts.terminalbench.agents import Agent
from sagent.scripts.terminalbench.image import image_files
from sagent.scripts.terminalbench.pod import Host
from sagent.scripts.terminalbench.process import Command, Exit
from sagent.scripts.terminalbench.sandbox import Bind, Spec
from sagent.scripts.terminalbench.task import (
    Artifact,
    Healthcheck,
    Hook,
    Image,
    Patch,
    Service,
    Task,
)
from sagent.scripts.terminalbench.trial import (
    Grade,
    Solve,
    grade,
    graded,
    solve,
    solved,
)


if TYPE_CHECKING:
    from collections.abc import Generator, Mapping, Sequence


_CONFIG = (
    '{"Env":["PATH=/usr/bin"],"WorkingDir":"/app","Entrypoint":["/init"],'
    '"Cmd":["serve"],"User":""}'
)

# Bash where the image has it, as Harbor runs agents; sh otherwise.
_SHELL = (
    "/bin/sh",
    "-c",
    'command -v bash >/dev/null && exec bash -c "$1"; exec sh -c "$1"',
    "sh",
)


@dataclass(slots=True, kw_only=True)
class _Pod:
    """Stand in for a running pod: record what runs where, and act as it would."""

    trial: Path
    services: list[tuple[Service, Spec]]
    network: bool
    events: list[str]
    commands: list[tuple[str, tuple[str, ...], dict[str, str] | None, Command]]
    reward: tuple[str, str]
    timed_out: bool

    def exec(
        self,
        name: str,
        argv: Sequence[str],
        *,
        env: Mapping[str, str] | None = None,
        stdin: str = "",
        output: Path | None = None,
        timeout_sec: float = float("inf"),
    ) -> Exit:
        self.events.append(f"exec {name} {argv[-1]}")
        self.commands.append(
            (
                name,
                tuple(argv),
                None if env is None else dict(env),
                Command(
                    argv=argv,
                    cwd=self.trial,
                    stdin=stdin,
                    output=output,
                    timeout_sec=timeout_sec,
                ),
            ),
        )
        if argv[-1] == "go":
            _ = (self.trial / "logs" / "artifacts" / "note.txt").write_text("n")
        if "test.sh" in argv[-1]:
            name_, text = self.reward
            _ = (self.trial / "logs" / "verifier" / name_).write_text(text)
        timed = self.timed_out and (argv[-1] == "go" or "test.sh" in argv[-1])
        if timed:
            return Exit(code=-9, timed_out=True)
        return Exit(code=3 if argv[-1] == "install" else 0)

    def copy(
        self,
        name: str,
        source: str,
        *,
        tree: Path,
        exclude: Sequence[str] = (),
        output: Path | None = None,
    ) -> Exit:
        # The copy runs from ``tree``, as ``copy_command`` does.
        assert tree.is_dir()
        assert output == self.trial / "logs" / "agent" / "collect.txt"
        self.events.append(f"copy {name} {source} {','.join(exclude)}")
        landed = tree / source.strip("/")
        if source == "/logs/artifacts":
            landed.mkdir(parents=True)
            for found in (self.trial / "logs" / "artifacts").iterdir():
                _ = (landed / found.name).write_bytes(found.read_bytes())
        elif source == "/root/out":
            landed.mkdir(parents=True)
            _ = (landed / "a.csv").write_text("1")
        return Exit(code=0)

    def place(
        self,
        name: str,
        source: Path,
        *,
        target: str,
        output: Path | None = None,
    ) -> Exit:
        assert output == self.trial / "grade.log"
        found = source.relative_to(self.trial / "artifacts")
        self.events.append(f"place {name} {found} at {target}")
        return Exit(code=0)

    def stop(self, name: str) -> None:
        self.events.append(f"stop {name}")

    def healthy(self, name: str, check: Healthcheck, *, since: float) -> None:
        self.events.append(f"healthy {name} {check.argv[-1]} since {since:g}")


@dataclass(slots=True, kw_only=True)
class _Fakes:
    trial: Path
    reward: tuple[str, str] = ("reward.txt", "1\n")
    timed_out: bool = False
    events: list[str] = field(default_factory=list[str])
    commands: list[tuple[str, tuple[str, ...], dict[str, str] | None, Command]] = field(
        default_factory=list,
    )
    pods: list[_Pod] = field(default_factory=list[_Pod])

    def run(self, command: Command) -> Exit:
        """Mount images and remove trees, as the host would."""
        if (
            command.argv[0] == "/bin/sh"
        ):  # A removal: its script ends in ``rm -rf PATH``.
            last = Path(command.argv[1]).read_text().splitlines()[-1]
            shutil.rmtree(last.rpartition(" rm -rf ")[2])
            self.events.append("remove")
        else:
            self.events.append(f"{command.argv[0]} {Path(command.argv[-2]).name}")
        return Exit(code=0)

    @contextmanager
    def running(
        self,
        services: Sequence[tuple[Service, Spec]],
        *,
        host: Host,
        scratch: Path,
        network: bool,
    ) -> Generator[_Pod]:
        assert host.run == self.run
        self.events.append(
            f"up {' '.join(s.name for s, _ in services)} at {scratch.relative_to(self.trial)}",
        )
        pod = _Pod(
            trial=self.trial,
            services=list(services),
            network=network,
            events=self.events,
            commands=self.commands,
            reward=self.reward,
            timed_out=self.timed_out,
        )
        self.pods.append(pod)
        try:
            yield pod
        finally:
            self.events.append("down")


@pytest.fixture
def fakes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> _Fakes:
    made = _Fakes(trial=tmp_path / "trial")
    monkeypatch.setattr(trial_module, "running", made.running)

    def subordinate(path: Path) -> tuple[int, int]:
        del path
        return (100_000, 65_536)

    monkeypatch.setattr(sandbox, "subordinate_ids", subordinate)
    return made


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
        verifier_cpus=2,
        artifacts=(Artifact(source="/root/out"), Artifact(source="/root/missing.json")),
        unsupported="",
        services=(
            Service(
                name="main",
                image=Image(),
                command=("sh", "-c", "sleep infinity"),
                env={"DB": "db"},
                cpus=3,
            ),
        ),
    )


def _with_db(task: Task) -> Task:
    db = Service(name="db", image=Image(), env={"PORT": "1"}, workdir="/srv")
    return replace(
        task,
        services=(*task.services, db),
        artifacts=(
            *task.artifacts,
            Artifact(source="/dump", service="db", exclude=("*.tmp",)),
        ),
        hooks=(
            Hook(command="finalize"),
            Hook(command="dump", service="db", timeout_sec=9.0),
        ),
        healthcheck=Healthcheck(argv=("true",)),
        patches=(Patch(name="pin", file="f", old="a", new="b"),),
    )


def _host(tmp_path: Path, fakes: _Fakes, task: Task) -> Host:
    for name in [*(s.name for s in task.services), "verifier"]:
        squashfs, kept = image_files(task, name, root=tmp_path / "images")
        kept.parent.mkdir(parents=True, exist_ok=True)
        _ = squashfs.write_text("")
        _ = kept.write_text(_CONFIG)
    return Host(images=tmp_path / "images", run=fakes.run, clock=lambda: 5.0)


def _bare(scratch: Path) -> Agent:
    """Return an agent with no setup, inputs or keys."""
    del scratch
    return Agent(name="a", run="go")


def _agent(scratch: Path) -> Agent:
    return Agent(
        name="a",
        run="go",
        setup="install",
        env={"KEY": "k"},
        binds=(Bind(source=scratch, target="/opt/x"),),
        layers=(scratch / "tree",),
    )


def test_solve_runs_the_agent_in_main_and_lays_out_the_trial(
    tmp_path: Path,
    fakes: _Fakes,
) -> None:
    task = _task(tmp_path)
    trial = fakes.trial
    started = time.monotonic()
    before = os.umask(0o077)
    try:
        done = solve(
            task,
            _agent,
            trial=trial,
            host=_host(tmp_path, fakes, task),
            cap_sec=600.0,
        )
    finally:
        _ = os.umask(before)
    assert [
        (trial / "logs" / name).stat().st_mode & 0o777
        for name in ("agent", "artifacts")
    ] == [0o755, 0o755]
    assert done == solved(trial)
    assert 0 <= done.wall_sec <= time.monotonic() - started
    # The setup's own exit is kept apart from the agent's.
    assert (done.exit_code, done.timed_out, done.setup_exit_code, done.patches) == (
        0,
        False,
        3,
        (),
    )
    assert fakes.events == [
        "up main at scratch/pod",
        "exec main install",
        "exec main go",
        "copy main /logs/artifacts ",
        "copy main /root/out ",
        "copy main /root/missing.json ",
        "down",
    ]
    [pod] = fakes.pods
    assert pod.network
    [(service, spec)] = pod.services
    assert service == task.services[0]
    assert spec == Spec(
        name="main",
        layers=(trial / "scratch" / "tree",),
        images=(tmp_path / "images" / "tbs" / "demo@d.sqsh",),
        upper=trial / "overlay" / "upper",
        work=trial / "overlay" / "work",
        argv=("/init", "sh", "-c", "sleep infinity"),
        workdir="/app",
        env={"HOME": "/root", "PATH": "/usr/bin", "DB": "db"},
        binds=(
            Bind(source=trial / "logs" / "agent", target="/logs/agent", writable=True),
            Bind(
                source=trial / "logs" / "artifacts",
                target="/logs/artifacts",
                writable=True,
            ),
            Bind(source=trial / "scratch", target="/opt/x"),
        ),
        cpus=3,
    )
    (_, setup, setup_env, setup_run), (_, agent, agent_env, agent_run) = fakes.commands
    assert (setup, agent) == ((*_SHELL, "install"), (*_SHELL, "go"))
    expected_env = {"HOME": "/root", "PATH": "/usr/bin", "DB": "db", "KEY": "k"}
    assert setup_env == agent_env == expected_env
    assert (setup_run.timeout_sec, setup_run.stdin, setup_run.output) == (
        1800.0,
        "",
        trial / "logs" / "agent" / "setup.txt",
    )
    assert (agent_run.timeout_sec, agent_run.stdin, agent_run.output) == (
        600.0,
        "Do it.",
        trial / "logs" / "agent" / "stdout.txt",
    )
    tree = trial / "artifacts"
    assert (tree / "root" / "out" / "a.csv").read_text() == "1"
    assert (tree / "logs" / "artifacts" / "note.txt").read_text() == "n"
    assert (trial.stat().st_gid, trial.stat().st_mode & 0o7777) == (os.getgid(), 0o755)


def test_solve_starts_every_service_and_collects_as_harbor_does(
    tmp_path: Path,
    fakes: _Fakes,
) -> None:
    task = _with_db(_task(tmp_path))
    done = solve(
        task,
        _bare,
        trial=fakes.trial,
        host=_host(tmp_path, fakes, task),
        cap_sec=6000.0,
    )
    assert (done.patches, done.setup_exit_code) == (("pin",), 0)
    assert fakes.events == [
        "up main db at scratch/pod",
        "healthy main true since 5",
        "exec main go",
        "exec main finalize",
        "copy main /logs/artifacts ",
        "copy main /root/out ",
        "copy main /root/missing.json ",
        "stop main",
        "exec db dump",
        "copy db /dump *.tmp",
        "down",
    ]
    [pod] = fakes.pods
    db_spec = pod.services[1][1]
    assert (db_spec.layers, db_spec.upper, db_spec.binds, db_spec.workdir) == (
        (),
        fakes.trial / "services" / "db" / "upper",
        (),
        "/srv",
    )
    hooks = [
        (name, argv, run.timeout_sec, run.output)
        for name, argv, _, run in fakes.commands[1:]
    ]
    log = fakes.trial / "logs" / "agent" / "collect.txt"
    assert hooks == [
        ("main", ("bash", "-c", "finalize"), 60.0, log),
        ("db", ("sh", "-c", "dump"), 9.0, log),
    ]


def test_solve_stops_main_for_a_sidecar_hook_with_no_sidecar_artifact(
    tmp_path: Path,
    fakes: _Fakes,
) -> None:
    task = replace(
        _with_db(_task(tmp_path)),
        artifacts=(),
        hooks=(Hook(command="dump", service="db"),),
    )
    _ = solve(
        task,
        _bare,
        trial=fakes.trial,
        host=_host(tmp_path, fakes, task),
        cap_sec=6000.0,
    )
    assert fakes.events[-4:] == [
        "copy main /logs/artifacts ",
        "stop main",
        "exec db dump",
        "down",
    ]


def test_solve_takes_an_explicit_convention_entry_instead(
    tmp_path: Path,
    fakes: _Fakes,
) -> None:
    task = replace(
        _task(tmp_path),
        artifacts=(Artifact(source="/logs/artifacts/", exclude=("*",)),),
    )
    _ = solve(
        task,
        _bare,
        trial=fakes.trial,
        host=_host(tmp_path, fakes, task),
        cap_sec=6000.0,
    )
    assert [e for e in fakes.events if e.startswith("copy")] == [
        "copy main /logs/artifacts/ *",
    ]


def test_solve_keeps_the_task_off_stdin_for_an_agent_that_reads_none(
    tmp_path: Path,
    fakes: _Fakes,
) -> None:
    def deaf(scratch: Path) -> Agent:
        del scratch
        return Agent(name="oracle", run="go", reads_task=False)

    task = _task(tmp_path)
    _ = solve(
        task,
        deaf,
        trial=fakes.trial,
        host=_host(tmp_path, fakes, task),
        cap_sec=6000.0,
    )
    [(_, argv, _, ran)] = fakes.commands
    assert (argv[-1], ran.stdin) == ("go", "")


def test_solve_keeps_a_finished_trial_and_restarts_an_unfinished_one(
    tmp_path: Path,
    fakes: _Fakes,
) -> None:
    task = _task(tmp_path)
    host = _host(tmp_path, fakes, task)
    fakes.trial.mkdir()
    _ = (fakes.trial / "stale").write_text("")
    first = solve(task, _agent, trial=fakes.trial, host=host, cap_sec=6000.0)
    assert not (fakes.trial / "stale").exists()
    assert fakes.events[0] == "remove"
    fakes.events.clear()
    assert solve(task, _agent, trial=fakes.trial, host=host, cap_sec=6000.0) == first
    assert fakes.events == []


def test_solve_records_a_timeout_and_the_task_limit(
    tmp_path: Path,
    fakes: _Fakes,
) -> None:
    fakes.timed_out = True
    task = _task(tmp_path)
    done = solve(
        task,
        _agent,
        trial=fakes.trial,
        host=_host(tmp_path, fakes, task),
        cap_sec=6000.0,
    )
    assert (done.exit_code, done.timed_out) == (-9, True)
    assert fakes.commands[1][3].timeout_sec == 6000.0


def _solved(tmp_path: Path, fakes: _Fakes) -> Host:
    task = _task(tmp_path)
    host = _host(tmp_path, fakes, task)
    _ = solve(task, _agent, trial=fakes.trial, host=host, cap_sec=6000.0)
    fakes.events.clear()
    fakes.commands.clear()
    fakes.pods.clear()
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
    fakes: _Fakes,
    reward: tuple[str, str],
    rewards: dict[str, float],
    error: str,
) -> None:
    fakes.reward = reward
    host = _solved(tmp_path, fakes)
    done = grade(_task(tmp_path), trial=fakes.trial, host=host)
    assert done == graded(fakes.trial)
    assert done.rewards == rewards
    assert done.error.startswith(error)
    assert bool(done.error) == bool(error)


def test_grade_runs_the_verifier_in_a_fresh_pod_over_the_artifacts(
    tmp_path: Path,
    fakes: _Fakes,
) -> None:
    host = _solved(tmp_path, fakes)
    trial = fakes.trial
    for stale in (trial / "grade" / "upper" / "x", trial / "logs" / "verifier" / "x"):
        stale.parent.mkdir(parents=True, exist_ok=True)
        _ = stale.write_text("")
    started = time.monotonic()
    done = grade(_task(tmp_path), trial=trial, host=host)
    assert 0 <= done.wall_sec <= time.monotonic() - started
    assert not (trial / "grade" / "upper" / "x").exists()
    assert not (trial / "logs" / "verifier" / "x").exists()
    # Each artifact collected is put in place first; the missing one is skipped.
    assert fakes.events == [
        "remove",
        "remove",
        "up main at grade/pod",
        "place main logs/artifacts at /logs/artifacts",
        "place main root/out at /root/out",
        (
            "exec main chmod +x /tests/test.sh;"
            " (/tests/test.sh) > /logs/verifier/test-stdout.txt 2>&1"
        ),
        "down",
    ]
    assert (trial / "logs" / "verifier").stat().st_mode & 0o777 == 0o777
    [pod] = fakes.pods
    assert not pod.network
    [(service, spec)] = pod.services
    assert (service.image, service.cpus) == (Image(), 2)
    assert (spec.layers, spec.images) == (
        (),
        (tmp_path / "images" / "tbs" / "demo@d.verifier.sqsh",),
    )
    assert (spec.upper, spec.work) == (
        trial / "grade" / "upper",
        trial / "grade" / "work",
    )
    assert spec.env == {"HOME": "/root", "PATH": "/usr/bin", "V": "1"}
    assert spec.binds == (
        Bind(
            source=trial / "logs" / "verifier",
            target="/logs/verifier",
            writable=True,
        ),
    )
    [(_, argv, env, run)] = fakes.commands
    assert (argv[:2], env, run.timeout_sec, run.output) == (
        ("/bin/bash", "-c"),
        None,
        60.0,
        trial / "grade.log",
    )


def test_grade_names_a_verifier_timeout(tmp_path: Path, fakes: _Fakes) -> None:
    host = _solved(tmp_path, fakes)
    fakes.timed_out = True
    done = grade(_task(tmp_path), trial=fakes.trial, host=host)
    assert (done.exit_code, done.error) == (-9, "verifier timed out")


def test_grade_runs_once_and_only_after_a_solve(tmp_path: Path, fakes: _Fakes) -> None:
    task = _task(tmp_path)
    with pytest.raises(FileNotFoundError, match=r"no solve\.json"):
        _ = grade(task, trial=fakes.trial, host=_host(tmp_path, fakes, task))
    host = _solved(tmp_path, fakes)
    first = grade(task, trial=fakes.trial, host=host)
    fakes.events.clear()
    assert grade(task, trial=fakes.trial, host=host) == first
    assert fakes.events == []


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
