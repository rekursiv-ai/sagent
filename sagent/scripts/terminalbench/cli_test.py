"""Tests for the sandbox runner's command line, with trials and hosts faked."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

import logging
import os
import signal
import threading

from treekle import json_dumps, to_plain

import pytest

from sagent.journal.jsonl import record_line
from sagent.journal.types import SessionContext, TokenUsage
from sagent.lib.userdirs import cache_dir
from sagent.scripts.swebench.cli import Usage
from sagent.scripts.terminalbench import agents, cli, process
from sagent.scripts.terminalbench.agents import Agent, SagentConfig
from sagent.scripts.terminalbench.pod import Pod
from sagent.scripts.terminalbench.process import Command, Exit
from sagent.scripts.terminalbench.task import Task, load
from sagent.scripts.terminalbench.trial import Grade, Solve


if TYPE_CHECKING:
    from collections.abc import Callable

    from sagent.journal.types import SessionRecord
    from sagent.scripts.terminalbench.pod import Host
    from sagent.scripts.terminalbench.process import Runner


_TOML = '[verifier]\nenvironment_mode = "separate"\n[environment]\n'


def _package(root: Path, name: str, *, toml: str = _TOML) -> Path:
    package = root / "tbs" / name / "d1"
    for folder in ("tests", "solution"):
        (package / folder).mkdir(parents=True)
    _ = (package / "tests" / "Dockerfile").write_text("")
    _ = (package / "solution" / "solve.sh").write_text("true\n")
    _ = (package / "instruction.md").write_text("Do it.")
    _ = (package / "task.toml").write_text(toml)
    return package


def _trial(out: Path, name: str, *, reward: float, wall_sec: float) -> Path:
    trial = out / name / "0"
    trial.mkdir(parents=True)
    solve = Solve(exit_code=0, timed_out=False, wall_sec=wall_sec)
    _ = (trial / "solve.json").write_text(json_dumps(to_plain(solve, target=Solve)))
    grade = Grade(rewards={"reward": reward}, exit_code=0, wall_sec=1.0)
    _ = (trial / "grade.json").write_text(json_dumps(to_plain(grade, target=Grade)))
    return trial


@dataclass(slots=True, kw_only=True)
class _Ssh:
    free: int
    fail: str = ""
    calls: list[list[str]] = field(default_factory=list[list[str]])

    def __call__(self, command: Command) -> Exit:
        self.calls.append(list(command.argv))
        if command.argv[0] == self.fail:
            return Exit(code=255)
        if command.argv[0] == "ssh" and command.output is not None:
            _ = command.output.write_text(f"Avail\n{self.free}\n")
        return Exit(code=0)


@pytest.mark.parametrize(
    ("fail", "error"),
    [("ssh", "ssh sf-a could not read its free space"), ("rsync", "rsync to sf-a:")],
)
def test_distribute_raises_when_a_copy_step_fails(
    tmp_path: Path,
    fail: str,
    error: str,
) -> None:
    task = load(_package(tmp_path, "demo"), suite="tbs")
    with pytest.raises(RuntimeError, match=error):
        cli.distribute(
            [task],
            root=tmp_path,
            node="sf-a",
            run=_Ssh(free=10**9, fail=fail),
            headroom_bytes=0,
        )


def test_main_distributes_to_the_named_node(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _ = _package(tmp_path, "a")
    sent: list[str] = []

    def distribute(chosen: list[Task], *, root: Path, node: str, run: Runner) -> None:
        del run
        sent.extend(f"{t.name} {root} {node}" for t in chosen)

    monkeypatch.setattr(cli, "distribute", distribute)
    argv = ["distribute", "--suite", "tbs", "--images", str(tmp_path), "--node", "sf-a"]
    assert cli.main(argv) == 0
    assert sent == [f"a {tmp_path} sf-a"]


@pytest.mark.parametrize(
    "named",
    ["sagent", "dsh", "kiro", "claude", "codex", "agy", "kimi"],
)
def test_main_gives_every_trial_the_same_agent(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    named: str,
) -> None:
    _ = _package(tmp_path, "a")
    made = Agent(name=named, run="go")
    asked: list[str] = []

    def venv(wheel: Path, *, root: Path, run: Runner) -> Path:
        del run
        asked.append(f"venv {wheel.name} {root}")
        return tmp_path / "venv"

    def sagent(config: SagentConfig, *, venv: Path) -> Agent:
        asked.append(f"sagent {config.model} {config.effort} {venv.name}")
        return made

    def cli_agent(name: str, *, model: str, effort: str) -> Agent:
        asked.append(f"cli {name} {model} {effort}")
        return made

    def solving(
        task: Task,
        agent: Callable[[Path], Agent],
        *,
        trial: Path,
        host: Host,
        cap_sec: float,
    ) -> Solve:
        del task, host
        assert cap_sec == 6000.0
        assert agent(trial / "scratch") is made
        return Solve(exit_code=0, timed_out=False, wall_sec=1.0)

    monkeypatch.setattr(agents, "sagent_venv", venv)
    monkeypatch.setattr(agents, "sagent", sagent)
    monkeypatch.setattr(agents, "cli", cli_agent)
    monkeypatch.setattr(cli, "solve", solving)
    monkeypatch.setattr(cli, "check_host", lambda: None)
    argv = ["solve", "--suite", "tbs", "--images", str(tmp_path), "--agent", named]
    argv += ["--out", str(tmp_path / "out"), "--model", "m", "--effort", "high"]
    assert cli.main([*argv, "--wheel", "/w/s.whl", "--trials", "2"]) == 0
    assert asked == (
        ["venv s.whl /opt/scratch/caches/tb-sandbox/sagent", "sagent m high venv"]
        if named == "sagent"
        else [f"cli {named} m high"]
    )


def test_main_opts_in_to_host_network(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _ = _package(tmp_path, "a")
    seen: list[bool] = []

    def solving(
        task: Task,
        agent: Callable[[Path], Agent],
        *,
        trial: Path,
        host: Host,
        cap_sec: float,
    ) -> Solve:
        del task, agent, trial, cap_sec
        seen.append(host.host_network)
        return Solve(exit_code=0, timed_out=False, wall_sec=1.0)

    monkeypatch.setattr(cli, "solve", solving)
    monkeypatch.setattr(cli, "check_host", lambda: None)
    argv = ["solve", "--suite", "tbs", "--images", str(tmp_path), "--agent", "oracle"]
    assert cli.main([*argv, "--out", str(tmp_path / "out"), "--host-network"]) == 0
    assert seen == [True]


@pytest.mark.parametrize(
    ("agent", "given", "cap_sec"),
    [
        ("dsh", [], 6000.0),
        ("dsh", ["--agent-timeout-sec", "300"], 300.0),
        # The reference solution gets its task's own time, as Harbor's oracle does.
        ("oracle", ["--agent-timeout-sec", "300"], float("inf")),
    ],
)
def test_main_caps_each_agent_s_time_by_the_flag(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    agent: str,
    given: list[str],
    cap_sec: float,
) -> None:
    _ = _package(tmp_path, "a")
    capped: list[float] = []

    def solving(
        task: Task,
        agent: Callable[[Path], Agent],
        *,
        trial: Path,
        host: Host,
        cap_sec: float,
    ) -> Solve:
        del task, agent, trial, host
        capped.append(cap_sec)
        return Solve(exit_code=0, timed_out=False, wall_sec=1.0)

    monkeypatch.setenv("DEEPSEEK_API_KEY", "k")
    monkeypatch.setattr(cli, "solve", solving)
    monkeypatch.setattr(cli, "check_host", lambda: None)
    argv = ["solve", "--suite", "tbs", "--images", str(tmp_path), "--agent", agent]
    assert cli.main([*argv, "--out", str(tmp_path / "out"), *given]) == 0
    assert capped == [cap_sec]


def test_main_reads_a_sagent_setup_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _ = _package(tmp_path, "a")
    setup = tmp_path / "swarm.toml"
    _ = setup.write_text('model = "deepseek/x"\neffort = "max"\n')
    seen: list[SagentConfig] = []

    def sagent(config: SagentConfig, *, venv: Path) -> Agent:
        del venv
        seen.append(config)
        return Agent(name="sagent", run="go")

    def venv(wheel: Path, *, root: Path, run: Runner) -> Path:
        del wheel, root, run
        return tmp_path

    def solving(
        task: Task,
        agent: Callable[[Path], Agent],
        *,
        trial: Path,
        host: Host,
        cap_sec: float,
    ) -> Solve:
        del task, agent, trial, host, cap_sec
        return Solve(exit_code=0, timed_out=False, wall_sec=1.0)

    monkeypatch.setattr(agents, "sagent_venv", venv)
    monkeypatch.setattr(agents, "sagent", sagent)
    argv = [
        "report",
        "--suite",
        "tbs",
        "--images",
        str(tmp_path),
        "--config",
        str(setup),
    ]
    assert cli.main(argv) == 0
    assert seen == []
    monkeypatch.setattr(cli, "check_host", lambda: None)
    monkeypatch.setattr(cli, "solve", solving)
    argv[0] = "solve"
    assert cli.main([*argv, "--out", str(tmp_path / "out")]) == 0
    assert seen == [SagentConfig(model="deepseek/x", effort="max")]


def test_report_shows_means_per_trial_with_units(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    out = tmp_path / "o"
    _ = _trial(out, "a", reward=1.0, wall_sec=60.0)
    _ = _trial(out, "b", reward=0.0, wall_sec=180.0)
    # A verifier that wrote no reward counts as reward 0.
    unrewarded = _trial(out, "c", reward=1.0, wall_sec=60.0)
    grade = Grade(exit_code=1, wall_sec=1.0, error="no reward file")
    _ = (unrewarded / "grade.json").write_text(
        json_dumps(to_plain(grade, target=Grade)),
    )
    (out / "d" / "0").mkdir(parents=True)

    def spent(agent: str, log: Path) -> Usage:
        raise AssertionError(
            f"the oracle logs no spend, yet {agent}'s at {log} is read",
        )

    monkeypatch.setattr(cli, "usage", spent)
    assert cli.report(out, agent="oracle", per_trial=True).splitlines() == [
        (
            "| trial | reward | graded | rate | min/trial | $/trial | in/trial |"
            " out/trial | in/out by model |"
        ),
        (
            "|-------|--------|--------|------|-----------|---------|----------|"
            "-----------|-----------------|"
        ),
        (
            "| o     |      1 |      3 |  33% |       1.7 |       ? |        ? |"
            "         ? |               ? |"
        ),
        (
            "| a/0   |      1 |      1 | 100% |       1.0 |       ? |        ? |"
            "         ? |               ? |"
        ),
        (
            "| b/0   |      0 |      1 |   0% |       3.0 |       ? |        ? |"
            "         ? |               ? |"
        ),
        (
            "| c/0   |      0 |      1 |   0% |       1.0 |       ? |        ? |"
            "         ? |               ? |"
        ),
    ]
    assert len(cli.report(out, agent="oracle").splitlines()) == 3


def test_report_prices_sagent_trials_from_their_journals(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    out = tmp_path / "sagent-x"
    _ = _trial(out, "a", reward=1.0, wall_sec=60.0)
    _ = _trial(out, "b", reward=1.0, wall_sec=60.0)
    seen: list[Path] = []

    def spent(agent: str, log: Path) -> Usage:
        assert agent == "sagent"
        seen.append(log)
        return Usage(cost_usd=0.5, input_tokens=2000, output_tokens=300)

    monkeypatch.setattr(cli, "usage", spent)
    row = cli.report(out, agent="sagent").splitlines()[2]
    assert row == (
        "| sagent-x |      2 |      2 | 100% |       1.0 |  $0.500 |       2k |"
        "      0.3k |               ? |"
    )
    assert seen == [
        out / "a" / "0" / "logs" / "agent",
        out / "b" / "0" / "logs" / "agent",
    ]


# Dsh prints no price: its tokens show, its cost stays unknown.
def test_report_reads_dsh_trials_from_its_printed_steps(tmp_path: Path) -> None:
    out = tmp_path / "dsh"
    trial = _trial(out, "a", reward=1.0, wall_sec=60.0)
    stdout = trial / "logs" / "agent" / "stdout.txt"
    stdout.parent.mkdir(parents=True)
    step = {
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
    }
    _ = stdout.write_text(json_dumps(step) + "\n")

    row = cli.report(out, agent="dsh").splitlines()[2]

    assert [c.strip() for c in row.split("|")[-5:-2]] == ["?", "7k", "0.2k"]


def test_report_says_a_token_mean_is_unknown_when_a_trial_left_a_count_unsaid(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    out = tmp_path / "sagent-x"
    _ = _trial(out, "a", reward=1.0, wall_sec=60.0)
    _ = _trial(out, "b", reward=1.0, wall_sec=60.0)
    said = {
        "a": Usage(cost_usd=0.5, input_tokens=2000, output_tokens=1000),
        # A mean of 1050 shows 1.1k only when counted in thousands.
        "b": Usage(cost_usd=0.5, input_tokens=None, output_tokens=1100),
    }

    def spent(agent: str, log: Path) -> Usage:
        del agent
        return said[log.parents[2].name]

    monkeypatch.setattr(cli, "usage", spent)
    row = cli.report(out, agent="sagent").splitlines()[2]
    assert [c.strip() for c in row.split("|")[-4:-2]] == ["?", "1.1k"]


def test_report_gives_each_model_s_tokens_over_the_driver_and_its_children(
    tmp_path: Path,
) -> None:
    """A multi-agent trial: the driver on one model, two children on another."""
    out = tmp_path / "sagent-swarm"
    trials = [_trial(out, name, reward=1.0, wall_sec=60.0) for name in "ab"]
    for trial, child_request in zip(trials, (1000, 3000), strict=True):
        driver = trial / "logs" / "agent" / "session.jsonl"
        driver.parent.mkdir(parents=True)
        _journal(
            driver,
            *_called("sol", request=2000, response=200),
            TokenUsage(info={"spend_usd": 0.4, "agent": "w1"}),
        )
        for n in range(2):
            child = driver.parent / f"child-{n}" / "session.jsonl"
            child.parent.mkdir()
            _journal(child, *_called("flash", request=child_request, response=100))

    lines = cli.report(out, agent="sagent", per_trial=True).splitlines()

    cells = [[c.strip() for c in line.split("|")[1:-1]] for line in lines]
    assert cells[0][-3:] == ["in/trial", "out/trial", "in/out by model"]
    # Per trial: sol 2k/0.2k; flash 2 children of 1k or 3k in, 0.1k out each.
    assert [row[-3:] for row in cells[2:]] == [
        ["6k", "0.4k", "flash 4k/0.2k, sol 2k/0.2k"],
        ["4k", "0.4k", "flash 2k/0.2k, sol 2k/0.2k"],
        ["8k", "0.4k", "flash 6k/0.2k, sol 2k/0.2k"],
    ]


def _called(
    model: str,
    *,
    request: int,
    response: int,
) -> tuple[SessionContext, TokenUsage]:
    """One call as an Anthropic journal has it: the model stated, none of the server's."""
    return SessionContext(model=model), TokenUsage(
        info={
            "request": request,
            "response": response,
            "cache_write": 0,
            "cache_write_1h": 0,
            "cache_read": 0,
            "spend_usd": 0.1,
        },
    )


def _journal(path: Path, *records: SessionRecord) -> None:
    _ = path.write_bytes(b"".join(record_line(r) for r in records))


def test_report_without_graded_trials(tmp_path: Path) -> None:
    assert cli.report(tmp_path, agent="dsh").splitlines()[2].split() == [
        "|",
        tmp_path.name,
        "|",
        "-",
        "|",
        "0",
        "|",
        "-",
        "|",
        "-",
        "|",
        "?",
        "|",
        "?",
        "|",
        "?",
        "|",
        "?",
        "|",
    ]


def test_distribute_copies_images_and_packages_when_room_remains(
    tmp_path: Path,
) -> None:
    task = load(_package(tmp_path, "demo"), suite="tbs")
    for name in (
        "demo@d1.sqsh",
        "demo@d1.json",
        "demo@d1.verifier.sqsh",
        "demo@d1.verifier.json",
    ):
        _ = (tmp_path / "tbs" / name).write_bytes(b"x" * 10)
    ssh = _Ssh(free=10**6)
    cli.distribute([task], root=tmp_path, node="sf-a", run=ssh, headroom_bytes=100)
    assert ssh.calls[0] == [
        "ssh",
        "sf-a",
        f"mkdir -p {tmp_path} && df -B1 --output=avail {tmp_path} | tail -1",
    ]
    assert ssh.calls[1] == [
        "rsync",
        "-a",
        "--partial",
        "--mkpath",
        *(str(tmp_path / "tbs" / n) for n in ("demo@d1.sqsh", "demo@d1.json")),
        *(
            str(tmp_path / "tbs" / n)
            for n in ("demo@d1.verifier.sqsh", "demo@d1.verifier.json")
        ),
        str(tmp_path / "tbs" / "demo"),
        f"sf-a:{tmp_path / 'tbs'}/",
    ]
    assert not (tmp_path / ".free").exists()


def test_distribute_refuses_to_fill_the_node(tmp_path: Path) -> None:
    task = load(_package(tmp_path, "demo"), suite="tbs")
    for name in (
        "demo@d1.sqsh",
        "demo@d1.json",
        "demo@d1.verifier.sqsh",
        "demo@d1.verifier.json",
    ):
        _ = (tmp_path / "tbs" / name).write_bytes(b"x" * 10)
    ssh = _Ssh(free=139)
    with pytest.raises(RuntimeError, match="139 bytes free; the copy needs 140"):
        cli.distribute([task], root=tmp_path, node="sf-a", run=ssh, headroom_bytes=100)
    assert len(ssh.calls) == 1


def test_label_names_the_setup() -> None:
    parser_flags = _flags(
        "report",
        "--agent",
        "sagent",
        "--model",
        "deepseek/x",
        "--effort",
        "high",
    )
    assert cli.label(parser_flags) == "sagent-deepseek_x-high"
    assert cli.label(_flags("--config", "swarm.toml")) == "sagent-swarm"
    assert cli.label(_flags("--agent", "oracle")) == "oracle"


def test_main_reads_every_flag_by_its_type_or_its_default() -> None:
    assert vars(_flags()) == {
        "command": "run",
        "suite": "terminal-bench-science",
        "packages": cache_dir() / "harbor" / "tasks" / "packages",
        "task": [],
        "images": Path("/opt/scratch/datasets/terminalbench"),
        "out": Path("/opt/scratch/artifacts/sagent/terminalbench-sandbox"),
        "agent": "sagent",
        "config": None,
        "model": "",
        "effort": "",
        "wheel": Path(
            "/opt/scratch/runs/wheels/sagent-0.1.dev1+gd2b32a0b7-py3-none-any.whl",
        ),
        "trials": 1,
        "agent_timeout_sec": 6000.0,
        "jobs": 1,
        "nice": 0,
        "host_network": False,
        "node": "",
        "per_trial": False,
    }
    given = [
        *("grade", "--suite", "tb", "--packages", "/p", "--task", "a", "--task", "b"),
        *("--images", "/i", "--out", "/o", "--agent", "kiro", "--config", "c.toml"),
        *("--model", "m", "--effort", "e", "--wheel", "/w.whl", "--trials", "2"),
        *("--agent-timeout-sec", "300", "--jobs", "3", "--nice", "19"),
        *("--node", "sf-a", "--per-trial", "--host-network"),
    ]
    assert vars(_flags(*given)) == {
        "command": "grade",
        "suite": "tb",
        "packages": Path("/p"),
        "task": ["a", "b"],
        "images": Path("/i"),
        "out": Path("/o"),
        "agent": "kiro",
        "config": Path("c.toml"),
        "model": "m",
        "effort": "e",
        "wheel": Path("/w.whl"),
        "trials": 2,
        "agent_timeout_sec": 300.0,
        "jobs": 3,
        "nice": 19,
        "host_network": True,
        "node": "sf-a",
        "per_trial": True,
    }
    for command in ("build", "distribute", "run", "solve", "report"):
        assert _flags(command).command == command
    for agent in ("oracle", "sagent", "dsh"):
        assert _flags("--agent", agent).agent == agent
    for unknown in (["bogus"], ["--agent", "bogus"]):
        with pytest.raises(SystemExit) as refused:
            _ = cli.main(unknown)
        assert refused.value.code == 2


def test_main_explains_the_timeout_flag(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        _ = cli.main(["--help"])
    assert "The most agent time a trial gets" in " ".join(
        capsys.readouterr().out.split(),
    )


def _flags(*argv: str) -> cli.Flags:
    captured: list[cli.Flags] = []

    def stop(flags: cli.Flags) -> list[Task]:
        captured.append(flags)
        raise SystemExit(0)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(cli, "_chosen", stop)
        with pytest.raises(SystemExit):
            _ = cli.main(list(argv))
    return captured[0]


def test_main_builds_from_harbor_packages(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _ = _package(tmp_path / "harbor", "a")
    _ = _package(tmp_path / "harbor", "b", toml="[environment]\n")
    built: list[str] = []

    def build(task: Task, *, root: Path, run: Runner) -> None:
        del run
        built.append(f"{task.name} {root}")

    monkeypatch.setattr(cli, "build", build)
    argv = ["build", "--suite", "tbs", "--packages", str(tmp_path / "harbor")]
    assert cli.main([*argv, "--images", str(tmp_path / "img")]) == 0
    assert built == [f"a {tmp_path / 'img'}"]


def test_main_builds_past_a_failure_and_names_it(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    caplog: pytest.LogCaptureFixture,
) -> None:
    for name in ("a", "b", "c"):
        _ = _package(tmp_path / "harbor", name)
    caplog.set_level(logging.INFO)
    built: list[str] = []

    def build(task: Task, *, root: Path, run: Runner) -> None:
        del root
        assert run is process.run
        if task.name != "b":
            raise RuntimeError(f"docker build failed for {task.name}")
        built.append(task.name)

    monkeypatch.setattr(cli, "build", build)
    argv = ["build", "--suite", "tbs", "--packages", str(tmp_path / "harbor")]
    assert cli.main([*argv, "--images", str(tmp_path / "img")]) == 1
    assert built == ["b"]
    assert capsys.readouterr().err == "2 failed to build: a c\n"
    assert [(r.getMessage(), r.exc_info is not None) for r in caplog.records] == [
        ("build a", False),
        ("build a failed", True),
        ("build b", False),
        ("build c", False),
        ("build c failed", True),
    ]


def test_main_refuses_an_unknown_task(tmp_path: Path) -> None:
    _ = _package(tmp_path, "a")
    argv = ["report", "--suite", "tbs", "--images", str(tmp_path)]
    with pytest.raises(SystemExit) as raised:
        _ = cli.main([*argv, "--task", "zz", "--task", "a", "--task", "y"])
    assert str(raised.value) == "No such task in tbs: y, zz"


def test_main_solves_then_grades_each_trial_then_reports(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    caplog: pytest.LogCaptureFixture,
) -> None:
    for name in ("a", "b"):
        _ = _package(tmp_path, name)
    _ = _package(tmp_path, "c", toml="[environment]\n")
    calls: list[str] = []

    def solving(
        task: Task,
        agent: Callable[[Path], Agent],
        *,
        trial: Path,
        host: Host,
        cap_sec: float,
    ) -> Solve:
        assert cap_sec == float("inf")
        made = agent(trial / "scratch")
        assert made.layers == (trial / "scratch" / "solution-tree",)
        calls.append(f"solve {task.suite} {task.name} {trial.name} {host.nice}")
        done = Solve(exit_code=0, timed_out=False, wall_sec=60.0)
        _ = (trial / "solve.json").write_text(json_dumps(to_plain(done, target=Solve)))
        return done

    def grading(task: Task, *, trial: Path, host: Host) -> Grade:
        calls.append(f"grade {task.name} {trial.name} {host.nice}")
        done = Grade(rewards={"reward": 1.0}, exit_code=0, wall_sec=1.0)
        _ = (trial / "grade.json").write_text(json_dumps(to_plain(done, target=Grade)))
        return done

    monkeypatch.setattr(cli, "solve", solving)
    monkeypatch.setattr(cli, "grade", grading)
    monkeypatch.setattr(cli, "check_host", lambda: None)
    argv = ["--suite", "tbs", "--images", str(tmp_path), "--out", str(tmp_path / "out")]
    caplog.set_level(logging.INFO)
    named = ["--task", "a", "--task", "c"]
    assert cli.main([*argv, *named, "--agent", "oracle", "--trials", "2"]) == 0
    assert calls == ["solve tbs a 0 0", "solve tbs a 1 0", "grade a 0 0", "grade a 1 0"]
    out = tmp_path / "out" / "tbs" / "oracle"
    printed = capsys.readouterr().out.splitlines()
    assert printed[0] == str(out)
    assert printed[3].startswith("| oracle |      2 |      2 | 100% |")
    assert [r.args for r in caplog.records] == [
        ("c", "shared verifier"),
        (out / "a" / "0", 0, 60.0),
        (out / "a" / "1", 0, 60.0),
        (out / "a" / "0", {"reward": 1.0}, ""),
        (out / "a" / "1", {"reward": 1.0}, ""),
    ]


def test_main_logs_a_failed_solve_and_skips_its_grade(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    _ = _package(tmp_path, "a")

    def failing(
        task: Task,
        agent: object,
        *,
        trial: Path,
        host: Host,
        cap_sec: float,
    ) -> Solve:
        del task, agent, trial, host, cap_sec
        raise RuntimeError("squashfuse could not mount")

    monkeypatch.setattr(cli, "solve", failing)
    monkeypatch.setattr(cli, "check_host", lambda: None)
    argv = ["--suite", "tbs", "--images", str(tmp_path), "--out", str(tmp_path / "out")]
    assert cli.main([*argv, "--agent", "oracle"]) == 0
    trial = tmp_path / "out" / "tbs" / "oracle" / "a" / "0"
    [record] = caplog.records
    assert (record.args, record.exc_info is not None) == ((trial,), True)
    assert not trial.exists()


def test_grade_logs_a_failed_grade(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    _ = _package(tmp_path, "a")
    trial = _trial(tmp_path / "out" / "tbs" / "oracle", "a", reward=1.0, wall_sec=1.0)
    (trial / "grade.json").unlink()

    def failing(task: Task, *, trial: Path, host: Host) -> Grade:
        del task, trial, host
        raise OSError("no image")

    monkeypatch.setattr(cli, "grade", failing)
    monkeypatch.setattr(cli, "check_host", lambda: None)
    argv = ["grade", "--suite", "tbs", "--images", str(tmp_path), "--agent", "oracle"]
    assert cli.main([*argv, "--out", str(tmp_path / "out")]) == 0
    [record] = caplog.records
    assert (record.args, record.exc_info is not None) == ((trial,), True)


def test_main_reaps_the_pods_a_killed_runner_left_in_its_experiment(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    _ = _package(tmp_path, "a")
    trial = _trial(tmp_path / "out" / "tbs" / "oracle", "a", reward=1.0, wall_sec=1.0)
    left = trial / "grade" / "pod"
    left.mkdir(parents=True)
    sandbox = process.spawn(
        Command(argv=["sh", "-c", "sleep 30", str(left)], cwd=tmp_path),
    )
    ended = process.spawn(Command(argv=["true"], cwd=tmp_path))
    _ = ended.popen.wait()
    _ = (left / "sessions.json").write_text(
        json_dumps({"owner": [ended.pid, 1], "sessions": [sandbox.pid]}),
    )
    monkeypatch.setattr(cli, "check_host", lambda: None)
    caplog.set_level(logging.INFO)
    argv = ["grade", "--suite", "tbs", "--images", str(tmp_path), "--agent", "oracle"]
    assert cli.main([*argv, "--out", str(tmp_path / "out")]) == 0
    assert sandbox.popen.wait(timeout=1) == -9
    reaped = [r.args for r in caplog.records if "reaped" in str(r.msg)]
    assert reaped == [(left,)]


@dataclass(slots=True, kw_only=True)
class _Holder:
    """Stand in for a pod's own process; count its kills."""

    kills: int = 0
    pid: int = 0

    def poll(self) -> int | None:
        return None

    def kill(self) -> None:
        self.kills += 1


@pytest.mark.parametrize("signum", [signal.SIGTERM, signal.SIGINT])
def test_main_takes_down_every_live_pod_on_a_signal_then_exits(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    signum: signal.Signals,
) -> None:
    _ = _package(tmp_path, "a")
    holder = _Holder()
    exits: list[int] = []
    exited = threading.Event()

    def solving(
        task: Task,
        agent: object,
        *,
        trial: Path,
        host: Host,
        cap_sec: float,
    ) -> Solve:
        del task, agent, cap_sec
        host.live.add(Pod(host=host, scratch=trial / "pod", holder=holder))
        # Sent, as kill does, to the main thread, which waits on this one.
        signal.pthread_kill(threading.main_thread().ident or 0, signum)
        assert exited.wait(timeout=5)
        raise RuntimeError("stopped")

    def exiting(code: int) -> None:
        exits.append(code)
        exited.set()

    monkeypatch.setattr(cli, "solve", solving)
    monkeypatch.setattr(cli, "check_host", lambda: None)
    monkeypatch.setattr(os, "_exit", exiting)
    caplog.set_level(logging.INFO)
    before = signal.getsignal(signum)
    argv = ["solve", "--suite", "tbs", "--images", str(tmp_path), "--agent", "oracle"]
    assert cli.main([*argv, "--out", str(tmp_path / "out")]) == 0
    assert (exits, holder.kills) == ([128 + signum], 1)
    trial = tmp_path / "out" / "tbs" / "oracle" / "a" / "0"
    took_down = [r.args for r in caplog.records if r.msg == "took down %s"]
    assert took_down == [(trial / "pod",)]
    assert signal.getsignal(signum) == before


def test_main_takes_down_what_is_still_up_when_it_ends(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    _ = _package(tmp_path, "a")
    holder = _Holder()

    def solving(
        task: Task,
        agent: object,
        *,
        trial: Path,
        host: Host,
        cap_sec: float,
    ) -> Solve:
        del task, agent, cap_sec
        host.live.add(Pod(host=host, scratch=trial / "pod", holder=holder))
        raise KeyboardInterrupt

    monkeypatch.setattr(cli, "solve", solving)
    monkeypatch.setattr(cli, "check_host", lambda: None)
    caplog.set_level(logging.INFO)
    argv = ["--suite", "tbs", "--images", str(tmp_path), "--agent", "oracle"]
    with pytest.raises(KeyboardInterrupt):
        _ = cli.main([*argv, "--out", str(tmp_path / "out")])
    assert holder.kills == 1


if __name__ == "__main__":
    from sagent.lib.testing.runner import test_main

    test_main(__file__)
