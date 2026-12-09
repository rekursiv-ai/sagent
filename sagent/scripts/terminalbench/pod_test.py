"""Tests for running a task's services in a pod, with the host faked."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import pytest

from sagent.scripts.terminalbench import sandbox
from sagent.scripts.terminalbench.pod import Host, running
from sagent.scripts.terminalbench.process import Command, Exit
from sagent.scripts.terminalbench.sandbox import Spec
from sagent.scripts.terminalbench.task import Healthcheck, Image, Service


@dataclass(slots=True, kw_only=True)
class _Process:
    name: str
    events: list[str]
    code: int | None = None

    def poll(self) -> int | None:
        return self.code

    def kill(self) -> None:
        self.events.append(f"kill {self.name}")


@dataclass(slots=True, kw_only=True)
class _Host:
    """Stand in for the host: start sandboxes, answer commands, keep time."""

    events: list[str] = field(default_factory=list[str])
    exits: dict[str, int] = field(default_factory=dict[str, int])
    """Services whose process ends at once, with this code."""

    broken: set[str] = field(default_factory=set[str])
    """Services, or ``pod``, whose sandbox fails to build."""

    probes: dict[str, list[int]] = field(default_factory=dict[str, list[int]])
    """Each service's healthcheck results, in turn; the last repeats."""

    killed: set[str] = field(default_factory=set[str])
    """Services whose sandbox starts, then dies without its process ending."""

    now: float = 0.0

    def spawn(self, command: Command) -> _Process:
        script = Path(command.argv[-1])
        name = "pod" if script.name == "pod.sh" else script.parent.name
        self.events.append(f"start {name}")
        if name in self.broken:
            return _Process(name=name, events=self.events, code=125)
        _ = (script.parent / "pid").write_text("7\n")
        if name != "pod":
            _ = (script.parent / "ready").write_text("")
        if name in self.exits:
            _ = (script.parent / "exit").write_text(f"{self.exits[name]}\n")
        code = -9 if name in self.killed else None
        return _Process(name=name, events=self.events, code=code)

    def run(self, command: Command) -> Exit:
        argv = list(command.argv)
        # A command runs from its service's directory, which the test names after it.
        name = command.cwd.name
        if argv[-1] == "probe":
            results = self.probes[name]
            code = results.pop(0) if len(results) > 1 else results[0]
            self.events.append(f"probe {name} {code}")
            return Exit(code=code)
        self.events.append(f"run {name} {argv[-1]}")
        return Exit(code=0)

    def sleep(self, seconds: float) -> None:
        self.now += seconds

    def clock(self) -> float:
        return self.now

    def host(self, tmp_path: Path) -> Host:
        return Host(
            images=tmp_path,
            run=self.run,
            spawn=self.spawn,
            sleep=self.sleep,
            clock=self.clock,
            start_sec=1.0,
        )


@pytest.fixture(autouse=True)
def host_tools(monkeypatch: pytest.MonkeyPatch) -> None:
    def subordinate(path: Path) -> tuple[int, int]:
        del path
        return (100_000, 65_536)

    monkeypatch.setattr(sandbox, "subordinate_ids", subordinate)


def _check(*, retries: int = 3, start_period_sec: float = 0.0) -> Healthcheck:
    return Healthcheck(
        argv=("probe",),
        interval_sec=2.0,
        retries=retries,
        start_period_sec=start_period_sec,
        start_interval_sec=1.0,
    )


def _services(tmp_path: Path, *services: Service) -> list[tuple[Service, Spec]]:
    return [
        (
            s,
            Spec(
                name=s.name,
                layers=(),
                images=(tmp_path / "image.sqsh",),
                upper=tmp_path / s.name / "upper",
                work=tmp_path / s.name / "work",
                argv=("serve",),
            ),
        )
        for s in services
    ]


def test_running_starts_services_after_what_they_need_and_kills_them_all(
    tmp_path: Path,
) -> None:
    fake = _Host(exits={"seed": 0}, probes={"db": [1, 0], "main": [0]})
    services = _services(
        tmp_path,
        Service(
            name="main",
            image=Image(),
            after={"db": "service_healthy", "seed": "service_completed_successfully"},
            healthcheck=_check(),
        ),
        Service(name="seed", image=Image(), after={"db": "service_started"}),
        Service(name="db", image=Image(), healthcheck=_check()),
    )
    with running(
        services,
        host=fake.host(tmp_path),
        scratch=tmp_path / "pod",
        network=True,
    ) as pod:
        assert fake.events == [
            "start pod",
            "start db",
            "start seed",
            "probe db 1",
            "probe db 0",
            "start main",
            "probe main 0",
            "probe db 0",
        ]
        assert sorted(pod.started) == ["db", "main", "seed"]
        assert pod.started["main"].pid == 7
        fake.events.clear()
        pod.stop("seed")
    assert fake.events == ["kill seed", "kill main", "kill seed", "kill db", "kill pod"]
    pod_script = (tmp_path / "pod" / "pod.sh").read_text()
    assert "pasta" in pod_script
    assert (tmp_path / "pod" / "hosts").read_text().endswith("\tmain seed db\n")


def test_running_runs_commands_in_the_named_service(tmp_path: Path) -> None:
    fake = _Host()
    services = _services(tmp_path, Service(name="main", image=Image()))
    host = fake.host(tmp_path)
    seen: list[Command] = []

    def run(command: Command) -> Exit:
        seen.append(command)
        return Exit(code=3)

    with running(
        services,
        host=Host(images=tmp_path, run=run, spawn=fake.spawn),
        scratch=tmp_path / "pod",
        network=False,
    ) as pod:
        assert pod.exec("main", ["ls"], stdin="x", timeout_sec=5.0) == Exit(code=3)
        _ = pod.exec("main", ["ls"], env={"A": "b"}, output=tmp_path / "o.txt")
        _ = pod.copy("main", "/out", tree=tmp_path / "tree", exclude=("*.pyc",))
        log = tmp_path / "place.txt"
        _ = pod.place("main", tmp_path / "tree" / "out", target="/out", output=log)
    del host
    ran, given, copied, placed = seen
    assert (placed.argv[2], placed.cwd, placed.output) == ("7", tmp_path / "tree", log)
    assert placed.argv[-1].startswith(f"p={tmp_path}/main/root;")
    assert ran.argv[-1] == "ls"
    assert tuple(ran.argv[1:3]) == ("--target", "7")
    assert (ran.stdin, ran.timeout_sec, dict(ran.env)) == ("x", 5.0, {})
    assert (dict(given.env), given.output) == ({"A": "b"}, tmp_path / "o.txt")
    assert "--exclude='*.pyc'" in copied.argv[-1]


def test_running_counts_failures_only_after_the_start_period(tmp_path: Path) -> None:
    fake = _Host(probes={"db": [1, 1, 1, 1, 1, 0]})
    services = _services(
        tmp_path,
        Service(
            name="db",
            image=Image(),
            healthcheck=_check(retries=3, start_period_sec=2.5),
        ),
    )
    with running(
        services,
        host=fake.host(tmp_path),
        scratch=tmp_path / "pod",
        network=False,
    ):
        pass
    # Three failures in the start period, slept a start interval apart, and two after.
    assert [e for e in fake.events if e.startswith("probe")] == [
        "probe db 1",
        "probe db 1",
        "probe db 1",
        "probe db 1",
        "probe db 1",
        "probe db 0",
    ]
    assert fake.now == 1.0 * 3 + 2.0 * 2


def test_running_gives_up_on_an_unhealthy_service_and_kills_the_rest(
    tmp_path: Path,
) -> None:
    fake = _Host(probes={"db": [1]})
    services = _services(
        tmp_path,
        Service(name="db", image=Image(), healthcheck=_check(retries=2)),
        Service(name="main", image=Image(), after={"db": "service_healthy"}),
    )
    with (
        pytest.raises(RuntimeError, match="db failed its healthcheck 2 times"),
        running(
            services,
            host=fake.host(tmp_path),
            scratch=tmp_path / "pod",
            network=False,
        ),
    ):
        pass
    assert fake.events[-2:] == ["kill db", "kill pod"]
    assert "start main" not in fake.events


def test_running_refuses_a_service_that_exited_before_it_was_healthy(
    tmp_path: Path,
) -> None:
    fake = _Host(exits={"db": 1}, probes={"db": [1]})
    services = _services(
        tmp_path,
        Service(name="db", image=Image(), healthcheck=_check()),
    )
    with (
        pytest.raises(RuntimeError, match="db exited before it was healthy"),
        running(
            services,
            host=fake.host(tmp_path),
            scratch=tmp_path / "pod",
            network=False,
        ),
    ):
        pass


def test_running_refuses_a_failed_one_shot_service(tmp_path: Path) -> None:
    fake = _Host(exits={"seed": 2})
    services = _services(
        tmp_path,
        Service(name="seed", image=Image()),
        Service(
            name="main",
            image=Image(),
            after={"seed": "service_completed_successfully"},
        ),
    )
    with (
        pytest.raises(RuntimeError, match="seed exited 2"),
        running(
            services,
            host=fake.host(tmp_path),
            scratch=tmp_path / "pod",
            network=False,
        ),
    ):
        pass


@pytest.mark.parametrize("broken", ["pod", "db"])
def test_running_names_a_sandbox_that_did_not_start(
    tmp_path: Path,
    broken: str,
) -> None:
    fake = _Host(broken={broken})
    services = _services(tmp_path, Service(name="db", image=Image()))
    what = "the pod" if broken == "pod" else "db"
    with (
        pytest.raises(RuntimeError, match=f"{what} did not start"),
        running(
            services,
            host=fake.host(tmp_path),
            scratch=tmp_path / "pod",
            network=False,
        ),
    ):
        pass
    assert fake.events[-1] == "kill pod"


def test_running_gives_a_sandbox_its_start_time_and_no_more(tmp_path: Path) -> None:
    fake = _Host()
    slept: list[float] = []

    def stalled(command: Command) -> _Process:
        del command
        fake.events.append("start")
        return _Process(name="pod", events=fake.events)

    def sleep(seconds: float) -> None:
        slept.append(seconds)
        fake.now += 0.5

    host = Host(
        images=tmp_path,
        run=fake.run,
        spawn=stalled,
        sleep=sleep,
        clock=fake.clock,
        start_sec=1.0,
    )
    with (
        pytest.raises(RuntimeError, match="the pod did not start"),
        running(
            _services(tmp_path, Service(name="db", image=Image())),
            host=host,
            scratch=tmp_path / "pod",
            network=False,
        ),
    ):
        pass
    # It polls every 50 ms and gives up once its time is spent, not after.
    assert (fake.now, slept) == (1.0, [0.05, 0.05])


def test_running_names_a_one_shot_service_killed_before_it_ended(
    tmp_path: Path,
) -> None:
    fake = _Host(killed={"seed"})
    services = _services(
        tmp_path,
        Service(name="seed", image=Image()),
        Service(
            name="main",
            image=Image(),
            after={"seed": "service_completed_successfully"},
        ),
    )
    with (
        pytest.raises(RuntimeError, match="seed was killed"),
        running(
            services,
            host=fake.host(tmp_path),
            scratch=tmp_path / "pod",
            network=False,
        ),
    ):
        pass


def test_running_refuses_services_that_wait_on_each_other(tmp_path: Path) -> None:
    fake = _Host()
    services = _services(
        tmp_path,
        Service(name="a", image=Image(), after={"b": "service_started"}),
        Service(name="b", image=Image(), after={"a": "service_started"}),
    )
    with (
        pytest.raises(RuntimeError, match="cannot order a, b by depends_on"),
        running(
            services,
            host=fake.host(tmp_path),
            scratch=tmp_path / "pod",
            network=False,
        ),
    ):
        pass


if __name__ == "__main__":
    from sagent.lib.testing.runner import test_main

    test_main(__file__)
