"""Tests for running a task's services in a pod, with the host faked."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path

import os
import sys

from treekle import json_dumps, json_loads

import pytest

from sagent.scripts.terminalbench import (
    pod as pod_module,
    sandbox,
)
from sagent.scripts.terminalbench.pod import Host, Live, reap, running
from sagent.scripts.terminalbench.process import Command, Exit, Started, spawn
from sagent.scripts.terminalbench.sandbox import Spec
from sagent.scripts.terminalbench.task import Healthcheck, Image, Service


@dataclass(slots=True, kw_only=True)
class _Process:
    name: str
    events: list[str]
    code: int | None = None
    pid: int = 0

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

    stuck: set[str] = field(default_factory=set[str])
    """Services whose pid namespace outlives its kill, and squashfuse its unmount."""

    alive: dict[int, str] = field(default_factory=dict[int, str])
    """Each live namespace and squashfuse pid, and the service it belongs to."""

    spawned: list[list[str]] = field(default_factory=list[list[str]])
    now: float = 0.0

    def spawn(self, command: Command) -> _Process:
        self.spawned.append(list(command.argv))
        script = Path(command.argv[-1])
        name = "pod" if script.name == "pod.sh" else script.parent.name
        self.events.append(f"start {name}")
        if name in self.broken:
            return _Process(name=name, events=self.events, code=125)
        pid = 100 + sum(e.startswith("start ") for e in self.events)
        if name == "pod":
            _ = (script.parent / "pid").write_text("7\n")
        else:
            _ = (script.parent / "pid").write_text(f"{pid + 1000}\n")
            _ = (script.parent / "fuse").write_text(f"{pid + 2000}\n")
            _ = (script.parent / "ready").write_text("")
            self.alive |= {pid + 1000: name, pid + 2000: name}
        if name in self.exits:
            _ = (script.parent / "exit").write_text(f"{self.exits[name]}\n")
        code = -9 if name in self.killed else None
        return _Process(name=name, events=self.events, code=code, pid=pid)

    def signal(self, pid: int, signum: int) -> None:
        if pid not in self.alive:
            raise ProcessLookupError(pid)
        name = self.alive[pid]
        self.events.append(f"end {name} {signum}")
        if name not in self.stuck:
            del self.alive[pid]

    def process_start(self, pid: int) -> int | None:
        return 1 if pid in self.alive else None

    def run(self, command: Command) -> Exit:
        argv = list(command.argv)
        # A command runs from its service's directory, which the test names after it.
        name = command.cwd.name
        if "umount" in argv[-1]:
            self.events.append(f"unmount {name}")
            if name not in self.stuck:
                self.alive = {p: n for p, n in self.alive.items() if n != name}
            return Exit(code=0)
        if argv[-1] == "probe":
            results = self.probes[name]
            code = results.pop(0) if len(results) > 1 else results[0]
            self.events.append(f"probe {name} {code}")
            return Exit(code=code)
        self.events.append(f"run {name} {argv[-1]}")
        return Exit(code=0)

    def sleep(self, seconds: float) -> None:
        # Rounded, so many 50 ms polls add up to the time they stand for.
        self.now = round(self.now + seconds, 6)

    def clock(self) -> float:
        return self.now

    def host(self, tmp_path: Path) -> Host:
        return Host(
            images=tmp_path,
            run=self.run,
            spawn=self.spawn,
            signal=self.signal,
            process_start=self.process_start,
            sleep=self.sleep,
            clock=self.clock,
            start_sec=1.0,
            stop_sec=2.0,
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
        assert pod.started["main"].pid == 1104
        fake.events.clear()
        pod.stop("seed")
    # Each service's namespace dies before its images are unmounted, then the pod.
    assert fake.events == [
        *("end seed 9", "unmount seed", "kill seed"),
        *("end main 9", "unmount main", "kill main"),
        *("end db 9", "unmount db", "kill db"),
        "kill pod",
    ]
    assert fake.alive == {}
    pod_script = (tmp_path / "pod" / "pod.sh").read_text()
    assert "pasta" in pod_script
    assert (tmp_path / "pod" / "hosts").read_text().endswith("\tmain seed db\n")


@pytest.mark.parametrize("network", [True, False])
def test_host_network_only_applies_to_networked_pods(
    tmp_path: Path,
    network: bool,
) -> None:
    fake = _Host()
    seen: list[Command] = []

    def run(command: Command) -> Exit:
        seen.append(command)
        return fake.run(command)

    host = replace(fake.host(tmp_path), run=run, host_network=True)
    scratch = tmp_path / "pod"
    services = _services(tmp_path, Service(name="main", image=Image()))
    with running(services, host=host, scratch=scratch, network=network) as pod:
        _ = pod.exec("main", ["true"])
    assert ("--net" in (scratch / "pod.sh").read_text()) is not network
    assert ("--net" in (scratch / "main" / "service.sh").read_text()) is not network
    assert ("--net" in seen[0].argv) is not network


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
        host=replace(host, run=run),
        scratch=tmp_path / "pod",
        network=False,
    ) as pod:
        assert pod.exec("main", ["ls"], stdin="x", timeout_sec=5.0) == Exit(code=3)
        _ = pod.exec("main", ["ls"], env={"A": "b"}, output=tmp_path / "o.txt")
        _ = pod.copy("main", "/out", tree=tmp_path / "tree", exclude=("*.pyc",))
        log = tmp_path / "place.txt"
        _ = pod.place("main", tmp_path / "tree" / "out", target="/out", output=log)
    ran, given, copied, placed, unmounted = seen
    assert (placed.argv[2], placed.cwd, placed.output) == (
        "1102",
        tmp_path / "tree",
        log,
    )
    assert placed.argv[-1].startswith(f"p={tmp_path}/main/root;")
    assert ran.argv[-1] == "ls"
    assert tuple(ran.argv[1:3]) == ("--target", "1102")
    # Teardown unmounts through squashfuse's own namespaces: the service's are gone.
    assert tuple(unmounted.argv[1:3]) == ("--target", "2102")
    assert unmounted.timeout_sec == host.stop_sec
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
    # A sandbox that failed to start is killed too, not left to outlive the pod.
    killed = ["kill pod"] if broken == "pod" else ["kill db", "kill pod"]
    assert fake.events[-len(killed) :] == killed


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


def test_running_records_its_sessions_until_it_ends(tmp_path: Path) -> None:
    fake = _Host()
    services = _services(
        tmp_path,
        Service(name="db", image=Image()),
        Service(name="main", image=Image()),
    )
    record = tmp_path / "pod" / "sessions.json"
    with running(
        services,
        host=fake.host(tmp_path),
        scratch=tmp_path / "pod",
        network=False,
    ):
        assert json_loads(record.read_bytes().decode(), dict[str, list[int]]) == {
            "owner": [os.getpid(), pod_module.started_at(os.getpid()) or 0],
            "sessions": [101, 102, 103],
        }
    assert not record.exists()


def test_live_downs_every_pod_through_its_own_teardown(tmp_path: Path) -> None:
    fake = _Host()
    live = Live()
    host = replace(fake.host(tmp_path), live=live)
    with running(
        _services(tmp_path, Service(name="main", image=Image())),
        host=host,
        scratch=tmp_path / "pod",
        network=False,
    ):
        assert live.down_all() == [tmp_path / "pod"]
        assert fake.events[-2:] == ["kill main", "kill pod"]
        assert not (tmp_path / "pod" / "sessions.json").exists()
        fake.events.clear()
    # Leaving the pod tears it down again, harmlessly, and it is no longer live.
    assert fake.events == ["kill pod"]
    assert live.down_all() == []


def test_down_unmounts_a_service_whose_namespace_already_ended(tmp_path: Path) -> None:
    fake = _Host()
    with running(
        _services(tmp_path, Service(name="main", image=Image())),
        host=fake.host(tmp_path),
        scratch=tmp_path / "pod",
        network=False,
    ) as pod:
        del fake.alive[pod.started["main"].pid]
        fake.events.clear()
    assert fake.events == ["unmount main", "kill main", "kill pod"]


def test_down_gives_a_namespace_and_its_servers_their_stop_time_each(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    fake = _Host(stuck={"main"})
    with running(
        _services(tmp_path, Service(name="main", image=Image())),
        host=replace(fake.host(tmp_path), nice=5),
        scratch=tmp_path / "pod",
        network=False,
    ):
        fake.events.clear()
    assert fake.events == ["end main 9", "unmount main", "kill main", "kill pod"]
    # Forty 50 ms polls for the namespace, then forty for squashfuse.
    assert fake.now == 4.0
    assert caplog.text.count("main did not end") == 2
    # The service's sandbox runs at the host's niceness.
    assert fake.spawned[1][1:3] == ["-n", "5"]


def _running(tmp_path: Path, argv: list[str]) -> Started:
    """Start ``argv``; return once ``/proc`` names it, as it names a process long run."""
    process = spawn(Command(argv=argv, cwd=tmp_path))
    # Spawn returns when exec closes its error pipe, before the kernel names the
    # process and gives it its command line: /proc shows Python's, or none.
    cmdline = Path(f"/proc/{process.pid}/cmdline")
    while cmdline.read_bytes() != b"".join(os.fsencode(a) + b"\0" for a in argv):
        assert process.poll() is None, f"{argv[0]} ended before it ran"
    return process


def _left(tmp_path: Path, scratch: Path) -> Started:
    """Start a stand-in sandbox whose command line names ``scratch``, as a pod's does."""
    return _running(tmp_path, ["sh", "-c", "sleep 30", str(scratch)])


def _owner_gone(tmp_path: Path) -> int:
    """Return the pid of a process that has ended."""
    ended = spawn(Command(argv=["true"], cwd=tmp_path))
    _ = ended.popen.wait()
    return ended.pid


def _record(scratch: Path, *, owner: list[int], sessions: list[int]) -> None:
    scratch.mkdir(exist_ok=True)
    _ = (scratch / "sessions.json").write_bytes(
        json_dumps({"owner": owner, "sessions": sessions}).encode(),
    )


def test_reap_kills_what_an_ended_runner_left(tmp_path: Path) -> None:
    scratch = tmp_path / "pod"
    left = _left(tmp_path, scratch)
    _record(scratch, owner=[_owner_gone(tmp_path), 1], sessions=[left.pid])
    assert reap(scratch)
    assert left.popen.wait(timeout=1) == -9
    assert not (scratch / "sessions.json").exists()


def test_reap_spares_a_live_runner_s_pod(tmp_path: Path) -> None:
    scratch = tmp_path / "pod"
    left = _left(tmp_path, scratch)
    me = [os.getpid(), pod_module.started_at(os.getpid()) or 0]
    _record(scratch, owner=me, sessions=[left.pid])
    try:
        assert not reap(scratch)
        assert left.poll() is None
        assert (scratch / "sessions.json").exists()
    finally:
        left.kill()


def test_reap_spares_a_pid_now_held_by_another_process(tmp_path: Path) -> None:
    scratch = tmp_path / "pod"
    stranger = _left(tmp_path, tmp_path / "elsewhere")
    # The owner's pid is alive but was reused: its start time differs.
    reused = [os.getpid(), (pod_module.started_at(os.getpid()) or 0) + 1]
    _record(scratch, owner=reused, sessions=[stranger.pid, _owner_gone(tmp_path)])
    try:
        assert reap(scratch)
        assert stranger.poll() is None
    finally:
        stranger.kill()


def test_reap_finds_nothing_without_a_record(tmp_path: Path) -> None:
    assert not reap(tmp_path / "pod")
    assert pod_module.started_at(_owner_gone(tmp_path)) is None


def test_started_at_counts_an_unreaped_process_as_gone(tmp_path: Path) -> None:
    ended = spawn(Command(argv=["true"], cwd=tmp_path))
    try:
        stat = Path(f"/proc/{ended.pid}/stat")
        while stat.read_bytes().rpartition(b")")[2].split()[0] != b"Z":
            pass
        assert pod_module.started_at(ended.pid) is None
    finally:
        _ = ended.popen.wait()


def test_started_at_reads_the_start_past_a_command_name_with_spaces_and_parens(
    tmp_path: Path,
) -> None:
    # Linux names a process after the file it ran. Not ``sleep``: a multicall
    # coreutils (uutils) exits at once when run under another name.
    odd = tmp_path / "a) b c"
    odd.symlink_to(sys.executable)
    process = _running(tmp_path, [str(odd), "-c", "import time; time.sleep(30)"])
    try:
        assert b" (a) b c) " in Path(f"/proc/{process.pid}/stat").read_bytes()
        ticks = os.sysconf("SC_CLK_TCK")
        now = float(Path("/proc/uptime").read_text().split()[0]) * ticks
        assert abs((pod_module.started_at(process.pid) or 0) - now) < 5 * ticks
    finally:
        process.kill()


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
