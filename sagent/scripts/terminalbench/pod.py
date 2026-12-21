"""Run a task's services in one pod, as ``docker compose up --wait`` runs them.

A service starts once every service it names in ``depends_on`` has reached its
condition: started, healthy, or exited 0. Once all have started, each service
with a healthcheck must pass it. Commands then run in any service by joining
it, and leaving the pod kills every service, and the pod, whatever ran. Each
service ends in order: its pid namespace is killed and waited for, then its
images are unmounted so their squashfuse servers exit, never while a process
in the service may still be waiting on one.

The pod and each service run in a session of their own, so they outlive a
runner that dies without leaving the pod. Two things reap them. While the
runner lives, ``Live`` knows every pod it started, so a signal handler can tear
them all down the way leaving does. Should the runner be killed outright, the
pod's ``sessions.json`` names it and its sessions; the next runner's ``reap``
kills what it left.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from contextlib import contextmanager, suppress
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, TypedDict

import logging
import os
import signal
import threading
import time

from treekle import json_dumps, json_loads

from sagent.scripts.terminalbench.process import Exit, Process, Runner, Spawner, spawn
from sagent.scripts.terminalbench.sandbox import (
    Spec,
    copy_command,
    exec_command,
    place_command,
    pod_command,
    service_command,
    unmount_command,
)


if TYPE_CHECKING:
    from collections.abc import Generator, Mapping

    from sagent.scripts.terminalbench.task import Condition, Healthcheck, Service


__all__ = ["Host", "Live", "Pod", "reap", "running", "started_at"]

logger = logging.getLogger(__name__)


@dataclass(slots=True, kw_only=True)
class Live:
    """The pods a runner has up, so a signal can take them all down."""

    pods: dict[Path, Pod] = field(default_factory=dict[Path, "Pod"])
    lock: threading.Lock = field(default_factory=threading.Lock)

    def add(self, pod: Pod) -> None:
        """Count ``pod`` as up until ``discard`` or ``down_all``."""
        with self.lock:
            self.pods[pod.scratch] = pod

    def discard(self, pod: Pod) -> None:
        """Count ``pod`` as down."""
        with self.lock:
            _ = self.pods.pop(pod.scratch, None)

    def down_all(self) -> list[Path]:
        """Tear down every pod still up, as leaving it does.

        Returns:
          scratches: The directories of the pods taken down.

        """
        with self.lock:
            pods = list(self.pods.values())
            self.pods.clear()
        for pod in pods:
            pod.down()
        return [pod.scratch for pod in pods]


@dataclass(frozen=True, slots=True, kw_only=True)
class Host:
    """Where trials run: the images, and how commands are run and waited for."""

    images: Path
    run: Runner
    spawn: Spawner = spawn
    signal: Callable[[int, int], None] = os.kill
    process_start: Callable[[int], int | None] = field(
        default_factory=lambda: started_at,
    )
    """When a process started; ``None`` once it has ended (``started_at``)."""

    nice: int = 0
    sleep: Callable[[float], None] = time.sleep
    clock: Callable[[], float] = time.monotonic
    start_sec: float = 120.0
    """How long a service's sandbox, or the pod, may take to be built."""

    stop_sec: float = 30.0
    """How long a service's processes, then its squashfuse servers, may take to end."""

    host_network: bool = False
    """Networked pods share the host's network; their service ports may collide."""

    live: Live = field(default_factory=Live)


@dataclass(slots=True, kw_only=True)
class _Started:
    spec: Spec
    scratch: Path
    process: Process
    pid: int
    since: float
    start: int | None
    """When ``pid``, the pid namespace's first process, started."""

    fuse: list[tuple[int, int | None]]
    """Each squashfuse server's pid and start."""

    ended: bool = False


@dataclass(slots=True, kw_only=True)
class Pod:
    """A trial's running services."""

    host: Host
    scratch: Path
    """The pod's directory; its ``sessions.json`` names what runs while it is up."""

    holder: Process
    """The pod's own namespaces."""

    host_network: bool = False
    started: dict[str, _Started] = field(default_factory=dict[str, "_Started"])

    def down(self) -> None:
        """End every service, then kill the pod, and forget its sessions; again does nothing."""
        for one in reversed(self.started.values()):
            self._end(one)
        self.holder.kill()
        (self.scratch / "sessions.json").unlink(missing_ok=True)

    def recorded(self) -> None:
        """Write which runner owns the pod and its sessions, for a later ``reap``."""
        owner = [os.getpid(), started_at(os.getpid()) or 0]
        sessions = [self.holder.pid, *(s.process.pid for s in self.started.values())]
        record = self.scratch / "sessions.json"
        partial = record.with_name(f"{record.name}.partial")
        _ = partial.write_bytes(
            json_dumps(_Record(owner=owner, sessions=sessions)).encode(),
        )
        _ = partial.replace(record)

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
        """Run ``argv`` as root in the service ``name``, in its working directory.

        Args:
          name: The service.
          argv: What runs.
          env: Its whole environment; the service's own when ``None``.
          stdin: Its standard input.
          output: Where its output goes.
          timeout_sec: When it is killed.

        Returns:
          exit: How it ended.

        """
        one = self.started[name]
        return self.host.run(
            exec_command(
                one.spec,
                argv,
                pid=one.pid,
                env=one.spec.env if env is None else env,
                stdin=stdin,
                output=output,
                timeout_sec=timeout_sec,
                nice=self.host.nice,
                host_network=self.host_network,
            ),
        )

    def copy(
        self,
        name: str,
        source: str,
        *,
        tree: Path,
        exclude: Sequence[str] = (),
        output: Path | None = None,
    ) -> Exit:
        """Copy ``source`` out of the service ``name`` to its own path under ``tree``.

        Args:
          name: The service.
          source: An absolute path in its filesystem; a missing one copies nothing.
          tree: The host directory the copy lands in.
          exclude: ``tar --exclude`` patterns, for a directory.
          output: Where the copy's complaints go.

        Returns:
          exit: How the copy ended.

        """
        one = self.started[name]
        return self.host.run(
            copy_command(
                one.spec,
                pid=one.pid,
                source=source,
                tree=tree,
                exclude=exclude,
                output=output,
            ),
        )

    def place(
        self,
        name: str,
        source: Path,
        *,
        target: str,
        output: Path | None = None,
    ) -> Exit:
        """Put the host's ``source`` at ``target`` in the service ``name``, as Harbor does.

        Args:
          name: The service.
          source: A host file or directory, named as ``target`` is.
          target: An absolute path in the service's filesystem.
          output: Where the copy's complaints go.

        Returns:
          exit: How the copy ended.

        """
        one = self.started[name]
        return self.host.run(
            place_command(
                one.spec,
                pid=one.pid,
                source=source,
                target=target,
                output=output,
            ),
        )

    def stop(self, name: str) -> None:
        """End the service ``name`` and everything running in it."""
        self._end(self.started[name])

    def healthy(self, name: str, check: Healthcheck, *, since: float) -> None:
        """Run ``check`` in the service ``name`` until it passes, as Docker does.

        Args:
          name: The service.
          check: The probe and its timing.
          since: When the start period began.

        Raises:
          RuntimeError: The service's process ended, or ``check.retries``
            probes after the start period failed in a row.

        """
        one = self.started[name]
        failures = 0
        while True:
            probe = self.exec(
                name,
                check.argv,
                output=one.scratch / "health.txt",
                timeout_sec=check.timeout_sec,
            )
            if probe.code == 0:
                return
            if (one.scratch / "exit").exists():
                raise RuntimeError(f"{name} exited before it was healthy")
            starting = self.host.clock() - since < check.start_period_sec
            failures = 0 if starting else failures + 1
            if failures >= check.retries:
                raise RuntimeError(f"{name} failed its healthcheck {failures} times")
            self.host.sleep(
                check.start_interval_sec if starting else check.interval_sec,
            )

    def _end(self, one: _Started) -> None:
        """Kill a service's pid namespace, then unmount its images, then its session."""
        if one.ended:
            return
        one.ended = True
        with suppress(ProcessLookupError):
            self.host.signal(one.pid, signal.SIGKILL)
        _ended(one.spec.name, [(one.pid, one.start)], host=self.host)
        if one.fuse:
            _ = self.host.run(
                unmount_command(
                    one.spec,
                    pid=one.fuse[0][0],
                    timeout_sec=self.host.stop_sec,
                ),
            )
            _ended(one.spec.name, one.fuse, host=self.host)
        one.process.kill()


@contextmanager
def running(
    services: Sequence[tuple[Service, Spec]],
    *,
    host: Host,
    scratch: Path,
    network: bool,
) -> Generator[Pod]:
    """Start ``services`` in one pod, in ``depends_on`` order; kill them all on exit.

    Args:
      services: Each service and its sandbox.
      host: How commands are run.
      scratch: A private directory for the pod's and services' files.
      network: Give the pod the internet.

    Yields:
      pod: Every service started, and every one with a healthcheck healthy.

    Raises:
      RuntimeError: The pod or a service failed to start, or a condition
        another service waits on failed.

    """
    scratch.mkdir(parents=True, exist_ok=True)
    names = [s.name for s, _ in services]
    holder = host.spawn(
        pod_command(
            network=network,
            names=names,
            scratch=scratch,
            host_network=host.host_network,
        ),
    )
    shared = network and host.host_network
    pod = Pod(host=host, scratch=scratch, holder=holder, host_network=shared)
    host.live.add(pod)
    try:
        pod.recorded()
        _waited(
            scratch / "pid",
            holder,
            host=host,
            failed="the pod did not start",
            limit_sec=host.start_sec,
        )
        for service, spec in _ordered(services):
            for after, condition in service.after.items():
                _reached(pod, after, condition, services=services)
            pod.started[service.name] = _start(spec, pod=pod)
            pod.recorded()
        for service, _ in services:
            if service.healthcheck is not None:
                pod.healthy(
                    service.name,
                    service.healthcheck,
                    since=pod.started[service.name].since,
                )
        yield pod
    finally:
        host.live.discard(pod)
        pod.down()


def reap(scratch: Path) -> bool:
    """Kill the sessions of a pod whose runner died without leaving it.

    Args:
      scratch: A pod's directory.

    Returns:
      reaped: Whether the pod's record named a dead runner; its sessions that
        still run, and whose command lines name ``scratch``, were killed and
        the record removed. A pod whose runner lives is left alone.

    """
    record = scratch / "sessions.json"
    if not record.exists():
        return False
    found = json_loads(record.read_bytes().decode(), _Record)
    pid, start = found["owner"]
    if started_at(pid) == start:
        return False
    for session in found["sessions"]:
        # A pid reused since then belongs to a process that does not name the pod.
        with suppress(OSError):
            if os.fsencode(scratch) in Path(f"/proc/{session}/cmdline").read_bytes():
                os.killpg(session, signal.SIGKILL)
    record.unlink()
    return True


def started_at(pid: int) -> int | None:
    """Return when ``pid`` started; a pid and its start name one process, reused or not.

    Args:
      pid: Any process.

    Returns:
      ticks: Its start, in clock ticks since boot; ``None`` when it is gone,
        or has ended and awaits its parent's ``wait``.

    """
    try:
        stat = Path(f"/proc/{pid}/stat").read_bytes()
    except OSError:
        return None
    # Fields 3 and 22, counted after the command name, which may hold spaces and
    # parentheses.
    fields = stat.rpartition(b")")[2].split()
    return None if fields[0] == b"Z" else int(fields[19])


class _Record(TypedDict):
    owner: list[int]
    """The runner's pid and its ``started_at``."""

    sessions: list[int]


def _start(spec: Spec, *, pod: Pod) -> _Started:
    """Start one service's sandbox and wait until commands can run in it."""
    scratch = pod.scratch / spec.name
    scratch.mkdir()
    host = pod.host
    since = host.clock()
    process = host.spawn(
        service_command(
            spec,
            pod=pod.scratch,
            scratch=scratch,
            nice=host.nice,
            host_network=pod.host_network,
        ),
    )
    try:
        for made in ("pid", "ready"):
            _waited(
                scratch / made,
                process,
                host=host,
                failed=f"{spec.name} did not start",
                limit_sec=host.start_sec,
            )
    except RuntimeError:
        # Not yet in the pod's services, so leaving the pod would not kill it.
        process.kill()
        raise
    pid = int((scratch / "pid").read_bytes())
    fuse = [int(p) for p in (scratch / "fuse").read_bytes().split()]
    return _Started(
        spec=spec,
        scratch=scratch,
        process=process,
        pid=pid,
        since=since,
        start=host.process_start(pid),
        fuse=[(p, host.process_start(p)) for p in fuse],
    )


def _ended(
    name: str,
    processes: Sequence[tuple[int, int | None]],
    *,
    host: Host,
) -> None:
    """Wait for ``processes``, each a pid and its start, to end; warn past ``stop_sec``."""
    ends = host.clock() + host.stop_sec
    while any(s is not None and host.process_start(p) == s for p, s in processes):
        if host.clock() >= ends:
            logger.warning(
                "%s did not end within %.0f s",  # pragma: no mutate[diagnostic-text] -- Only a person reads it.
                name,
                host.stop_sec,
            )
            return
        host.sleep(0.05)


def _reached(
    pod: Pod,
    name: str,
    condition: Condition,
    *,
    services: Sequence[tuple[Service, Spec]],
) -> None:
    """Wait until the started service ``name`` reaches ``condition``."""
    one = pod.started[name]
    if condition == "service_completed_successfully":
        # As compose does, wait for a one-shot service however long it runs.
        _waited(
            one.scratch / "exit",
            one.process,
            host=pod.host,
            failed=f"{name} was killed",
            limit_sec=float("inf"),
        )
        code = int((one.scratch / "exit").read_bytes())
        if code != 0:
            raise RuntimeError(f"{name} exited {code}")
        return
    service = next(s for s, _ in services if s.name == name)
    # Compose waits on a service without a healthcheck only for it to start.
    if condition == "service_healthy" and service.healthcheck is not None:
        pod.healthy(name, service.healthcheck, since=one.since)


def _waited(
    path: Path,
    process: Process,
    *,
    host: Host,
    failed: str,
    limit_sec: float,
) -> None:
    """Wait for ``path`` to appear while ``process`` runs, for at most ``limit_sec``."""
    ends = host.clock() + limit_sec
    while not path.exists():
        if process.poll() is not None or host.clock() >= ends:
            raise RuntimeError(f"{failed}; see {path.parent}")
        host.sleep(0.05)


def _ordered(services: Sequence[tuple[Service, Spec]]) -> list[tuple[Service, Spec]]:
    """Return ``services`` so each follows those it depends on."""
    left = list(services)
    done: list[tuple[Service, Spec]] = []
    while left:
        ready = [p for p in left if set(p[0].after) <= {s.name for s, _ in done}]
        if not ready:
            raise RuntimeError(
                f"cannot order {', '.join(s.name for s, _ in left)} by depends_on",
            )
        done.append(ready[0])
        left.remove(ready[0])
    return done
