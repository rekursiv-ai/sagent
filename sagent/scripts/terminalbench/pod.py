"""Run a task's services in one pod, as ``docker compose up --wait`` runs them.

A service starts once every service it names in ``depends_on`` has reached its
condition: started, healthy, or exited 0. Once all have started, each service
with a healthcheck must pass it. Commands then run in any service by joining
it, and leaving the pod kills every service, and the pod, whatever ran.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

import time

from sagent.scripts.terminalbench.process import Exit, Process, Runner, Spawner, spawn
from sagent.scripts.terminalbench.sandbox import (
    Spec,
    copy_command,
    exec_command,
    place_command,
    pod_command,
    service_command,
)


if TYPE_CHECKING:
    from collections.abc import Generator, Mapping

    from sagent.scripts.terminalbench.task import Condition, Healthcheck, Service


__all__ = ["Host", "Pod", "running"]


@dataclass(frozen=True, slots=True, kw_only=True)
class Host:
    """Where trials run: the images, and how commands are run and waited for."""

    images: Path
    run: Runner
    spawn: Spawner = spawn
    nice: int = 0
    sleep: Callable[[float], None] = time.sleep
    clock: Callable[[], float] = time.monotonic
    start_sec: float = 120.0
    """How long a service's sandbox, or the pod, may take to be built."""


@dataclass(slots=True, kw_only=True)
class _Started:
    spec: Spec
    scratch: Path
    process: Process
    pid: int
    since: float


@dataclass(slots=True, kw_only=True)
class Pod:
    """A trial's running services."""

    host: Host
    started: dict[str, _Started] = field(default_factory=dict[str, "_Started"])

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
        """Kill the service ``name`` and everything running in it."""
        self.started[name].process.kill()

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
    holder = host.spawn(pod_command(network=network, names=names, scratch=scratch))
    pod = Pod(host=host)
    try:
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
            pod.started[service.name] = _start(spec, pod=scratch, host=host)
        for service, _ in services:
            if service.healthcheck is not None:
                pod.healthy(
                    service.name,
                    service.healthcheck,
                    since=pod.started[service.name].since,
                )
        yield pod
    finally:
        for one in reversed(pod.started.values()):
            one.process.kill()
        holder.kill()


def _start(spec: Spec, *, pod: Path, host: Host) -> _Started:
    """Start one service's sandbox and wait until commands can run in it."""
    scratch = pod / spec.name
    scratch.mkdir(parents=True, exist_ok=True)
    since = host.clock()
    process = host.spawn(
        service_command(spec, pod=pod, scratch=scratch, nice=host.nice),
    )
    for made in ("pid", "ready"):
        _waited(
            scratch / made,
            process,
            host=host,
            failed=f"{spec.name} did not start",
            limit_sec=host.start_sec,
        )
    pid = int((scratch / "pid").read_bytes())
    return _Started(spec=spec, scratch=scratch, process=process, pid=pid, since=since)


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
