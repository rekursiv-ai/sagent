"""Tests for watching processes by pid: written, running, gone."""

from __future__ import annotations

from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING

import asyncio
import fcntl
import os
import pty
import signal
import subprocess
import sys
import threading
import time

import pytest

from sagent.lib.posix import pids
from sagent.lib.posix.pids import (
    children,
    controlling_terminal,
    gone_within,
    kill_and_reap,
    lock_holder,
    locked,
    running,
    unlocked_within,
    written_pid,
)


if TYPE_CHECKING:
    from collections.abc import Callable


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "proc",
    [Path("/proc"), Path("/nonexistent/proc")],
    ids=["proc", "kill"],
)
async def test_a_process_runs_until_it_has_exited(
    proc: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    child = await asyncio.create_subprocess_exec("/bin/sh", "-c", "exec sleep 60")
    sent: list[int] = []
    monkeypatch.setattr(os, "kill", partial(_kill_noting, sent, os.kill))
    try:
        assert running(child.pid, proc=proc)
        # Asking signals nothing: at most the existence probe, signal 0.
        assert set(sent) <= {0}
        assert running(child.pid)
        child.kill()
        _ = await child.wait()
        assert not running(child.pid, proc=proc)
    finally:
        if child.returncode is None:
            child.kill()
            _ = await child.wait()


@pytest.mark.parametrize(
    ("proc", "counted"),
    [
        pytest.param(
            Path("/proc"),
            False,
            marks=pytest.mark.skipif(
                sys.platform != "linux",
                reason="Only Linux lists processes under /proc.",
            ),
        ),
        (Path("/nonexistent/proc"), True),
    ],
    ids=["proc", "kill"],
)
def test_an_unreaped_zombie_runs_only_where_its_state_is_unreadable(
    proc: Path,
    counted: bool,
) -> None:
    """It only waits for its parent to collect it, which ``kill(pid, 0)`` cannot tell."""
    # In the body, not a skipif marker: ty narrows ``os.waitid`` only on this
    # check, so a marker brings back its missing-attribute warning on macOS.
    if sys.platform == "darwin" and sys.version_info < (3, 13):
        pytest.skip("macOS has os.waitid only from Python 3.13")
    # The interpreter, not ``/bin/true``: macOS has ``true`` only in ``/usr/bin``.
    pid = os.posix_spawn(sys.executable, [sys.executable, "-c", ""], os.environ)
    try:
        _ = os.waitid(os.P_PID, pid, os.WEXITED | os.WNOWAIT)
        assert running(pid, proc=proc) == counted
    finally:
        _ = os.waitpid(pid, 0)


@pytest.mark.asyncio
async def test_a_name_holding_a_parenthesis_does_not_hide_the_state(
    tmp_path: Path,
) -> None:
    """``/proc``'s ``stat`` puts the name in parentheses, and a name may hold ``) Z``."""
    # Linux names a process after the file it ran. Not ``sleep``: a multicall
    # coreutils (uutils) exits at once when run under another name.
    program = tmp_path / "x) Z"
    program.symlink_to(sys.executable)
    child = await asyncio.create_subprocess_exec(str(program), "-c", _SLEEP)
    try:
        assert running(child.pid)
    finally:
        child.kill()
        _ = await child.wait()


@pytest.mark.parametrize("state", ["R", "S", "D", "T", "t", "I", "Z", "X", "x"])
def test_process_state_distinguishes_living_from_zombie_and_dead(
    tmp_path: Path,
    state: str,
) -> None:
    (tmp_path / "42").mkdir()
    (tmp_path / "42" / "stat").write_text(f"42 (a) b) {state} 1 42 42 0\n")

    assert running(42, proc=tmp_path) == (state not in {"Z", "X", "x"})


def test_a_process_reaped_while_its_state_is_read_has_exited(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Its ``stat`` can vanish between the open and the read, which then fails ESRCH."""

    def reaped(path: Path) -> str:
        del path
        raise ProcessLookupError(3, "No such process")

    monkeypatch.setattr(Path, "read_text", reaped)
    # A directory stands in for /proc, which a Mac lacks; the read fails all the same.
    assert not running(os.getpid(), proc=tmp_path)


def test_a_process_this_user_cannot_signal_still_runs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def denied(pid: int, sig: int) -> None:
        del pid, sig
        raise PermissionError(1, "Operation not permitted")

    monkeypatch.setattr(os, "kill", denied)
    assert running(os.getpid(), proc=Path("/nonexistent/proc"))


@pytest.mark.asyncio
async def test_gone_within_says_whether_every_process_ended_in_time() -> None:
    child = await asyncio.create_subprocess_exec("/bin/sh", "-c", "exec sleep 60")
    try:
        assert not await gone_within([child.pid], seconds=0.02)
        os.kill(child.pid, signal.SIGKILL)
        _ = await child.wait()
        assert await gone_within([child.pid], seconds=3.0)
    finally:
        if child.returncode is None:
            child.kill()
            _ = await child.wait()


@pytest.mark.asyncio
async def test_gone_within_waits_for_an_exit_and_notices_it_promptly() -> None:
    child = await asyncio.create_subprocess_exec("/bin/sh", "-c", "sleep 0.05")
    try:
        assert await asyncio.wait_for(gone_within([child.pid], seconds=3.0), 0.5)
    finally:
        _ = await child.wait()


def test_a_killed_child_is_reaped_so_no_one_else_collects_it() -> None:
    """A harness that waits on any child, as mutmut does, would collect it."""
    pid = os.posix_spawn("/bin/sleep", ["/bin/sleep", "60"], os.environ)
    kill_and_reap([pid])
    with pytest.raises(ChildProcessError):
        _ = os.waitpid(pid, os.WNOHANG)


@pytest.mark.asyncio
async def test_a_process_not_ours_is_killed_and_not_waited_for(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One this user may not signal is passed over; the rest are still killed."""
    first, second = tmp_path / "first.pid", tmp_path / "second.pid"
    child = await asyncio.create_subprocess_exec(
        "/bin/sh",
        "-c",
        f"sleep 60 & echo $! > {first}; sleep 60 & echo $! > {second}",
    )
    _ = await child.wait()
    denied, killed = await written_pid(first), await written_pid(second)
    kill = os.kill

    def guarded(pid: int, sig: int) -> None:
        if pid == denied:
            raise PermissionError(1, "Operation not permitted")
        kill(pid, sig)

    try:
        with monkeypatch.context() as patched:
            patched.setattr(os, "kill", guarded)
            kill_and_reap([denied, killed])
        assert await gone_within([killed])
        assert running(denied)
    finally:
        os.kill(denied, signal.SIGKILL)


def test_a_process_long_gone_is_passed_over(monkeypatch: pytest.MonkeyPatch) -> None:
    attempted: list[tuple[int, int]] = []

    def gone(pid: int, sig: int) -> None:
        attempted.append((pid, sig))
        raise ProcessLookupError(3, "No such process")

    def reaped(pid: int, options: int) -> tuple[int, int]:
        attempted.append((pid, options))
        raise ChildProcessError(10, "No child processes")

    monkeypatch.setattr(os, "kill", gone)
    monkeypatch.setattr(os, "waitpid", reaped)
    kill_and_reap([42])
    assert attempted == [(42, signal.SIGKILL), (42, 0)]


@pytest.mark.asyncio
async def test_a_pid_is_read_once_its_file_holds_one(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "job.pid"
    polls = _Polls()
    monkeypatch.setattr(
        pids,
        "asyncio",
        SimpleNamespace(timeout=asyncio.timeout, sleep=polls.sleep),
    )
    reading = asyncio.create_task(written_pid(path))
    await polls.after(1)
    path.write_text("")
    await polls.after(len(polls.waited) + 1)
    assert not reading.done()
    path.write_text("4242\n")
    assert await asyncio.wait_for(reading, timeout=0.5) == 4242
    assert set(polls.waited) == {0.01}


@pytest.mark.asyncio
async def test_a_pid_never_written_is_waited_for_no_longer_than_asked(
    tmp_path: Path,
) -> None:
    loop = asyncio.get_running_loop()
    began = loop.time()
    with pytest.raises(TimeoutError):
        await asyncio.wait_for(written_pid(tmp_path / "none", timeout_sec=0.05), 1)
    assert loop.time() - began < 0.5


@pytest.mark.skipif(
    not Path("/proc/locks").exists(),
    reason="Only Linux lists locks under /proc.",
)
def test_the_holder_of_a_lock_is_named_and_an_unlocked_file_has_none(
    tmp_path: Path,
) -> None:
    path = tmp_path / "held"
    path.touch()
    assert lock_holder(path) is None
    fd = os.open(path, os.O_RDWR)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        assert lock_holder(path) == os.getpid()
    finally:
        os.close(fd)
    assert lock_holder(path) is None


def test_a_waiter_is_not_the_holder_and_another_file_is_not_this_one(
    tmp_path: Path,
) -> None:
    """A blocked waiter is listed under the holder with ``->``."""
    path = tmp_path / "held"
    path.touch()
    info = path.stat()
    device = f"{os.major(info.st_dev):02x}:{os.minor(info.st_dev):02x}"
    proc = tmp_path / "proc"
    proc.mkdir()
    (proc / "locks").write_text(
        f"1: FLOCK  ADVISORY  WRITE 11 {device}:{info.st_ino + 1} 0 EOF\n"
        f"2: FLOCK  ADVISORY  WRITE 22 {device}:{info.st_ino} 0 EOF\n"
        f"2: -> FLOCK  ADVISORY  WRITE 33 {device}:{info.st_ino} 0 EOF\n",
    )
    assert lock_holder(path, proc=proc) == 22


def test_a_holder_a_page_boundary_skipped_is_found_on_the_next_read(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A lock released ahead of the reader shifts the table back a line mid-read."""
    path = tmp_path / "held"
    path.touch()
    info = path.stat()
    held = (
        f"1: FLOCK  ADVISORY  WRITE 22 {os.major(info.st_dev):02x}:"
        f"{os.minor(info.st_dev):02x}:{info.st_ino} 0 EOF\n"
    )
    table = _LockTable("", "", held)
    monkeypatch.setattr(Path, "read_text", table.read_text)

    assert lock_holder(path, proc=tmp_path) == 22


def test_a_lock_absent_from_every_read_has_no_holder(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "held"
    path.touch()
    table = _LockTable("", "", "", "")
    monkeypatch.setattr(Path, "read_text", table.read_text)

    assert lock_holder(path, proc=tmp_path) is None
    assert table.served == 3


class _LockTable:
    """Stands in for ``Path.read_text``: each read returns the next of ``reads``."""

    def __init__(self, *reads: str) -> None:
        self._reads = list(reads)
        self.served = 0

    def read_text(self) -> str:
        self.served += 1
        return self._reads.pop(0)


_SLEEP = "import time; time.sleep(60)"

_LINUX = pytest.mark.skipif(
    not Path("/proc/self/stat").exists(),
    reason="Only Linux lists processes under /proc.",
)


@_LINUX
def test_a_child_is_listed_under_its_parent_until_it_is_gone() -> None:
    child = subprocess.Popen([sys.executable, "-c", _SLEEP])  # noqa: S603 -- fixed.
    try:
        assert child.pid in children(os.getpid())
        assert children(child.pid) == []
    finally:
        child.kill()
        _ = child.wait()
    assert child.pid not in children(os.getpid())


@_LINUX
def test_a_process_on_a_terminal_names_it_and_a_daemon_has_none() -> None:
    daemon = subprocess.Popen(  # noqa: S603 -- fixed interpreter and script.
        [sys.executable, "-c", _SLEEP],
        start_new_session=True,
    )
    leader, follower = pty.openpty()
    on_terminal = subprocess.Popen(
        [
            sys.executable,
            "-c",
            "import os, time; os.setsid(); open(os.ttyname(0)); time.sleep(60)",
        ],
        stdin=follower,
        stdout=follower,
        stderr=follower,
    )
    try:
        assert controlling_terminal(daemon.pid) is None
        deadline = time.monotonic() + 10
        while controlling_terminal(on_terminal.pid) is None:
            assert time.monotonic() < deadline
            time.sleep(0.01)  # house-ignore[sleep] -- No event marks the change.
        assert controlling_terminal(on_terminal.pid) == os.ttyname(follower)
    finally:
        for process in (daemon, on_terminal):
            process.kill()
            _ = process.wait()
        os.close(leader)
        os.close(follower)
    assert controlling_terminal(daemon.pid) is None


def test_a_terminal_its_input_does_not_name_is_given_by_device_number(
    tmp_path: Path,
) -> None:
    """A process that redirected its input still belongs to its terminal."""
    (tmp_path / "42").mkdir()
    tty = os.makedev(136, 5)
    (tmp_path / "42" / "stat").write_text(f"42 (a) b) S 1 42 42 {tty} 42 0\n")
    assert controlling_terminal(42, proc=tmp_path) == "tty 136:5"


def test_a_process_with_no_terminal_has_none_and_one_named_on_its_input_is_that(
    tmp_path: Path,
) -> None:
    (tmp_path / "7").mkdir()
    (tmp_path / "7" / "stat").write_text("7 (a) S 1 7 7 0 7 0\n")
    assert controlling_terminal(7, proc=tmp_path) is None
    (tmp_path / "8" / "fd").mkdir(parents=True)
    tty = os.makedev(136, 5)
    (tmp_path / "8" / "stat").write_text(f"8 (a) S 1 8 8 {tty} 8 0\n")
    (tmp_path / "8" / "fd" / "0").symlink_to("/dev/pts/5")
    assert controlling_terminal(8, proc=tmp_path) == "/dev/pts/5"


def test_a_held_lock_is_locked_until_its_holder_lets_go(tmp_path: Path) -> None:
    path = tmp_path / "held"
    assert not locked(path)
    path.touch()
    assert not locked(path)
    # ``flock`` belongs to an open file, not a process: this one holds the lock
    # against the file ``locked`` opens, as another process's would.
    fd = os.open(path, os.O_RDWR)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        assert locked(path)
        assert not unlocked_within(path, seconds=0.001)
        release = threading.Timer(0.01, fcntl.flock, (fd, fcntl.LOCK_UN))
        release.start()
        assert unlocked_within(path, seconds=10.0)
        release.join()
    finally:
        os.close(fd)


def test_without_a_process_table_nothing_is_known(tmp_path: Path) -> None:
    assert children(os.getpid(), proc=tmp_path) == []
    assert controlling_terminal(os.getpid(), proc=tmp_path) is None


def test_without_a_lock_table_no_holder_is_known(tmp_path: Path) -> None:
    path = tmp_path / "held"
    path.touch()
    assert lock_holder(path, proc=tmp_path / "none") is None


class _Clock:
    """Stands in for ``pids``'s ``time``: each read returns the next of ``reads``.

    Only ``pids`` sees it: the event loop running the test keeps the real clock.
    """

    def __init__(self, *reads: float) -> None:
        self._reads = list(reads)
        self.slept: list[float] = []

    def monotonic(self) -> float:
        return self._reads.pop(0)

    def sleep(self, seconds: float) -> None:
        self.slept.append(seconds)


class _Asyncio:
    """Stands in for ``pids``'s ``asyncio``: its sleeps return at once, recorded."""

    def __init__(self, clock: _Clock) -> None:
        self._clock = clock

    async def sleep(self, seconds: float) -> None:
        self._clock.slept.append(seconds)


@pytest.mark.asyncio
async def test_gone_within_waits_three_seconds_by_default_then_gives_up(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """At the deadline itself it looks once more; only past it does it give up."""
    clock = _Clock(10.0, 13.0, 13.5)

    def running_7(pid: int) -> bool:
        return pid == 7

    monkeypatch.setattr(pids, "running", running_7)
    monkeypatch.setattr(pids, "time", clock)
    monkeypatch.setattr(pids, "asyncio", _Asyncio(clock))

    assert not await gone_within([7])
    assert clock.slept == [0.01]


def test_unlocked_within_polls_every_five_milliseconds_until_past_the_deadline(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    clock = _Clock(10.0, 11.0, 11.5)

    def held(path: Path) -> bool:
        return path == tmp_path

    monkeypatch.setattr(pids, "locked", held)
    monkeypatch.setattr(pids, "time", clock)

    assert not unlocked_within(tmp_path, seconds=1.0)
    assert clock.slept == [0.005]


@pytest.mark.asyncio
async def test_a_pid_is_waited_for_five_seconds_by_default(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    limits: list[float | None] = []
    timeout = asyncio.timeout

    def recorded(delay: float | None) -> asyncio.Timeout:
        limits.append(delay)
        return timeout(delay)

    monkeypatch.setattr(asyncio, "timeout", recorded)
    path = tmp_path / "job.pid"
    path.write_text("7\n")

    assert await written_pid(path) == 7
    assert limits == [5.0]


def test_children_gathers_every_thread_s_and_skips_one_gone_mid_read(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for task, listed in (("1", "5 6"), ("2", "7"), ("3", "8"), ("4", "9")):
        (tmp_path / "42" / "task" / task).mkdir(parents=True)
        (tmp_path / "42" / "task" / task / "children").write_text(listed)
    read = Path.read_text

    def racing(self: Path) -> str:
        if self.parent.name == "3":
            raise FileNotFoundError(self)
        if self.parent.name == "4":
            raise ProcessLookupError(3, "No such process")
        return read(self)

    monkeypatch.setattr(Path, "read_text", racing)

    assert sorted(children(42, proc=tmp_path)) == [5, 6, 7]


def _kill_noting(
    sent: list[int],
    kill: Callable[[int, int], None],
    pid: int,
    number: int,
) -> None:
    """Send as ``kill`` does, noting each signal number in ``sent``."""
    sent.append(number)
    kill(pid, number)


class _Polls:
    """Stands in for ``pids``' wait between reads, noting each read that found nothing."""

    def __init__(self) -> None:
        self.waited: list[float] = []
        self._polled = asyncio.Event()

    async def sleep(self, seconds: float) -> None:
        self.waited.append(seconds)
        self._polled.set()
        await asyncio.sleep(0)

    async def after(self, count: int) -> None:
        """Return once ``count`` reads have found nothing."""
        async with asyncio.timeout(5):
            while len(self.waited) < count:
                self._polled.clear()
                _ = await self._polled.wait()


if __name__ == "__main__":
    from sagent.lib.testing.runner import test_main

    test_main(__file__)
