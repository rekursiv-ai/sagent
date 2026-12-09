"""Tests for building sandbox commands; no namespace is made here."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path

import os
import platform
import pwd
import shutil
import struct
import zlib

import pytest

from sagent.scripts.terminalbench import sandbox
from sagent.scripts.terminalbench.process import Command, Exit
from sagent.scripts.terminalbench.sandbox import (
    Bind,
    Spec,
    command,
    launcher,
    mounted,
    owned_dir,
    remove,
    seccomp_filter,
    subordinate_ids,
)


@dataclass(slots=True, kw_only=True)
class _Runner:
    code: int = 0
    failing: str = "squashfuse"
    calls: list[list[str]] = field(default_factory=list[list[str]])

    def __call__(self, command: Command) -> Exit:
        self.calls.append(list(command.argv))
        return Exit(code=self.code if command.argv[0] == self.failing else 0)


def _spec(
    tmp_path: Path,
    *,
    network: bool = False,
    entrypoint: tuple[str, ...] = (),
) -> Spec:
    return Spec(
        layers=(tmp_path / "tree", tmp_path / "image"),
        upper=tmp_path / "t" / "upper",
        work=tmp_path / "t" / "work",
        argv=("/bin/sh", "-c", "make"),
        workdir="/app",
        env={"PATH": "/usr/bin", "KEY": "secret"},
        binds=(
            Bind(source=tmp_path / "logs", target="/logs/agent", writable=True),
            Bind(source=tmp_path / "venv", target="/opt/venv"),
        ),
        network=network,
        entrypoint=entrypoint,
        timeout_sec=9.0,
        output=tmp_path / "out.txt",
        stdin="task",
    )


def _on_host(name: str) -> str:
    return f"/host/{name}"


def _which(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(shutil, "which", _on_host)


def test_seccomp_filter_answers_ownership_calls_with_success() -> None:
    program = seccomp_filter("x86_64")
    records = [
        struct.unpack("<HBBI", program[i : i + 8]) for i in range(0, len(program), 8)
    ]
    n = 13
    assert len(records) == n + 5
    assert records[:3] == [
        (0x20, 0, 0, 4),
        (0x15, 0, n + 1, 0xC000_003E),
        (0x20, 0, 0, 0),
    ]
    assert records[3] == (0x15, n, 0, 92)
    assert records[3 + n - 1] == (0x15, 1, 0, 123)
    assert records[-2:] == [(0x06, 0, 0, 0x7FFF_0000), (0x06, 0, 0, 0x0005_0000)]
    # Each match jumps to the last record, the errno-0 return.
    assert all(
        3 + i + jump + 1 == len(records) - 1
        for i, (_, jump, _, _) in enumerate(records[3:-2])
    )


def test_seccomp_filter_covers_arm_and_refuses_other_machines() -> None:
    assert struct.unpack("<HBBI", seccomp_filter("aarch64")[8:16])[3] == 0xC000_00B7
    with pytest.raises(KeyError):
        _ = seccomp_filter("riscv64")


def _subuid(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "subuid"
    _ = path.write_text(text)
    return path


def test_launcher_prefers_mapped_users_then_bwrap(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    found = {"bwrap", "unshare", "nsenter", "newuidmap", "newgidmap"}

    def which(name: str) -> str | None:
        return name if name in found else None

    monkeypatch.setattr(shutil, "which", which)
    _ = _subuid(tmp_path, f"{os.getuid()}:100000:65536\n")
    assert launcher(tmp_path) == "bwrap"  # No subgid range.
    _ = (tmp_path / "subgid").write_text(f"{os.getuid()}:100000:65536\n")
    assert launcher(tmp_path) == "nsenter"
    found.discard("newgidmap")
    assert launcher(tmp_path) == "bwrap"
    found.discard("bwrap")
    with pytest.raises(RuntimeError, match="neither"):
        _ = launcher(tmp_path)


def _ranges(monkeypatch: pytest.MonkeyPatch, *, gids: bool = True) -> None:
    given = {"/etc/subuid": (100_000, 65_536), "/etc/subgid": (300_000, 1_000)}
    if not gids:
        del given["/etc/subgid"]

    def subordinate(path: Path) -> tuple[int, int] | None:
        return given.get(str(path))

    monkeypatch.setattr(sandbox, "subordinate_ids", subordinate)


def test_nsenter_needs_both_ranges(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _ranges(monkeypatch, gids=False)
    with pytest.raises(RuntimeError, match="no range"):
        _ = command(_spec(tmp_path), using="nsenter", scratch=tmp_path)


def test_subordinate_ids_finds_the_caller_by_name_or_uid(tmp_path: Path) -> None:
    name = pwd.getpwuid(os.getuid()).pw_name
    text = f"other:1:2\n{name}:bad:3\n{name}:200000:65536\n{os.getuid()}:5:6\n"
    assert subordinate_ids(_subuid(tmp_path, text)) == (200_000, 65_536)
    assert subordinate_ids(_subuid(tmp_path, f"x:1:2\n{os.getuid()}:5:6\n")) == (5, 6)
    assert subordinate_ids(_subuid(tmp_path, "x:1:2\n")) is None
    assert subordinate_ids(tmp_path / "none") is None


def test_remove_deletes_through_a_namespace_for_nsenter(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _ranges(monkeypatch)
    trial = tmp_path / "trial"
    (trial / "a").mkdir(parents=True)
    scripts: list[str] = []

    def run(command: Command) -> Exit:
        scripts.append(Path(command.argv[1]).read_text())
        return Exit(code=0)

    remove(trial, using="nsenter", run=run)
    [script] = scripts
    assert script.splitlines()[-1] == (
        f"nsenter --target $pid --user --mount --pid --ipc --uts --net rm -rf {trial}"
    )
    assert not (tmp_path / ".trial.remove.sh").exists()
    with pytest.raises(RuntimeError, match="could not remove"):
        remove(trial, using="nsenter", run=_Runner(code=1, failing="/bin/sh"))
    assert not (tmp_path / ".trial.remove.sh").exists()
    remove(tmp_path / "missing", using="nsenter", run=run)
    assert len(scripts) == 1


def test_remove_deletes_directly_for_bwrap(tmp_path: Path) -> None:
    (tmp_path / "trial" / "a").mkdir(parents=True)
    remove(tmp_path / "trial", using="bwrap", run=_Runner())
    assert list(tmp_path.iterdir()) == []


def test_bwrap_command_builds_the_sandbox(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _which(monkeypatch)
    monkeypatch.setattr(platform, "machine", lambda: "x86_64")
    built = command(_spec(tmp_path), using="bwrap", scratch=tmp_path, nice=19)
    argv = list(built.argv)
    assert argv[:7] == [
        "/host/nice",
        "-n",
        "19",
        "/host/bash",
        "-c",
        'umask 022; exec "$@" 9<"$0"',
        str(tmp_path / "seccomp.bpf"),
    ]
    assert (tmp_path / "seccomp.bpf").read_bytes() == seccomp_filter("x86_64")
    rest = " ".join(argv[7:])
    assert rest == (
        "/host/bwrap --unshare-user --uid 0 --gid 0 --unshare-pid --unshare-ipc"
        " --unshare-uts --hostname sandbox --unshare-net --die-with-parent"
        f" --new-session --overlay-src {tmp_path}/tree --overlay-src {tmp_path}/image"
        f" --overlay-src {tmp_path}/bwrap-layer"
        f" --overlay {tmp_path}/t/upper {tmp_path}/t/work / --dev /dev --proc /proc"
        f" --bind {tmp_path}/logs /logs/agent --ro-bind {tmp_path}/venv /opt/venv"
        " --chdir /app --seccomp 9 -- /bin/sh -c make"
    )
    apt = tmp_path / "bwrap-layer" / "etc" / "apt" / "apt.conf.d" / "00tb-sandbox"
    assert apt.read_text() == 'APT::Sandbox::User "root";\n'
    # A second command reuses the scratch directory.
    _ = command(_spec(tmp_path), using="bwrap", scratch=tmp_path)
    assert (built.env, built.stdin, built.timeout_sec) == (
        {"PATH": "/usr/bin", "KEY": "secret"},
        "task",
        9.0,
    )
    assert "secret" not in rest
    assert built.output == tmp_path / "out.txt"


def _five(pid: int) -> set[int]:
    assert pid == 0  # This process's CPUs.
    return {2, 3, 5, 7, 11}


def test_command_pins_a_sandbox_to_its_declared_cpus(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _which(monkeypatch)
    monkeypatch.setattr(os, "sched_getaffinity", _five)
    spec = replace(_spec(tmp_path), cpus=2)
    argv = list(command(spec, using="bwrap", scratch=tmp_path, nice=5).argv)
    assert argv[:5] == ["/host/nice", "-n", "5", "/host/taskset", "-c"]
    allowed = [2, 3, 5, 7, 11]
    start = zlib.crc32(str(spec.upper).encode()) % 4
    assert argv[5] == ",".join(str(c) for c in allowed[start : start + 2])
    four = replace(spec, cpus=4)
    argv = list(command(four, using="bwrap", scratch=tmp_path).argv)
    start = zlib.crc32(str(spec.upper).encode()) % 2
    assert argv[:3] == [
        "/host/taskset",
        "-c",
        ",".join(map(str, allowed[start : start + 4])),
    ]
    for cpus in (0, 5, 9):
        argv = list(
            command(replace(spec, cpus=cpus), using="bwrap", scratch=tmp_path).argv,
        )
        assert argv[0] == "/host/bash"


def test_command_prepares_overlay_directories(tmp_path: Path) -> None:
    spec = _spec(tmp_path)
    _ = command(spec, using="bwrap", scratch=tmp_path)
    for directory in (spec.upper, spec.work):
        assert directory.is_dir()
        assert directory.stat().st_gid == os.getgid()
        assert directory.stat().st_mode & 0o7777 == 0o755


def test_networked_bwrap_gets_its_own_copy_of_the_resolver(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _which(monkeypatch)
    argv = list(
        command(_spec(tmp_path, network=True), using="bwrap", scratch=tmp_path).argv,
    )
    assert "--unshare-net" not in argv
    assert argv[0] == "/host/bash"
    index = argv.index("--chdir")
    assert argv[index - 3 : index] == [
        "--bind",
        str(tmp_path / "resolv.conf"),
        "/etc/resolv.conf",
    ]
    copied = (tmp_path / "resolv.conf").read_bytes()
    assert copied == Path("/etc/resolv.conf").read_bytes()


def test_owned_dir_drops_a_shared_tree_s_acls(tmp_path: Path) -> None:
    # USER_OBJ rwx, GROUP_OBJ rwx, OTHER r-x: a minimal POSIX ACL, version 2.
    acl = struct.pack("<I", 2) + b"".join(
        struct.pack("<HHI", tag, perm, 0xFFFFFFFF)
        for tag, perm in ((1, 7), (4, 7), (32, 5))
    )
    shared = tmp_path / "shared"
    shared.mkdir()
    os.setxattr(shared, "system.posix_acl_default", acl)
    os.setxattr(shared, "system.posix_acl_access", acl)
    assert owned_dir(shared) == shared
    assert [a for a in os.listxattr(shared) if a.startswith("system.posix_acl")] == []
    assert shared.stat().st_mode & 0o7777 == 0o755


def test_entrypoint_starts_first_in_the_background(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _which(monkeypatch)
    spec = _spec(tmp_path, entrypoint=("/start", "a b"))
    argv = list(command(spec, using="bwrap", scratch=tmp_path).argv)
    tail = argv[argv.index("--") + 1 :]
    assert tail == [
        "/bin/sh",
        "-c",
        "/start 'a b' sh -c 'sleep infinity' >/tmp/entrypoint.log 2>&1 & exec \"$@\"",
        "sh",
        "/bin/sh",
        "-c",
        "make",
    ]


def test_nsenter_command_maps_users_then_runs_the_setup_script(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _which(monkeypatch)
    _ranges(monkeypatch)
    (tmp_path / "logs").mkdir()
    built = command(_spec(tmp_path, network=True), using="nsenter", scratch=tmp_path)
    enter, script = tmp_path / "enter.sh", tmp_path / "setup.sh"
    assert list(built.argv) == ["/host/sh", str(enter)]
    shared = "--user --mount --pid --ipc --uts"
    assert enter.read_text().splitlines() == [
        "set -u",
        f"unshare {shared} --propagation unchanged --fork --kill-child sleep infinity &",
        "holder=$!",
        "pid=",
        "trap 'kill -KILL $pid $holder 2>/dev/null' EXIT",
        "for _ in $(seq 200); do",
        (
            "  pid=$(cat /proc/$holder/task/$holder/children 2>/dev/null)"
            ' && [ -n "$pid" ] && break'
        ),
        "  sleep 0.05",
        "done",
        f"newuidmap $pid 0 {os.getuid()} 1 1 100000 65536 || exit 125",
        f"newgidmap $pid 0 {os.getgid()} 1 1 300000 1000 || exit 125",
        f"nsenter --target $pid {shared} /bin/sh {script}",
    ]
    root = tmp_path / "t" / "root"
    dev = root / "dev"
    assert script.read_text().splitlines() == [
        "set -eu",
        "umask 022",
        'image_path="$PATH"',
        "PATH=/usr/sbin:/usr/bin:/sbin:/bin",
        f"mkdir -p {root}",
        (
            f"mount -t overlay overlay -o lowerdir={tmp_path}/tree:{tmp_path}/image,"
            f"upperdir={tmp_path}/t/upper,workdir={tmp_path}/t/work,userxattr {root}"
        ),
        f"mount -t proc proc {root}/proc",
        f"mount -t tmpfs -o mode=755,nosuid tmpfs {dev}",
        (
            f"for d in null zero full random urandom tty; do touch {dev}/$d;"
            f" mount --bind /dev/$d {dev}/$d; done"
        ),
        f"mkdir -p {dev}/shm {dev}/pts",
        f"mount -t tmpfs -o nosuid,nodev tmpfs {dev}/shm",
        f"ln -s /proc/self/fd {dev}/fd",
        "ip link set lo up 2>/dev/null || true",
        "hostname sandbox 2>/dev/null || true",
        f"mkdir -p {root}/logs/agent && mount --bind {tmp_path}/logs {root}/logs/agent",
        (
            f"mkdir -p $(dirname {root}/opt/venv) && touch {root}/opt/venv"
            f" && mount --bind {tmp_path}/venv {root}/opt/venv"
            f" && mount -o remount,bind,ro {root}/opt/venv"
        ),
        (
            f"mkdir -p $(dirname {root}/etc/resolv.conf) && touch {root}/etc/resolv.conf"
            f" && mount --bind {tmp_path}/resolv.conf {root}/etc/resolv.conf"
        ),
        (
            f'PATH="$image_path" exec /host/chroot {root} /bin/sh -c'
            """ 'cd "$0" && exec "$@"' /app /bin/sh -c make"""
        ),
    ]


def test_nsenter_without_network_gets_its_own(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _which(monkeypatch)
    _ranges(monkeypatch)
    _ = command(_spec(tmp_path), using="nsenter", scratch=tmp_path)
    lines = (tmp_path / "enter.sh").read_text().splitlines()
    assert lines[1].startswith("unshare --user --mount --pid --ipc --uts --net ")
    assert lines[-1].startswith(
        "nsenter --target $pid --user --mount --pid --ipc --uts --net ",
    )
    assert "resolv.conf" not in (tmp_path / "setup.sh").read_text()


def test_mounted_mounts_as_the_caller_and_unmounts(tmp_path: Path) -> None:
    runner = _Runner()
    with mounted(tmp_path / "x.sqsh", run=runner) as point:
        assert point.is_dir()
        assert runner.calls == [
            [
                "squashfuse",
                "-o",
                f"ro,uid={os.getuid()},gid={os.getgid()}",
                str(tmp_path / "x.sqsh"),
                str(point),
            ],
        ]
    assert runner.calls[-1] == ["fusermount3", "-u", str(point)]
    assert not point.exists()


def test_mounted_raises_and_cleans_up_when_squashfuse_fails(tmp_path: Path) -> None:
    runner = _Runner(code=1)
    with (
        pytest.raises(RuntimeError, match="could not mount"),
        mounted(tmp_path / "x", run=runner),
    ):
        pass
    assert len(runner.calls) == 1
    assert not Path(runner.calls[0][-1]).exists()


if __name__ == "__main__":
    from sagent.lib.testing.runner import test_main

    test_main(__file__)
