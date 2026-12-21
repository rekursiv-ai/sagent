"""Tests for building sandbox commands; no namespace is made here."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path

import os
import pwd
import shutil
import struct
import zlib

import pytest

from sagent.scripts.terminalbench import sandbox
from sagent.scripts.terminalbench.process import Command, Exit, run
from sagent.scripts.terminalbench.sandbox import (
    Bind,
    Spec,
    check_host,
    copy_command,
    exec_command,
    owned_dir,
    place_command,
    pod_command,
    remove,
    service_command,
    subordinate_ids,
    unmount_command,
)


@dataclass(slots=True, kw_only=True)
class _Runner:
    code: int = 0
    failing: str = "squashfuse"
    calls: list[list[str]] = field(default_factory=list[list[str]])

    def __call__(self, command: Command) -> Exit:
        self.calls.append(list(command.argv))
        return Exit(code=self.code if command.argv[0] == self.failing else 0)


def _spec(tmp_path: Path, *, cpus: int = 0) -> Spec:
    (tmp_path / "logs").mkdir(exist_ok=True)
    return Spec(
        name="db",
        layers=(tmp_path / "tree",),
        images=(tmp_path / "a.sqsh", tmp_path / "b.sqsh"),
        upper=tmp_path / "t" / "upper",
        work=tmp_path / "t" / "work",
        argv=("/init", "serve it"),
        workdir="/app",
        env={"PATH": "/usr/bin", "KEY": "secret"},
        binds=(
            Bind(source=tmp_path / "logs", target="/logs/agent", writable=True),
            Bind(source=tmp_path / "venv", target="/opt/venv"),
        ),
        cpus=cpus,
    )


def _on_host(name: str) -> str:
    return f"/host/{name}"


@pytest.fixture(autouse=True)
def host_tools(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(shutil, "which", _on_host)

    def subordinate(path: Path) -> tuple[int, int] | None:
        return {"/etc/subuid": (100_000, 65_536), "/etc/subgid": (300_000, 1_000)}.get(
            str(path),
        )

    monkeypatch.setattr(sandbox, "subordinate_ids", subordinate)


def _parses(script: Path) -> bool:
    """Return whether ``sh`` reads ``script`` as valid shell."""
    return (
        run(Command(argv=["/bin/sh", "-n", str(script)], cwd=script.parent)).code == 0
    )


def test_check_host_names_what_is_missing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    check_host(Path("/etc"))
    found = {"unshare", "nsenter", "newuidmap", "newgidmap", "ip"}

    def which(name: str) -> str | None:
        return name if name in found else None

    monkeypatch.setattr(shutil, "which", which)
    lacks = "it lacks pasta, squashfuse, a subuid and subgid range"
    with pytest.raises(RuntimeError, match=lacks):
        check_host(tmp_path)


def test_subordinate_ids_finds_the_caller_by_name_or_uid(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.undo()
    path = tmp_path / "subuid"
    name = pwd.getpwuid(os.getuid()).pw_name
    _ = path.write_text(
        f"other:1:2\n{name}:bad:3\n{name}:200000:65536\n{os.getuid()}:5:6\n",
    )
    assert subordinate_ids(path) == (200_000, 65_536)
    _ = path.write_text(f"x:1:2\n{os.getuid()}:5:6\n")
    assert subordinate_ids(path) == (5, 6)
    _ = path.write_text("x:1:2\n")
    assert subordinate_ids(path) is None
    assert subordinate_ids(tmp_path / "none") is None


def test_pod_command_maps_users_and_gives_the_pod_the_internet(tmp_path: Path) -> None:
    built = pod_command(network=True, names=["main", "db"], scratch=tmp_path)
    script = tmp_path / "pod.sh"
    assert (list(built.argv), built.cwd) == (["/host/sh", str(script)], tmp_path)
    assert _parses(script)
    lines = script.read_text().splitlines()
    assert lines[1] == (
        "/host/unshare --user --net --fork --kill-child /host/sleep infinity &"
    )
    join = "/host/nsenter --target $pid --user --net"
    assert lines[9:] == [
        f"newuidmap $pid 0 {os.getuid()} 1 1 100000 65536 || exit 125",
        f"newgidmap $pid 0 {os.getgid()} 1 1 300000 1000 || exit 125",
        f"{join} /host/ip link set lo up || exit 125",
        (
            "/host/pasta --config-net --quiet --foreground --no-map-gw -t none -u none"
            " -T none -U none --dns-forward 169.254.1.1 $pid &"
        ),
        f'route="{join} /host/ip route show default"',
        'for _ in $(seq 200); do [ -n "$($route)" ] && break; sleep 0.05; done',
        '[ -n "$($route)" ] || exit 125',
        f"echo $pid > {tmp_path}/pid.partial && mv {tmp_path}/pid.partial {tmp_path}/pid",
        "wait $holder",
    ]
    assert (tmp_path / "hosts").read_text() == (
        "127.0.0.1\tlocalhost\n::1\tlocalhost ip6-localhost ip6-loopback\n"
        "127.0.0.1\tmain db\n"
    )
    assert (tmp_path / "resolv.conf").read_text() == "nameserver 169.254.1.1\n"


def test_pod_command_without_network_keeps_only_loopback(tmp_path: Path) -> None:
    _ = pod_command(network=False, names=["main"], scratch=tmp_path)
    text = (tmp_path / "pod.sh").read_text()
    assert "pasta" not in text
    assert "ip link set lo up" in text
    assert not (tmp_path / "resolv.conf").exists()


def test_host_network_uses_the_host_resolver_without_pasta(tmp_path: Path) -> None:
    _ = pod_command(network=True, host_network=True, names=["main"], scratch=tmp_path)
    script = tmp_path / "pod.sh"
    assert _parses(script)
    text = script.read_text()
    assert "--net" not in text
    assert "pasta" not in text
    assert "ip link" not in text
    assert (tmp_path / "resolv.conf").read_bytes() == Path(
        "/etc/resolv.conf",
    ).read_bytes()


def test_pod_command_needs_both_ranges(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def no_gids(path: Path) -> tuple[int, int] | None:
        return (1, 2) if path.name == "subuid" else None

    monkeypatch.setattr(sandbox, "subordinate_ids", no_gids)
    with pytest.raises(RuntimeError, match="no range"):
        _ = pod_command(network=False, names=["main"], scratch=tmp_path)


def _pod(tmp_path: Path, *, network: bool = True) -> Path:
    pod = tmp_path / "pod"
    pod.mkdir()
    _ = pod_command(network=network, names=["main", "db"], scratch=pod)
    return pod


def test_service_command_joins_the_pod_then_builds_the_sandbox(tmp_path: Path) -> None:
    pod = _pod(tmp_path)
    scratch = tmp_path / "db"
    scratch.mkdir()
    spec = _spec(tmp_path)
    before = os.umask(0o077)
    try:
        built = service_command(spec, pod=pod, scratch=scratch, nice=19)
    finally:
        _ = os.umask(before)
    assert [
        (scratch / name).stat().st_mode & 0o777 for name in ("hosts", "resolv.conf")
    ] == [0o644, 0o644]
    script = scratch / "service.sh"
    assert list(built.argv) == ["/host/nice", "-n", "19", "/host/sh", str(script)]
    assert (built.env, built.output, built.cwd) == (
        spec.env,
        scratch / "output.txt",
        scratch,
    )
    assert "secret" not in script.read_text()
    assert _parses(script)
    lines = script.read_text().splitlines()
    assert lines[0] == f"podpid=$(cat {pod}/pid)"
    assert lines[2] == (
        "/host/nsenter --target $podpid --user --net /host/unshare --mount --pid --ipc"
        " --uts --propagation unchanged --fork --kill-child /host/sleep infinity &"
    )
    # Squashfuse joins the user and mount namespaces only: outside the pid one,
    # killing the service cannot kill the server its readers wait on.
    mount = "/host/nsenter --target $pid --user --mount"
    images = f"{tmp_path}/t/image0 {tmp_path}/t/image1"
    assert lines[-14:] == [
        f"echo $pid > {scratch}/pid.partial && mv {scratch}/pid.partial {scratch}/pid",
        f"mkdir -p {images}",
        "fuse=",
        f"{mount} /host/squashfuse -f {tmp_path}/a.sqsh {tmp_path}/t/image0 &",
        'fuse="$fuse $!"',
        f"{mount} /host/squashfuse -f {tmp_path}/b.sqsh {tmp_path}/t/image1 &",
        'fuse="$fuse $!"',
        (
            f"mounted() {{ for p in {images}; do {mount} /host/mountpoint -q $p"
            " || return 1; done; }"
        ),
        "for _ in $(seq 200); do mounted && break; sleep 0.05; done",
        "mounted || exit 125",
        f"echo $fuse > {scratch}/fuse.partial && mv {scratch}/fuse.partial {scratch}/fuse",
        (
            "/host/nsenter --target $pid --user --mount --pid --ipc --uts --net"
            f" /bin/sh {scratch}/setup.sh"
        ),
        f"echo $? > {scratch}/exit.partial && mv {scratch}/exit.partial {scratch}/exit",
        "wait $holder",
    ]
    # Each service rewrites its own copies of the pod's files.
    assert (scratch / "hosts").read_text() == (pod / "hosts").read_text()
    assert (scratch / "resolv.conf").read_text() == "nameserver 169.254.1.1\n"
    for directory in (spec.upper, spec.work):
        assert directory.is_dir()
        assert directory.stat().st_gid == os.getgid()
        assert directory.stat().st_mode & 0o7777 == 0o755


def test_service_setup_mounts_the_overlay_and_binds_then_runs_the_process(
    tmp_path: Path,
) -> None:
    pod = _pod(tmp_path)
    scratch = tmp_path / "db"
    scratch.mkdir()
    _ = service_command(_spec(tmp_path), pod=pod, scratch=scratch)
    root = tmp_path / "t" / "root"
    dev = root / "dev"
    setup = scratch / "setup.sh"
    assert _parses(setup)
    assert setup.read_text().splitlines() == [
        "set -eu",
        "umask 022",
        'image_path="$PATH"',
        "PATH=/usr/sbin:/usr/bin:/sbin:/bin",
        f"mkdir -p {root}",
        (
            f"mount -t overlay overlay -o lowerdir={tmp_path}/tree:{tmp_path}/t/image0"
            f":{tmp_path}/t/image1,"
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
        "hostname db",
        f"mkdir -p {root}/logs/agent && mount --bind {tmp_path}/logs {root}/logs/agent",
        (
            f"mkdir -p $(dirname {root}/opt/venv) && touch {root}/opt/venv"
            f" && mount --bind {tmp_path}/venv {root}/opt/venv"
            f" && mount -o remount,bind,ro {root}/opt/venv"
        ),
        (
            f"mkdir -p $(dirname {root}/etc/hosts) && touch {root}/etc/hosts"
            f" && mount --bind {scratch}/hosts {root}/etc/hosts"
        ),
        (
            f"mkdir -p $(dirname {root}/etc/resolv.conf) && touch {root}/etc/resolv.conf"
            f" && mount --bind {scratch}/resolv.conf {root}/etc/resolv.conf"
        ),
        f"touch {scratch}/ready",
        (
            f'PATH="$image_path" exec /host/chroot {root} /bin/sh -c'
            """ 'cd "$0" && exec "$@"' /app /init 'serve it'"""
        ),
    ]


def test_service_without_network_keeps_the_image_s_resolver(tmp_path: Path) -> None:
    pod = _pod(tmp_path, network=False)
    scratch = tmp_path / "db"
    scratch.mkdir()
    _ = service_command(_spec(tmp_path), pod=pod, scratch=scratch)
    assert "resolv.conf" not in (scratch / "setup.sh").read_text()


def _five(pid: int) -> set[int]:
    assert pid == 0  # This process's CPUs.
    return {2, 3, 5, 7, 11}


def test_a_service_and_its_commands_share_its_declared_cpus(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(os, "sched_getaffinity", _five)
    pod = _pod(tmp_path)
    scratch = tmp_path / "db"
    scratch.mkdir()
    spec = _spec(tmp_path, cpus=2)
    started = list(service_command(spec, pod=pod, scratch=scratch).argv)
    ran = list(exec_command(spec, ["true"], pid=7, env={}).argv)
    allowed = [2, 3, 5, 7, 11]
    start = zlib.crc32(str(spec.upper).encode()) % 4
    pinned = ["/host/taskset", "-c", ",".join(map(str, allowed[start : start + 2]))]
    assert (started[:3], ran[:3]) == (pinned, pinned)
    for cpus in (0, 5, 9):
        argv = exec_command(replace(spec, cpus=cpus), ["true"], pid=7, env={}).argv
        assert argv[0] == "/host/nsenter"


def test_exec_command_joins_the_service_and_its_root(tmp_path: Path) -> None:
    spec = _spec(tmp_path)
    built = exec_command(
        spec,
        ["make", "it"],
        pid=42,
        env={"A": "b"},
        stdin="task",
        output=tmp_path / "out.txt",
        timeout_sec=9.0,
        nice=5,
    )
    assert list(built.argv) == [
        *("/host/nice", "-n", "5"),
        *("/host/nsenter", "--target", "42", "--user", "--mount", "--pid", "--ipc"),
        *("--uts", "--net", "/host/chroot", str(spec.root)),
        *("/bin/sh", "-c", 'umask 022; cd "$0" && exec "$@"', "/app", "make", "it"),
    ]
    assert (built.env, built.stdin, built.output, built.timeout_sec) == (
        {"A": "b"},
        "task",
        tmp_path / "out.txt",
        9.0,
    )
    elsewhere = exec_command(spec, ["ls"], pid=42, env={}, workdir="/srv")
    assert "/srv" in elsewhere.argv


def test_unmount_command_unmounts_the_overlay_then_the_images(tmp_path: Path) -> None:
    spec = _spec(tmp_path)
    built = unmount_command(spec, pid=9, timeout_sec=5.0)
    # Lazy: a squashfuse server that no longer answers cannot hold the unmount.
    assert list(built.argv) == [
        *("/host/nsenter", "--target", "9", "--user", "--mount", "/bin/sh", "-c"),
        (
            f"/host/umount -R -l {spec.root}; /host/umount -l {tmp_path}/t/image0;"
            f" /host/umount -l {tmp_path}/t/image1"
        ),
    ]
    assert (built.cwd, built.timeout_sec) == (spec.upper.parent, 5.0)


def _copied(tmp_path: Path, source: str, exclude: tuple[str, ...] = ()) -> Path:
    """Run ``copy_command``'s script as this user, outside any namespace."""
    spec = _spec(tmp_path)
    tree = tmp_path / "artifacts"
    tree.mkdir(exist_ok=True)
    built = copy_command(spec, pid=1, source=source, tree=tree, exclude=exclude)
    assert list(built.argv[:6]) == [
        "/host/nsenter",
        "--target",
        "1",
        "--user",
        "--mount",
        "/bin/sh",
    ]
    script = built.argv[-1].replace("/host/tar", "tar")
    assert run(Command(argv=["/bin/sh", "-c", script], cwd=tree)).code == 0
    return tree


def test_copy_command_copies_a_directory_without_what_it_excludes(
    tmp_path: Path,
) -> None:
    found = tmp_path / "t" / "root" / "app" / "src"
    (found / "node_modules").mkdir(parents=True)
    _ = (found / "a.py").write_text("a")
    _ = (found / "a.pyc").write_text("b")
    _ = (found / "node_modules" / "x").write_text("c")
    tree = _copied(tmp_path, "/app/src/", ("node_modules", "*.pyc"))
    assert sorted(p.name for p in (tree / "app" / "src").iterdir()) == ["a.py"]


def test_copy_command_copies_a_file_and_skips_a_missing_one(tmp_path: Path) -> None:
    found = tmp_path / "t" / "root" / "srv"
    found.mkdir(parents=True)
    _ = (found / "dump").write_text("d")
    tree = _copied(tmp_path, "/srv/dump")
    assert (tree / "srv" / "dump").read_text() == "d"
    tree = _copied(tmp_path, "/srv/missing")
    assert sorted(p.name for p in (tree / "srv").iterdir()) == ["dump"]


def test_copy_command_empties_a_directory_excluding_everything(tmp_path: Path) -> None:
    found = tmp_path / "t" / "root" / "logs" / "artifacts"
    found.mkdir(parents=True)
    _ = (found / "a").write_text("a")
    tree = _copied(tmp_path, "/logs/artifacts", ("*",))
    assert list((tree / "logs" / "artifacts").iterdir()) == []


def _placed(tmp_path: Path, source: Path, target: str) -> Path:
    """Run ``place_command``'s script as this user, outside any namespace."""
    log = tmp_path / "place.txt"
    built = place_command(
        _spec(tmp_path),
        pid=1,
        source=source,
        target=target,
        output=log,
    )
    assert list(built.argv[:7]) == [
        "/host/nsenter",
        "--target",
        "1",
        "--user",
        "--mount",
        "/bin/sh",
        "-c",
    ]
    assert (built.cwd, built.output) == (source.parent, log)
    script = built.argv[-1].replace("/host/tar", "tar")
    assert run(Command(argv=["/bin/sh", "-c", script], cwd=tmp_path)).code == 0
    return tmp_path / "t" / "root"


def test_place_command_puts_a_file_beside_what_the_image_has(tmp_path: Path) -> None:
    root = tmp_path / "t" / "root"
    (root / "var").mkdir(parents=True)
    (root / "srv").mkdir(mode=0o750)
    _ = (root / "var" / "kept").write_text("k")
    source = tmp_path / "artifacts" / "var" / "dump"
    source.parent.mkdir(parents=True)
    _ = source.write_text("d")
    source.chmod(0o4777)
    _ = _placed(tmp_path, source, "/var/dump")
    assert sorted(p.name for p in (root / "var").iterdir()) == ["dump", "kept"]
    assert (root / "var" / "dump").read_text() == "d"
    # Harbor's data filter drops setuid and group/other write; the parent becomes 777.
    assert (root / "var" / "dump").stat().st_mode & 0o7777 == 0o755
    assert (root / "var").stat().st_mode & 0o7777 == 0o777
    assert (root / "srv").stat().st_mode & 0o7777 == 0o750


def test_place_command_replaces_a_directory_s_contents(tmp_path: Path) -> None:
    root = tmp_path / "t" / "root"
    (root / "app" / "out" / "old").mkdir(parents=True)
    (root / "app" / "out").chmod(0o700)
    source = tmp_path / "artifacts" / "app" / "out"
    (source / "new").mkdir(parents=True)
    _ = (source / "new" / "a").write_text("a")
    (source / "new" / "a").chmod(0o666)
    (source / "link").symlink_to("/etc/passwd")
    _ = _placed(tmp_path, source, "/app/out/")
    out = root / "app" / "out"
    assert sorted(p.name for p in out.iterdir()) == ["link", "new"]
    assert (out / "new" / "a").stat().st_mode & 0o777 == 0o644
    assert (out / "link").is_symlink()
    assert out.stat().st_mode & 0o7777 == 0o777
    # A file standing where the directory goes is replaced.
    (root / "app" / "file").write_text("f")
    (tmp_path / "artifacts" / "app" / "file").mkdir()
    _ = _placed(tmp_path, tmp_path / "artifacts" / "app" / "file", "/app/file")
    assert (root / "app" / "file").is_dir()


def test_remove_deletes_through_a_mapped_namespace(tmp_path: Path) -> None:
    trial = tmp_path / "trial"
    (trial / "a").mkdir(parents=True)
    scripts: list[str] = []

    def run(command: Command) -> Exit:
        scripts.append(Path(command.argv[1]).read_text())
        return Exit(code=0)

    remove(trial, run=run)
    [script] = scripts
    lines = script.splitlines()
    assert lines[1] == "/host/unshare --user --fork --kill-child /host/sleep infinity &"
    assert lines[-1] == f"/host/nsenter --target $pid --user rm -rf {trial}"
    assert not (tmp_path / ".trial.remove.sh").exists()
    with pytest.raises(RuntimeError, match="could not remove"):
        remove(trial, run=_Runner(code=1, failing="/bin/sh"))
    assert not (tmp_path / ".trial.remove.sh").exists()
    remove(tmp_path / "missing", run=run)
    assert len(scripts) == 1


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


if __name__ == "__main__":
    from sagent.lib.testing.runner import test_main

    test_main(__file__)
