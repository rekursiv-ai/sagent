"""Run a command as root in a rootless sandbox over squashfs images, without Docker.

The image's squashfs is mounted read-only with squashfuse, every file owned by
the caller, so in a user namespace that maps the caller to uid 0 the command is
root over the whole image. A kernel overlay on top takes every write, so the
overlay's upper directory holds exactly the files the command changed.

Two launchers build the same sandbox, chosen by what the host has:

- ``nsenter``, where ``newuidmap`` and a ``/etc/subuid`` range exist:
  ``unshare`` makes the namespaces around a placeholder process,
  ``newuidmap`` maps the caller to root and the subordinate range to uids
  1..N, and ``nsenter`` joins them to mount the overlay, ``/proc``, ``/dev`` and
  the binds, then ``chroot``. Joining, unlike creating, is outside Ubuntu's
  AppArmor user-namespace restriction, so root there keeps its capabilities
  and can become other users, as Rewardkit's verifiers do.
- ``bwrap``, elsewhere, experimental: bubblewrap makes the namespaces and the overlay, mapping
  only root. AppArmor leaves its children no capabilities, so a seccomp filter
  makes the ownership and uid calls apt and dpkg make (``chown``, ``setuid``,
  ``setgroups`` ...) succeed without effect, as enroot's does.

The sandbox sees only its image layers, the binds named, ``/dev``, ``/proc`` and,
with network, a copy of the host's ``/etc/resolv.conf``. Files it makes as another user
belong on the host to a subordinate uid, so only ``remove`` deletes a trial.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import os
import platform
import pwd
import shlex
import shutil
import struct
import tempfile
import zlib

from sagent.scripts.terminalbench.process import Command


if TYPE_CHECKING:
    from collections.abc import Generator

    from sagent.scripts.terminalbench.process import Runner


__all__ = [
    "Bind",
    "Launcher",
    "Spec",
    "command",
    "launcher",
    "mounted",
    "owned_dir",
    "remove",
    "seccomp_filter",
    "subordinate_ids",
]

type Launcher = Literal["bwrap", "nsenter"]


@dataclass(frozen=True, slots=True, kw_only=True)
class Bind:
    """A host path seen at ``target`` in the sandbox."""

    source: Path
    target: str
    writable: bool = False


@dataclass(frozen=True, slots=True, kw_only=True)
class Spec:
    """One sandboxed command: its filesystem, network, environment and argv."""

    layers: Sequence[Path]
    """Read-only directories, topmost first: mounted images, then extra trees."""

    upper: Path
    """Where the overlay writes; it ends holding every file the command changed."""

    work: Path
    """The overlay's scratch, empty, on ``upper``'s filesystem."""

    argv: Sequence[str]
    workdir: str = "/"
    env: Mapping[str, str] = field(default_factory=dict[str, str])
    """The command's whole environment; secrets ride here, never in argv."""

    binds: Sequence[Bind] = ()
    network: bool = False
    entrypoint: Sequence[str] = ()
    """The image's entrypoint, started first in the background, as Docker's is."""

    timeout_sec: float = float("inf")
    output: Path | None = None
    stdin: str = ""
    cpus: int = 0
    """CPUs the sandbox may run on, as the task's image declares; 0 for all.

    Docker's limit shows a program few CPUs; without one, a program that sizes
    its thread pool to the host's (OpenBLAS) can exceed a verifier's process
    limit.
    """


def launcher(etc: Path = Path("/etc")) -> Launcher:
    """Return the launcher this host has: ``nsenter`` where it maps users, else bwrap.

    Args:
      etc: Where the host's ``subuid`` and ``subgid`` ranges are.

    Returns:
      launcher: ``nsenter`` or ``bwrap``.

    Raises:
      RuntimeError: The host has neither.

    """
    tools = ("unshare", "nsenter", "newuidmap", "newgidmap")
    if all(shutil.which(t) is not None for t in tools) and _ranges(etc) is not None:
        return "nsenter"
    if shutil.which("bwrap") is not None:
        return "bwrap"
    raise RuntimeError(
        "This host has neither newuidmap with a subuid range, nor bwrap.",
    )


def subordinate_ids(path: Path) -> tuple[int, int] | None:
    """Return the caller's first ``(start, count)`` in ``path``, e.g. /etc/subuid.

    Args:
      path: ``name:start:count`` lines; a line names the user or the uid.

    Returns:
      ids: The range, or ``None`` when the caller has none or the file is missing.

    """
    names = {pwd.getpwuid(os.getuid()).pw_name, str(os.getuid())}
    lines = path.read_bytes().decode().splitlines() if path.exists() else []
    for line in lines:
        name, _, rest = line.partition(":")
        start, _, count = rest.partition(":")
        if name in names and start.isdecimal() and count.isdecimal():
            return int(start), int(count)
    return None


def remove(path: Path, *, using: Launcher, run: Runner) -> None:
    """Delete the tree ``path``, files made by the sandbox's other users too.

    Args:
      path: A trial's directory, or one in it; nothing when it is missing.
      using: The launcher that made what is in it.
      run: What runs the deletion in a user namespace, for ``nsenter``.

    Raises:
      RuntimeError: The deletion failed.

    """
    if not path.exists():
        return
    if using == "bwrap":
        shutil.rmtree(path)
        return
    script = path.with_name(f".{path.name}.remove.sh")
    _ = script.write_bytes(
        _enter_script(network=False, then=["rm", "-rf", str(path)]).encode(),
    )
    try:
        if run(Command(argv=["/bin/sh", str(script)], cwd=path.parent)).code != 0:
            raise RuntimeError(f"could not remove {path}")
    finally:
        script.unlink()


@contextmanager
def mounted(squashfs: Path, *, run: Runner) -> Generator[Path]:
    """Mount ``squashfs`` read-only, every file the caller's; unmount on exit.

    The mount point is under /tmp, one of the places Ubuntu's AppArmor profile
    for fusermount3 allows.

    Args:
      squashfs: The packed image.
      run: What runs squashfuse and fusermount3.

    Yields:
      point: Where the image is mounted.

    Raises:
      RuntimeError: squashfuse failed.

    """
    point = Path(tempfile.mkdtemp(prefix="tb-sandbox-"))
    owner = f"ro,uid={os.getuid()},gid={os.getgid()}"
    try:
        argv = ["squashfuse", "-o", owner, str(squashfs), str(point)]
        if run(Command(argv=argv, cwd=point.parent)).code != 0:
            raise RuntimeError(f"squashfuse could not mount {squashfs}")
        try:
            yield point
        finally:
            _ = run(Command(argv=["fusermount3", "-u", str(point)], cwd=point.parent))
    finally:
        point.rmdir()


def command(spec: Spec, *, using: Launcher, scratch: Path, nice: int = 0) -> Command:
    """Return the host command that runs ``spec``'s argv in its sandbox.

    Args:
      spec: What runs, and over what.
      using: The launcher; ``launcher()`` names this host's.
      scratch: A private directory for the seccomp filter or the setup script.
      nice: The niceness the whole sandbox runs at.

    Returns:
      command: For a ``Runner``; its environment is ``spec.env``, and the
        sandbox inherits it.

    """
    for directory in (spec.upper, spec.work):
        owned_dir(directory)
    if spec.network:
        # A copy: the sandbox may rewrite its resolver, as a container may.
        resolver = scratch / "resolv.conf"
        _ = shutil.copyfile("/etc/resolv.conf", resolver)
        own = Bind(source=resolver, target="/etc/resolv.conf", writable=True)
        spec = replace(spec, binds=(*spec.binds, own))
    inner = _with_entrypoint(spec)
    if using == "bwrap":
        argv = _bwrap(spec, inner=inner, scratch=scratch)
    else:
        setup = scratch / "setup.sh"
        _ = setup.write_bytes(_setup_script(spec, inner=inner).encode())
        enter = scratch / "enter.sh"
        then = ["/bin/sh", str(setup)]
        _ = enter.write_bytes(_enter_script(network=spec.network, then=then).encode())
        argv = [_host("sh"), str(enter)]
    return Command(
        argv=[
            *((_host("nice"), "-n", str(nice)) if nice else ()),
            *_pinned(spec.cpus, key=str(spec.upper)),
            *argv,
        ],
        cwd=scratch,
        env=spec.env,
        stdin=spec.stdin,
        output=spec.output,
        timeout_sec=spec.timeout_sec,
    )


def owned_dir(path: Path) -> Path:
    """Make ``path`` a directory of the caller's own group, not setgid; return it.

    A shared tree's setgid directories give what is made in them a group the
    sandbox's namespace does not map: the overlay then refuses to mount over
    them, and copying one up (a ``chmod``, a new file) fails with EOVERFLOW.

    Args:
      path: The directory, made with its parents if missing.

    Returns:
      path: The same, mode 755; what is made below it keeps the caller's group.

    """
    path.mkdir(parents=True, exist_ok=True)
    os.chown(path, -1, os.getgid())
    # A shared tree's default ACL would pass on group write, which Rewardkit
    # refuses in the parents of its private paths.
    for acl in ("system.posix_acl_default", "system.posix_acl_access"):
        if acl in os.listxattr(path):
            os.removexattr(path, acl)
    path.chmod(0o755)
    return path


def seccomp_filter(machine: str) -> bytes:
    """Return a classic-BPF seccomp program: ownership and uid calls succeed, inert.

    Args:
      machine: ``platform.machine()``: ``x86_64`` or ``aarch64``.

    Returns:
      program: ``struct sock_filter`` records, for ``bwrap --seccomp``; a call
        from another architecture passes through.

    Raises:
      KeyError: Another machine.

    """
    # `chown`, fchown, lchown, fchownat, setuid, setgid, setreuid, setregid,
    # setgroups, setresuid, setresgid, setfsuid, setfsgid; aarch64 lacks the first
    # and third.
    arch, numbers = {
        "x86_64": (
            0xC000_003E,
            (92, 93, 94, 260, 105, 106, 113, 114, 116, 117, 119, 122, 123),
        ),
        "aarch64": (0xC000_00B7, (55, 54, 146, 144, 145, 143, 159, 147, 149, 151, 152)),
    }[machine]
    load, equal, give = 0x20, 0x15, 0x06
    n = len(numbers)
    records = [
        (load, 0, 0, 4),
        (equal, 0, n + 1, arch),
        (load, 0, 0, 0),
        *((equal, n - i, 0, number) for i, number in enumerate(numbers)),
        (give, 0, 0, 0x7FFF_0000),  # SECCOMP_RET_ALLOW
        (give, 0, 0, 0x0005_0000),  # SECCOMP_RET_ERRNO with errno 0: success.
    ]
    return b"".join(struct.pack("<HBBI", *record) for record in records)


# The CPUs are a run of the ones this process may use, starting where ``key`` hashes, so
# sandboxes running at once spread over the host.
def _pinned(cpus: int, *, key: str) -> list[str]:
    """Return a ``taskset`` prefix holding a sandbox to ``cpus`` CPUs; none for 0."""
    allowed = sorted(os.sched_getaffinity(0))
    if not cpus or cpus >= len(allowed):
        return []
    start = zlib.crc32(key.encode()) % (len(allowed) - cpus + 1)
    chosen = ",".join(str(c) for c in allowed[start : start + cpus])
    return [_host("taskset"), "-c", chosen]


# The command's environment is the sandbox's, whose PATH is the image's.
def _host(program: str) -> str:
    """Return where ``program`` is on this host's PATH, as the sandbox's may differ."""
    return shutil.which(program) or program


def _with_entrypoint(spec: Spec) -> list[str]:
    """Return the argv that starts the entrypoint, if any, then runs ``spec.argv``."""
    if not spec.entrypoint:
        return list(spec.argv)
    # Docker runs the entrypoint with Harbor's ``sh -c "sleep infinity"`` as its CMD.
    started = shlex.join([*spec.entrypoint, "sh", "-c", "sleep infinity"])
    return [
        "/bin/sh",
        "-c",
        f'{started} >/tmp/entrypoint.log 2>&1 & exec "$@"',
        "sh",
        *spec.argv,
    ]


def _bwrap(spec: Spec, *, inner: Sequence[str], scratch: Path) -> list[str]:
    program = scratch / "seccomp.bpf"
    _ = program.write_bytes(seccomp_filter(platform.machine()))
    # `apt` checks that dropping to its _apt user took; under the filter it cannot,
    # so a layer over the image tells apt to stay root.
    apt = scratch / "bwrap-layer" / "etc" / "apt" / "apt.conf.d" / "00tb-sandbox"
    apt.parent.mkdir(parents=True, exist_ok=True)
    _ = apt.write_bytes(b'APT::Sandbox::User "root";\n')
    layers = [*spec.layers, scratch / "bwrap-layer"]
    argv = [
        _host("bwrap"),
        *("--unshare-user", "--uid", "0", "--gid", "0"),
        *("--unshare-pid", "--unshare-ipc", "--unshare-uts", "--hostname", "sandbox"),
        *(() if spec.network else ("--unshare-net",)),
        "--die-with-parent",
        "--new-session",
    ]
    for layer in layers:
        argv += ["--overlay-src", str(layer)]
    argv += ["--overlay", str(spec.upper), str(spec.work), "/"]
    argv += ["--dev", "/dev", "--proc", "/proc"]
    for bind in spec.binds:
        argv += [
            "--bind" if bind.writable else "--ro-bind",
            str(bind.source),
            bind.target,
        ]
    argv += ["--chdir", spec.workdir, "--seccomp", "9", "--", *inner]
    # Bwrap reads the filter from descriptor 9, which the shell opens on the file;
    # the umask is Docker's, which verifiers' permission checks expect.
    return [_host("bash"), "-c", 'umask 022; exec "$@" 9<"$0"', str(program), *argv]


# ``unshare`` holds the namespaces open around a placeholder; its child is pid 1 of the
# new pid namespace, so when the script ends, or is killed, ``unshare`` takes the child
# and with it every process inside.
def _enter_script(*, network: bool, then: Sequence[str]) -> str:
    """Return host shell that runs ``then`` as root in new namespaces mapping many users."""
    ranges = _ranges(Path("/etc"))
    if ranges is None:
        raise RuntimeError(
            "This user has no range in /etc/subuid and /etc/subgid.",  # pragma: no mutate[diagnostic-text] -- Only a person reads it.
        )
    (uid_start, uid_count), (gid_start, gid_count) = ranges
    shared = [
        "--user",
        "--mount",
        "--pid",
        "--ipc",
        "--uts",
        *(() if network else ("--net",)),
    ]
    holder = [
        "unshare",
        *shared,
        "--propagation",
        "unchanged",
        "--fork",
        "--kill-child",
        "sleep",
        "infinity",
    ]
    return (
        "\n".join(
            [
                "set -u",
                f"{shlex.join(holder)} &",
                "holder=$!",
                "pid=",
                # Unshare --fork ignores SIGTERM, and the namespace's pid 1 takes
                # only SIGKILL from outside; its death ends every process inside.
                "trap 'kill -KILL $pid $holder 2>/dev/null' EXIT",
                "for _ in $(seq 200); do",
                '  pid=$(cat /proc/$holder/task/$holder/children 2>/dev/null) && [ -n "$pid" ] && break',
                "  sleep 0.05",
                "done",
                f"newuidmap $pid 0 {os.getuid()} 1 1 {uid_start} {uid_count} || exit 125",
                f"newgidmap $pid 0 {os.getgid()} 1 1 {gid_start} {gid_count} || exit 125",
                f"nsenter --target $pid {shlex.join([*shared, *then])}",
            ],
        )
        + "\n"
    )


def _ranges(etc: Path) -> tuple[tuple[int, int], tuple[int, int]] | None:
    """Return the caller's subordinate uid and gid ranges; ``None`` lacking either."""
    uids = subordinate_ids(etc / "subuid")
    gids = subordinate_ids(etc / "subgid")
    return None if uids is None or gids is None else (uids, gids)


def _setup_script(spec: Spec, *, inner: Sequence[str]) -> str:
    """Return the script that builds the sandbox once inside its namespaces."""
    root = spec.upper.parent / "root"
    dev = root / "dev"
    q = shlex.quote
    lower = ":".join(str(layer) for layer in spec.layers)
    options = f"lowerdir={lower},upperdir={spec.upper},workdir={spec.work},userxattr"
    lines = [
        "set -eu",
        "umask 022",
        'image_path="$PATH"',
        "PATH=/usr/sbin:/usr/bin:/sbin:/bin",
        f"mkdir -p {q(str(root))}",
        f"mount -t overlay overlay -o {q(options)} {q(str(root))}",
        f"mount -t proc proc {q(str(root / 'proc'))}",
        f"mount -t tmpfs -o mode=755,nosuid tmpfs {q(str(dev))}",
        (
            f"for d in null zero full random urandom tty; do touch {q(str(dev))}/$d;"
            f" mount --bind /dev/$d {q(str(dev))}/$d; done"
        ),
        f"mkdir -p {q(str(dev / 'shm'))} {q(str(dev / 'pts'))}",
        f"mount -t tmpfs -o nosuid,nodev tmpfs {q(str(dev / 'shm'))}",
        f"ln -s /proc/self/fd {q(str(dev / 'fd'))}",
        "ip link set lo up 2>/dev/null || true",
        "hostname sandbox 2>/dev/null || true",
    ]
    for bind in spec.binds:
        target = q(f"{root}{bind.target}")
        make = (
            f"mkdir -p {target}"
            if bind.source.is_dir()
            else (f"mkdir -p $(dirname {target}) && touch {target}")
        )
        readonly = "" if bind.writable else f" && mount -o remount,bind,ro {target}"
        lines.append(f"{make} && mount --bind {q(str(bind.source))} {target}{readonly}")
    enter = shlex.join(
        [
            _host("chroot"),
            str(root),
            "/bin/sh",
            "-c",
            'cd "$0" && exec "$@"',
            spec.workdir,
        ],
    )
    lines.append(f'PATH="$image_path" exec {enter} {shlex.join(inner)}')
    return "\n".join(lines) + "\n"
