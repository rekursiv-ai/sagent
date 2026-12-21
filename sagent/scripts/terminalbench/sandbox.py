"""Run a task's services as root in rootless sandboxes over squashfs images, without Docker.

A trial's services share a pod: one user namespace, mapping the caller to root
and its subordinate range to uids 1..N, and one network namespace, holding
loopback and, with network, pasta's route to the internet. A pod with network
may share the host's network namespace instead, without pasta; then its
services' ports are the host's. Each service is a
sandbox in the pod -- its own mount, pid, IPC and UTS namespaces, its overlay
as root -- whose process lives for the whole trial, as a container's does.
Commands run in a service by joining its namespaces, as ``docker exec`` does.
``unshare`` makes the namespaces, ``newuidmap`` maps the users, and ``nsenter``
joins them: joining, unlike creating, is outside Ubuntu's AppArmor
user-namespace restriction, so root there keeps its capabilities and can become
other users, as Rewardkit's verifiers do.

Each service mounts its image's squashfs read-only with squashfuse, in its user
and mount namespaces, so every file keeps the owner the image gave it: a
directory a Dockerfile gave ``nobody`` is ``nobody``'s. A kernel overlay on top
takes every write, so the overlay's upper directory holds exactly the files the
service changed. Image uids must fall in the mapped range, as Docker's
userns-remap needs. Squashfuse stays outside the service's pid namespace: killing
that namespace must never kill the FUSE server while a process in it still
waits on a read, which no signal can end. Teardown kills the namespace, waits
for it to empty, then ``unmount_command`` lets each squashfuse exit.

A service sees its image layers, the binds named, ``/dev``, ``/proc``, an
``/etc/hosts`` naming every service at ``127.0.0.1``, and, with network, an
``/etc/resolv.conf`` naming pasta's DNS forwarder, or the host's resolver on the
host's network. Files it makes as another
user belong on the host to a subordinate uid, so only ``remove`` deletes a
trial.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

import os
import pwd
import shlex
import shutil
import zlib

from sagent.scripts.terminalbench.process import Command


if TYPE_CHECKING:
    from sagent.scripts.terminalbench.process import Runner


__all__ = [
    "Bind",
    "Spec",
    "check_host",
    "copy_command",
    "exec_command",
    "owned_dir",
    "place_command",
    "pod_command",
    "remove",
    "service_command",
    "subordinate_ids",
    "unmount_command",
]


@dataclass(frozen=True, slots=True, kw_only=True)
class Bind:
    """A host path seen at ``target`` in the sandbox."""

    source: Path
    target: str
    writable: bool = False


@dataclass(frozen=True, slots=True, kw_only=True)
class Spec:
    """One service's sandbox: its filesystem, environment and process."""

    name: str
    """The service's name, and its sandbox's host name."""

    layers: Sequence[Path]
    """Read-only directories laid over the images, topmost first."""

    images: Sequence[Path]
    """Squashfs images below ``layers``, topmost first, mounted in the sandbox."""

    upper: Path
    """Where the overlay writes; it ends holding every file the service changed."""

    work: Path
    """The overlay's scratch, empty, on ``upper``'s filesystem."""

    argv: Sequence[str]
    """The service's process: its image's entrypoint and command."""

    workdir: str = "/"
    env: Mapping[str, str] = field(default_factory=dict[str, str])
    """The process's whole environment; secrets ride here, never in argv."""

    binds: Sequence[Bind] = ()
    cpus: int = 0
    """CPUs the service may run on, as its task declares; 0 for all.

    Docker's limit shows a program few CPUs; without one, a program that sizes
    its thread pool to the host's (OpenBLAS) can exceed a verifier's process
    limit.
    """

    @property
    def root(self) -> Path:
        """Return where the service's root is mounted, in its mount namespace."""
        return self.upper.parent / "root"


def check_host(etc: Path = Path("/etc")) -> None:
    """Raise unless this host can make pods: mapped users, and pasta for network.

    Args:
      etc: Where the host's ``subuid`` and ``subgid`` ranges are.

    Raises:
      RuntimeError: A tool or the caller's subordinate ranges are missing.

    """
    tools = (
        "unshare",
        "nsenter",
        "newuidmap",
        "newgidmap",
        "pasta",
        "ip",
        "squashfuse",
    )
    missing = [t for t in tools if shutil.which(t) is None]
    if _ranges(etc) is None:
        missing.append("a subuid and subgid range")
    if missing:
        raise RuntimeError(
            f"This host cannot run sandboxes; it lacks {', '.join(missing)}.",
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


def pod_command(
    *,
    network: bool,
    names: Sequence[str],
    scratch: Path,
    host_network: bool = False,
) -> Command:
    """Return the host command that makes a pod and holds it until killed.

    Making the pod is the only step that depends on how the host makes user
    namespaces; services, commands and copies join it with ``nsenter``.
    Once the pod is ready, ``scratch/pid`` holds the pid that ``service_command``
    joins; ``scratch`` also gets the ``hosts`` and, with network, the
    ``resolv.conf`` every service copies.

    Args:
      network: Give the pod the internet, through pasta.
      names: The services, each named in ``/etc/hosts``.
      scratch: A private directory for the pod's files.
      host_network: With ``network``, share the host's network namespace instead
        of pasta's; a pod without ``network`` keeps one of its own.

    Returns:
      command: For a ``Spawner``.

    """
    hosts = "127.0.0.1\tlocalhost\n::1\tlocalhost ip6-localhost ip6-loopback\n"
    _ = (scratch / "hosts").write_bytes(
        f"{hosts}127.0.0.1\t{' '.join(names)}\n".encode(),
    )
    shared = network and host_network
    # Pasta answers DNS sent here, forwarding it to the host's resolver.
    dns = "169.254.1.1"
    if network:
        _ = (scratch / "resolv.conf").write_bytes(
            Path("/etc/resolv.conf").read_bytes()
            if shared
            else f"nameserver {dns}\n".encode(),
        )
    pasta = [
        *(_host("pasta"), "--config-net", "--quiet", "--foreground", "--no-map-gw"),
        # No port is forwarded either way: a service's ports stay in its pod.
        *("-t", "none", "-u", "none", "-T", "none", "-U", "none"),
        *("--dns-forward", dns),
    ]
    join = f"{_host('nsenter')} --target $pid --user --net"
    own = [f"{join} {_host('ip')} link set lo up || exit 125"]
    if network:
        own += [
            f"{shlex.join(pasta)} $pid &",
            f'route="{join} {_host("ip")} route show default"',
            'for _ in $(seq 200); do [ -n "$($route)" ] && break; sleep 0.05; done',
            '[ -n "$($route)" ] || exit 125',
        ]
    lines = [
        *_held(_host("unshare"), "--user", *_net(own_network=not shared)),
        *_mapped(),
        *([] if shared else own),
        *_published("$pid", scratch / "pid"),
        "wait $holder",
    ]
    script = scratch / "pod.sh"
    _ = script.write_bytes(("\n".join(lines) + "\n").encode())
    return Command(argv=[_host("sh"), str(script)], cwd=scratch)


def service_command(
    spec: Spec,
    *,
    pod: Path,
    scratch: Path,
    nice: int = 0,
    host_network: bool = False,
) -> Command:
    """Return the host command that runs ``spec``'s process in a sandbox in ``pod``.

    ``scratch/pid`` gets the pid ``exec_command`` joins, and the pid namespace's
    first process; ``scratch/fuse`` the pids of the image's squashfuse servers,
    which ``unmount_command`` ends; ``scratch/ready`` appears once the service's
    filesystem is built, and ``scratch/exit`` holds its process's exit code
    once it ends; the sandbox stays until killed.

    Args:
      spec: The service.
      pod: The pod's scratch directory, as ``pod_command`` filled it.
      scratch: A private directory for the service's files.
      nice: The niceness the whole sandbox runs at.
      host_network: The pod shares the host's network namespace, which its user
        namespace may not join.

    Returns:
      command: For a ``Spawner``; its environment is ``spec.env``, which the
        service's process inherits.

    """
    for directory in (spec.upper, spec.work):
        owned_dir(directory)
    binds = [*spec.binds]
    for name in ("hosts", "resolv.conf"):
        if (pod / name).exists():
            # Programs that drop root, such as apt's downloader, still need DNS.
            copied = shutil.copyfile(pod / name, scratch / name)
            copied.chmod(0o644)
            binds.append(Bind(source=copied, target=f"/etc/{name}", writable=True))
    setup = scratch / "setup.sh"
    _ = setup.write_bytes(
        _setup_script(spec, binds=binds, ready=scratch / "ready").encode(),
    )
    # The service's own namespaces; the pod gives it the user and network ones.
    own = ("--mount", "--pid", "--ipc", "--uts")
    net = _net(own_network=not host_network)
    q = shlex.quote
    mount = f"{_host('nsenter')} --target $pid --user --mount"
    points = [point for _, point in _mounts(spec)]
    listed = " ".join(q(str(point)) for point in points)
    lines = [
        f"podpid=$(cat {q(str(pod / 'pid'))})",
        *_held(
            _host("nsenter"),
            *("--target", "$podpid", "--user", *net),
            _host("unshare"),
            *own,
            *("--propagation", "unchanged"),
        ),
        *_published("$pid", scratch / "pid"),
        f"mkdir -p {listed}",
        "fuse=",
        *(
            line
            for image, point in _mounts(spec)
            for line in (
                f"{mount} {_host('squashfuse')} -f {q(str(image))} {q(str(point))} &",
                'fuse="$fuse $!"',
            )
        ),
        # The mount table names a mount by its resolved path, which a symlinked
        # /opt/scratch hides; mountpoint resolves it.
        (
            f"mounted() {{ for p in {listed}; do {mount} {_host('mountpoint')} -q $p"
            " || return 1; done; }"
        ),
        "for _ in $(seq 200); do mounted && break; sleep 0.05; done",
        "mounted || exit 125",
        *_published("$fuse", scratch / "fuse"),
        f"{_host('nsenter')} --target $pid --user {' '.join((*own, *net))} /bin/sh {setup}",
        *_published("$?", scratch / "exit"),
        "wait $holder",
    ]
    script = scratch / "service.sh"
    _ = script.write_bytes(("\n".join(lines) + "\n").encode())
    return Command(
        argv=[*_niced(nice), *_pinned(spec), _host("sh"), str(script)],
        cwd=scratch,
        env=spec.env,
        output=scratch / "output.txt",
    )


def exec_command(
    spec: Spec,
    argv: Sequence[str],
    *,
    pid: int,
    env: Mapping[str, str],
    workdir: str = "",
    stdin: str = "",
    output: Path | None = None,
    timeout_sec: float = float("inf"),
    nice: int = 0,
    host_network: bool = False,
) -> Command:
    """Return the host command that runs ``argv`` as root in a running service.

    Args:
      spec: The service.
      argv: What runs, in the service's filesystem.
      pid: The service's pid, from its ``scratch/pid``.
      env: The command's whole environment.
      workdir: Where it starts; the service's own when empty.
      stdin: Its standard input.
      output: Where its output goes.
      timeout_sec: When it is killed.
      nice: Its niceness.
      host_network: The service's pod shares the host's network namespace.

    Returns:
      command: For a ``Runner``.

    """
    enter = [
        *(_host("nsenter"), "--target", str(pid), "--user", "--mount", "--pid"),
        *("--ipc", "--uts", *_net(own_network=not host_network)),
    ]
    inside = [
        "/bin/sh",
        "-c",
        'umask 022; cd "$0" && exec "$@"',
        workdir or spec.workdir,
    ]
    return Command(
        argv=[
            *_niced(nice),
            *_pinned(spec),
            *enter,
            _host("chroot"),
            str(spec.root),
            *inside,
            *argv,
        ],
        cwd=spec.upper.parent,
        env=env,
        stdin=stdin,
        output=output,
        timeout_sec=timeout_sec,
    )


def unmount_command(spec: Spec, *, pid: int, timeout_sec: float) -> Command:
    """Return the host command that unmounts a service's root, then its images.

    Each squashfuse server exits once its image is unmounted. Run it after the
    service's pid namespace has emptied, so no process still reads them.

    Args:
      spec: The service.
      pid: One of its squashfuse servers, which hold its mount namespace.
      timeout_sec: When it is killed.

    Returns:
      command: For a ``Runner``.

    """
    q = shlex.quote
    # Lazy, as a plain unmount of the overlay waits on a stopped or hung server.
    umount = f"{_host('umount')} -l"
    script = "; ".join(
        [
            f"{_host('umount')} -R -l {q(str(spec.root))}",
            *(f"{umount} {q(str(point))}" for _, point in _mounts(spec)),
        ],
    )
    return Command(
        argv=[
            *(_host("nsenter"), "--target", str(pid), "--user", "--mount"),
            *("/bin/sh", "-c", script),
        ],
        cwd=spec.upper.parent,
        timeout_sec=timeout_sec,
    )


def copy_command(
    spec: Spec,
    *,
    pid: int,
    source: str,
    tree: Path,
    exclude: Sequence[str] = (),
    output: Path | None = None,
) -> Command:
    """Return the host command that copies ``source`` out of a running service.

    The copy lands at ``source``'s own path under ``tree``, owned by root, as
    Harbor collects an artifact; a directory is copied without what ``exclude``
    names, as ``tar --exclude`` reads its patterns. A missing source copies
    nothing.

    Args:
      spec: The service.
      pid: The service's pid.
      source: An absolute path in the service's filesystem.
      tree: A host directory.
      exclude: Patterns left out of a directory.
      output: Where tar's complaints go.

    Returns:
      command: For a ``Runner``; it runs as root in the pod, outside the
        service's root, so the agent cannot see or change ``tree``.

    """
    found = str(Path(f"{spec.root}{source}"))
    landed = str(Path(f"{tree}{source}"))
    tar = _host("tar")
    skip = " ".join(f"--exclude={shlex.quote(p)}" for p in exclude)
    q = shlex.quote
    script = (
        f"if [ -d {q(found)} ] && [ ! -L {q(found)} ]; then mkdir -p {q(landed)}"
        f" && {tar} -C {q(found)} {skip} -cf - . | {tar} -C {q(landed)} --no-same-owner -xf -;"
        f" elif [ -e {q(found)} ] || [ -L {q(found)} ]; then"
        f" mkdir -p {q(str(Path(landed).parent))} && {tar} -C {q(str(Path(found).parent))}"
        f" -cf - {q(Path(found).name)} | {tar} -C {q(str(Path(landed).parent))}"
        " --no-same-owner -xf -; fi"
    )
    return Command(
        argv=[
            _host("nsenter"),
            "--target",
            str(pid),
            "--user",
            "--mount",
            "/bin/sh",
            "-c",
            script,
        ],
        cwd=tree,
        output=output,
    )


def place_command(
    spec: Spec,
    *,
    pid: int,
    source: Path,
    target: str,
    output: Path | None = None,
) -> Command:
    """Return the host command that puts ``source`` at ``target`` in a running service.

    As Harbor uploads an artifact to its verifier: a directory's target is
    emptied, made mode 777, and filled with its contents; a file's parent is
    made, mode 777, and the file put in it. What lands is root's, without
    setuid, setgid, sticky, or group and other write bits, as Harbor's ``data``
    tar filter leaves it; the image's other directories keep their modes.

    Args:
      spec: The service.
      pid: The service's pid.
      source: A host file or directory, named as ``target`` is.
      target: An absolute path in the service's filesystem.
      output: Where the commands' complaints go.

    Returns:
      command: For a ``Runner``; it runs as root in the pod, outside the
        service's root.

    """
    q = shlex.quote
    tar = _host("tar")
    landed = str(Path(f"{spec.root}{target}"))
    tame = "-exec chmod u-s,g-s,o-t,g-w,o-w {} +"
    if source.is_dir():
        script = (
            f't={q(landed)}; if [ -L "$t" ] || {{ [ -e "$t" ] && [ ! -d "$t" ]; }};'
            ' then rm -rf "$t"; fi; mkdir -p "$t"'
            ' && find "$t" -mindepth 1 -maxdepth 1 -exec rm -rf -- {} +'
            f" && {tar} -C {q(str(source))} -cf - ."
            f' | {tar} -C "$t" --no-same-owner -xf -'
            f' && find "$t" -mindepth 1 ! -type l {tame}'
            # Last: extracting ``.`` gives ``$t`` the source's mode, even
            # under GNU tar's ``--no-overwrite-dir``.
            ' && chmod 777 "$t"'
        )
    else:
        script = (
            f'p={q(str(Path(landed).parent))}; mkdir -p "$p" && chmod 777 "$p"'
            f" && {tar} -C {q(str(source.parent))} -cf - {q(source.name)}"
            f' | {tar} -C "$p" --no-same-owner -xf -'
            f' && find "$p/"{q(source.name)} -maxdepth 0 ! -type l {tame}'
        )
    return Command(
        argv=[
            *(_host("nsenter"), "--target", str(pid), "--user", "--mount"),
            *("/bin/sh", "-c", script),
        ],
        cwd=source.parent,
        output=output,
    )


def remove(path: Path, *, run: Runner) -> None:
    """Delete the tree ``path``, files made by the sandbox's other users too.

    Args:
      path: A trial's directory, or one in it; nothing when it is missing.
      run: What runs the deletion in a user namespace.

    Raises:
      RuntimeError: The deletion failed.

    """
    if not path.exists():
        return
    script = path.with_name(f".{path.name}.remove.sh")
    lines = [
        *_held(_host("unshare"), "--user"),
        *_mapped(),
        f"{_host('nsenter')} --target $pid --user rm -rf {shlex.quote(str(path))}",
    ]
    _ = script.write_bytes(("\n".join(lines) + "\n").encode())
    try:
        if run(Command(argv=["/bin/sh", str(script)], cwd=path.parent)).code != 0:
            raise RuntimeError(f"could not remove {path}")
    finally:
        script.unlink()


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


# The CPUs are a run of the ones this process may use, starting where the service's
# overlay hashes, so services running at once spread over the host; a command run in a
# service gets the same run.
def _pinned(spec: Spec) -> list[str]:
    """Return a ``taskset`` prefix holding a service to its CPUs; none for 0."""
    allowed = sorted(os.sched_getaffinity(0))
    if not spec.cpus or spec.cpus >= len(allowed):
        return []
    start = zlib.crc32(str(spec.upper).encode()) % (len(allowed) - spec.cpus + 1)
    chosen = ",".join(str(c) for c in allowed[start : start + spec.cpus])
    return [_host("taskset"), "-c", chosen]


# A user namespace may enter only a network namespace it owns: the host's is not.
def _net(*, own_network: bool) -> list[str]:
    """Return the flag that makes or joins the pod's own network namespace, if any."""
    return ["--net"] if own_network else []


def _niced(nice: int) -> list[str]:
    return [_host("nice"), "-n", str(nice)] if nice else []


# The command's environment is the sandbox's, whose PATH is the image's.
def _host(program: str) -> str:
    """Return where ``program`` is on this host's PATH, as the sandbox's may differ."""
    return shutil.which(program) or program


# The holder keeps the namespaces open around a placeholder: with `--fork`, its child
# is pid 1 of any new pid namespace, so when the script ends, or is killed, the holder
# takes the child and with it every process inside.
def _held(*holder: str) -> list[str]:
    """Return shell that starts ``holder`` around a placeholder and finds its ``$pid``."""
    return [
        "set -u",
        f"{' '.join(holder)} --fork --kill-child {_host('sleep')} infinity &",
        "holder=$!",
        "pid=",
        # The namespace's pid 1 takes only SIGKILL from outside; its death ends
        # every process inside.
        "trap 'kill -KILL $pid $holder 2>/dev/null' EXIT",
        "for _ in $(seq 200); do",
        '  pid=$(cat /proc/$holder/task/$holder/children 2>/dev/null) && [ -n "$pid" ] && break',
        "  sleep 0.05",
        "done",
    ]


def _mapped() -> list[str]:
    """Return shell mapping ``$pid``'s user namespace: the caller to root, then its range."""
    ranges = _ranges(Path("/etc"))
    if ranges is None:
        raise RuntimeError(
            "This user has no range in /etc/subuid and /etc/subgid.",  # pragma: no mutate[diagnostic-text] -- Only a person reads it.
        )
    (uid_start, uid_count), (gid_start, gid_count) = ranges
    return [
        f"newuidmap $pid 0 {os.getuid()} 1 1 {uid_start} {uid_count} || exit 125",
        f"newgidmap $pid 0 {os.getgid()} 1 1 {gid_start} {gid_count} || exit 125",
    ]


def _published(value: str, path: Path) -> list[str]:
    """Return shell writing ``value`` to ``path`` whole: a reader never sees part."""
    q = shlex.quote
    return [
        f"echo {value} > {q(f'{path}.partial')} && mv {q(f'{path}.partial')} {q(str(path))}",
    ]


def _ranges(etc: Path) -> tuple[tuple[int, int], tuple[int, int]] | None:
    """Return the caller's subordinate uid and gid ranges; ``None`` lacking either."""
    uids = subordinate_ids(etc / "subuid")
    gids = subordinate_ids(etc / "subgid")
    return None if uids is None or gids is None else (uids, gids)


def _mounts(spec: Spec) -> list[tuple[Path, Path]]:
    """Return each of ``spec``'s images and where it is mounted, topmost first."""
    return [
        (image, spec.upper.parent / f"image{i}") for i, image in enumerate(spec.images)
    ]


def _setup_script(spec: Spec, *, binds: Sequence[Bind], ready: Path) -> str:
    """Return the script that builds the sandbox in its namespaces, then runs it."""
    root = spec.root
    dev = root / "dev"
    q = shlex.quote
    points = [point for _, point in _mounts(spec)]
    lower = ":".join(str(layer) for layer in [*spec.layers, *points])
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
        f"hostname {q(spec.name)}",
    ]
    for bind in binds:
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
    lines.append(f"touch {q(str(ready))}")
    lines.append(f'PATH="$image_path" exec {enter} {shlex.join(spec.argv)}')
    return "\n".join(lines) + "\n"
