"""Pack a task's images into squashfs files: the only step that uses Docker.

Each image -- every service's and the verifier's -- is built (from its
Dockerfile) or pulled (by reference), exported as a flat filesystem, and packed
into one squashfs file; its Docker config (environment, working directory,
entrypoint, command, user) is kept beside it as JSON. A task's build patches
are made on a copy of its package before any of its images build. Packing an
image there already is skipped, so a rerun resumes.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, TypedDict

import os
import shutil

from treekle import json_loads

from sagent.scripts.terminalbench.process import Command


if TYPE_CHECKING:
    from pathlib import Path

    from sagent.scripts.terminalbench.process import Runner
    from sagent.scripts.terminalbench.task import Image, Task


__all__ = ["Config", "build", "config", "image_files"]


@dataclass(frozen=True, slots=True, kw_only=True)
class Config:
    """What Docker would set up for a process in the image."""

    env: dict[str, str]
    workdir: str
    entrypoint: tuple[str, ...]
    cmd: tuple[str, ...]


def image_files(task: Task, name: str, *, root: Path) -> tuple[Path, Path]:
    """Return where an image of ``task`` and its config are kept under ``root``.

    Args:
      task: Whose image.
      name: A service, ``main`` for the agent's, or ``verifier``.
      root: The images' directory.

    Returns:
      squashfs: ``<suite>/<task>@<digest>[+<patch>...][.<name>].sqsh``, with no
        ``.<name>`` for ``main``.
      config: The same name, ending ``.json``.

    """
    patched = "".join(f"+{p.name}" for p in task.patches)
    suffix = "" if name == "main" else f".{name}"
    stem = f"{task.name}@{task.digest}{patched}{suffix}"
    folder = root / task.suite
    return folder / f"{stem}.sqsh", folder / f"{stem}.json"


def build(task: Task, *, root: Path, run: Runner) -> None:
    """Pack every image of ``task`` under ``root``, unless already packed.

    The task's package goes beside them, at ``<suite>/<task>/<digest>/`` as in
    Harbor's cache, so ``root`` alone is what a host needs to run the task. A
    Docker image this call built or pulled is removed once packed; one there
    before is kept.

    Args:
      task: Whose images.
      root: The images' directory.
      run: What runs Docker and mksquashfs.

    Raises:
      RuntimeError: A Docker or mksquashfs step failed; its log is beside the
        image. Or a patch's text is not in its file exactly once.

    """
    folder = root / task.suite
    folder.mkdir(parents=True, exist_ok=True)
    patched = folder / f".{task.name}@{task.digest}.patched"
    shutil.rmtree(patched, ignore_errors=True)
    try:
        if task.patches:
            _ = shutil.copytree(task.root, patched, symlinks=True)
            for patch in task.patches:
                edited = patched / patch.file
                text = edited.read_bytes().decode()
                if text.count(patch.old) != 1:
                    raise RuntimeError(
                        f"patch {patch.name}: its text is in {patch.file}"
                        f" {text.count(patch.old)} times, not once",
                    )
                _ = edited.write_bytes(text.replace(patch.old, patch.new).encode())
        source = patched if task.patches else task.root
        images = [(s.name, s.image) for s in task.services]
        for name, image in [*images, ("verifier", task.verifier)]:
            _build(task, name, image, source=source, root=root, run=run)
    finally:
        shutil.rmtree(patched, ignore_errors=True)
    package = folder / task.name / task.digest
    if not package.exists():
        partial = package.with_name(f"{package.name}.partial")
        shutil.rmtree(partial, ignore_errors=True)
        _ = shutil.copytree(task.root, partial)
        _ = partial.rename(package)


def config(path: Path) -> Config:
    """Return the image config ``build`` kept at ``path``.

    Args:
      path: Docker's ``.Config`` of the image, as JSON.

    Returns:
      config: Its environment, working directory, entrypoint and command.
        The environment has what Docker adds to a root process's when the
        image leaves it out: ``HOME`` and ``PATH``.

    Raises:
      ValueError: The JSON is not a Docker config.

    """
    found = json_loads(path.read_bytes().decode(), _DockerConfig)
    pairs = (e.partition("=") for e in found.get("Env") or [])
    docker = {
        "HOME": "/root",
        "PATH": "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
    }
    return Config(
        env=docker | {name: value for name, _, value in pairs},
        workdir=found.get("WorkingDir") or "/",
        entrypoint=tuple(found.get("Entrypoint") or ()),
        cmd=tuple(found.get("Cmd") or ()),
    )


class _DockerConfig(TypedDict, total=False):
    Env: list[str] | None
    WorkingDir: str
    Entrypoint: list[str] | None
    Cmd: list[str] | None


def _build(
    task: Task,
    name: str,
    image: Image,
    *,
    source: Path,
    root: Path,
    run: Runner,
) -> None:
    """Pack one image, built in ``source``, the task's package or its patched copy."""
    squashfs, kept = image_files(task, name, root=root)
    if squashfs.exists() and kept.exists():
        return
    log = squashfs.with_suffix(".log")
    patched = "".join(f"-{p.name}" for p in task.patches)
    tag = (
        image.reference or f"tb-sandbox/{task.name}:{name}-{task.digest[:12]}{patched}"
    )
    where = squashfs.parent

    def must(argv: list[str], output: Path = log) -> None:
        if run(Command(argv=argv, cwd=where, output=output)).code != 0:
            raise RuntimeError(f"{argv[0]} {argv[1]} failed for {tag}; see {output}")

    inspect = ["docker", "image", "inspect", tag]
    present = run(Command(argv=inspect, cwd=where, output=log)).code == 0
    if not present:
        if image.context is None:
            must(["docker", "pull", tag])
        else:
            context = source / image.context.relative_to(task.root)
            dockerfile = context / (image.dockerfile or "Dockerfile")
            # Lean's mathlib cache opens thousands of files at once; dockerd's default
            # limit fails its `lake exe cache get`.
            must(
                [
                    *("docker", "build", "--ulimit", "nofile=1048576:1048576"),
                    *("--file", str(dockerfile), "--tag", tag, str(context)),
                ],
            )
    container = f"tb-sandbox-{os.getpid()}-{name}-{task.digest[:12]}"
    partial = squashfs.with_name(f"{squashfs.name}.partial")
    try:
        kept.unlink(missing_ok=True)
        must(["docker", "image", "inspect", "--format", "{{json .Config}}", tag], kept)
        # `true` is never run; it lets an image with no CMD be created.
        must(["docker", "create", "--name", container, tag, "true"])
        try:
            must(
                [
                    "bash",
                    "-c",
                    (
                        'set -o pipefail; docker export "$0"'
                        ' | mksquashfs - "$1" -tar -noappend -quiet -comp zstd'
                    ),
                    container,
                    str(partial),
                ],
            )
        finally:
            _ = run(Command(argv=["docker", "rm", container], cwd=where, output=log))
        _ = partial.rename(squashfs)
    finally:
        partial.unlink(missing_ok=True)
        if not present:
            _ = run(Command(argv=["docker", "rmi", tag], cwd=where, output=log))
