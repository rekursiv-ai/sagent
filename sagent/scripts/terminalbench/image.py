"""Pack a task's images into squashfs files: the only step that uses Docker.

Each image is built (from its Dockerfile) or pulled (by reference), exported as
a flat filesystem, and packed into one squashfs file; its Docker config
(environment, working directory, entrypoint, user) is kept beside it as JSON.
Packing an image there already is skipped, so a rerun resumes.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, TypedDict

import os
import shutil

from treekle import json_loads

from sagent.scripts.terminalbench.process import Command


if TYPE_CHECKING:
    from pathlib import Path

    from sagent.scripts.terminalbench.process import Runner
    from sagent.scripts.terminalbench.task import Task


__all__ = ["Config", "Side", "build", "config", "image_files"]

type Side = Literal["environment", "verifier"]


@dataclass(frozen=True, slots=True, kw_only=True)
class Config:
    """What Docker would set up for a process in the image."""

    env: dict[str, str]
    workdir: str
    entrypoint: tuple[str, ...]
    user: str


def image_files(task: Task, side: Side, *, root: Path) -> tuple[Path, Path]:
    """Return where ``task``'s ``side`` image and its config are kept under ``root``.

    Args:
      task: Whose image.
      side: The agent's ``environment`` image, or the ``verifier``'s.
      root: The images' directory.

    Returns:
      squashfs: ``<suite>/<task>@<digest>.sqsh``, or ``...@<digest>.verifier.sqsh``.
      config: The same name, ending ``.json``.

    """
    suffix = {"environment": "", "verifier": ".verifier"}[side]
    stem = f"{task.name}@{task.digest}{suffix}"
    folder = root / task.suite
    return folder / f"{stem}.sqsh", folder / f"{stem}.json"


def build(task: Task, *, root: Path, run: Runner) -> None:
    """Pack both of ``task``'s images under ``root``, unless already packed.

    The task's package goes beside them, at ``<suite>/<task>/<digest>/`` as in
    Harbor's cache, so ``root`` alone is what a host needs to run the task. A
    Docker image this call built or pulled is removed once packed; one there
    before is kept.

    Args:
      task: Whose images.
      root: The images' directory.
      run: What runs Docker and mksquashfs.

    Raises:
      RuntimeError: A Docker or mksquashfs step failed; its log is beside the image.

    """
    for side in ("environment", "verifier"):
        _build(task, side, root=root, run=run)
    package = root / task.suite / task.name / task.digest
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
      config: Its environment, working directory, entrypoint and user. The
        environment has what Docker adds to a root process's when the image
        leaves it out: ``HOME`` and ``PATH``.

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
        user=found.get("User") or "",
    )


class _DockerConfig(TypedDict, total=False):
    Env: list[str] | None
    WorkingDir: str
    Entrypoint: list[str] | None
    User: str


def _build(task: Task, side: Side, *, root: Path, run: Runner) -> None:
    squashfs, kept = image_files(task, side, root=root)
    if squashfs.exists() and kept.exists():
        return
    squashfs.parent.mkdir(parents=True, exist_ok=True)
    log = squashfs.with_suffix(".log")
    image = task.environment if side == "environment" else task.verifier
    tag = image.reference or f"tb-sandbox/{task.name}:{side}-{task.digest[:12]}"
    where = squashfs.parent

    def must(argv: list[str], output: Path = log) -> None:
        if run(Command(argv=argv, cwd=where, output=output)).code != 0:
            raise RuntimeError(f"{argv[0]} {argv[1]} failed for {tag}; see {output}")

    inspect = ["docker", "image", "inspect", tag]
    present = run(Command(argv=inspect, cwd=where, output=log)).code == 0
    if not present:
        # Lean's mathlib cache opens thousands of files at once; dockerd's default
        # limit fails its `lake exe cache get`.
        build = ["docker", "build", "--ulimit", "nofile=1048576:1048576"]
        must(
            [*build, "--tag", tag, str(image.context)]
            if image.context is not None
            else ["docker", "pull", tag],
        )
    name = f"tb-sandbox-{os.getpid()}-{side}-{task.digest[:12]}"
    partial = squashfs.with_name(f"{squashfs.name}.partial")
    try:
        kept.unlink(missing_ok=True)
        must(["docker", "image", "inspect", "--format", "{{json .Config}}", tag], kept)
        # `true` is never run; it lets an image with no CMD be created.
        must(["docker", "create", "--name", name, tag, "true"])
        try:
            must(
                [
                    "bash",
                    "-c",
                    (
                        'set -o pipefail; docker export "$0"'
                        ' | mksquashfs - "$1" -tar -noappend -quiet -comp zstd'
                    ),
                    name,
                    str(partial),
                ],
            )
        finally:
            _ = run(Command(argv=["docker", "rm", name], cwd=where, output=log))
        _ = partial.rename(squashfs)
    finally:
        partial.unlink(missing_ok=True)
        if not present:
            _ = run(Command(argv=["docker", "rmi", tag], cwd=where, output=log))
