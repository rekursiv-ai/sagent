"""Tests for packing task images, with Docker faked."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

import os

import pytest

from sagent.scripts.terminalbench.image import Config, build, config, image_files
from sagent.scripts.terminalbench.process import Exit
from sagent.scripts.terminalbench.task import Image, Task


if TYPE_CHECKING:
    from sagent.scripts.terminalbench.process import Command


_CONFIG = (
    '{"Env":["PATH=/usr/bin","A=b=c"],"WorkingDir":"/app","Entrypoint":null,"User":""}'
)


@dataclass(slots=True, kw_only=True)
class _Docker:
    """Answer Docker's commands as a host with ``images`` would."""

    images: set[str] = field(default_factory=set)
    fail: str = ""
    calls: list[list[str]] = field(default_factory=list)
    places: set[tuple[Path, Path | None]] = field(default_factory=set)

    def __call__(self, command: Command) -> Exit:
        argv = list(command.argv)
        self.calls.append(argv)
        self.places.add((command.cwd, command.output))
        if self.fail and self.fail in " ".join(argv):
            return Exit(code=1)
        if argv[:3] == ["docker", "image", "inspect"] and argv[3] != "--format":
            return Exit(code=0 if argv[3] in self.images else 1)
        if "--format" in argv and command.output is not None:
            _ = command.output.write_text(_CONFIG)
        if argv[0] == "bash":
            _ = Path(argv[-1]).write_bytes(b"hsqs")
        return Exit(code=0)


def _task(tmp_path: Path, *, environment: Image) -> Task:
    package = tmp_path / "harbor" / "demo" / "0123456789abcdef"
    package.mkdir(parents=True, exist_ok=True)
    _ = (package / "task.toml").write_text("[environment]\n")
    return Task(
        suite="tbs",
        name="demo",
        digest="0123456789abcdef",
        root=package,
        instruction="",
        environment=environment,
        verifier=Image(reference="v@sha256:1"),
        agent_timeout_sec=60.0,
        agent_network=True,
        verifier_timeout_sec=60.0,
        verifier_network=False,
        verifier_env={},
        artifacts=(),
        unsupported="",
    )


def test_build_packs_both_images_and_removes_what_it_fetched(tmp_path: Path) -> None:
    task = _task(tmp_path, environment=Image(context=tmp_path / "environment"))
    docker = _Docker(images={"v@sha256:1"})
    build(task, root=tmp_path / "out", run=docker)
    squashfs, kept = image_files(task, "environment", root=tmp_path / "out")
    assert squashfs == tmp_path / "out" / "tbs" / "demo@0123456789abcdef.sqsh"
    assert (squashfs.read_bytes(), kept.read_text()) == (b"hsqs", _CONFIG)
    assert image_files(task, "verifier", root=tmp_path / "out")[0].exists()
    copied = tmp_path / "out" / "tbs" / "demo" / "0123456789abcdef" / "task.toml"
    assert copied.read_text() == "[environment]\n"
    assert not copied.parent.with_name("0123456789abcdef.partial").exists()
    tag = "tb-sandbox/demo:environment-0123456789ab"
    folder = tmp_path / "out" / "tbs"
    name = f"tb-sandbox-{os.getpid()}-%s-0123456789ab"
    export = (
        'set -o pipefail; docker export "$0"'
        ' | mksquashfs - "$1" -tar -noappend -quiet -comp zstd'
    )

    def packed(image: str, side: str, sqsh: Path) -> list[list[str]]:
        return [
            ["docker", "image", "inspect", "--format", "{{json .Config}}", image],
            ["docker", "create", "--name", name % side, image, "true"],
            ["bash", "-c", export, name % side, f"{sqsh}.partial"],
            ["docker", "rm", name % side],
        ]

    verifier = image_files(task, "verifier", root=tmp_path / "out")[0]
    assert docker.calls == [
        ["docker", "image", "inspect", tag],
        [
            *("docker", "build", "--ulimit", "nofile=1048576:1048576"),
            *("--tag", tag, str(tmp_path / "environment")),
        ],
        *packed(tag, "environment", squashfs),
        ["docker", "rmi", tag],
        ["docker", "image", "inspect", "v@sha256:1"],
        *packed("v@sha256:1", "verifier", verifier),
    ]
    logs = {
        folder / "demo@0123456789abcdef.log",
        folder / "demo@0123456789abcdef.verifier.log",
    }
    assert {cwd for cwd, _ in docker.places} == {folder}
    written = logs | {kept, verifier.with_suffix(".json")}
    assert {out for _, out in docker.places} == written


def test_build_repacks_an_image_missing_its_config(tmp_path: Path) -> None:
    task = _task(tmp_path, environment=Image(reference="e@sha256:2"))
    for side in ("environment", "verifier"):
        squashfs, _ = image_files(task, side, root=tmp_path)
        squashfs.parent.mkdir(parents=True, exist_ok=True)
        _ = squashfs.write_text("")
    docker = _Docker(images={"e@sha256:2", "v@sha256:1"})
    build(task, root=tmp_path, run=docker)
    assert image_files(task, "environment", root=tmp_path)[0].read_bytes() == b"hsqs"


def test_build_skips_an_image_already_packed(tmp_path: Path) -> None:
    task = _task(tmp_path, environment=Image(reference="e@sha256:2"))
    for side in ("environment", "verifier"):
        for path in image_files(task, side, root=tmp_path):
            path.parent.mkdir(parents=True, exist_ok=True)
            _ = path.write_text("")
    package = tmp_path / "tbs" / "demo" / "0123456789abcdef"
    package.mkdir(parents=True)
    docker = _Docker()
    build(task, root=tmp_path, run=docker)
    assert docker.calls == []
    assert list(package.iterdir()) == []


def test_build_pulls_a_reference_and_cleans_up_after_a_failed_export(
    tmp_path: Path,
) -> None:
    task = _task(tmp_path, environment=Image(reference="e@sha256:2"))
    docker = _Docker(fail="mksquashfs")
    with pytest.raises(RuntimeError, match="bash -c failed for e@sha256:2"):
        build(task, root=tmp_path, run=docker)
    assert ["docker", "pull", "e@sha256:2"] in docker.calls
    assert docker.calls[-2][:2] == ["docker", "rm"]
    assert docker.calls[-1] == ["docker", "rmi", "e@sha256:2"]
    assert list((tmp_path / "tbs").glob("*.sqsh*")) == []


def test_config_reads_env_workdir_and_entrypoint(tmp_path: Path) -> None:
    path = tmp_path / "c.json"
    _ = path.write_text(_CONFIG)
    assert config(path) == Config(
        env={"HOME": "/root", "PATH": "/usr/bin", "A": "b=c"},
        workdir="/app",
        entrypoint=(),
        user="",
    )


def test_config_gives_docker_s_home_and_path(tmp_path: Path) -> None:
    path = tmp_path / "c.json"
    _ = path.write_text('{"Env":null,"WorkingDir":"","Entrypoint":["/init"]}')
    assert config(path) == Config(
        env={
            "HOME": "/root",
            "PATH": "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
        },
        workdir="/",
        entrypoint=("/init",),
        user="",
    )


if __name__ == "__main__":
    from sagent.lib.testing.runner import test_main

    test_main(__file__)
