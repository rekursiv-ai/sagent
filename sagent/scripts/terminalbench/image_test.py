"""Tests for packing task images, with Docker faked."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING

import os

import pytest

from sagent.scripts.terminalbench.image import Config, build, config, image_files
from sagent.scripts.terminalbench.process import Exit
from sagent.scripts.terminalbench.task import Image, Patch, Service, Task


if TYPE_CHECKING:
    from sagent.scripts.terminalbench.process import Command


_CONFIG = (
    '{"Env":["PATH=/usr/bin","A=b=c"],"WorkingDir":"/app","Entrypoint":null,'
    '"Cmd":["serve"],"User":""}'
)


@dataclass(slots=True, kw_only=True)
class _Docker:
    """Answer Docker's commands as a host with ``images`` would."""

    images: set[str] = field(default_factory=set)
    fail: str = ""
    calls: list[list[str]] = field(default_factory=list)
    places: set[tuple[Path, Path | None]] = field(default_factory=set)
    built: dict[str, str] = field(default_factory=dict)

    def __call__(self, command: Command) -> Exit:
        argv = list(command.argv)
        self.calls.append(argv)
        self.places.add((command.cwd, command.output))
        if self.fail and self.fail in " ".join(argv):
            return Exit(code=1)
        if argv[:3] == ["docker", "image", "inspect"] and argv[3] != "--format":
            return Exit(code=0 if argv[3] in self.images else 1)
        if argv[:2] == ["docker", "build"]:
            dockerfile = Path(argv[argv.index("--file") + 1])
            self.built[argv[argv.index("--tag") + 1]] = dockerfile.read_text()
        if "--format" in argv and command.output is not None:
            _ = command.output.write_text(_CONFIG)
        if argv[0] == "bash":
            _ = Path(argv[-1]).write_bytes(b"hsqs")
        return Exit(code=0)


def _task(tmp_path: Path, *, environment: Image) -> Task:
    package = tmp_path / "harbor" / "demo" / "0123456789abcdef"
    (package / "environment").mkdir(parents=True, exist_ok=True)
    _ = (package / "task.toml").write_text("[environment]\n")
    _ = (package / "environment" / "Dockerfile").write_text("RUN pip install a\n")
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
        services=(Service(name="main", image=environment),),
    )


def test_image_files_name_each_image_of_a_task(tmp_path: Path) -> None:
    task = _task(tmp_path, environment=Image(reference="e"))
    folder = tmp_path / "tbs"
    assert image_files(task, "main", root=tmp_path) == (
        folder / "demo@0123456789abcdef.sqsh",
        folder / "demo@0123456789abcdef.json",
    )
    assert image_files(task, "verifier", root=tmp_path)[0] == (
        folder / "demo@0123456789abcdef.verifier.sqsh"
    )
    patched = replace(task, patches=(Patch(name="p", file="f", old="a", new="b"),))
    assert image_files(patched, "db", root=tmp_path)[1] == (
        folder / "demo@0123456789abcdef+p.db.json"
    )


def test_build_packs_both_images_and_removes_what_it_fetched(tmp_path: Path) -> None:
    task = _task(
        tmp_path,
        environment=Image(
            context=tmp_path / "harbor" / "demo" / "0123456789abcdef" / "environment",
        ),
    )
    docker = _Docker(images={"v@sha256:1"})
    build(task, root=tmp_path / "out", run=docker)
    squashfs, kept = image_files(task, "main", root=tmp_path / "out")
    assert squashfs == tmp_path / "out" / "tbs" / "demo@0123456789abcdef.sqsh"
    assert (squashfs.read_bytes(), kept.read_text()) == (b"hsqs", _CONFIG)
    assert image_files(task, "verifier", root=tmp_path / "out")[0].exists()
    copied = tmp_path / "out" / "tbs" / "demo" / "0123456789abcdef" / "task.toml"
    assert copied.read_text() == "[environment]\n"
    assert not copied.parent.with_name("0123456789abcdef.partial").exists()
    tag = "tb-sandbox/demo:main-0123456789ab"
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
    assert task.environment.context is not None
    assert docker.calls == [
        ["docker", "image", "inspect", tag],
        [
            *("docker", "build", "--ulimit", "nofile=1048576:1048576"),
            *("--file", str(task.environment.context / "Dockerfile")),
            *("--tag", tag, str(task.environment.context)),
        ],
        *packed(tag, "main", squashfs),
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


def test_build_packs_every_service_and_builds_patched_copies(tmp_path: Path) -> None:
    task = _task(tmp_path, environment=Image(reference="e@sha256:2"))
    context = task.root / "environment"
    (context / "seed").mkdir()
    _ = (context / "seed" / "Dockerfile").write_text("FROM x\nRUN pip install a\n")
    task = replace(
        task,
        services=(
            *task.services,
            Service(
                name="seed",
                image=Image(context=context, dockerfile="seed/Dockerfile"),
            ),
            Service(name="db", image=Image(reference="d@sha256:3")),
        ),
        patches=(
            Patch(
                name="pin",
                file="environment/seed/Dockerfile",
                old="pip install a",
                new="pip install b",
            ),
        ),
    )
    docker = _Docker(images={"e@sha256:2", "d@sha256:3", "v@sha256:1"})
    build(task, root=tmp_path, run=docker)
    for name in ("main", "seed", "db", "verifier"):
        assert image_files(task, name, root=tmp_path)[0].read_bytes() == b"hsqs"
    assert docker.built == {
        "tb-sandbox/demo:seed-0123456789ab-pin": "FROM x\nRUN pip install b\n",
    }
    # The package itself is left as Harbor wrote it, and the copy goes.
    assert (
        context / "seed" / "Dockerfile"
    ).read_text() == "FROM x\nRUN pip install a\n"
    assert list((tmp_path / "tbs").glob(".*")) == []


@pytest.mark.parametrize("old", ["absent", "a"])
def test_build_refuses_a_patch_not_found_exactly_once(tmp_path: Path, old: str) -> None:
    task = _task(tmp_path, environment=Image(reference="e@sha256:2"))
    _ = (task.root / "environment" / "Dockerfile").write_text("a a")
    task = replace(
        task,
        patches=(Patch(name="pin", file="environment/Dockerfile", old=old, new="b"),),
    )
    times = "a a".count(old)
    with pytest.raises(
        RuntimeError,
        match=f"is in environment/Dockerfile {times} times",
    ):
        build(task, root=tmp_path, run=_Docker())
    assert list((tmp_path / "tbs").glob(".*")) == []


def test_build_repacks_an_image_missing_its_config(tmp_path: Path) -> None:
    task = _task(tmp_path, environment=Image(reference="e@sha256:2"))
    for side in ("main", "verifier"):
        squashfs, _ = image_files(task, side, root=tmp_path)
        squashfs.parent.mkdir(parents=True, exist_ok=True)
        _ = squashfs.write_text("")
    docker = _Docker(images={"e@sha256:2", "v@sha256:1"})
    build(task, root=tmp_path, run=docker)
    assert image_files(task, "main", root=tmp_path)[0].read_bytes() == b"hsqs"


def test_build_skips_an_image_already_packed(tmp_path: Path) -> None:
    task = _task(tmp_path, environment=Image(reference="e@sha256:2"))
    for side in ("main", "verifier"):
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


def test_config_reads_env_workdir_entrypoint_and_command(tmp_path: Path) -> None:
    path = tmp_path / "c.json"
    _ = path.write_text(_CONFIG)
    assert config(path) == Config(
        env={"HOME": "/root", "PATH": "/usr/bin", "A": "b=c"},
        workdir="/app",
        entrypoint=(),
        cmd=("serve",),
    )


def test_config_refuses_json_that_is_no_docker_config(tmp_path: Path) -> None:
    path = tmp_path / "c.json"
    _ = path.write_text('{"Env":"PATH=/usr/bin"}')
    with pytest.raises(ValueError, match="Env"):
        _ = config(path)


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
        cmd=(),
    )


if __name__ == "__main__":
    from sagent.lib.testing.runner import test_main

    test_main(__file__)
