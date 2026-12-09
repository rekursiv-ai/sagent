"""Tests for reading Harbor task packages."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from sagent.scripts.terminalbench.task import Image, Task, load, tasks


if TYPE_CHECKING:
    from pathlib import Path


_BUILT = """
artifacts = ["/root/results/summary.json", "/root/out"]

[verifier]
environment_mode = "separate"
timeout_sec = 300

[verifier.environment]
network_mode = "no-network"

[agent]
timeout_sec = 28800.0

[environment]
network_mode = "public"
cpus = 4
"""

_PREBUILT = """
[verifier]
environment_mode = "separate"
[verifier.environment]
docker_image = "harbor/x:verifier@sha256:aa"
cpus = 1.5
[environment]
docker_image = "harbor/x:environment@sha256:bb"
allow_internet = false
"""


def _package(
    root: Path,
    toml: str,
    *,
    name: str = "demo",
    digest: str = "ab12",
    files: tuple[str, ...] = ("environment/Dockerfile", "tests/Dockerfile"),
) -> Path:
    package = root / name / digest
    for relative in ("instruction.md", *files):
        (package / relative).parent.mkdir(parents=True, exist_ok=True)
        _ = (package / relative).write_text(
            "Do it.\n" if relative == "instruction.md" else "",
        )
    _ = (package / "task.toml").write_text(toml)
    return package


def test_load_reads_a_built_task(tmp_path: Path) -> None:
    package = _package(tmp_path, _BUILT)
    assert load(package, suite="tbs") == Task(
        suite="tbs",
        name="demo",
        digest="ab12",
        root=package,
        instruction="Do it.\n",
        environment=Image(context=package / "environment"),
        verifier=Image(context=package / "tests"),
        agent_timeout_sec=28800.0,
        agent_network=True,
        verifier_timeout_sec=300.0,
        verifier_network=False,
        verifier_env={},
        artifacts=("/root/results/summary.json", "/root/out"),
        unsupported="",
        agent_cpus=4,
        verifier_cpus=0,
    )


def test_load_reads_prebuilt_images_and_allow_internet(tmp_path: Path) -> None:
    task = load(_package(tmp_path, _PREBUILT, files=()), suite="tb")
    assert task.environment == Image(reference="harbor/x:environment@sha256:bb")
    assert task.verifier == Image(reference="harbor/x:verifier@sha256:aa")
    assert (task.agent_cpus, task.verifier_cpus) == (0, 2)
    # The verifier's own environment table, not the agent's, sets its network.
    assert (task.agent_network, task.verifier_network) == (False, True)
    assert (task.agent_timeout_sec, task.verifier_timeout_sec) == (float("inf"), 600.0)


@pytest.mark.parametrize(
    ("toml", "files", "reason"),
    [
        (_BUILT, ("environment/docker-compose.yaml",), "multi-container"),
        (_BUILT + "gpus = 1\n", (), "needs a GPU"),
        (_BUILT.replace("[agent]", '[agent]\nuser = "agent"'), (), "runs as agent"),
        (
            _BUILT + "[environment.healthcheck]\ncommand = 'true'\n",
            (),
            "waits on a healthcheck",
        ),
        ("[environment]\n", ("environment/Dockerfile",), "shared verifier"),
        (
            'artifacts = [{source = "/x"}]\n' + _BUILT[_BUILT.index("[verifier]") :],
            (),
            "artifact",
        ),
    ],
)
def test_load_names_why_a_task_is_unsupported(
    tmp_path: Path,
    toml: str,
    files: tuple[str, ...],
    reason: str,
) -> None:
    task = load(
        _package(
            tmp_path,
            toml,
            files=("environment/Dockerfile", "tests/Dockerfile", *files),
        ),
        suite="tbs",
    )
    assert reason in task.unsupported


def test_load_prefers_a_phase_network_over_its_image(tmp_path: Path) -> None:
    toml = _BUILT.replace("[agent]", '[agent]\nnetwork_mode = "no-network"')
    toml = toml.replace(
        "timeout_sec = 300",
        'timeout_sec = 300\nnetwork_mode = "public"',
    )
    task = load(_package(tmp_path, toml), suite="tbs")
    assert (task.agent_network, task.verifier_network) == (False, True)


def test_load_needs_a_verifier_image(tmp_path: Path) -> None:
    task = load(
        _package(tmp_path, _BUILT, files=("environment/Dockerfile",)),
        suite="tbs",
    )
    assert task.unsupported == "verifier image without tests/Dockerfile"


def test_tasks_skips_a_package_left_partial(tmp_path: Path) -> None:
    _ = _package(tmp_path, _BUILT)
    _ = _package(tmp_path, _BUILT, digest="ab12.partial")
    _ = _package(tmp_path, _BUILT, name="copying", digest="cd34.partial")
    (tmp_path / "empty").mkdir()
    assert [(t.suite, t.digest) for t in tasks(tmp_path, suite="tbs")] == [
        ("tbs", "ab12"),
    ]


def test_tasks_lists_each_package_once_in_name_order(tmp_path: Path) -> None:
    _ = _package(tmp_path, _BUILT, name="b")
    _ = _package(tmp_path, _BUILT, name="a")
    assert [t.name for t in tasks(tmp_path, suite="tbs")] == ["a", "b"]


def test_tasks_rejects_a_task_with_two_packages(tmp_path: Path) -> None:
    _ = _package(tmp_path, _BUILT, digest="one")
    _ = _package(tmp_path, _BUILT, digest="two")
    with pytest.raises(ValueError, match="demo has 2 packages"):
        _ = tasks(tmp_path, suite="tbs")


if __name__ == "__main__":
    from sagent.lib.testing.runner import test_main

    test_main(__file__)
