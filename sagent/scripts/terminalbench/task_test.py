"""Tests for reading Harbor task packages."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from sagent.scripts.terminalbench.task import (
    Artifact,
    Healthcheck,
    Hook,
    Image,
    Patch,
    Service,
    Task,
    load,
    tasks,
)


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
[verifier.environment.healthcheck]
command = "true"
[environment]
docker_image = "harbor/x:environment@sha256:bb"
allow_internet = false
"""

_COMPOSE = """
services:
  main:
    image: ignored
    depends_on:
      db: {condition: service_healthy}
      seed: {condition: service_completed_successfully}
      plain: {}
    environment:
    - DB_HOST=db
    - EMPTY
    healthcheck:
      test: ["CMD-SHELL", "for p in 1 2; do echo $$p; done"]
      interval: 1m30s
      retries: 9
    working_dir: /srv
  db:
    image: postgres@sha256:1
    command: postgres -c max_connections=5
    environment:
      PORT: 5432
      FLAG: true
      NAME: Value
      UNSET:
    healthcheck:
      test: ["CMD", "pg_isready"]
      timeout: 500ms
      start_period: 2s
      start_interval: 1s
    cpus: 1.5
    cap_add: [SYS_PTRACE]
    expose: ["5432"]
    networks: [task]
  seed:
    build:
      context: ${CONTEXT_DIR}
      dockerfile: seed/Dockerfile
    depends_on: [db]
    healthcheck:
      test: [NONE]
    cpus: ${CPUS:-9}
  plain:
    build: plain
    healthcheck:
      test: curl -f localhost
  quiet:
    image: o
    healthcheck:
      test: ["CMD", "true"]
      disable: true
  bare:
    command: [serve]
    healthcheck:
      interval: 5s
  nested:
    build:
      dockerfile: x/Dockerfile
networks:
  task: {internal: true}
"""


def _package(
    root: Path,
    toml: str,
    *,
    name: str = "demo",
    digest: str = "ab12",
    files: tuple[str, ...] = ("environment/Dockerfile", "tests/Dockerfile"),
    compose: str = "",
) -> Path:
    package = root / name / digest
    for relative in ("instruction.md", *files):
        (package / relative).parent.mkdir(parents=True, exist_ok=True)
        _ = (package / relative).write_text(
            "Do it.\n" if relative == "instruction.md" else "",
        )
    _ = (package / "task.toml").write_text(toml)
    if compose:
        _ = (package / "environment" / "docker-compose.yaml").write_text(compose)
    return package


def _no_patches(root: Path) -> Path:
    path = root / "patches.toml"
    _ = path.write_text("")
    return path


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
        artifacts=(
            Artifact(source="/root/results/summary.json"),
            Artifact(source="/root/out"),
        ),
        unsupported="",
        services=(
            Service(
                name="main",
                image=Image(context=package / "environment"),
                command=("sh", "-c", "sleep infinity"),
                cpus=4,
            ),
        ),
        verifier_cpus=0,
    )


def test_load_reads_prebuilt_images_and_allow_internet(tmp_path: Path) -> None:
    task = load(_package(tmp_path, _PREBUILT, files=()), suite="tb")
    assert task.environment == Image(reference="harbor/x:environment@sha256:bb")
    assert task.service("main").image == task.environment
    assert task.verifier == Image(reference="harbor/x:verifier@sha256:aa")
    assert (task.service("main").cpus, task.verifier_cpus) == (0, 2)
    # The verifier's own environment table, not the agent's, sets its network.
    assert (task.agent_network, task.verifier_network) == (False, True)
    assert (task.agent_timeout_sec, task.verifier_timeout_sec) == (float("inf"), 600.0)
    # Harbor runs no healthcheck for a separate verifier, so neither does the sandbox.
    assert (task.unsupported, task.healthcheck) == ("", None)


def test_load_reads_main_s_healthcheck_env_and_hooks(tmp_path: Path) -> None:
    toml = _BUILT + (
        '[environment.env]\nURL = "http://sim:1"\n'
        "[environment.healthcheck]\ncommand = 'test -f /ready'\nretries = 30\n"
        "start_period_sec = 120.0\n"
        '[[verifier.collect]]\nservice = "db"\ncommand = "dump"\ntimeout_sec = 9\n'
        '[[verifier.collect]]\ncommand = "diff"\n'
    )
    task = load(
        _package(tmp_path, toml, compose="services:\n  db:\n    image: d\n"),
        suite="tbs",
    )
    assert task.healthcheck == Healthcheck(
        argv=("bash", "-c", "test -f /ready"),
        interval_sec=5.0,
        retries=30,
        start_period_sec=120.0,
    )
    assert task.service("main").env == {"URL": "http://sim:1"}
    assert task.hooks == (
        Hook(command="dump", service="db", timeout_sec=9.0),
        Hook(command="diff"),
    )


def test_load_reads_a_compose_file_as_docker_compose_does(tmp_path: Path) -> None:
    package = _package(tmp_path, _BUILT, compose=_COMPOSE)
    task = load(package, suite="tbs")
    assert task.unsupported == ""
    names = ["main", "db", "seed", "plain", "quiet", "bare", "nested"]
    assert [s.name for s in task.services] == names
    main, db, seed, plain, quiet, bare, nested = task.services
    assert quiet.healthcheck is None
    # A service names its image or builds one, here in the compose file's directory.
    assert bare == Service(name="bare", image=Image(), command=("serve",))
    assert nested.image == Image(
        context=package / "environment",
        dockerfile="x/Dockerfile",
    )
    # Main keeps the task's image, command and CPUs; the compose file adds the rest.
    assert main == Service(
        name="main",
        image=Image(context=package / "environment"),
        command=("sh", "-c", "sleep infinity"),
        env={"DB_HOST": "db", "EMPTY": ""},
        workdir="/srv",
        healthcheck=Healthcheck(
            argv=("/bin/sh", "-c", "for p in 1 2; do echo $p; done"),
            interval_sec=90.0,
            retries=9,
        ),
        after={
            "db": "service_healthy",
            "seed": "service_completed_successfully",
            "plain": "service_started",
        },
        cpus=4,
    )
    assert db == Service(
        name="db",
        image=Image(reference="postgres@sha256:1"),
        command=("postgres", "-c", "max_connections=5"),
        env={"PORT": "5432", "FLAG": "true", "NAME": "Value", "UNSET": ""},
        healthcheck=Healthcheck(
            argv=("pg_isready",),
            timeout_sec=0.5,
            start_period_sec=2.0,
            start_interval_sec=1.0,
        ),
        cpus=2,
    )
    environment = package / "environment"
    assert (seed.image, seed.healthcheck, seed.after, seed.cpus) == (
        Image(context=environment, dockerfile="seed/Dockerfile"),
        None,
        {"db": "service_started"},
        4,
    )
    # Docker's defaults: probes 30 s apart, 30 s each, three failures, no start period.
    assert (plain.image, plain.healthcheck, plain.cpus) == (
        Image(context=environment / "plain"),
        Healthcheck(
            argv=("/bin/sh", "-c", "curl -f localhost"),
            interval_sec=30.0,
            timeout_sec=30.0,
            retries=3,
            start_period_sec=0.0,
            start_interval_sec=5.0,
        ),
        0,
    )


@pytest.mark.parametrize(
    ("compose", "reason"),
    [
        ("services:\n  db:\n    volumes: [x:/y]\n", "compose db uses ['volumes']"),
        (
            "services:\n  db:\n    image: ${NOPE}\n",
            "compose names an unset variable 'NOPE'",
        ),
        ("volumes: {}\nservices: {}\n", "compose keys ['volumes']"),
        ("[]\n", "compose file holds no services"),
        ("services:\n  verifier:\n    image: v\n", "a service named verifier"),
        (
            "services:\n  db:\n    healthcheck: {test: [CMD, x], interval: soon}\n",
            "compose db: not a compose duration: 'soon'",
        ),
    ],
)
def test_load_names_a_compose_file_it_cannot_run(
    tmp_path: Path,
    compose: str,
    reason: str,
) -> None:
    task = load(_package(tmp_path, _BUILT, compose=compose), suite="tbs")
    assert task.unsupported == reason


def test_load_takes_a_variable_s_value_or_its_default(tmp_path: Path) -> None:
    compose = (
        "services:\n  db:\n    image: ${CONTEXT_DIR-x}/${MEMORY:-1M}\n"
        "    environment:\n    - A=${MISSING-dash}\n    - B=${MISSING:-colon}\n"
    )
    toml = _BUILT.replace("cpus = 4", "cpus = 0.5\nmemory_mb = 512")
    package = _package(tmp_path, toml, compose=compose)
    db = load(package, suite="tbs").service("db")
    assert db.image == Image(reference=f"{package / 'environment'}/512M")
    assert db.env == {"A": "dash", "B": "colon"}


def test_load_reads_artifacts_with_options(tmp_path: Path) -> None:
    toml = (
        'artifacts = ["/a", {source = "/logs/artifacts", destination = "x",'
        ' exclude = ["*"]}, {source = "/db.dump", service = "db"}]\n'
        + _BUILT[_BUILT.index("[verifier]") :]
    )
    task = load(
        _package(tmp_path, toml, compose="services:\n  db:\n    image: d\n"),
        suite="tbs",
    )
    assert task.artifacts == (
        Artifact(source="/a"),
        Artifact(source="/logs/artifacts", exclude=("*",)),
        Artifact(source="/db.dump", service="db"),
    )
    assert task.unsupported == ""
    alone = load(_package(tmp_path, toml, name="alone"), suite="tbs")
    assert alone.unsupported == "artifact from unknown service db"


def test_load_reads_the_task_s_build_patches(tmp_path: Path) -> None:
    patches = tmp_path / "patches.toml"
    _ = patches.write_text(
        '[[demo]]\nname = "pin"\nfile = "environment/Dockerfile"\nold = "a"\nnew = "b"\n'
        '[[other]]\nname = "x"\nfile = "f"\nold = "a"\nnew = "b"\n',
    )
    task = load(_package(tmp_path, _BUILT), suite="tbs", patches=patches)
    assert task.patches == (
        Patch(name="pin", file="environment/Dockerfile", old="a", new="b"),
    )
    unpatched = load(
        _package(tmp_path, _BUILT, name="x"),
        suite="tbs",
        patches=_no_patches(tmp_path),
    )
    assert unpatched.patches == ()


def test_the_shipped_patches_pin_animal_reid_s_lightglue(tmp_path: Path) -> None:
    task = load(_package(tmp_path, _BUILT, name="animal-reid"), suite="tbs")
    [patch] = task.patches
    assert (patch.name, patch.file) == ("lightglue-eb42fee", "environment/Dockerfile")
    assert "--override /tmp/lightglue-override.txt" in patch.new
    assert "LightGlue.git@eb42fee2d71449efb0aa5c10549752b5d75384d8" in patch.new


@pytest.mark.parametrize(
    ("toml", "reason"),
    [
        (_BUILT + "gpus = 1\n", "needs a GPU"),
        (_BUILT.replace("[agent]", '[agent]\nuser = "agent"'), "runs as agent"),
        (
            _BUILT + '[[verifier.collect]]\ncommand = "x"\nuser = "app"\n',
            "collect hook with a user",
        ),
        ("[environment]\n", "shared verifier"),
        (_BUILT + "[[steps]]\nname = 'a'\n", "multi-step"),
    ],
)
def test_load_names_why_a_task_is_unsupported(
    tmp_path: Path,
    toml: str,
    reason: str,
) -> None:
    task = load(_package(tmp_path, toml), suite="tbs")
    assert task.unsupported == reason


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
