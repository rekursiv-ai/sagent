r"""Run Terminal-Bench tasks in a rootless sandbox, without Harbor or Docker.

Docker only packs each task's images into squashfs files (``build``, once per
task, where Docker runs); every trial then runs its task's services in
user-namespace sandboxes over them (``sandbox`` says how; the host needs
newuidmap, a subuid range and pasta). The agent is root in the task's image
with the task's network; the verifier runs as Harbor's separate-verifier mode
runs it. Rerunning a command resumes it: a solved or graded trial is not run
again. SIGTERM or SIGINT takes every sandbox down before the runner exits; the
sandboxes of a runner killed outright are reaped by the next run over the same
experiment.

Usage, to benchmark a sagent setup:
  1. Write the setup as TOML; ``swarm.toml`` beside this file is a sample.
  2. Run it: ``python -m sagent.scripts.terminalbench
     --config my.toml --wheel sagent.whl --jobs 8``. Add ``--task NAME``
     (repeatable) for a subset, ``--trials N`` for repeats.
  3. Read the table it prints: per trial, reward, wall minutes, dollars and
     tokens; ``report --config my.toml --per-trial`` prints it again.

The images must be on the host first: ``build`` packs them where Docker runs,
``distribute --node HOST`` copies them to another host's own disk.

  build:      pack the images, and copy the task packages, into --images.
  distribute: copy --images' tasks to another host's own disk (--node).
  run:        (default) solve, then grade, then report.
  solve:      each trial: the agent in its sandbox, for at most its task's
              limit and --agent-timeout-sec (100 minutes by default).
  grade:      each solved trial: the task's verifier, in a fresh sandbox.
  report:     reward, wall time, tokens and cost; --per-trial for each trial.

Agents: oracle (the task's solution/), sagent (a wheel, on --config's setup or
--model and --effort), and claude, codex, agy, dsh, kimi and kiro (installed per
trial). Claude, Codex and Antigravity need a fresh file-backed CLI login on the
runner. Each trial uses a writable copy on its private tmpfs; refreshes are not
written back to the runner. Dsh, Kimi and Kiro use DEEPSEEK_API_KEY,
KIMI_MODEL_API_KEY and KIRO_API_KEY respectively, or a key in
config_dir()/rekursiv-ai/secrets/<vendor>. Trials go to
--out/<suite>/<setup>/<task>/<n>/; see ``trial`` for what each holds.

Examples:
  python -m sagent.scripts.terminalbench build
  python -m sagent.scripts.terminalbench --agent oracle --jobs 8
  python -m sagent.scripts.terminalbench --config swarm.toml \\
      --wheel /opt/scratch/runs/wheels/sagent-0.1.dev1+gd2b32a0b7-py3-none-any.whl
  python -m sagent.scripts.terminalbench report --config swarm.toml --per-trial

"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Protocol, cast

import argparse
import logging
import os
import signal
import sys

from sagent.lib.userdirs import cache_dir
from sagent.scripts.provider_cli import PROVIDER_CLIS
from sagent.scripts.swebench.cli import AGENTS, ModelTokens, Usage, usage
from sagent.scripts.terminalbench import agents
from sagent.scripts.terminalbench.image import build, image_files
from sagent.scripts.terminalbench.pod import Host, Live, reap
from sagent.scripts.terminalbench.process import Command, run
from sagent.scripts.terminalbench.sandbox import check_host
from sagent.scripts.terminalbench.task import tasks
from sagent.scripts.terminalbench.trial import grade, graded, pods, solve, solved


if TYPE_CHECKING:
    from collections.abc import Callable, Generator, Sequence

    from sagent.scripts.swebench import cli
    from sagent.scripts.terminalbench.agents import Agent
    from sagent.scripts.terminalbench.process import Runner
    from sagent.scripts.terminalbench.task import Task


__all__ = ["Flags", "distribute", "label", "main", "report"]

logger = logging.getLogger(__name__)


class Flags(Protocol):
    """Parsed command-line flags."""

    command: str
    suite: str
    packages: Path
    task: list[str]
    images: Path
    out: Path
    agent: str
    config: Path | None
    model: str
    effort: str
    wheel: Path
    trials: int
    agent_timeout_sec: float
    jobs: int
    nice: int
    host_network: bool
    node: str
    per_trial: bool


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command ``argv`` names.

    Args:
      argv: The command line, less the program; ``sys.argv``'s when ``None``.

    Returns:
      code: The process exit code.

    """
    parser = argparse.ArgumentParser(
        description=(__doc__ or "").strip(),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    _add_arguments(parser)
    flags = cast(Flags, parser.parse_args(argv))
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    chosen = _chosen(flags)
    out = flags.out / flags.suite / label(flags)
    if flags.command == "build":
        failed = [t.name for t in chosen if not _build(t, root=flags.images)]
        if failed:
            sys.stderr.write(f"{len(failed)} failed to build: {' '.join(failed)}\n")
        return 1 if failed else 0
    if flags.command == "distribute":
        distribute(chosen, root=flags.images, node=flags.node, run=run)
        return 0
    host = Host(
        images=flags.images,
        run=run,
        nice=flags.nice,
        host_network=flags.host_network,
    )
    picked = [t for t in chosen for _ in range(flags.trials)]
    trials = [out / t.name / str(i) for t in chosen for i in range(flags.trials)]
    if flags.command != "report":
        check_host()
        for scratch in (p for t in sorted(out.glob("*/*")) for p in pods(t)):
            if reap(scratch):
                logger.info(
                    "reaped %s, left by a runner that was killed",  # pragma: no mutate[diagnostic-text] -- Only a person reads it.
                    scratch,
                )
    with _stopping(host.live):
        if flags.command in {"run", "solve"}:
            # The reference solution gets its task's own time, as Harbor's oracle does.
            cap_sec = (
                float("inf") if flags.agent == "oracle" else flags.agent_timeout_sec
            )
            solving = partial(_solve, agent=_agent(flags), host=host, cap_sec=cap_sec)
            with ThreadPoolExecutor(max_workers=flags.jobs) as pool:
                _ = list(pool.map(solving, picked, trials))
        if flags.command in {"run", "grade"}:
            with ThreadPoolExecutor(max_workers=flags.jobs) as pool:
                _ = list(pool.map(partial(_grade, host=host), picked, trials))
    sys.stdout.write(
        f"{out}\n{report(out, agent=flags.agent, per_trial=flags.per_trial)}\n",
    )
    return 0


def label(flags: Flags) -> str:
    """Return the directory name of the agent's setup: the same flags, the same name."""
    if flags.config is not None:
        return f"{flags.agent}-{flags.config.stem}"
    parts = [flags.agent, flags.model.replace("/", "_"), flags.effort]
    return "-".join(p for p in parts if p)


def distribute(
    chosen: Sequence[Task],
    *,
    root: Path,
    node: str,
    run: Runner,
    headroom_bytes: int = 200 * 2**30,
) -> None:
    """Copy ``chosen``'s images and packages to ``node``'s own ``root``, keeping disk free.

    Args:
      chosen: The tasks that go, as read from ``root``.
      root: The images' directory, the same path on both hosts.
      node: An ssh destination, e.g. ``sf-a``.
      run: What runs ssh and rsync.
      headroom_bytes: What must stay free on the node after the copy.

    Raises:
      RuntimeError: The node would keep less than ``headroom_bytes`` free, or a
        copy failed.

    """
    files = [
        path
        for task in chosen
        for name in [*(s.name for s in task.services), "verifier"]
        for path in image_files(task, name, root=root)
    ] + [task.root.parent for task in chosen]
    free = root / ".free"
    query = f"mkdir -p {root} && df -B1 --output=avail {root} | tail -1"
    if run(Command(argv=["ssh", node, query], cwd=root, output=free)).code != 0:
        raise RuntimeError(f"ssh {node} could not read its free space")
    available = int(free.read_bytes().split()[-1])
    free.unlink()
    # Packages are small beside their images; the headroom covers them.
    needed = sum(p.stat().st_size for p in files if p.is_file()) + headroom_bytes
    if needed > available:
        raise RuntimeError(
            f"{node} has {available} bytes free; the copy needs {needed}.",
        )
    for folder in sorted({p.parent for p in files}):
        argv = ["rsync", "-a", "--partial", "--mkpath"]
        argv += [*(str(p) for p in files if p.parent == folder), f"{node}:{folder}/"]
        if run(Command(argv=argv, cwd=root)).code != 0:
            raise RuntimeError(f"rsync to {node}:{folder} failed")


def report(out: Path, *, agent: str, per_trial: bool = False) -> str:
    """Return a table of the experiment's rewards, wall time, tokens and cost.

    Args:
      out: The experiment's directory: ``<task>/<trial>/``.
      agent: Who solved, which says how its logs report spend.
      per_trial: One row per trial, after the summary row.

    Returns:
      text: A Markdown table; a mean is over graded trials, and cost is ``?``
        unless every graded trial reports one.

    """
    # The oracle has no log of spend; every other agent's own log says what it spent.
    logged: list[cli.Agent] = [a for a in AGENTS if a == agent]
    entries = [
        _Entry(
            name=f"{path.parent.name}/{path.name}",
            reward=done.rewards.get("reward", 0.0),
            wall_sec=solve_.wall_sec,
            spent=usage(logged[0], path / "logs" / "agent") if logged else None,
        )
        for path in sorted(out.glob("*/*"))
        if (done := graded(path)) is not None and (solve_ := solved(path)) is not None
    ]
    head = [
        "trial",
        "reward",
        "graded",
        "rate",
        "min/trial",
        "$/trial",
        "in/trial",
        "out/trial",
        "in/out by model",
    ]
    rows = [head, _row(out.name, entries)]
    rows += [_row(e.name, [e]) for e in entries] if per_trial else []
    widths = [max(len(r[c]) for r in rows) for c in range(len(head))]

    def line(row: Sequence[str]) -> str:
        cells = [row[0].ljust(widths[0])]
        cells += [row[i].rjust(widths[i]) for i in range(1, len(widths))]
        return "| " + " | ".join(cells) + " |"

    rule = "|" + "|".join("-" * (w + 2) for w in widths) + "|"
    return "\n".join([line(rows[0]), rule, *map(line, rows[1:])])


@dataclass(frozen=True, slots=True, kw_only=True)
class _Entry:
    name: str
    reward: float
    wall_sec: float
    spent: Usage | None


def _row(name: str, entries: Sequence[_Entry]) -> list[str]:
    """Return a row of per-trial means over ``entries``."""
    n = len(entries)
    if not n:
        return [name, "-", "0", "-", "-", "?", "?", "?", "?"]
    known = [e.spent for e in entries if e.spent is not None]
    costs = [u.cost_usd for u in known if u.cost_usd is not None]
    reward = sum(e.reward for e in entries)
    # Each model's mean is over the trials whose usage is known, as the totals' are.
    by_model = [
        f"{m or '?'} {_tokens(ins, 0)}/{_tokens(outs, 1)}"
        for m in sorted({m for u in known for m in u.by_model})
        for ins, outs in [
            (
                _mean([_model(u, m).input_tokens for u in known]),
                _mean([_model(u, m).output_tokens for u in known]),
            ),
        ]
    ]
    return [
        name,
        f"{reward:g}",
        str(n),
        f"{100.0 * reward / n:.0f}%",
        f"{sum(e.wall_sec for e in entries) / n / 60:.1f}",
        f"${sum(costs) / n:.3f}" if len(costs) == n else "?",
        _tokens(_mean([u.input_tokens for u in known]), 0),
        _tokens(_mean([u.output_tokens for u in known]), 1),
        ", ".join(by_model) or "?",
    ]


def _model(spent: Usage, model: str) -> ModelTokens:
    """Return ``model``'s tokens in ``spent``: none at all when it made no call there."""
    return spent.by_model.get(model, ModelTokens(input_tokens=0, output_tokens=0))


def _mean(counts: Sequence[int | None]) -> float | None:
    """Return the counts' mean; ``None`` without counts, or when any is unknown."""
    known = [c for c in counts if c is not None]
    return sum(known) / len(known) if known and len(known) == len(counts) else None


def _tokens(mean: float | None, digits: int) -> str:
    """Return a mean token count in thousands, or ``?`` when it is unknown."""
    return f"{mean / 1e3:.{digits}f}k" if mean is not None else "?"


# ``build`` reads Harbor's packages; every other command reads the copies ``build``
# keeps beside the images.
def _chosen(flags: Flags) -> list[Task]:
    """Return the tasks the flags name (every one when none), less the unsupported."""
    packages = flags.packages if flags.command == "build" else flags.images
    found = tasks(packages / flags.suite, suite=flags.suite)
    named = [t for t in found if not flags.task or t.name in flags.task]
    missing = set(flags.task) - {t.name for t in found}
    if missing:
        raise SystemExit(f"No such task in {flags.suite}: {', '.join(sorted(missing))}")
    for task in named:
        if task.unsupported:
            logger.info(
                "skip %s: %s",  # pragma: no mutate[diagnostic-text] -- Only a person reads it.
                task.name,
                task.unsupported,
            )
    return [t for t in named if not t.unsupported]


def _agent(flags: Flags) -> Callable[[Task, Path], Agent]:
    """Return what makes the flags' agent for one task, given a private directory."""
    if flags.agent == "oracle":
        return _oracle
    if flags.agent == "sagent":
        config = (
            agents.sagent_config(flags.config)
            if flags.config is not None
            else agents.SagentConfig(model=flags.model, effort=flags.effort)
        )
        venv = agents.sagent_venv(
            flags.wheel,
            root=Path("/opt/scratch/caches/tb-sandbox/sagent"),
            run=run,
        )
        return partial(_same, agents.sagent(config, venv=venv))
    return partial(
        _same,
        agents.cli(flags.agent, model=flags.model, effort=flags.effort),
    )


def _build(task: Task, *, root: Path) -> bool:
    """Pack ``task``'s images; return whether it worked, logging why not."""
    # pragma: no mutate[diagnostic-text] start -- Only a person reads the log lines.
    logger.info("build %s", task.name)
    try:
        build(task, root=root, run=run)
    except RuntimeError:
        logger.exception("build %s failed", task.name)
        return False
    # pragma: no mutate end
    return True


# A signal ends the runner at once, after the teardown: no trial may record a result
# from a sandbox the teardown killed, as unwinding the worker threads would.
@contextmanager
def _stopping(live: Live) -> Generator[None]:
    """Take every live pod down on SIGTERM or SIGINT, then exit; and on leaving."""

    def stop(signum: int, frame: object) -> None:
        del frame
        _down(live)
        os._exit(128 + signum)

    before = {s: signal.signal(s, stop) for s in (signal.SIGTERM, signal.SIGINT)}
    try:
        yield
    finally:
        for s, handler in before.items():
            _ = signal.signal(s, handler)
        _down(live)


def _down(live: Live) -> None:
    """Take every live pod down, logging each."""
    for scratch in live.down_all():
        logger.info(
            "took down %s",  # pragma: no mutate[diagnostic-text] -- Only a person reads it.
            scratch,
        )


def _oracle(task: Task, scratch: Path) -> Agent:
    return agents.oracle(task, scratch=scratch)


def _same(made: Agent, task: Task, scratch: Path) -> Agent:
    del task, scratch
    return made


def _solve(
    task: Task,
    trial: Path,
    *,
    agent: Callable[[Task, Path], Agent],
    host: Host,
    cap_sec: float,
) -> None:
    # pragma: no mutate[diagnostic-text] start -- Only a person reads the log lines.
    try:
        done = solve(
            task,
            partial(agent, task),
            trial=trial,
            host=host,
            cap_sec=cap_sec,
        )
    except (OSError, RuntimeError):
        logger.exception("solve %s failed", trial)
        return
    logger.info("solved %s: exit %d in %.0f s", trial, done.exit_code, done.wall_sec)
    # pragma: no mutate end


def _grade(task: Task, trial: Path, *, host: Host) -> None:
    if solved(trial) is None:
        return
    # pragma: no mutate[diagnostic-text] start -- Only a person reads the log lines.
    try:
        done = grade(task, trial=trial, host=host)
    except (OSError, RuntimeError):
        logger.exception("grade %s failed", trial)
        return
    logger.info("graded %s: %s %s", trial, done.rewards, done.error)
    # pragma: no mutate end


def _add_arguments(parser: argparse.ArgumentParser) -> None:
    """Register the commands and their flags."""
    parser.add_argument(
        "command",
        nargs="?",
        default="run",
        choices=["build", "distribute", "run", "solve", "grade", "report"],
    )
    parser.add_argument(
        "--suite",
        default="terminal-bench-science",
        help="Harbor dataset name (default: %(default)s).",
    )
    parser.add_argument(
        "--packages",
        type=Path,
        default=cache_dir() / "harbor" / "tasks" / "packages",
        help="Harbor's downloaded task packages (default: %(default)s).",
    )
    parser.add_argument(
        "--task",
        action="append",
        default=[],
        help="A task to run; repeat for more (default: all).",
    )
    parser.add_argument(
        "--images",
        type=Path,
        default=Path("/opt/scratch/datasets/terminalbench"),
        help="Where packed images are kept (default: %(default)s).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("/opt/scratch/artifacts/sagent/terminalbench-sandbox"),
        help="Where trials go, under <suite>/<agent setup>/ (default: %(default)s).",
    )
    parser.add_argument(
        "--agent",
        choices=["oracle", "sagent", *PROVIDER_CLIS],
        default="sagent",
        help="Who solves (default: %(default)s).",
    )
    parser.add_argument(
        "--config",
        type=Path,
        help="A sagent setup TOML (see above); names the experiment.",
    )
    parser.add_argument(
        "--model",
        default="",
        help="The agent's model, without --config; dsh uses its headless profile.",
    )
    parser.add_argument(
        "--effort",
        default="",
        help="The agent's reasoning effort, without --config.",
    )
    parser.add_argument(
        "--wheel",
        type=Path,
        default=Path(
            "/opt/scratch/runs/wheels/sagent-0.1.dev1+gd2b32a0b7-py3-none-any.whl",
        ),
        help="The sagent wheel installed in the sandbox (default: %(default)s).",
    )
    parser.add_argument(
        "--trials",
        type=int,
        default=1,
        help="Trials per task (default: %(default)s).",
    )
    parser.add_argument(
        "--agent-timeout-sec",
        type=float,
        default=6000.0,
        help=(
            "The most agent time a trial gets, below its task's own limit; the"
            " oracle gets its task's (default: %(default)s)."
        ),
    )
    parser.add_argument(
        "--jobs",
        type=int,
        default=1,
        help="Trials at once (default: %(default)s).",
    )
    parser.add_argument(
        "--nice",
        type=int,
        default=0,
        help="Niceness of every sandbox (default: %(default)s).",
    )
    parser.add_argument(
        "--host-network",
        action="store_true",
        help="Use the host's network for networked pods (Kiro streams can reset through pasta); service ports are shared.",
    )
    parser.add_argument(
        "--node",
        default="",
        help="distribute: the ssh destination, e.g. sf-a.",
    )
    parser.add_argument(
        "--per-trial",
        action="store_true",
        help="report: one row per trial too.",
    )
