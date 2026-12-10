"""Run SWE-bench Verified with sagent and provider CLIs; grade and compare them.

The provider CLIs are Claude Code (claude), Codex (codex), Antigravity CLI (agy),
DeepSeek's dsh, Kimi Code CLI (kimi), and Kiro CLI (kiro). Each agent solves each
task alone, headless, in a fresh checkout of only the
task's base commit, and its patch is what it changed there. Grading runs the
SWE-bench harness, which applies each patch in the task's Docker image and
runs its tests. The agents run with their permission prompts off, so run this
where that is safe.

  run:    (the default) every agent at once, --jobs tasks each at a time, in
          the order --seed sets; then grade --workers tasks at a time, keeping
          every Docker image pulled; then print the report. Rerun the same
          command to resume: what is solved and graded is skipped, and a run
          that failed before changing anything (a lost login, a crash) is
          tried again. A run its account's rate limit or quota ended is tried
          again after --hold-sec, its log set aside. Each agent runs niced, in
          a sandbox where the mirrors, the other checkouts, the experiment's
          directory, and each --hide path are empty, but for its own
          checkout and log; /tmp is its own, the runner's python and the
          interpreter it is made from are read-only, so no agent installs
          into them, and its user installs go where its task ends them.
  solve:  as run, but grade nothing; a later run grades what was solved.
  report: per agent, tasks resolved of tasks graded, and what they cost. An
          empty patch is graded unresolved.
  order:  the tasks, one id a line, in the order a run takes them.

--pair sets a provider's CLI against sagent on that provider's model, each
signed in as its own CLI is: neon is agy and sagent on google-cli, opus is
claude and sagent on anthropic-cli, sol is codex and sagent on openai-sub,
deepseek is dsh and sagent on deepseek, kimi is kimi and sagent on kimi-code,
ergo is kiro and sagent on kiro-cli. Those three run at their own effort.

Signing in, for the new CLIs: dsh takes DEEPSEEK_API_KEY (install with
``npx @deepseek-ai/dsh``); kimi takes its account's Kimi Code Console key as
KIMI_MODEL_API_KEY, and never sees KIMI_CODE_API_KEY, the key sagent's
kimi-code bills (install with ``curl -fsSL
https://code.kimi.com/kimi-code/install.sh | bash``); kiro takes account B's
KIRO_API_KEY, in a home with no stored login, which would outrank the key.

The flags name the experiment's directory, so the same flags always find it;
sagent-noskills is sagent without its Skill tool, and joins the same report.

Examples:
  python -m sagent.scripts.swebench
  python -m sagent.scripts.swebench --pair sol
  python -m sagent.scripts.swebench report --pair sol
  python -m sagent.scripts.swebench --agent sagent-noskills
  python -m sagent.scripts.swebench --agent sagent --instance django__django-11099

"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import (
    TYPE_CHECKING,
    Final,
    Literal,
    NoReturn,
    NotRequired,
    Protocol,
    Required,
    TypedDict,
    cast,
)

import argparse
import hashlib
import logging
import os
import shlex
import shutil
import signal
import statistics
import subprocess
import sys
import tempfile
import threading
import time

from treekle import PlainTree, ReadError, from_plain, json_dumps, json_loads

from sagent.agent.agent import calls_by_model
from sagent.journal.jsonl import read_record
from sagent.lib.userdirs import cache_dir, relocated_base_dir_variables
from sagent.providers.moonshot.sub import KimiCode


_CWD: Final[Path] = Path(__file__).resolve().parent

_SAGENT_MAIN: Final = _CWD.parents[1] / "__main__.py"
_DOCKER_SOCKET: Final = Path("/var/run/docker.sock")
_DEVNULL: Final = Path(os.devnull)
_OUT: Final = Path("/opt/scratch/artifacts/sagent/swebench")
_WORK: Final = Path("/opt/scratch/runs/swebench")
_DATASET: Final = "SWE-bench/SWE-bench_Verified"

# sagent's every tool but Skill; its --tools names what to load, not what to drop.
_NO_SKILL_TOOLS: Final = [
    "Bash",
    "Read",
    "Write",
    "Edit",
    "Grep",
    "Glob",
    "List",
    "WebSearch",
    "WebFetch",
    "PaperSearch",
    "PaperDetails",
    "PaperAuthor",
    "PaperFetch",
    "Memory",
    "PlayAudio",
    "AgentSpawn",
    "AgentSend",
    "AgentSelf",
    "AgentSession",
    "BackgroundTask",
]

if TYPE_CHECKING:
    from collections.abc import Iterable
    from types import FrameType

    from datasets import load_dataset
else:
    from wrapt import lazy_import

    load_dataset = lazy_import("datasets", "load_dataset")  # Seconds cold.


__all__ = [
    "AGENTS",
    "DEFAULT_AGENTS",
    "PAIRS",
    "PAIR_EFFORTS",
    "Agent",
    "Lockstep",
    "Mirrors",
    "ModelTokens",
    "Task",
    "Usage",
    "command",
    "experiment",
    "main",
    "prompt",
    "report",
    "run",
    "shuffled",
    "solve",
    "stratified",
    "usage",
]


logger = logging.getLogger(__name__)

type Agent = Literal[
    "sagent",
    "claude",
    "codex",
    "agy",
    "dsh",
    "kimi",
    "kiro",
    "sagent-noskills",
]

AGENTS: Final[tuple[Agent, ...]] = (
    "sagent",
    "claude",
    "codex",
    "agy",
    "dsh",
    "kimi",
    "kiro",
    "sagent-noskills",
)
DEFAULT_AGENTS: Final[tuple[Agent, ...]] = ("sagent", "claude", "codex")

# Each provider's CLI takes the model as that provider names it; sagent takes its
# catalog's name, on the route that signs in as the same CLI does.
PAIRS: Final[Mapping[str, Mapping[Agent, str]]] = {
    "neon": {"sagent": "google-cli/gemini-neon-4.0", "agy": "gemini-4-neon"},
    "opus": {"sagent": "anthropic-cli/opus-5.5", "claude": "claude-opus-5-5"},
    "sol": {"sagent": "openai-sub/sol-6.2", "codex": "gpt-6.2-sol"},
    "deepseek": {"sagent": "deepseek/deepseek-flash-4.1", "dsh": "deepseek-flash"},
    "kimi": {"sagent": "kimi-code/kimi-pro-3.1", "kimi": "k3.1-pro"},
    "ergo": {"sagent": "kiro-cli/ergo-1.0", "kiro": "amazon-ergo"},
}

# The shared --effort cannot serve these: DeepSeek's catalog refuses medium, and
# Ergo offers none alone, which every agent spells as no effort at all.
PAIR_EFFORTS: Final[Mapping[str, str]] = {
    "deepseek": "high",
    "kimi": "high",
    "ergo": "none",
}

type Runner = Callable[[Sequence[str], Path, str, float, Path | None], int]
"""Run argv in a directory with stdin, a time limit in seconds, and the file its
output goes to (inherited when ``None``); return its exit code."""


@dataclass(frozen=True, slots=True, kw_only=True)
class Task:
    """One SWE-bench task: a repository at a commit, and the issue to resolve."""

    instance_id: str
    repo: str
    """``owner/name`` on GitHub."""

    base_commit: str
    problem_statement: str


@dataclass(frozen=True, slots=True, kw_only=True)
class ModelTokens:
    """What one model's calls took in and gave back; ``None`` where any call left it unsaid."""

    input_tokens: int | None
    output_tokens: int | None


@dataclass(frozen=True, slots=True, kw_only=True)
class Usage:
    """What one agent spent on one task, as its own logs report it."""

    cost_usd: float | None
    """``None`` when the agent reports tokens but no price."""

    input_tokens: int | None
    """Every prompt token, cached or not; ``None`` when the log leaves any unsaid."""

    output_tokens: int | None
    """``None`` when the log leaves any unsaid."""

    cache_read_tokens: int | None = None
    """Prompt tokens served from cache; ``None`` when the log leaves any unsaid."""

    turns: int | None = None
    """Model calls made; ``None`` when the log does not count them."""

    model: str = ""
    """The model of the last call: as sagent's session stated it, as the server named it
    for the other agents; ``""`` when none says."""

    throttles: int | None = None
    """Rate limits met; ``None`` when the log does not report them."""

    credits: float | None = None
    """Kiro plan credits charged; ``None`` when the log names no credit."""

    by_model: Mapping[str, ModelTokens] = field(default_factory=dict[str, ModelTokens])
    """Each model's tokens, as the session stated the model of each call; ``""`` for
    calls before it stated any; empty when the log does not split them by model."""


@dataclass(slots=True, kw_only=True)
class Mirrors:
    """Each repository mirrored once under ``root``, fetched once a run, for every thread."""

    root: Path
    _locks: dict[str, threading.Lock] = field(default_factory=dict, init=False)
    _fresh: set[str] = field(default_factory=set, init=False)
    _guard: threading.Lock = field(default_factory=threading.Lock, init=False)

    def get(self, repo: str, run: Runner) -> Path:
        """Return the mirror of ``repo``, cloning or fetching it the first time it is asked.

        Args:
          repo: ``owner/name`` on GitHub.
          run: What runs git.

        Returns:
          mirror: The bare mirror, current as of this run.

        """
        name = repo.replace("/", "__")
        with self._guard:
            lock = self._locks.setdefault(name, threading.Lock())
        mirror = self.root / f"{name}.git"
        with lock:
            if name in self._fresh:
                return mirror
            if mirror.exists():
                argv = ["git", "-C", str(mirror), "fetch", "--quiet"]
                _must(run(argv, self.root, "", 600.0, None))
            else:
                self.root.mkdir(parents=True, exist_ok=True)
                url = f"https://github.com/{repo}.git"
                argv = ["git", "clone", "--quiet", "--mirror", url, str(mirror)]
                _must(run(argv, self.root, "", 3600.0, None))
            self._fresh.add(name)
        return mirror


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
    effort = PAIR_EFFORTS.get(flags.pair or "", flags.effort)
    name = experiment(
        dataset=flags.dataset,
        instances=flags.instance,
        sample=flags.sample,
        seed=flags.seed,
        effort=effort,
        model=flags.model,
        pair=flags.pair,
    )
    out = flags.out or _OUT / name
    paired = PAIRS[flags.pair] if flags.pair is not None else {}
    if paired and set(flags.agent).difference(paired):
        parser.error(f"--pair {flags.pair} runs only {', '.join(paired)}")
    named: list[Agent] = [a for a in AGENTS if a in (flags.agent or paired)]
    if flags.command == "report":
        sys.stdout.write(f"{out}\n{report(out, agents=named or _predicted(out))}\n")
        return 0
    tasks = _tasks(
        flags.dataset,
        instances=flags.instance,
        sample=flags.sample,
        seed=flags.seed,
    )
    if flags.command == "order":
        sys.stdout.write("".join(f"{t.instance_id}\n" for t in tasks))
        return 0
    agents = named or list(DEFAULT_AGENTS)
    models = paired or (
        dict.fromkeys(agents, flags.model) if flags.model is not None else {}
    )
    # SIGTERM kills without unwinding; as an exit it removes each open checkout.
    _ = signal.signal(signal.SIGTERM, _exit_on_term)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    for noisy in ("httpx", "huggingface_hub", "datasets"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    logger.info("experiment %s: %s", out, ", ".join(agents))
    _ = run(
        agents,
        tasks,
        out=out,
        mirrors=Mirrors(root=flags.mirrors),
        work=flags.work or _WORK / name,
        models=models,
        effort=effort,
        timeout_sec=flags.timeout_sec,
        jobs=flags.jobs,
        hide=flags.hide,
        hold_sec=flags.hold_sec,
        lockstep=flags.lockstep,
        grade=flags.command == "run",
        dataset=flags.dataset,
        workers=flags.workers,
        runner=_run,
    )
    shown = agents if paired else _predicted(out)
    sys.stdout.write(f"{out}\n{report(out, agents=shown)}\n")
    return 0


def experiment(
    *,
    dataset: str,
    instances: Sequence[str],
    sample: int,
    seed: int,
    effort: str,
    model: str | None,
    pair: str | None,
) -> str:
    """Return the directory name the flags give an experiment, the same for the same flags.

    Args:
      dataset: The tasks' dataset; named only when not the default.
      instances: The tasks named, if any; named by a hash of them.
      sample: How many tasks are drawn.
      seed: Which draw.
      effort: Every agent's reasoning effort.
      model: Every agent's model, if one is given.
      pair: The ``PAIRS`` entry that gives each agent its model, if one is.

    Returns:
      name: E.g. ``n50-seed0-medium``, or ``n50-seed0-medium-pair-sol``.

    """
    parts = [] if dataset == _DATASET else [dataset.replace("/", "_")]
    if instances:
        ids = "\n".join(sorted(instances)).encode()
        parts.append(f"ids{hashlib.sha256(ids).hexdigest()[:8]}")
    parts += [f"n{sample}", f"seed{seed}", effort]
    if model is not None:
        parts.append(model.replace("/", "_"))
    if pair is not None:
        parts.append(f"pair-{pair}")
    return "-".join(parts)


class Flags(Protocol):
    """Parsed command-line flags."""

    command: str
    agent: list[Agent]
    dataset: str
    instance: list[str]
    sample: int
    seed: int
    model: str | None
    pair: str | None
    effort: str
    timeout_sec: float
    jobs: int
    workers: int
    out: Path | None
    mirrors: Path
    work: Path | None
    hide: list[Path]
    hold_sec: float
    lockstep: bool


def run(
    agents: Sequence[Agent],
    tasks: Sequence[Task],
    *,
    out: Path,
    mirrors: Mirrors,
    work: Path,
    models: Mapping[Agent, str],
    effort: str,
    timeout_sec: float,
    jobs: int,
    hide: Sequence[Path],
    hold_sec: float,
    lockstep: bool,
    grade: bool,
    dataset: str,
    workers: int,
    runner: Runner,
) -> dict[Agent, int]:
    """Have every agent solve ``tasks`` at once, then grade them a batch at a time.

    Each batch is ``workers`` tasks, graded for every agent. Every Docker image
    the harness pulls stays: pulling it again is what Docker Hub rate-limits.

    Args:
      agents: Who solves.
      tasks: What each solves, in the order each starts them.
      out: Where each agent's predictions, logs, and grades go.
      mirrors: The repositories, shared by every agent.
      work: Where each agent checks out each task.
      models: Each agent's model; one it does not name runs on its own default.
      effort: Every agent's reasoning effort.
      timeout_sec: How long an agent may take on one task.
      jobs: Tasks each agent solves at once.
      hide: Paths no agent may read; the mirrors, ``work`` and ``out`` are too,
        but for an agent's own checkout and log.
      hold_sec: How long an agent waits after a run its rate limit ended.
      lockstep: Whether no agent starts a task before every other agent has
        started the one before it.
      grade: Whether the harness grades what is solved; a later run that does
        grades it then.
      dataset: The tasks' dataset, for the harness.
      workers: Tasks the harness grades at once, and in a batch.
      runner: What runs the agents, git, and the harness.

    Returns:
      codes: Each agent's worst harness exit code.

    """
    step = (
        Lockstep(agents=agents, tasks=[t.instance_id for t in tasks])
        if lockstep
        else None
    )

    def one(agent: Agent) -> None:
        try:
            solved = solve(
                agent,
                tasks,
                out=out,
                mirrors=mirrors,
                work=work / agent,
                model=models.get(agent),
                effort=effort,
                timeout_sec=timeout_sec,
                jobs=jobs,
                hide=[*hide, mirrors.root, work, out],
                hold_sec=hold_sec,
                lockstep=step,
                run=runner,
            )
        except BaseException:
            if step is not None:
                step.abandon(agent)
            raise
        logger.info("%s: %d solved", agent, solved)

    # Kiro extracts a runtime on first use; once here, so no timed task pays for it.
    if "kiro" in agents or any(
        models[a].startswith("kiro-cli/") for a in agents if a in models
    ):
        out.mkdir(parents=True, exist_ok=True)
        warm_sec = _kiro_warm(out, run=runner)
        (out / "kiro-warm.json").write_text(json_dumps({"kiro_warm_sec": warm_sec}))
    with ThreadPoolExecutor(max_workers=len(agents)) as pool:
        _ = list(pool.map(one, agents))
    codes: dict[Agent, int] = dict.fromkeys(agents, 0)
    for start in range(0, len(tasks) if grade else 0, workers):
        batch = tasks[start : start + workers]
        for agent in agents:
            code = _grade(
                agent,
                [t.instance_id for t in batch],
                out=out,
                dataset=dataset,
                workers=workers,
                run=runner,
            )
            codes[agent] = codes[agent] or code
        logger.info("graded %d of %d tasks", start + len(batch), len(tasks))
    return codes


def solve(
    agent: Agent,
    tasks: Iterable[Task],
    *,
    out: Path,
    mirrors: Mirrors,
    work: Path,
    model: str | None,
    effort: str,
    timeout_sec: float,
    jobs: int,
    hide: Sequence[Path],
    hold_sec: float,
    lockstep: Lockstep | None,
    run: Runner,
) -> int:
    """Have ``agent`` solve each task not yet in its predictions; return how many it did.

    Args:
      agent: Who solves.
      tasks: What to solve, in the order it starts them.
      out: Where ``<agent>/predictions.jsonl`` and each task's log go.
      mirrors: The repositories each checkout is cloned from.
      work: Where each task is checked out, and removed once its patch is kept.
      model: The agent's model; its own default when ``None``.
      effort: The agent's reasoning effort.
      timeout_sec: How long the agent may take on one task.
      jobs: Tasks solved at once.
      hide: Paths the agent may not read, but for its own checkout and log.
      hold_sec: How long the agent waits, every job of it, after a run its rate
        limit or quota ended; then that task runs again.
      lockstep: What keeps it in step with other agents, if anything does.
      run: What runs the agent and git.

    Returns:
      solved: The tasks this call wrote a prediction for. A run that failed
        before leaving a patch (a lost login, a crash) gets none, so it stays
        ungraded and a rerun tries it again; one that ran out of time or ended
        without changing anything is kept, and is graded unresolved.

    """
    root = out / agent
    root.mkdir(parents=True, exist_ok=True)
    predictions = root / "predictions.jsonl"
    done = _done(predictions)
    pending = [t for t in tasks if t.instance_id not in done]
    written = threading.Lock()
    hold = _Hold()
    if lockstep is not None:
        lockstep.skip(agent, done)

    def one(task: Task) -> bool:
        if lockstep is not None:
            lockstep.start(agent, task.instance_id)
        log = root / "logs" / task.instance_id
        while True:
            hold.wait()
            code, wall_sec, patch = _attempt(
                agent,
                task,
                log=log,
                mirrors=mirrors,
                work=work,
                model=model,
                effort=effort,
                timeout_sec=timeout_sec,
                hide=hide,
                run=run,
            )
            # A run out of time after a limit spent that time waiting on the limit.
            if code == 0 or not _limited(log):
                break
            hold.extend(hold_sec)
            logger.warning(
                "%s: %s ended on a rate limit; held %.0f s before it runs again",
                agent,
                task.instance_id,
                hold_sec,
            )
        if not patch and _failed(agent, code, log / "stdout.txt"):
            logger.warning(
                "%s: %s failed with exit %d, no patch kept",
                agent,
                task.instance_id,
                code,
            )
            return False
        record: dict[str, PlainTree] = {
            "instance_id": task.instance_id,
            "model_name_or_path": agent,
            "model_patch": patch,
            "exit_code": code,
            "wall_sec": wall_sec,
        }
        with written, predictions.open("ab") as file:
            _ = file.write(f"{json_dumps(record)}\n".encode())
        logger.info(
            "%s: %s exit %d, %d-byte patch",
            agent,
            task.instance_id,
            code,
            len(patch),
        )
        return True

    with ThreadPoolExecutor(max_workers=jobs) as pool:
        return sum(pool.map(one, pending))


@dataclass(slots=True, kw_only=True)
class Lockstep:
    """Starts no agent's task before every other agent has started the one before it.

    A task an agent solved in an earlier run counts as started.
    """

    agents: Sequence[Agent]
    tasks: Sequence[str]
    """Every task's instance id, in the order each agent starts them."""

    _started: dict[Agent, set[int]] = field(default_factory=dict, init=False)
    _stopped: set[Agent] = field(default_factory=set, init=False)
    _changed: threading.Condition = field(
        default_factory=threading.Condition,
        init=False,
    )

    def start(self, agent: Agent, instance_id: str) -> None:
        """Wait until every other agent has started each task before this one; claim it.

        Args:
          agent: Who starts.
          instance_id: The task it starts.

        Raises:
          RuntimeError: An agent this one waits on stopped.

        """
        position = self.tasks.index(instance_id)
        others: list[Agent] = [a for a in self.agents if a != agent]
        with self._changed:
            while any(self._reached(a) < position for a in others):
                if stopped := self._stopped.intersection(others):
                    named = ", ".join(sorted(stopped))
                    raise RuntimeError(f"{named} stopped; {agent} keeps step with it")
                _ = self._changed.wait()
            self._started.setdefault(agent, set()).add(position)
            self._changed.notify_all()

    def skip(self, agent: Agent, solved: Iterable[str]) -> None:
        """Count the tasks ``agent`` solved before as started."""
        with self._changed:
            self._started.setdefault(agent, set()).update(
                self.tasks.index(i) for i in solved if i in self.tasks
            )
            self._changed.notify_all()

    def abandon(self, agent: Agent) -> None:
        """Say ``agent`` starts no more tasks, so none waits on it."""
        with self._changed:
            self._stopped.add(agent)
            self._changed.notify_all()

    def _reached(self, agent: Agent) -> int:
        """Return how many tasks ``agent`` has started, counted from the first."""
        started = self._started.get(agent, set())
        return next(i for i in range(len(self.tasks) + 1) if i not in started)


def command(
    agent: Agent,
    task: Task,
    *,
    log: Path,
    model: str | None,
    effort: str,
) -> list[str]:
    """Return how ``agent`` is run headless on ``task``, its permission prompts off.

    Args:
      agent: Who solves.
      task: What it solves.
      log: Where the agent's own session record goes.
      model: The agent's model; its own default when ``None``.
      effort: The agent's reasoning effort, the same for every agent.

    Returns:
      argv: The command; sagent reads its prompt from stdin, the others take
        it as an argument.

    """
    chosen = ["--model", model] if model is not None else []
    if agent in ("sagent", "sagent-noskills"):
        tools = ["--tools", *_NO_SKILL_TOOLS] if agent == "sagent-noskills" else []
        return [
            # Sagent finds peers through the daemon under its state dir: a shared one
            # lets one task's agent see and message another's, and swaps the user's
            # own daemon for this build's.
            "env",
            *(
                f"{k}={v}"
                for k, v in relocated_base_dir_variables(log, bases=("state",)).items()
            ),
            "sh",
            str(_SAGENT_MAIN),
            "--session",
            str(log / "session.jsonl"),
            "--effort",
            effort,
            *chosen,
            *tools,
        ]
    if agent == "claude":
        return [
            "claude",
            "-p",
            prompt(task),
            "--dangerously-skip-permissions",
            "--output-format",
            "json",
            "--effort",
            effort,
            *chosen,
        ]
    if agent == "agy":
        return [
            "agy",
            "-p",
            prompt(task),
            # A project of its own: no conversation shared with another solve.
            "--new-project",
            "--dangerously-skip-permissions",
            "--disable-slash-commands",
            "--output-format",
            "stream-json",
            "--effort",
            effort,
            *chosen,
        ]
    if agent == "dsh":
        # dsh's headless profile takes neither --model nor an effort (dsh --profile
        # headless --help): its profile names both. --json prints run events.
        return [
            "dsh",
            "--profile",
            "headless",
            "--json",
            "--permission-mode",
            "workspace-write",
            "--approval-policy",
            "never",
            prompt(task),
        ]
    if agent == "kimi":
        # Key mode, on the KIMI_MODEL_API_KEY inherited; never sagent's
        # KIMI_CODE_API_KEY, which bills sagent's account. A home of its own shares
        # no login with sagent's, and holds the journal ``usage`` reads.
        return [
            "env",
            "-u",
            "KIMI_CODE_API_KEY",
            f"KIMI_CODE_HOME={log / '.kimi-code'}",
            "KIMI_MODEL_PROVIDER_TYPE=kimi",
            f"KIMI_MODEL_BASE_URL={KimiCode.url}",
            *([f"KIMI_MODEL_NAME={model}"] if model is not None else []),
            f"KIMI_MODEL_THINKING_EFFORT={effort}",
            "KIMI_DISABLE_TELEMETRY=true",
            "KIMI_CODE_NO_AUTO_UPDATE=true",
            "kimi",
            "--prompt",
            prompt(task),
            "--output-format",
            "stream-json",
        ]
    if agent == "kiro":
        # A stored login outranks KIRO_API_KEY, so it runs in a HOME holding none:
        # account B's key bills, never account A's login.
        return [
            "env",
            "-u",
            "KIRO_HOME",
            f"HOME={log}",
            # The runtime run() warmed, shared: the fresh HOME would extract anew.
            f"KIRO_RUNTIME_DIR={cache_dir() / 'kiro-cli'}",
            "kiro-cli",
            "chat",
            "--v3",
            "--no-interactive",
            "--trust-all-tools",
            *chosen,
            # Ergo offers no effort level, and Kiro warns on any it is given.
            *(["--effort", effort] if effort != "none" else []),
            "--output-format",
            "stream-json",
            prompt(task),
        ]
    return [
        "codex",
        "exec",
        "--dangerously-bypass-approvals-and-sandbox",
        "--skip-git-repo-check",
        "--json",
        "-c",
        f"model_reasoning_effort={effort}",
        *chosen,
        prompt(task),
    ]


def prompt(task: Task) -> str:
    """Return what every agent is asked: the issue, and to fix it here."""
    return (
        f"{task.problem_statement.strip()}\n\n"
        "Resolve the issue above by editing the repository in the current directory."
        " Change only what the fix needs. Do not commit."
    )


def report(out: Path, *, agents: Sequence[Agent]) -> str:
    """Return a table of what each agent resolved and spent, one row per agent.

    Args:
      out: Where ``run`` left each agent's predictions, logs, and grades.
      agents: Whose results to read, in order.

    Returns:
      text: A Markdown table of per-task means, so agents graded on different
        numbers of tasks compare; cost is ``?`` unless every task has a price,
        and tokens ``?`` when no task's log says what it spent. Then the median
        wall time, model calls per task, the models served, cached input over
        all input, rate limits met, and runs out of time; each ``?`` where no
        log says, the cache rate where any leaves it unsaid.

    """
    rows = [
        [
            "agent",
            "resolved",
            "graded",
            "rate",
            "$/task",
            "in/task",
            "out/task",
            "wall p50",
            "turns/task",
            "model",
            "cache hit",
            "throttles",
            "timeouts",
            "credits/task",
        ],
    ]
    for a in agents:
        graded = _graded(out, a)
        rows.append(
            _row(out, a, graded=graded)
            if graded
            else [a, "-", "0", *["-"] * (len(rows[0]) - 3)],
        )
    widths = [max(len(r[c]) for r in rows) for c in range(len(rows[0]))]

    def line(row: Sequence[str]) -> str:
        cells = [
            row[0].ljust(widths[0]),
            *(v.rjust(widths[c]) for c, v in enumerate(row[1:], start=1)),
        ]
        return "| " + " | ".join(cells) + " |"

    rule = "|" + "|".join("-" * (w + 2) for w in widths) + "|"
    return "\n".join([line(rows[0]), rule, *map(line, rows[1:])])


def usage(agent: Agent, log: Path) -> Usage | None:
    """Return what ``agent`` spent on the task logged in ``log``; ``None`` without a log.

    Args:
      agent: Whose log it is: sagent's session, or the others' printed output.
      log: The task's log directory.

    Returns:
      usage: Its cost and tokens; Codex, agy, dsh, kimi and kiro print no cost.

    """
    if agent in ("sagent", "sagent-noskills"):
        return _sagent_usage(log / "session.jsonl")
    if agent == "kimi":
        return _kimi_usage(log / ".kimi-code")
    path = log / "stdout.txt"
    if not path.exists():
        return None
    lines = [
        s for s in path.read_text(encoding="utf-8").splitlines() if s.startswith("{")
    ]
    if agent == "claude":
        found = [
            result
            for s in lines
            if '"total_cost_usd"' in s and (result := _read(s, _ClaudeResult))
        ]
        if not found:
            return None
        result = found[-1]
        u = result["usage"]
        return Usage(
            cost_usd=result["total_cost_usd"],
            input_tokens=u["input_tokens"]
            + u["cache_creation_input_tokens"]
            + u["cache_read_input_tokens"],
            output_tokens=u["output_tokens"],
        )
    if agent == "agy":
        result = _agy_result(lines)
        spent: _AgyUsage = result.get("usage", {}) if result is not None else {}
        if not spent:
            return None
        # As sagent's google-cli counts it: input_tokens leaves out the cache reads.
        return Usage(
            cost_usd=None,
            input_tokens=_summed(
                [spent.get("input_tokens"), spent.get("cache_read_tokens")],
            ),
            output_tokens=spent.get("output_tokens"),
        )
    if agent == "dsh":
        return _dsh_usage(lines)
    if agent == "kiro":
        return _kiro_usage(lines)
    turns = [
        turn["usage"]
        for s in lines
        if '"turn.completed"' in s and (turn := _read(s, _CodexTurn))
    ]
    if not turns:
        return None
    return Usage(
        cost_usd=None,
        input_tokens=sum(t["input_tokens"] for t in turns),
        output_tokens=sum(t["output_tokens"] for t in turns),
    )


def stratified(tasks: Sequence[Task], size: int, *, seed: int) -> list[Task]:
    """Return ``size`` of ``tasks`` at random, each repository's share as in ``tasks``.

    Each repository gets the floor of its share; what is left goes to the
    largest remainders, so the shares sum to ``size``.

    Args:
      tasks: What to draw from.
      size: How many to draw; all of ``tasks`` when it is at least their number.
      seed: Which draw: the same seed draws the same tasks.

    Returns:
      sample: The tasks drawn, in the order of ``tasks``.

    """
    by_repo: dict[str, list[Task]] = {}
    for task in tasks:
        by_repo.setdefault(task.repo, []).append(task)
    repos = sorted(by_repo)
    shares = {r: size * len(by_repo[r]) / len(tasks) for r in repos}
    counts = {r: int(shares[r]) for r in repos}
    left = size - sum(counts.values())
    for r in sorted(repos, key=lambda r: counts[r] - shares[r])[:left]:
        counts[r] += 1
    chosen = {
        t.instance_id
        for r in repos
        for t in sorted(by_repo[r], key=partial(_rank, seed=seed))[: counts[r]]
    }
    return [t for t in tasks if t.instance_id in chosen]


def shuffled(tasks: Iterable[Task], *, seed: int) -> list[Task]:
    """Return ``tasks`` in the order ``seed`` sets, whatever order they came in."""
    return sorted(tasks, key=partial(_rank, seed=seed))


def _rank(task: Task, *, seed: int) -> str:
    """Return where ``task`` falls in the order ``seed`` sets."""
    return hashlib.sha256(f"{seed}:{task.instance_id}".encode()).hexdigest()


# Each agent a session spawns keeps its own journal in a folder beside its spawner's
# (journal/projects.py, ``child_journal``), and its spawner records only its price, as
# a charge naming it. So a price is read from the root journal alone, and every call's
# tokens from the journal of the agent that made it.
# ``None`` without a journal, or when no journal records a call or a charge.
def _sagent_usage(path: Path) -> Usage | None:
    """Return what sagent's session at ``path``, and every agent it spawned, spent."""
    if not path.exists():
        return None
    charged = _infos(path)
    spawned = [_infos(j) for j in sorted(path.parent.glob("*/**/session.jsonl"))]
    if not any([charged, *spawned]):
        return None
    # A charge names the agent it is for; every other record is a model call.
    calls = [
        (m, i) for infos in [charged, *spawned] for m, i in infos if "agent" not in i
    ]
    models = sorted({m for m, _ in calls})
    return Usage(
        cost_usd=sum(i["spend_usd"] for _, i in charged),
        input_tokens=_summed([_prompted(i) for _, i in calls]),
        output_tokens=_summed([i.get("response") for _, i in calls]),
        cache_read_tokens=_summed([i.get("cache_read") for _, i in calls]),
        turns=len(calls),
        model=next((m for m, i in reversed(charged) if "agent" not in i), ""),
        credits=sum(credits)
        if (credits := [i["credits"] for _, i in calls if "credits" in i])
        else None,
        by_model={
            m: ModelTokens(
                input_tokens=_summed([_prompted(i) for n, i in calls if n == m]),
                output_tokens=_summed([i.get("response") for n, i in calls if n == m]),
            )
            for m in models
        },
    )


def _infos(journal: Path) -> list[tuple[str, _SagentInfo]]:
    """Return each usage record ``journal`` holds, call or charge, beside its model."""
    return [
        (model, from_plain(dict(record.info), _SagentInfo))
        for model, record in calls_by_model(
            read_record(line) for line in journal.read_bytes().splitlines()
        )
    ]


# The journal leaves out a meter the provider did not report (agent/agent.py,
# ``_journaled``), so an absent key is a count unknown, never a zero.
def _prompted(call: _SagentInfo) -> int | None:
    """Return every prompt token of one call, cached or not; ``None`` if any is unsaid."""
    return _summed(
        [
            call.get("request"),
            call.get("cache_write"),
            call.get("cache_write_1h"),
            call.get("cache_read"),
        ],
    )


# Dsh 0.2.2's --json output prints no result and no model (its profile names the model):
# each model call ends a step, and the step's usage counts it, its inputTokens less the
# cache reads. A step a refused call ended carries no usage.
def _dsh_usage(lines: Sequence[str]) -> Usage | None:
    """Return what dsh's printed ``lines`` say it spent; ``None`` without a counted step."""
    objects = [o for s in lines if (o := _read(s, dict[str, object])) is not None]
    spent = [
        _object(o["usage"])
        for o in objects
        if o.get("type") == "status" and o.get("phase") == "step_end" and "usage" in o
    ]
    if not spent:
        return None
    return Usage(
        cost_usd=None,
        input_tokens=_summed(
            [
                _int(u.get(meter))
                for u in spent
                for meter in ("inputTokens", "cacheReadTokens", "cacheWriteTokens")
            ],
        ),
        output_tokens=_summed([_int(u.get("outputTokens")) for u in spent]),
        cache_read_tokens=_summed([_int(u.get("cacheReadTokens")) for u in spent]),
        turns=len(spent),
        throttles=sum(
            o.get("type") == "error" and "rate limit" in str(o).casefold()
            for o in objects
        ),
    )


# As Harbor's kimi_code_trajectory.py reads Kimi Code's session journal: one
# ``usage.record`` a model call, input split into uncached, cache read and written.
def _kimi_usage(home: Path) -> Usage | None:
    """Return what Kimi Code's journals under ``home`` say it spent; ``None`` without a call."""
    records = [
        o
        for wire in sorted(home.glob("sessions/*/session_*/agents/main/wire.jsonl"))
        for s in wire.read_bytes().decode(errors="replace").splitlines()
        if (o := _read(s, dict[str, object])) is not None
    ]
    spent = [
        _object(o.get("usage")) for o in records if o.get("type") == "usage.record"
    ]
    if not spent:
        return None
    models = [
        m
        for o in records
        if o.get("type") == "llm.request" and (m := str(o.get("model") or ""))
    ]
    return Usage(
        cost_usd=None,
        input_tokens=_summed(
            [
                _int(u.get(meter))
                for u in spent
                for meter in ("inputOther", "inputCacheRead", "inputCacheCreation")
            ],
        ),
        output_tokens=_summed([_int(u.get("output")) for u in spent]),
        cache_read_tokens=_summed([_int(u.get("inputCacheRead")) for u in spent]),
        turns=len(spent),
        model=models[-1] if models else "",
    )


# Unverified: Kiro's stream-json usage lines; its error record and their fields
# are as https://kiro.dev/docs/cli/headless/ ("Error records") names them.
def _kiro_usage(lines: Sequence[str]) -> Usage | None:
    """Return what Kiro's printed ``lines`` say it spent and met; ``None`` if nothing."""
    objects = [o for s in lines if (o := _read(s, dict[str, object])) is not None]
    spent = [_object(o.get("usage")) for o in objects if o.get("type") == "usage"]
    errors = [_object(o.get("data")) for o in objects if o.get("type") == "runError"]
    charged = [
        m["value"]
        for s in lines
        if '"metadata"' in s and (meta := _read(s, _KiroMetadata))
        for m in meta["data"].get("meteringUsage", [])
        if m["unit"] == "credit"
    ]
    if not spent and not errors and not charged:
        return None
    models = [m for o in objects if (m := str(o.get("model") or ""))]
    # A run that printed no usage line said no count at all.
    counted = spent or [{}]
    return Usage(
        cost_usd=None,
        input_tokens=_summed([_int(u.get("inputTokens")) for u in counted]),
        output_tokens=_summed([_int(u.get("outputTokens")) for u in counted]),
        cache_read_tokens=_summed(
            [_int(u.get("cacheReadInputTokens")) for u in counted],
        ),
        turns=len(spent),
        model=models[-1] if models else "",
        throttles=sum(
            e.get("errorType") == "ThrottlingException"
            or e.get("retryErrorType") == "THROTTLING"
            for e in errors
        ),
        credits=sum(charged) if charged else None,
    )


class _KiroCharge(TypedDict):
    value: float
    unit: str


class _KiroMetadataData(TypedDict, total=False):
    meteringUsage: list[_KiroCharge]


class _KiroMetadata(TypedDict):
    type: Literal["metadata"]
    data: _KiroMetadataData


class _SagentInfo(TypedDict, total=False):
    request: int
    response: int
    cache_write: int
    cache_write_1h: int
    cache_read: int
    # The journal prices every call and every charge; the meters it may leave out.
    spend_usd: Required[float]
    credits: float
    agent: str
    unreported: list[str]


class _ClaudeUsage(TypedDict):
    input_tokens: int
    cache_creation_input_tokens: int
    cache_read_input_tokens: int
    output_tokens: int


class _ClaudeResult(TypedDict):
    total_cost_usd: float
    usage: _ClaudeUsage


class _CodexUsage(TypedDict):
    input_tokens: int
    output_tokens: int


class _CodexTurn(TypedDict):
    usage: _CodexUsage


class _AgyUsage(TypedDict, total=False):
    input_tokens: int
    output_tokens: int
    cache_read_tokens: int


class _AgyResult(TypedDict):
    status: str
    usage: NotRequired[_AgyUsage]


class _AgyEvent(TypedDict):
    event: Literal["result"]
    result: _AgyResult


class _Prediction(TypedDict):
    instance_id: str
    model_patch: str
    exit_code: NotRequired[int]
    wall_sec: NotRequired[float]


class _Report(TypedDict):
    resolved: bool


# A run killed mid-write leaves its last line torn.
def _read[T](line: str, kind: type[T]) -> T | None:
    """Return ``line`` as ``kind``; ``None`` when it is no whole ``kind``."""
    try:
        return json_loads(line, kind)
    except ValueError:
        return None


def _graded(out: Path, agent: Agent) -> dict[str, bool]:
    """Return each task the harness finished for ``agent``, and whether it was resolved."""
    root = out / agent / "logs" / "run_evaluation" / agent / agent
    # The harness skips an empty patch and writes it no report; it resolved nothing.
    found: dict[str, bool] = {
        i: False for i, p in _predictions(out, agent).items() if not p["model_patch"]
    }
    for path in sorted(root.glob("*/report.json")):
        try:
            entries = json_loads(path.read_text(encoding="utf-8"), dict[str, _Report])
        # Malformed JSON or the wrong shape: a report the harness never finished.
        except ValueError:
            continue
        found.update({i: r["resolved"] for i, r in entries.items()})
    return found


def _predictions(out: Path, agent: Agent) -> dict[str, _Prediction]:
    """Return each whole prediction ``agent`` has made, by task."""
    predictions = out / agent / "predictions.jsonl"
    if not predictions.exists():
        return {}
    return {
        p["instance_id"]: p
        for line in predictions.read_bytes().decode().splitlines()
        if (p := _read(line, _Prediction))
    }


def _object(value: object) -> dict[str, object]:
    try:
        return from_plain(value, dict[str, object])
    except ReadError:
        return {}


def _int(value: object) -> int | None:
    """Return ``value`` if a log gave a count there; ``None`` if it gave none."""
    return value if isinstance(value, int) else None


def _summed(counts: Sequence[int | None]) -> int | None:
    """Return the counts' sum; ``None`` if any is unknown, as their total then is."""
    known = [c for c in counts if c is not None]
    return sum(known) if len(known) == len(counts) else None


def _done(predictions: Path) -> set[str]:
    """Return the tasks ``predictions`` already holds; raise on a line that is none."""
    if not predictions.exists():
        return set()
    return {
        from_plain(json_loads(line, dict[str, object]).get("instance_id"), str)
        for line in predictions.read_bytes().decode().splitlines()
        if line.strip()
    }


def _failed(agent: Agent, code: int, printed: Path) -> bool:
    """Return whether a run ended in error rather than in time or by its own choice."""
    if code == 124:
        return False
    if code != 0 or agent != "agy":
        return code != 0
    # The agy CLI also exits 0 on a refused login; its result says so.
    result = _agy_result(printed.read_text(encoding="utf-8").splitlines())
    return result is None or result["status"] != "SUCCESS"


def _agy_result(lines: Sequence[str]) -> _AgyResult | None:
    for line in reversed(lines):
        if '"result"' in line and (event := _read(line, _AgyEvent)) is not None:
            return event["result"]
    return None


# Return how it ended.
def _attempt(
    agent: Agent,
    task: Task,
    *,
    log: Path,
    mirrors: Mirrors,
    work: Path,
    model: str | None,
    effort: str,
    timeout_sec: float,
    hide: Sequence[Path],
    run: Runner,
) -> tuple[int, float, str]:
    """Run ``agent`` on ``task`` once, in a fresh checkout and log."""
    _set_aside(log)
    log.mkdir(parents=True)
    checkout = _checkout(task, mirror=mirrors.get(task.repo, run), work=work, run=run)
    installs = checkout.with_name(f"{checkout.name}.installs")
    shutil.rmtree(installs, ignore_errors=True)
    # What an earlier attempt left unremovable stays; this run is all it holds else.
    installs.mkdir(exist_ok=True)
    argv = _confined(
        command(agent, task, log=log, model=model, effort=effort),
        hide=hide,
        own=(checkout, log),
        installs=installs,
    )
    stdin = prompt(task) if agent.startswith("sagent") else ""
    try:
        started = time.monotonic()
        code = run(argv, checkout, stdin, timeout_sec, log / "stdout.txt")
        wall_sec = time.monotonic() - started
        patch = _patch(checkout, log=log, run=run)
    finally:
        shutil.rmtree(checkout, ignore_errors=True)
        shutil.rmtree(installs, ignore_errors=True)
    return code, wall_sec, patch


# A run left by an earlier attempt would be resumed: sagent continues the session
# file it is handed rather than starting the task afresh.
def _set_aside(log: Path) -> None:
    """Move an earlier attempt's ``log`` to the first free ``<log>.attempt-<n>``."""
    if not log.exists():
        return
    n = 1
    while (aside := log.with_name(f"{log.name}.attempt-{n}")).exists():
        n += 1
    _ = log.rename(aside)


# The runner's own python is first on the agent's PATH (uv run puts it there), so an
# agent's ``pip install`` landed in the runner's environment, and every later task
# imported it. Now it and its base interpreter are read-only, a user install goes to
# ``installs``, and the temp dir is the task's own: no install outlives its task.
def _confined(
    argv: Sequence[str],
    *,
    hide: Sequence[Path],
    own: Sequence[Path],
    installs: Path,
) -> list[str]:
    """Return ``argv`` niced, seeing each of ``hide`` empty but for the paths it ``own``s."""
    # The interpreter the venv is made from takes a ``--system`` install as gladly.
    pythons = dict.fromkeys(Path(p).resolve() for p in (sys.prefix, sys.base_prefix))
    frozen = [w for p in pythons for w in ("--ro-bind", str(p), str(p))]
    hidden = [w for p in hide for w in ("--tmpfs", str(p.resolve()))]
    kept = [
        w
        for p in (*own, installs)
        for w in ("--bind", str(p.resolve()), str(p.resolve()))
    ]
    return [
        "nice",
        "-n",
        "19",
        "bwrap",
        # A timeout or a stopped run kills only bwrap or its parent. Then its own
        # process namespace dies with it, and with that every process the agent
        # started; else they run on, unwatched, and edit the next task's tree.
        "--die-with-parent",
        "--unshare-pid",
        "--dev-bind",
        "/",
        "/",
        "--proc",
        "/proc",
        "--tmpfs",
        tempfile.gettempdir(),
        *hidden,
        *frozen,
        *kept,
        "--setenv",
        "PYTHONUSERBASE",
        str(installs.resolve()),
        "--setenv",
        "PIP_CACHE_DIR",
        str(installs.resolve() / "pip-cache"),
        "--chdir",
        str(own[0].resolve()),
        "--",
        *argv,
    ]


# Kimi prints only that its turn failed, and Kiro retries a 429 silently for minutes;
# each CLI's own log, under the HOME or home it was given, names the 429. Kimi logs
# in its home and, since 2.9.0, each session's model calls in that session's log.
def _limited(log: Path) -> bool:
    """Return whether the run logged in ``log`` met its account's rate limit or quota."""
    return any(
        marker in p.read_bytes()
        for p in (
            log / "stdout.txt",
            *log.glob(".kimi-code/**/kimi-code.log"),
            *log.glob(".kiro/logs/*/kiro.log"),
        )
        if p.exists()
        for marker in (
            b"RateLimitedError",
            b"statusCode=429",
            b'statusCode\\":429',
            b"ThrottlingException",
            b"THROTTLING",
            b"RESOURCE_EXHAUSTED",
        )
    )


@dataclass(slots=True, kw_only=True)
class _Hold:
    """When an agent may next start a run: never before a limit it met has passed."""

    clock: Callable[[], float] = time.monotonic
    sleep: Callable[[float], None] = time.sleep
    _until: float = field(default=0.0, init=False)
    _extending: threading.Lock = field(default_factory=threading.Lock, init=False)

    def wait(self) -> None:
        """Return once the hold, as long as it is extended meanwhile, has passed."""
        while (left := self._until - self.clock()) > 0:
            self.sleep(left)

    def extend(self, seconds: float) -> None:
        """Hold every run from now for ``seconds``; a shorter hold ends none sooner."""
        with self._extending:
            self._until = max(self._until, self.clock() + seconds)


# Return how long it took.
#
# An ACP ``initialize`` extracts it and starts no session, so spends no credit;
# ``--version`` and ``whoami`` do not extract it. A server still up after its stdin ends
# has extracted all the same, so its timeout is no failure.
def _kiro_warm(out: Path, *, run: Runner) -> float:
    """Extract Kiro's bundled runtime where each run reads it."""
    initialize: dict[str, PlainTree] = {
        "jsonrpc": "2.0",
        "id": 0,
        "method": "initialize",
        "params": {"protocolVersion": 1, "clientCapabilities": {}},
    }
    argv = ["env", f"KIRO_RUNTIME_DIR={cache_dir() / 'kiro-cli'}", "kiro-cli", "acp"]
    started = time.monotonic()
    _ = run(argv, out, json_dumps(initialize) + "\n", 30.0, _DEVNULL)
    return time.monotonic() - started


# Only the base and its history are fetched: no branch, tag, reflog entry, or alternate
# object store, so the agent cannot reach the upstream fix.
def _checkout(task: Task, *, mirror: Path, work: Path, run: Runner) -> Path:
    """Return a fresh checkout of the task's base commit, holding nothing later."""
    checkout = work / task.instance_id
    work.mkdir(parents=True, exist_ok=True)
    shutil.rmtree(checkout, ignore_errors=True)
    _must(run(["git", "init", "--quiet", str(checkout)], work, "", 600.0, None))
    for argv in (
        # Git 2.53 refuses to delete the pseudoref FETCH_HEAD, so it is never written.
        [
            "git",
            "fetch",
            "--quiet",
            "--no-tags",
            "--no-write-fetch-head",
            str(mirror),
            task.base_commit,
        ],
        ["git", "checkout", "--quiet", "--detach", task.base_commit],
        ["git", "reflog", "expire", "--expire=now", "--all"],
    ):
        _must(run(argv, checkout, "", 600.0, None))
    _require_base_only(checkout, task.base_commit, run=run)
    return checkout


def _require_base_only(checkout: Path, base_commit: str, *, run: Runner) -> None:
    """Raise unless ``checkout`` holds no ref and no commit past ``base_commit``."""
    printed = checkout.with_name(f"{checkout.name}.preflight")
    for argv in (
        ["git", "for-each-ref"],
        ["git", "log", "--all", "--oneline", f"{base_commit}.."],
    ):
        _must(run(argv, checkout, "", 600.0, printed))
        leaked = printed.read_bytes()
        printed.unlink()
        if leaked:
            raise RuntimeError(f"{' '.join(argv)} in {checkout} printed {leaked!r}")


def _patch(checkout: Path, *, log: Path, run: Runner) -> str:
    """Return what was changed in ``checkout``, new files included, as a diff."""
    _must(run(["git", "add", "--all"], checkout, "", 600.0, None))
    diff = log / "patch.diff"
    argv = ["git", "diff", "--cached", "--binary", f"--output={diff}"]
    _must(run(argv, checkout, "", 600.0, None))
    return diff.read_text(encoding="utf-8", errors="replace")


# The harness skips a task it already has a report for.
def _grade(
    agent: Agent,
    instances: Sequence[str],
    *,
    out: Path,
    dataset: str,
    workers: int,
    run: Runner,
) -> int:
    """Run the SWE-bench harness on ``agent``'s predictions of ``instances``; return its code."""
    root = out / agent
    predictions = root / "predictions.jsonl"
    if not predictions.exists():
        return 0
    argv = [
        "uvx",
        "--from",
        "swebench",
        "python",
        "-m",
        "swebench.harness.run_evaluation",
        "--dataset_name",
        dataset,
        "--predictions_path",
        str(predictions),
        "--max_workers",
        str(workers),
        "--run_id",
        agent,
        "--instance_ids",
        *instances,
    ]
    return run(_docker(argv), root, "", 24 * 3600.0, root / "grade.log")


def _docker(argv: list[str]) -> list[str]:
    """Return ``argv`` run in the ``docker`` group when this process is not yet in it."""
    if os.access(_DOCKER_SOCKET, os.W_OK):
        return argv
    # Joined to the group since login: only sg's new group set reaches the socket.
    return ["/usr/bin/sg", "docker", "-c", shlex.join(argv)]


def _exit_on_term(signum: int, frame: FrameType | None) -> NoReturn:
    """Exit as on Ctrl-C, unwinding, so cleanup in ``finally`` runs."""
    del frame
    raise SystemExit(128 + signum)


def _must(code: int) -> None:
    """Raise unless a command succeeded."""
    if code != 0:
        raise RuntimeError(f"a setup command failed with exit code {code}")


def _run(
    argv: Sequence[str],
    cwd: Path,
    stdin: str,
    timeout_sec: float,
    output: Path | None,
) -> int:
    """Run ``argv`` in ``cwd``; return its exit code, or 124 when it ran out of time."""
    with output.open("w", encoding="utf-8") if output else nullcontext() as sink:
        try:
            done = subprocess.run(  # noqa: S603 -- The argv is built here, never from input.
                list(argv),
                cwd=cwd,
                input=stdin,
                stdout=sink,
                stderr=subprocess.STDOUT if sink else None,
                text=True,
                timeout=timeout_sec,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return 124
    return done.returncode


def _add_arguments(parser: argparse.ArgumentParser) -> None:
    """Register the commands and their flags."""
    parser.add_argument(
        "command",
        nargs="?",
        default="run",
        choices=["run", "solve", "report", "order"],
    )
    parser.add_argument(
        "--agent",
        action="append",
        choices=AGENTS,
        default=[],
        help=(
            "Who solves; repeat for more (default: sagent, claude, codex; with --pair,"
            " its two). For report, whose results (default: every agent in the"
            " experiment)."
        ),
    )
    parser.add_argument(
        "--dataset",
        default=_DATASET,
        help="The Hugging Face dataset of tasks (default: SWE-bench Verified).",
    )
    parser.add_argument(
        "--instance",
        action="append",
        default=[],
        metavar="ID",
        help="A task to solve; repeat for more. Every task when none is given.",
    )
    parser.add_argument(
        "--sample",
        type=int,
        default=50,
        help=(
            "Solve this many tasks, each repository's share as in the dataset;"
            " 500 is all of Verified (default: 50)."
        ),
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Which sample --sample draws (default: 0).",
    )
    models = parser.add_mutually_exclusive_group()
    models.add_argument(
        "--model",
        help="Every agent's model; its default when omitted.",
    )
    models.add_argument(
        "--pair",
        choices=PAIRS,
        help=(
            "A provider's CLI against sagent on that provider's model, each its own"
            " (neon: agy; opus: claude; sol: codex; deepseek: dsh; kimi: kimi;"
            " ergo: kiro). Not with --model."
        ),
    )
    parser.add_argument(
        "--effort",
        choices=["none", "low", "medium", "high"],
        default="medium",
        help="Every agent's reasoning effort (default: medium).",
    )
    parser.add_argument(
        "--timeout-sec",
        type=float,
        default=1800.0,
        help="How long an agent may take on one task (default: 1800).",
    )
    parser.add_argument(
        "--jobs",
        type=int,
        default=2,
        help="Tasks each agent solves at once (default: 2).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=2,
        help="Tasks graded at once (default: 2).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        help=f"The experiment's directory (default: {_OUT}/<named by the flags>).",
    )
    parser.add_argument(
        "--mirrors",
        type=Path,
        default=Path("/opt/scratch/caches/swebench/repos"),
        help="Where each repository is mirrored once.",
    )
    parser.add_argument(
        "--work",
        type=Path,
        help=f"Where tasks are checked out while solved (default: {_WORK}/<experiment>).",
    )
    parser.add_argument(
        "--hide",
        type=Path,
        action="append",
        default=[],
        metavar="PATH",
        help=(
            "A path no agent may read, beside the mirrors, the checkouts, and the"
            " experiment's directory; repeat for more."
        ),
    )
    parser.add_argument(
        "--hold-sec",
        type=float,
        default=900.0,
        help=(
            "How long an agent waits after a task ends on a rate limit or quota"
            " before it tries that task again (default: 900)."
        ),
    )
    parser.add_argument(
        "--lockstep",
        action="store_true",
        help=(
            "Start no agent's next task until every other agent has started the one"
            " before it."
        ),
    )


def _tasks(
    dataset: str,
    *,
    instances: Sequence[str],
    sample: int,
    seed: int,
) -> list[Task]:
    """Return ``sample`` of the dataset's tasks, of those named else of all, in seed order."""
    rows = cast("Iterable[dict[str, object]]", load_dataset(dataset, split="test"))
    tasks = [
        Task(
            instance_id=str(row["instance_id"]),
            repo=str(row["repo"]),
            base_commit=str(row["base_commit"]),
            problem_statement=str(row["problem_statement"]),
        )
        for row in rows
        if not instances or row["instance_id"] in instances
    ]
    return shuffled(stratified(tasks, sample, seed=seed), seed=seed)


def _predicted(out: Path) -> list[Agent]:
    """Return each agent with predictions under ``out``."""
    return [a for a in AGENTS if (out / a / "predictions.jsonl").exists()]


def _row(out: Path, agent: Agent, *, graded: Mapping[str, bool]) -> list[str]:
    """Return ``agent``'s row of the report, over the tasks it has ``graded``."""
    resolved = sum(graded.values())
    known = [
        u for i in graded if (u := usage(agent, out / agent / "logs" / i)) is not None
    ]
    costs = [u.cost_usd for u in known if u.cost_usd is not None]
    priced = bool(costs) and len(costs) == len(known) == len(graded)
    n = len(known)
    predicted = _predictions(out, agent)
    ran = [predicted[i] for i in graded if i in predicted]
    walls = [p["wall_sec"] for p in ran if "wall_sec" in p]
    turns = [u.turns for u in known if u.turns is not None]
    # One task whose log leaves a count unsaid leaves its total, and any rate of it,
    # unknown.
    prompted = _summed([u.input_tokens for u in known])
    replied = _summed([u.output_tokens for u in known])
    cached = _summed([u.cache_read_tokens for u in known])
    throttles = [u.throttles for u in known if u.throttles is not None]
    charges = [u.credits for u in known if u.credits is not None]
    return [
        agent,
        str(resolved),
        str(len(graded)),
        f"{100.0 * resolved / len(graded):.0f}%",
        f"${sum(costs) / len(costs):.3f}" if priced else "?",
        f"{prompted / n / 1e3:.0f}k" if n and prompted is not None else "?",
        f"{replied / n / 1e3:.1f}k" if n and replied is not None else "?",
        f"{statistics.median(walls):.0f}s" if walls else "?",
        f"{sum(turns) / len(turns):.1f}" if turns else "?",
        ",".join(sorted({u.model for u in known if u.model})) or "?",
        # No prompt token at all has no cache rate either.
        f"{100.0 * cached / prompted:.0f}%"
        if prompted is not None and prompted > 0 and cached is not None
        else "?",
        str(sum(throttles)) if throttles else "?",
        str(sum(p.get("exit_code") == 124 for p in ran)) if ran else "?",
        # Credits not known for every task would undercount a mean of them.
        f"{sum(charges) / len(charges):.2f}"
        if charges and len(charges) == len(graded)
        else "?",
    ]
