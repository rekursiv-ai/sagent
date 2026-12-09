"""Run a coding agent: interactively on a terminal, or once on piped input.

A terminal on stdin opens the interactive screen; anything else is read to
its end as one prompt, answered, and printed. Sessions are journaled under
the per-project directory and resumable by id, from this directory or any.

``run`` prints through one ``Screen`` over the patched stdout, above the prompt:
its console writes there, and so do ``sys.stdout`` and ``sys.stderr`` until the
session ends.

Examples:
  python -m sagent                                   # interactive
  python -m sagent --provider anthropic --model sonnet
  echo 'fix the bug' | python -m sagent              # text in, text out
  python -m sagent --output-format json < prompt.txt
  python -m sagent --input-format stream-json --output-format stream-json < p.ndjson
  python -m sagent --resume 3f2a                     # resume by id prefix
  python -m sagent --model work@oaisub/gpt+highthink+fast
  python -m sagent --effort max --tool.Bash.display.output.lines 3,1
  python -m sagent login --provider oaisub --account work
  python -m sagent keyring set openai                 # save an API key privately
  python -m sagent mcp                               # the MCP commands
  python -m sagent mcp list                          # each MCP server's state
  python -m sagent mcp add -t http linear https://mcp.linear.app/mcp
  python -m sagent mcp login linear --headless       # sign in to a remote one

Every setting ``/help`` lists is a flag too, matched as the prompt matches it:
``--NAME VALUE``. They apply once the agent is built, in order, ``--model``
last, so what the model's name says wins. Every action the shell may run,
``/login`` and ``/mcp.add`` among them, is a command: ``sagent login ARGS``,
``sagent mcp add ARGS``, each with ``--help``.

"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Protocol, cast

import argparse
import asyncio
import contextlib
import functools
import hashlib
import itertools
import logging
import math
import os
import shlex
import signal
import sys
import time

from treekle import from_plain, json_dumps, json_loads
from wesearch.fetch import FetchSession

from sagent.agent.agent import Agent, NoShrinker, default_system_prompt
from sagent.agent.agents_md import TIERS, AgentsMdConfig
from sagent.agent.compaction.compactor import SummaryCompactor
from sagent.agent.compaction.pruner import Pruner
from sagent.agent.team import Team
from sagent.host import daemon
from sagent.host.shared import host_gate
from sagent.host.strings import ServeDirs
from sagent.journal.jsonl import JournalInUseError, JsonlJournal
from sagent.journal.legacy_journal import find_old, is_legacy, upgrade
from sagent.journal.projects import (
    find_sessions,
    latest_session,
    list_sessions,
    new_session_path,
    project_dir,
    unused_session_path,
)
from sagent.journal.types import Failed, ModelIdle, Succeeded, ToolCall, ToolMessage
from sagent.lib.asyncio_stalls import watch_stalls
from sagent.lib.files.owner_only import open_private
from sagent.lib.posix.attach import attach, viewers
from sagent.lib.posix.host import launch
from sagent.lib.posix.pids import (
    children,
    controlling_terminal,
    lock_holder,
    locked,
    unlocked_within,
)
from sagent.lib.posix.relay import real_fd, terminal_size
from sagent.lib.posix.sockets import accepts, socket_address
from sagent.lib.userdirs import config_dir, data_dir, state_dir
from sagent.providers.anthropic.cli import AnthropicCLI
from sagent.providers.catalog import ModelCatalog, default_provider
from sagent.providers.login import Logins
from sagent.providers.table import ModelTags
from sagent.runtime import types
from sagent.settings.exceptions import SettingError
from sagent.settings.flags import flags
from sagent.settings.harvest import harvest
from sagent.settings.match import match
from sagent.tools.agent_session import AgentSession
from sagent.tools.agent_spawn import AgentSpawn
from sagent.tools.builtin import TOOLS, builders
from sagent.tools.mcp import McpServer, McpSession, servers
from sagent.tools.mcp_settings import add_config_arguments
from sagent.tools.remote import Link, RemoteSession, local_link, saved, tls_link
from sagent.tools.types import ToolContext
from sagent.tools.watch import watched_reply
from sagent.tui import keyring
from sagent.tui.prompt import (
    OPEN_TREE,
    Input,
    Panes,
    PromptSource,
    prompt_text,
    repaint_on_change,
)
from sagent.tui.render import error_text, login_text, logins_spent_text, suspended_text
from sagent.tui.slash import Commands, apply_setting, help_text, owners_without_agent
from sagent.tui.theme import ThemeState
from sagent.tui.types import CommandOutput, Frame, ThinkingView


if TYPE_CHECKING:
    from collections.abc import (
        AsyncGenerator,
        Awaitable,
        Callable,
        Generator,
        Iterable,
        Mapping,
    )

    from prompt_toolkit import PromptSession
    from prompt_toolkit.auto_suggest import AutoSuggestFromHistory
    from prompt_toolkit.history import FileHistory
    from prompt_toolkit.key_binding import DynamicKeyBindings
    from prompt_toolkit.patch_stdout import StdoutProxy
    from prompt_toolkit.styles import DynamicStyle
    from treekle import PlainTree

    from sagent.agent.agents_md import Tier
    from sagent.agent.types import (
        Agent as AgentProtocol,
        Factory,
        Shrinker,
    )
    from sagent.journal.projects import SessionInfo
    from sagent.model.types import Response
    from sagent.providers.types import (
        Model,
        ModelCatalog as Catalog,
    )
    from sagent.settings.types import Setting
    from sagent.tools.types import Tool
    from sagent.tui.console import ConsolePrinter, Screen, terminal_console
    from sagent.tui.tree import pick
    from sagent.tui.views import Views
    from sagent.tui.welcome import print_welcome
else:
    from wrapt import lazy_import

    # The screen: ``opened`` builds a headless agent too, for a caller that never
    # draws. These bring ``markdown_it``, ``rich`` and ``prompt_toolkit``.
    ConsolePrinter = lazy_import("sagent.tui.console", "ConsolePrinter")
    Screen = lazy_import("sagent.tui.console", "Screen")
    terminal_console = lazy_import("sagent.tui.console", "terminal_console")
    pick = lazy_import("sagent.tui.tree", "pick")
    Views = lazy_import("sagent.tui.views", "Views")
    print_welcome = lazy_import("sagent.tui.welcome", "print_welcome")
    PromptSession = lazy_import("prompt_toolkit", "PromptSession")  # 80 ms cold.
    AutoSuggestFromHistory = lazy_import(
        "prompt_toolkit.auto_suggest",
        "AutoSuggestFromHistory",
    )
    FileHistory = lazy_import("prompt_toolkit.history", "FileHistory")
    DynamicKeyBindings = lazy_import("prompt_toolkit.key_binding", "DynamicKeyBindings")
    StdoutProxy = lazy_import("prompt_toolkit.patch_stdout", "StdoutProxy")
    DynamicStyle = lazy_import("prompt_toolkit.styles", "DynamicStyle")


__all__ = [
    "Flags",
    "OpenAgent",
    "StartError",
    "main",
    "opened",
    "parse_flags",
    "run",
    "signals",
]


logger = logging.getLogger(__name__)


def main() -> int:
    """Run the agent.

    Returns:
      code: The process exit code.

    """
    argv = sys.argv[1:]
    try:
        return _run(argv)
    # ``signals`` answers the first SIGINT by cancelling the run, which
    # ``asyncio.run`` re-raises as ``CancelledError``: uncaught, a Ctrl+C
    # printed a traceback and exited 1.
    except (KeyboardInterrupt, asyncio.CancelledError):
        return 130


class Flags(Protocol):
    """Parsed command-line flags."""

    allow_providers: str
    name: str
    system_prompt: str | None
    append_system_prompt: str
    compact: bool
    compactor: str
    prune: bool
    tools: list[str] | None
    max_budget_usd: float | None
    max_tool_call_rounds: int | None
    session: Path | None
    hosted_session: Path | None
    ephemeral: bool
    resume: str | None
    continue_: bool
    resume_all: bool
    continue_all: bool
    resume_limit: int
    resume_persistent: bool
    add_dir: list[Path]
    directives: frozenset[Tier]
    mcp_config: list[str]
    strict_mcp_config: bool
    history: Path | None
    output_format: str
    input_format: str
    log_level: str | None
    watch: str


def parse_flags(argv: Sequence[str]) -> tuple[Flags, Sequence[tuple[str, str]]]:
    """Parse ``argv`` as ``sagent`` does: its flags, and the settings given as flags.

    Args:
      argv: The command line, without the program.

    Returns:
      flags: The flags argparse knows.
      given: Each setting given as ``--NAME VALUE``, its name and value, in order.

    """
    # No ``allow_abbrev``: ``flags`` takes every word argparse does not know as a
    # setting, so an abbreviation never reaches argparse to be expanded.
    parser = argparse.ArgumentParser(
        description=(__doc__ or "").strip(),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    static = _add_arguments(parser)
    try:
        rest, given = flags(argv, static=static)
    except ValueError as e:
        parser.error(str(e))
    return cast("Flags", parser.parse_args(rest)), given


@dataclass(frozen=True, kw_only=True, slots=True)
class OpenAgent:
    """An agent ``opened`` built and opened, and what its screen is built on."""

    agent: Agent
    catalog: ModelCatalog
    team: Team
    remote: RemoteSession
    """The machines whose tools the agent reaches."""

    links: Sequence[Link]
    """The links sagent built ``remote`` with: each saved host's, then this machine's
    daemon's, which is left out when opened with ``use_daemon=False``."""

    screen: ThinkingView
    """Whether reasoning shows, as ``--screen.thinking`` left it."""

    theme: ThemeState


class StartError(Exception):
    """The agent could not be built; the text says why, as ``Error: ...`` prints it."""


@contextlib.asynccontextmanager
async def opened(
    flags: Flags,
    *,
    given: Sequence[tuple[str, str]],
    interactive: bool,
    user: str | None,
    use_daemon: bool = True,
    tools: Sequence[Tool] = (),
) -> AsyncGenerator[OpenAgent]:
    """Build the agent ``flags`` and the settings ``given`` describe, and open it.

    Args:
      flags: The parsed flags.
      given: Each setting given as a flag, as :func:`parse_flags` returns it.
      interactive: Whether a person watches at a terminal: the welcome prints, logs
        go to the session's ``.log`` file, and a long rate limit is waited out.
      user: Whose session it is, as the caller knows them from a sign-in of its
        own; the model is told, and a message that names them needs no label.
        ``None`` tells the model no name: sagent itself holds a model login, and no
        identity of the person.
      use_daemon: Whether to start this machine's sagent daemon and link it, which
        carries messages between the agents of the sessions on this machine. Without,
        none is started and none is linked.
      tools: Tools of the caller's own, such as ``tool(function, name=...)`` makes,
        offered after sagent's and the MCP servers'. ``--tools`` chooses among them
        as among the others. Each object is shared, not copied: the agent, its
        children and its watcher all call it.

    Yields:
      opened: The agent, open, with its persistent children started again.

    Raises:
      StartError: A flag or a setting does not hold, a server would not start, or
        two tools have one name.
      JournalInUseError: Another process holds the journal.

    """
    cwd = Path.cwd()
    screen = _Screen()
    theme = ThemeState()
    Logins(AnthropicCLI.default_login_path(), own_directory=True).move_in()
    async with (
        ModelCatalog() as catalog,
        Team(catalog=catalog) as team,
        FetchSession() as fetch,
        contextlib.AsyncExitStack() as servers_stack,
    ):
        try:
            name = _provider_name(catalog, flags.allow_providers)
            model = catalog.model("default", current=name)
            wanted = _wanted(
                servers(cwd, flags=flags.mcp_config, strict=flags.strict_mcp_config),
                tools=flags.tools,
            )
            remotes = saved()
            # Checked before the journal is made, so a mistyped name leaves no
            # session behind; a server's own tools are known only once it connects.
            _chosen_tools(
                flags,
                known=[
                    *_tool_names(built=TOOLS, given=[t.name for t in tools]),
                    *(n for n in flags.tools or () if any(s.names(n) for s in wanted)),
                ],
            )
        except (KeyError, OSError, ValueError) as e:
            raise StartError(error_text(e)) from e
        path = _session_path(flags, cwd=cwd, interactive=interactive)
        serve = ServeDirs(
            secrets=config_dir() / "rekursiv-ai" / "secrets" / "sagent" / "serve",
            state=state_dir() / "rekursiv-ai" / "sagent" / "serve",
        )
        if use_daemon:
            _ = await daemon.ensure(serve)
        catalog.gate = fetch.gate = host_gate()
        links = [tls_link(r) for r in remotes]
        if use_daemon:
            links.append(local_link(socket_address(serve.state / "daemon.sock")))
        remote = RemoteSession(links, journal=path, team=team)
        # Before the servers connect: at a terminal, what they log must reach the
        # session's file, not overlay the screen.
        _logging(flags.log_level, path=path, interactive=interactive)
        # From here a start error first closes what is open, as returning did before
        # this raised: an exit told of the error could swallow it, and a generator
        # that neither yields nor raises fails as one that "didn't yield".
        try:
            mcp = await servers_stack.enter_async_context(McpSession(wanted))
            _ = await servers_stack.enter_async_context(remote)
            chosen = _tools(
                flags,
                cwd=cwd,
                team=team,
                remote=remote,
                mcp=mcp.tools(),
                tools=tools,
            )
        except ValueError as e:
            await servers_stack.aclose()
            raise StartError(error_text(e)) from e
        journal = JsonlJournal(path) if path is not None else None
        agent = _agent(
            flags,
            model=model,
            tools=chosen,
            journal=journal,
            tool_context=ToolContext(cwd=cwd, fetch_session=fetch),
            interactive=interactive,
            user=user,
        )
        async with contextlib.AsyncExitStack() as stack:
            if journal is not None:
                try:
                    await stack.enter_async_context(journal)
                except JournalInUseError:
                    await servers_stack.aclose()
                    raise
            # What the session stood comes back first; the flags apply on top.
            try:
                await agent.recall(catalog)
                # The team signs in as the session did, until a flag says otherwise.
                catalog.use_account(agent.account)
                system = _system(flags)
                if system is not None:
                    agent.system_prompt = system
                label = team.join(agent, label=flags.name)
                commands = Commands(
                    agent,
                    catalog=catalog,
                    team=team,
                    print_output=_dropped,
                    screen=screen,
                    panes=Panes(),
                    theme=theme,
                )
                await _configure(
                    harvest(commands.owners()),
                    catalog=catalog,
                    given=given,
                )
            except ValueError as e:
                await stack.aclose()
                await servers_stack.aclose()
                raise StartError(error_text(e)) from e
            if interactive:
                print_welcome(folder=cwd, theme=theme.current)
                described = ModelTags.from_settings(
                    agent.model.capability,
                    agent.model.settings,
                    provider=agent.model.provider.name,
                    account=catalog.account,
                )
                sys.stderr.write(f"[/model] {described}\n")
            await stack.enter_async_context(agent)
            spawn = agent.tools.get("AgentSpawn")
            if flags.resume_persistent and isinstance(spawn, AgentSpawn):
                await spawn.resume(label)
            yield OpenAgent(
                agent=agent,
                catalog=catalog,
                team=team,
                remote=remote,
                links=links,
                screen=screen,
                theme=theme,
            )


async def run(
    agent: AgentProtocol,
    *,
    catalog: Catalog,
    team: Team,
    history: Path | None = None,
    show_thinking: bool = False,
    print_batch_sec: float = 0.2,
    theme: ThemeState | None = None,
    commands: Callable[..., Commands] | None = None,
) -> None:
    """Show ``agent``'s session and take what the user types, until they quit.

    Args:
      agent: An open agent.
      catalog: Where the model's settings find models.
      team: The session's agents, ``agent`` among them: those ``/send``, ``/halt``
        and ``/kill`` may reach by label.
      history: The input history; the per-user one when omitted.
      show_thinking: Whether reasoning shows; ``/screen.thinking`` flips it.
      print_batch_sec: How long prints above the prompt gather into one repaint;
        quitting waits out the last one.
      theme: The screen's shared theme; terminal-native when omitted.
      commands: Builds each view's commands, as ``Views`` takes it; ``Commands``
        when omitted. Another front end on the same agent passes its own to run its
        lines on the commands the screen runs what is typed on.

    """
    theme = theme if theme is not None else ThemeState()
    path = (
        history
        if history is not None
        else state_dir() / "rekursiv-ai" / "sagent" / "repl-history"
    )
    # Made now: Enter writes history before it clears the line, so a missing
    # directory would leave the sent text in the prompt. Private: it is all
    # the user typed.
    os.close(open_private(path, os.O_WRONLY))
    # Not ``patch_stdout``: it builds its proxy with no way to set the batch time.
    # Whatever else writes to the terminal, such as a library's warning, goes through
    # the printer's screen, so a result below it names its call again. A stall past
    # a frame logs the code holding the loop, which a keystroke waits behind.
    with (
        watch_stalls(threshold_sec=0.05),
        StdoutProxy(sleep_between_writes=print_batch_sec, raw=True) as proxy,
        contextlib.redirect_stdout(screen := Screen(proxy)),
        contextlib.redirect_stderr(screen),
    ):
        printer = ConsolePrinter(
            terminal_console(screen),
            show_thinking=show_thinking,
            theme=theme,
        )

        def shown() -> int:
            return printer.output_width

        # Children resumed before the printer existed copied the default; later
        # spawns inherit this from their parent.
        for member in team.values():
            member.runtime.tool_context.columns = shown
        entry = Input()
        views = Views(
            agent,
            team=team,
            printer=printer,
            catalog=catalog,
            commands=commands if commands is not None else Commands,
            switched=lambda: setattr(source, "panes", views.current.panes),
            theme=theme,
        )
        session = _prompt_session(views, entry=entry, history=path)
        source = PromptSource(session, panes=views.current.panes, notice=printer.note)
        background = [
            asyncio.create_task(
                repaint_on_change(
                    session.app.invalidate,
                    lambda: Frame(
                        deferred=views.current.deferred.frame(),
                        input=entry.frame(),
                        status=views.current.status.frame(),
                    ),
                ),
            ),
            asyncio.create_task(views.watch()),
        ]
        try:
            while (line := await source.line()) is not None:
                if line == OPEN_TREE:
                    await _tree(views)
                    continue
                try:
                    if await views.current.commands(line):
                        break
                    session.app.invalidate()
                except Exception as e:
                    logger.warning("command %r failed", line, exc_info=True)
                    printer.error(error_text(e), prose=True)
        finally:
            for task in background:
                task.cancel()
            await views.aclose()
    journal = agent.session.journal.path
    if journal is not None:
        ways = {
            f"sagent --resume {journal.parent.name}": "this session",
            "sagent --continue": "the latest in this directory",
            "sagent --resume": "pick one in this directory",
            "sagent --continue-all": "the latest anywhere",
            "sagent --resume-all": "pick one anywhere",
        }
        column = max(map(len, ways)) + 3
        # The printer's screen writes to the proxy, closed by now with the session.
        sys.stderr.write(
            "\n".join(
                ["Resume this session with:"]
                + [f"{command:<{column}}# {what}" for command, what in ways.items()],
            )
            + "\n",
        )


# Public, so another front end on ``opened`` answers signals as this one does.
@contextlib.contextmanager
def signals() -> Generator[None]:
    """Cancel the running task on the first SIGINT or SIGTERM; exit on the second.

    Yields:
      None: While the block runs, the two signals are answered here.

    """
    loop = asyncio.get_running_loop()
    task = asyncio.current_task()
    assert isinstance(task, asyncio.Task)
    hits = 0

    def handle() -> None:
        nonlocal hits
        hits += 1
        if hits > 1:
            os._exit(1)
        task.cancel()

    for sig in (signal.SIGINT, signal.SIGTERM):
        with contextlib.suppress(NotImplementedError):
            loop.add_signal_handler(sig, handle)
    try:
        yield
    finally:
        for sig in (signal.SIGINT, signal.SIGTERM):
            with contextlib.suppress(NotImplementedError, RuntimeError):
                loop.remove_signal_handler(sig)


def _prompt_session(views: Views, *, entry: Input, history: Path) -> PromptSession[str]:
    """Return the prompt: what waits over ``> ``, status under, for the agent shown."""
    return PromptSession(
        lambda: prompt_text(views.current.deferred, entry),
        multiline=True,
        erase_when_done=True,
        history=FileHistory(str(history)),
        auto_suggest=AutoSuggestFromHistory(),
        bottom_toolbar=views.toolbar,
        key_bindings=DynamicKeyBindings(lambda: views.current.keys),
        style=DynamicStyle(views.theme.prompt_style),
    )


# Nothing may print while the tree is up: a print suspends a full-screen app.
async def _tree(views: Views) -> None:
    """Show the tree; show the agent picked, or the one before with what it did."""
    views.hold()
    picked: str | None = None
    try:
        picked = await pick(
            views.team,
            focused=views.current.label,
            kill=views.kill,
            cancel=views.cancel,
            theme=views.theme.current,
        )
    finally:
        views.release(show=picked is None or picked == views.current.label)
    if picked is not None and picked in views.team:
        views.focus(picked)


def _run(argv: list[str]) -> int:
    """Run what ``argv`` names: an action, a session here, or one at its host."""
    if argv[:1] == ["daemon"]:
        return daemon.main(argv[1:])
    if argv[:1] == ["keyring"]:
        return keyring.main(argv[1:])
    if argv and not argv[0].startswith("-"):
        return asyncio.run(_action(argv))
    parsed, given = parse_flags(argv)
    journal = _hosted_journal(parsed)
    if journal is None:
        return asyncio.run(_main(parsed, given=given))
    _ = asyncio.run(
        daemon.ensure(
            ServeDirs(
                secrets=config_dir() / "rekursiv-ai" / "secrets" / "sagent" / "serve",
                state=state_dir() / "rekursiv-ai" / "sagent" / "serve",
            ),
        ),
    )
    return _resume(
        journal,
        command=[
            sys.executable,
            "-P",
            "-m",
            "sagent",
            *argv,
            "--hosted-session",
            str(journal),
        ],
    )


# A setting is no flag here: ``flags`` hands argparse only what this knows.
def _add_arguments(parser: argparse.ArgumentParser) -> frozenset[str]:
    """Register flags on ``parser``; return every option string it now knows."""
    actions = [*_session_arguments(parser), *_run_arguments(parser)]
    return frozenset(
        ("-h", "--help", *(o for action in actions for o in action.option_strings)),
    )


def _session_arguments(parser: argparse.ArgumentParser) -> list[argparse.Action]:
    """Register what picks the session and its journal."""
    source = parser.add_mutually_exclusive_group()
    return [
        source.add_argument(
            "--session",
            type=Path,
            help="Journal file to write and resume.",
        ),
        source.add_argument(
            "--ephemeral",
            action="store_true",
            help="Keep no journal and no memories.",
        ),
        source.add_argument(
            "--resume",
            nargs="?",
            const="",
            metavar="ID",
            help="Resume a session: by id prefix, or pick one for this directory.",
        ),
        source.add_argument(
            "--continue",
            dest="continue_",
            action="store_true",
            help="Resume this directory's latest session.",
        ),
        source.add_argument(
            "--resume-all",
            action="store_true",
            help="Pick a session from every directory.",
        ),
        source.add_argument(
            "--continue-all",
            action="store_true",
            help="Resume the latest session of any directory.",
        ),
        # The journal the terminal that started the host already picked.
        parser.add_argument("--hosted-session", type=Path, help=argparse.SUPPRESS),
        parser.add_argument(
            "--resume-limit",
            type=_positive_int,
            default=20,
            metavar="N",
            help="Sessions the picker lists (default: %(default)s).",
        ),
        parser.add_argument(
            "--resume-persistent",
            action=argparse.BooleanOptionalAction,
            default=True,
            help="Restart the persistent agents a resumed session left running"
            " (default: on).",
        ),
        parser.add_argument(
            "--history",
            type=Path,
            metavar="PATH",
            help="Input history file (default: the per-user one).",
        ),
        parser.add_argument(
            "--output-format",
            choices=("text", "json", "stream-json"),
            default="text",
            help="Piped mode: the reply, the reply as JSON, or every event as NDJSON.",
        ),
        parser.add_argument(
            "--input-format",
            choices=("text", "stream-json"),
            default="text",
            help="Piped mode: text, or NDJSON prompt objects joined by blank lines.",
        ),
        parser.add_argument(
            "--log-level",
            default=os.environ.get("SAGENT_LOG_LEVEL"),
            choices=("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"),
            help="Log level; interactive logs go to the session's .log file.",
        ),
        parser.add_argument(
            "--watch",
            default="",
            metavar="TEXT",
            help="Piped mode: start the agent's watcher, which may only read the"
            " session and message, and send it TEXT, as /send parent does; each"
            " message it sends the idle agent runs another turn.",
        ),
    ]


def _run_arguments(parser: argparse.ArgumentParser) -> list[argparse.Action]:
    """Register what builds the agent: its tools, prompt, caps, and helpers."""
    return [
        _allow_providers_argument(parser),
        parser.add_argument(
            "--name",
            default="Agent",
            help="The agent's label in its team (default: %(default)s).",
        ),
        parser.add_argument(
            "--system-prompt",
            help="System prompt replacing the default one.",
        ),
        parser.add_argument(
            "--append-system-prompt",
            default="",
            help="Instructions added after the system prompt.",
        ),
        parser.add_argument(
            "--compact",
            action=argparse.BooleanOptionalAction,
            default=True,
            help="Compact the session when the window fills (default: on).",
        ),
        parser.add_argument(
            "--compactor",
            choices=["summary", "session-audit"],
            default="summary",
            help="How to compact: condense what the model sees, or audit the whole"
            " session from its journal (default: summary).",
        ),
        parser.add_argument(
            "--prune",
            action=argparse.BooleanOptionalAction,
            default=True,
            help="Note old tool output the model may prune, and drop what it queues"
            " once that costs less than keeping it cached (default: on).",
        ),
        parser.add_argument(
            "--tools",
            nargs="+",
            metavar="NAME",
            help="Tools to load, or 'none'. Default: every tool, without Memory"
            " when --ephemeral.",
        ),
        parser.add_argument(
            "--max-budget-usd",
            type=_positive_float,
            metavar="USD",
            help="Most the session may spend on model calls.",
        ),
        parser.add_argument(
            "--max-tool-call-rounds",
            type=_positive_int,
            metavar="N",
            help="Most tool-call rounds one prompt may run. Default: no cap.",
        ),
        parser.add_argument(
            "--add-dir",
            type=Path,
            nargs="+",
            default=[],
            metavar="DIR",
            help="More directories whose AGENTS.md files extend the prompt.",
        ),
        parser.add_argument(
            "--directives",
            type=_tiers,
            default=TIERS,
            metavar="TIERS",
            help="The tiers of AGENTS.md files and skills read, comma separated:"
            " Managed, User, Project, Local. Default: every one. An agent whose"
            " folders another account writes reads Managed alone.",
        ),
        *add_config_arguments(parser),
    ]


# A session and an action (``sagent login``) narrow the catalog alike.
def _allow_providers_argument(parser: argparse.ArgumentParser) -> argparse.Action:
    """Register ``--allow-providers`` on ``parser``."""
    return parser.add_argument(
        "--allow-providers",
        default=os.environ.get("SAGENT_ALLOW_PROVIDERS", ""),
        metavar="LIST",
        help="Comma-separated providers this agent and the agents it spawns"
        " may use; $SAGENT_PROVIDER joins them. Default:"
        " $SAGENT_ALLOW_PROVIDERS, else every provider.",
    )


# Only a real terminal: a host's pty stands in for this descriptor.
def _hosted_journal(flags: Flags) -> Path | None:
    """Return the journal a session at a terminal runs hosted on; ``None`` to run here."""
    if (
        flags.ephemeral
        or flags.hosted_session is not None
        or not os.isatty(real_fd(sys.stdin))
    ):
        return None
    # Named, not made: the hosted session makes it once its flags check out.
    return _session_path(
        flags,
        cwd=Path.cwd(),
        interactive=True,
        mint=unused_session_path,
    )


# Outside any event loop: a prompt read on a worker thread outlives Ctrl+C, and
# ``asyncio.run`` then waits on it forever.
def _resume(journal: Path, *, command: Sequence[str]) -> int:
    """Attach this terminal to ``journal``'s session, starting its host if none runs."""
    address = _host_address(journal)
    log = address.with_suffix(".log")
    if not accepts(address):
        if locked(journal):
            status = _take_over(journal)
            if status is not None:
                return status
        ready = launch(
            address,
            command,
            log=log,
            winsize=terminal_size(real_fd(sys.stdin)),
            timeout_sec=30.0,
        )
        # Not ready also when another terminal's host took the address first.
        if ready is not True and not accepts(address):
            why = "did not start in time" if ready is None else "failed to start"
            sys.stderr.write(f"Error: the session's host {why}; see {log}\n")
            return 1
    read_only = _join(journal, address)
    if read_only is None:
        return 0
    return asyncio.run(_attach(journal, address=address, log=log, read_only=read_only))


def _host_address(journal: Path) -> Path:
    """Return the socket the host of ``journal``'s session listens on; one per journal."""
    hosts = state_dir() / "rekursiv-ai" / "sagent" / "hosts"
    hosts.mkdir(parents=True, exist_ok=True, mode=0o700)
    digest = hashlib.blake2b(os.fsencode(journal.resolve()), digest_size=8)
    return socket_address(hosts / f"{digest.hexdigest()}.sock")


# A holder with no host is a sagent from before hosting: nothing can attach to it,
# so killing it is the only way back in.
def _take_over(
    journal: Path,
    *,
    term_sec: float = 10.0,
    kill_sec: float = 10.0,
) -> int | None:
    """Offer to kill ``journal``'s holder; ``None`` once free, else the status to exit."""
    pid = lock_holder(journal)
    session = journal.parent.name
    if pid is None:
        sys.stderr.write(
            f"Error: session {session} is open in another process,"
            " which has no host to attach to.\n",
        )
        return 1
    terminal = controlling_terminal(pid) or "no terminal"
    running = len(children(pid))
    commands = "command" if running == 1 else "commands"
    answer = _ask(
        f"Session {session} is open in pid {pid} ({terminal}, {running} {commands}"
        " running). [K]ill it and resume / [Q]uit: ",
    )
    if answer.strip().lower() not in ("k", "kill"):
        return 0
    for sig, seconds in ((signal.SIGTERM, term_sec), (signal.SIGKILL, kill_sec)):
        with contextlib.suppress(ProcessLookupError):
            os.kill(pid, sig)
        if unlocked_within(journal, seconds=seconds):
            return None
    sys.stderr.write(f"Error: pid {pid} still holds session {session}.\n")
    return 1


def _join(journal: Path, address: Path) -> bool | None:
    """Ask how to join a hosted session; False takes it over, True watches, None leaves."""
    # None: the host ended in between; the attach then says so.
    try:
        count = asyncio.run(viewers(address))
    except OSError:
        count = None
    if count is None or count == 0:
        return False
    others = "terminal" if count == 1 else "terminals"
    answer = _ask(
        f"Session {journal.parent.name} is attached in {count} other {others}."
        " [A]ttach here / [R]ead-only / [Q]uit: ",
    )
    return {"a": False, "r": True}.get(answer.strip().lower()[:1])


async def _attach(journal: Path, *, address: Path, log: Path, read_only: bool) -> int:
    """Attach this terminal to the host of ``journal``'s session listening at ``address``."""
    try:
        status = await attach(address, read_only=read_only, take_over=not read_only)
    except OSError:
        sys.stderr.write(
            f"Error: the session ended before it could attach; see {log}\n",
        )
        return 1
    if status is None:
        sys.stderr.write(
            "\n[sagent] Detached; the session runs on. Attach again with:"
            f" sagent --resume {journal.parent.name}\n",
        )
        return 0
    return status


def _ask(question: str) -> str:
    """Ask ``question`` on stderr; return the line typed, empty at the end of input."""
    sys.stderr.write(question)
    sys.stderr.flush()
    return cast(str, sys.stdin.readline())


async def _main(flags: Flags, *, given: Sequence[tuple[str, str]]) -> int:
    """Build the agent from ``flags`` and the settings ``given``; run it until done."""
    interactive = sys.stdin.isatty()
    try:
        # Sagent holds a model login and no identity of the person at the terminal.
        async with opened(flags, given=given, interactive=interactive, user=None) as o:
            with signals():
                if interactive:
                    await run(
                        o.agent,
                        catalog=o.catalog,
                        team=o.team,
                        history=flags.history,
                        show_thinking=o.screen.show_thinking,
                        theme=o.theme,
                    )
                    return 0
                if flags.watch:
                    watcher = await _watcher(o.team, o.agent, flags.watch)
                    return await _headless(o.agent, flags, watcher=watcher)
                return await _headless(o.agent, flags)
    except (StartError, JournalInUseError) as e:
        sys.stderr.write(f"Error: {e}\n")
        return 1


# The allow list bounds the team too: a spawned agent finds its models in the same
# catalog. ``$SAGENT_PROVIDER`` joins it, never fails it.
def _provider_name(catalog: ModelCatalog, allow: str) -> str:
    """Narrow ``catalog`` to ``--allow-providers``; return the provider to start on."""
    allowed = [p.strip() for p in allow.split(",") if p.strip()]
    provider = os.environ.get("SAGENT_PROVIDER")
    if not allowed:
        return catalog.name(provider if provider is not None else default_provider())
    if provider is None:
        return catalog.allow(allowed)[0]
    _ = catalog.allow([*allowed, provider])
    return catalog.name(provider)


# The MCP actions need no model, so they run where no provider is set up; only
# an action of the agent's own, such as ``login``, builds one.
async def _action(argv: Sequence[str]) -> int:
    """Run the action ``sagent NAME... ARGS`` names, as ``/NAME ARGS`` runs it."""
    # Its lines are the output; what goes wrong goes to the log, as interactive.
    _logging(os.environ.get("SAGENT_LOG_LEVEL"), path=None, interactive=True)
    try:
        found = await _dispatch(
            harvest(owners_without_agent(cwd=Path.cwd(), print_output=_print_to_shell)),
            argv,
        )
        return await _agent_action(argv) if found is None else found
    # As at the prompt: what an action did not turn into a message, said as one.
    except Exception as e:
        logger.warning("command %r failed", argv, exc_info=True)
        _print_to_shell(CommandOutput(text=error_text(e), tone="error"))
        return 1


async def _agent_action(argv: Sequence[str]) -> int:
    """Run the agent's action ``argv`` names, after the setting flags it gives."""
    words = _command_words(argv)
    named = [a.name for a in Commands.actions() if a.cli]
    if not any(tuple(words[: len(name)]) == name for name in named):
        return _unknown(argv)
    screen = _Screen()
    allow = argparse.ArgumentParser(
        add_help=False,
        allow_abbrev=False,  # pragma: no mutate[truthiness] -- argparse reads its truth.
    )
    _allow_providers_argument(allow)
    allowed, argv = allow.parse_known_args(argv)
    Logins(AnthropicCLI.default_login_path(), own_directory=True).move_in()
    async with ModelCatalog() as catalog, Team(catalog=catalog) as team:
        name = _provider_name(catalog, cast(str, allowed.allow_providers))
        agent = Agent(model=catalog.model("default", current=name))
        _ = team.join(agent)
        commands = Commands(
            agent,
            catalog=catalog,
            print_output=_print_to_shell,
            screen=screen,
            panes=Panes(),
            team=team,
        )
        settings = harvest(commands.owners())

        async def apply_flags(action: Setting, tail: list[str]) -> list[str]:
            rest, given = flags(tail, static=_action_options(action, tail, settings))
            commands.provider_named = await _configure(
                settings,
                catalog=catalog,
                given=given,
            )
            return rest

        found = await _dispatch(settings, argv, configure=apply_flags)
    # Never None: ``settings`` holds each action ``named`` lists, checked above.
    assert isinstance(found, int)
    return found


def _unknown(argv: Sequence[str]) -> int:
    """Say ``argv`` names no command; return the exit code."""
    words = " ".join(_command_words(argv))
    _print_to_shell(
        CommandOutput(
            text=f"unknown command: sagent {words}; see sagent --help",
            tone="error",
        ),
    )
    return 2


async def _dispatch(
    settings: Sequence[Setting],
    argv: Sequence[str],
    *,
    configure: Callable[[Setting, list[str]], Awaitable[list[str]]] | None = None,
) -> int | None:
    """Run the action ``argv`` names, or list its group; ``None`` if it names neither."""
    words = _command_words(argv)
    actions = [s for s in settings if s.cli and s.value is None]
    for n in range(len(words), 0, -1):
        named = tuple(words[:n])
        action = next((a for a in actions if a.name == named), None)
        if action is not None:
            tail = list(argv[n:])
            rest = tail if configure is None else await configure(action, tail)
            return (
                0
                if await apply_setting(
                    action,
                    shlex.join(rest),
                    print_output=_print_to_shell,
                )
                else 1
            )
        if not any(a.name[:n] == named for a in actions):
            continue
        if len(words) > n or any(w not in ("-h", "--help") for w in argv[n:]):
            _print_to_shell(
                CommandOutput(
                    text=f"unknown command: sagent {' '.join(words)};"
                    f" see sagent {' '.join(named)} --help",
                    tone="error",
                ),
            )
            return 2
        text = help_text(
            settings,
            ".".join(named),
            spell=lambda name: f"sagent {' '.join(name)}",
        )
        _print_to_shell(CommandOutput(text=text, tone="note"))
        return 0
    return None


def _command_words(argv: Sequence[str]) -> list[str]:
    """Return the words before the first flag: an action's name, and what follows."""
    return list(itertools.takewhile(lambda w: not w.startswith("-"), argv))


# Its own first: a setting's letters may spell an action's option, as ``--out``
# spells ``model.thinking.output``. One naming nothing, or naming an action, is left
# for the action to refuse. Matched as ``_configure`` matches it: ``--add`` spells
# ``screen.theme.default.added`` by its letters, yet there names ``mcp.add``.
def _action_options(
    action: Setting,
    tail: Sequence[str],
    settings: Sequence[Setting],
) -> frozenset[str]:
    """Return the ``--NAME`` words of ``tail`` that are ``action``'s, not a setting's."""
    cli = [s for s in settings if s.cli]
    before = tail[: tail.index("--")] if "--" in tail else tail
    unnamed = {
        option
        for word in before
        if (option := word.partition("=")[0]).startswith("--")
        and ((named := match(cli, option[2:])) is None or named.value is None)
    }
    return action.flags | unnamed


def _print_to_shell(output: CommandOutput) -> None:
    """Print what a command run from the shell says: an error to stderr, else stdout."""
    if output.tone == "error":
        sys.stderr.write(f"Error: {output.text}\n")
    else:
        sys.stdout.write(f"{output.text}\n")


def _system(flags: Flags) -> str | None:
    """Return the system prompt the flags give; ``None`` when they give none."""
    system = flags.system_prompt
    if flags.append_system_prompt:
        base = system if system is not None else default_system_prompt()
        system = f"{base}\n\n{flags.append_system_prompt}"
    return system


# At a terminal a long rate limit is waited out, the user watching; piped, it ends the
# run, whose caller decides. ``--runtime.retry`` says otherwise.
def _agent(
    flags: Flags,
    *,
    model: Model,
    tools: Sequence[Tool],
    journal: JsonlJournal | None,
    tool_context: ToolContext,
    interactive: bool,
    user: str | None,
) -> Agent:
    """Return the root agent ``flags`` describe, not yet opened."""
    audits = flags.compactor == "session-audit"
    compactor: Factory[Shrinker] = (
        (
            functools.partial(SummaryCompactor, style="session-audit")
            if audits
            else SummaryCompactor
        )
        if flags.compact
        else NoShrinker
    )
    pruner: Factory[Shrinker] = Pruner if flags.prune else NoShrinker
    return Agent(
        model=model,
        tools=tools,
        system_prompt=_system(flags),
        journal=journal,
        compactor=compactor,
        pruner=pruner,
        tool_context=tool_context,
        max_rounds=flags.max_tool_call_rounds,
        max_spend_usd=flags.max_budget_usd,
        persistent_retry=interactive,
        agents_md=AgentsMdConfig(
            additional_dirs=tuple(flags.add_dir),
            tiers=flags.directives,
        ),
        user=user,
    )


# The account applies first, so every model a later setting names signs in as it; then
# the model, so each other flag is checked against it; then the model again, so what
# its name says wins over a flag for the same choice.
async def _configure(
    harvested: Sequence[Setting],
    *,
    catalog: Catalog,
    given: Sequence[tuple[str, str]],
) -> bool:
    """Apply the settings ``given``; return whether one of them named the provider."""
    settings = [s for s in harvested if s.cli]
    chosen: list[tuple[Setting, str]] = []
    for name, value in given:
        setting = match(settings, name)
        if setting is None:
            raise SettingError(f"--{name} names no setting; see /help")
        chosen.append((setting, value))
    account, model, provider = (
        ("model", "provider", "account"),
        ("model",),
        ("model", "provider"),
    )
    named = {s.name: v for s, v in chosen if s.name in (model, provider)}
    rest = [(s, v) for s, v in chosen if s.name not in (model, provider)]
    if named:
        spec = named.get(model, "default")
        if provider in named and not _owned(catalog, spec):
            spec = f"{_named(catalog, named[provider])}/{spec}"
        whole = (next(s for s in settings if s.name == model), spec)
        rest = [whole, *rest, whole]
    for setting, value in sorted(rest, key=lambda c: c[0].name != account):
        try:
            await setting.apply(value)
        except ValueError as e:
            name = ".".join(setting.name)
            raise SettingError(f"[--{name}] {error_text(e)}") from e
    return provider in named


def _owned(catalog: Catalog, model: str) -> bool:
    """Return whether ``model`` names its own provider, as ``[ACCOUNT@]P/M`` does."""
    prefix, slash, _ = model.partition("/")
    try:
        catalog.name(prefix.rpartition("@")[2])
    except ValueError:
        return False
    return bool(slash)


def _named(catalog: Catalog, provider: str) -> str:
    """Return the provider ``--provider`` names, as the setting would refuse it."""
    try:
        return catalog.name(provider)
    except ValueError as e:
        raise SettingError(f"[--model.provider] {error_text(e)}") from e


def _dropped(output: CommandOutput) -> None:
    """Drop what a command run from a flag says; a failure raises instead."""
    del output


# All for none.
#
# A server named by no tool is never started, so ``--tools none`` connects none.
def _wanted(found: Sequence[McpServer], *, tools: list[str] | None) -> list[McpServer]:
    """Return the servers of ``found`` that ``--tools`` names a tool of."""
    if tools is None:
        return list(found)
    return [s for s in found if any(s.names(name) for name in tools)]


def _tools(
    flags: Flags,
    *,
    cwd: Path,
    team: Team,
    remote: RemoteSession,
    mcp: Sequence[Tool] = (),
    tools: Sequence[Tool] = (),
) -> list[Tool]:
    """Return the tools ``--tools`` names: sagent's, the MCP servers', ``tools``."""
    built = builders(cwd=cwd, team=team, remote=remote, tiers=flags.directives)
    names = _chosen_tools(
        flags,
        known=_tool_names(
            built=built,
            served=[t.name for t in mcp],
            given=[t.name for t in tools],
        ),
    )
    made = {t.name: t for t in (*mcp, *tools)}
    chosen = {name: made[name] if name in made else built[name]() for name in names}
    return list(chosen.values())


# A name is the model's only way to say which tool it calls, so of two with one
# name, one would never be called.
def _tool_names(
    *,
    built: Iterable[str],
    served: Iterable[str] = (),
    given: Iterable[str] = (),
) -> list[str]:
    """Return sagent's tool names, the MCP servers', then ``given``; raise on a twin."""
    known: dict[str, str] = {}
    for source, names in (
        ("sagent's built-ins", built),
        ("an MCP server", served),
        ("opened(tools=...)", given),
    ):
        for name in names:
            if name in known:
                raise ValueError(
                    f"tool {name} is given twice: by {known[name]} and by {source}",
                )
            known[name] = source
    return list(known)


def _chosen_tools(flags: Flags, *, known: Sequence[str]) -> list[str]:
    """Return the tools ``--tools`` asks for, of ``known``; every one when unset."""
    named = flags.tools
    names = list(known) if named is None else [] if named == ["none"] else list(named)
    if flags.ephemeral and "Memory" in names:
        if named is not None:
            raise ValueError("--ephemeral saves no memories; drop Memory from --tools.")
        names.remove("Memory")
    unknown = sorted(set(names) - set(known))
    if unknown:
        raise ValueError(
            f"unknown tools {', '.join(unknown)}; known: {', '.join(known)}",
        )
    return names


def _session_path(
    flags: Flags,
    *,
    cwd: Path,
    interactive: bool,
    mint: Callable[[Path], Path] = new_session_path,
) -> Path | None:
    """Return the journal :func:`_journal_path` picks, an old log upgraded first."""
    path = _journal_path(flags, cwd=cwd, interactive=interactive, mint=mint)
    if path is not None and is_legacy(path) and not upgrade(path):
        sys.stderr.write("[resume] nothing to resume; starting fresh.\n")
        return mint(project_dir(cwd))
    return path


def _journal_path(
    flags: Flags,
    *,
    cwd: Path,
    interactive: bool,
    mint: Callable[[Path], Path] = new_session_path,
) -> Path | None:
    """Return the journal ``--session``, ``--resume`` and the rest pick; ``None`` for none."""
    here = project_dir(cwd)
    if flags.ephemeral:
        return None
    if flags.hosted_session is not None:
        return flags.hosted_session
    if flags.session is not None:
        return flags.session
    found: SessionInfo | None = None
    if flags.continue_:
        found = latest_session(here)
    elif flags.continue_all:
        found = next(iter(find_sessions("", limit=1)), None)
    elif flags.resume is not None and flags.resume:
        path = _by_prefix(flags.resume, here=here)
        sys.stderr.write(f"[resume] {path}\n")
        return path
    elif flags.resume is not None or flags.resume_all:
        listed = (
            find_sessions("", limit=flags.resume_limit + 1)
            if flags.resume_all
            else list_sessions(here, limit=flags.resume_limit + 1)
        )
        found = _pick(listed, cap=flags.resume_limit) if interactive else None
    if found is not None:
        sys.stderr.write(f"[resume] {found.path}\n")
        return found.path
    if (
        flags.continue_
        or flags.continue_all
        or flags.resume is not None
        or flags.resume_all
    ):
        sys.stderr.write("[resume] nothing to resume; starting fresh.\n")
    return mint(here)


# This directory first, then every one: a prefix unique here wins even when another
# project shares it. Ambiguity in the scope that matched is an error, never a guess.
def _by_prefix(prefix: str, *, here: Path) -> Path:
    """Return the journal or old log of the one session ``prefix`` names; else exit."""
    for scope, root in (("this directory", here), ("all projects", None)):
        matches = [
            *(s.path for s in find_sessions(prefix, root=root)),
            *find_old(prefix, root=root),
        ]
        if len(matches) > 1:
            ids = ", ".join(sorted(path.parent.name for path in matches))
            sys.stderr.write(f"[resume] {prefix!r} is ambiguous in {scope}: {ids}.\n")
            raise SystemExit(1)
        if matches:
            return matches[0]
    sys.stderr.write(f"[resume] no session matching {prefix!r}.\n")
    raise SystemExit(1)


def _pick(sessions: Sequence[SessionInfo], *, cap: int) -> SessionInfo | None:
    """Ask which of ``sessions`` to resume; ``None`` when none is chosen."""
    if not sessions:
        return None
    shown = sessions[:cap]
    if len(sessions) > cap:
        sys.stderr.write(f"  (showing {cap} sessions; older ones hidden)\n")
    now = time.time()
    for i, s in enumerate(shown, start=1):
        title = s.title if len(s.title) <= 60 else s.title[:59] + "…"
        sys.stderr.write(
            f"  [{i:>2}] {_ago(now - s.mtime):>7} · {s.records:>4} records"
            f" · {title or '(no user messages)'}\n",
        )
    while True:
        line = _ask("Resume which? [1] ")
        if not line:
            return None
        raw = line.strip()
        if not raw:
            return shown[0]
        if not raw.isdigit():
            sys.stderr.write(f"  not a number: {raw!r}\n")
            continue
        return shown[int(raw) - 1] if 0 < int(raw) <= len(shown) else None


def _ago(seconds: float) -> str:
    """Return ``seconds`` as ``12s ago``, ``5m ago``, ``3h ago``, or ``2d ago``."""
    s = max(0, int(seconds))
    for unit, size in (("d", 86_400), ("h", 3_600), ("m", 60)):
        if s >= size:
            return f"{s // size}{unit} ago"
    return f"{s}s ago"


# Interactive logs never touch stderr: any write there overlays the prompt.
def _logging(level: str | None, *, path: Path | None, interactive: bool) -> None:
    """Send logs to stderr when piped, to the session's ``.log`` when interactive."""
    if not interactive:
        if level is not None:
            logging.basicConfig(
                level=logging.WARNING,
                format="%(asctime)s %(levelname)s %(name)s: %(message)s",
            )
            logging.getLogger("sagent").setLevel(level)
        return
    logging.lastResort = logging.NullHandler()
    root = logging.getLogger()
    root.handlers = [
        h
        for h in root.handlers
        if isinstance(h, logging.FileHandler)
        or not isinstance(h, logging.StreamHandler)
    ]
    log = (
        path.with_suffix(".log")
        if path is not None
        else data_dir() / "rekursiv-ai" / "sagent" / "repl.log"
    )
    # Private, as the journal it sits beside is.
    os.close(open_private(log, os.O_WRONLY))
    handler = logging.FileHandler(log)
    handler.setFormatter(
        logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"),
    )
    root.addHandler(handler)
    logging.getLogger("sagent").setLevel(level or "DEBUG")


async def _watcher(team: Team, agent: Agent, text: str) -> Agent:
    """Start ``agent``'s watcher, reading its session and messaging; send ``text``."""
    # When the watcher messages the user, the line lands on stderr.
    team.to_user = _tell_user
    own = agent.runtime.tool_context.label
    existing = team.above(own)
    label = (
        existing
        if existing is not None
        else await AgentSpawn(team=team).start_watcher(own, tools=(AgentSession.name,))
    )
    team.send("user", label, text)
    return team[label]


def _tell_user(sender: str, text: str) -> None:
    """Write what an agent tells the user to stderr: headless shows no screen."""
    sys.stderr.write(f"[{sender} → user] {text}\n")


async def _headless(
    agent: AgentProtocol,
    flags: Flags,
    *,
    watcher: Agent | None = None,
) -> int:
    """Answer stdin as one prompt; print the reply as ``--output-format`` says."""
    raw = await asyncio.to_thread(sys.stdin.read)
    if flags.input_format == "stream-json":
        try:
            prompts = [
                p
                for line in raw.splitlines()
                if line.strip()
                if (
                    p := from_plain(
                        json_loads(line, dict[str, object]).get("prompt"),
                        str,
                        default="",  # pragma: no mutate[truthiness] -- A falsy prompt is dropped.
                    )
                )
            ]
        except ValueError as e:
            sys.stderr.write(f"Error: invalid stream-json input: {e}\n")
            return 1
        prompt = "\n\n".join(prompts)
    else:
        prompt = raw.strip()
    if not prompt:
        sys.stderr.write("Error: no input on stdin.\n")
        return 1
    stream = flags.output_format == "stream-json"

    def emit(record: Mapping[str, PlainTree]) -> None:
        sys.stdout.write(json_dumps(record) + "\n")
        sys.stdout.flush()

    def observe(event: types.RuntimeEvent) -> None:
        for record in _records(event, tools=agent.tools):
            emit(record)

    if stream:
        agent.runtime.observers.append(observe)
    try:
        reply = await watched_reply(agent, prompt=prompt, watcher=watcher)
    except Exception as e:  # noqa: BLE001 -- Any failure of the turn is the run's result.
        message = error_text(e)
        if flags.output_format == "text":
            sys.stderr.write(f"Error: {message}\n")
        else:
            emit({"error": message})
        return 1
    finally:
        if stream:
            agent.runtime.observers.remove(observe)
    if flags.output_format == "text":
        sys.stdout.write(reply + "\n")
    else:
        emit({"content": reply, **({"descriptor": "result"} if stream else {})})
    return 0


def _records(
    event: types.RuntimeEvent,
    *,
    tools: Mapping[str, Tool],
) -> list[dict[str, PlainTree]]:
    """Return ``event`` as stream-json records; none for an event not streamed."""
    if isinstance(event, types.ModelResponseTextStreamed):
        return [{"descriptor": "text/plain", "content": event.text}]
    if isinstance(event, types.ModelResponseThinkingStreamed):
        return [{"descriptor": "text/x-thinking", "content": event.text}]
    ended = event.outcome if isinstance(event, types.ModelResponseCompleted) else None
    if isinstance(ended, Succeeded):
        return [
            {
                "descriptor": "text/x-tool-label",
                "call_id": call.call_id,
                "content": tool.summary(call.arguments)
                if (tool := tools.get(call.name))
                else call.name,
            }
            for call in _calls(ended.value)
        ]
    # A detached call streams its stand-in, marked, then its result when it lands. A
    # stand-in is the note it shows; what a call run apart wrote since is pending too,
    # and shows its output, so it is no stand-in.
    if isinstance(event, ToolMessage):
        return [
            {
                "descriptor": "application/x-tool-result",
                "call_id": event.call_id,
                "content": event.text(),
                "is_error": event.is_error or None,
                **(
                    {"stub": event.state}
                    if event.state == "cancelled"
                    or (event.state == "pending" and event.shown is not None)
                    else {}
                ),
            },
        ]
    # A turn that failed, not a call: after a call that failed the turn may go on.
    if isinstance(event, ModelIdle) and isinstance(event.outcome, Failed):
        return [
            {
                "descriptor": "application/x-error",
                "content": error_text(event.outcome.exception),
            },
        ]
    if isinstance(event, types.ModelResponseSuspended):
        notices = (
            [logins_spent_text(event), suspended_text(event)]
            if event.reset_at_by_login
            else [suspended_text(event)]
        )
        return [{"descriptor": "text/x-notice", "content": n} for n in notices]
    if isinstance(event, types.LoginSwitched):
        return [{"descriptor": "text/x-notice", "content": login_text(event)}]
    return []


def _calls(response: Response) -> list[ToolCall]:
    """Return the tool calls of a model turn."""
    return [r for r in response.records if isinstance(r, ToolCall)]


def _tiers(raw: str) -> frozenset[Tier]:
    """Parse ``--directives``: tiers of AGENTS.md files, comma separated."""
    named = [word.strip() for word in raw.split(",") if word.strip()]
    unknown = sorted(set(named) - TIERS)
    if unknown or not named:
        raise argparse.ArgumentTypeError(
            f"{raw!r} names no tiers of: {', '.join(sorted(TIERS))}",
        )
    return frozenset(tier for tier in TIERS if tier in named)


def _positive_int(raw: str) -> int:
    """Parse a count of at least one."""
    try:
        value = int(raw)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected an integer, got {raw!r}") from None
    if value < 1:
        raise argparse.ArgumentTypeError(f"must be >= 1, got {value}")
    return value


def _positive_float(raw: str) -> float:
    """Parse a finite amount above zero."""
    try:
        value = float(raw)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected a number, got {raw!r}") from None
    if math.isnan(value) or math.isinf(value) or value <= 0.0:
        raise argparse.ArgumentTypeError(f"must be finite and > 0, got {raw}")
    return value


@dataclass(slots=True, kw_only=True)
class _Screen:
    """Whether reasoning shows, settled by ``--screen.thinking`` before a screen opens."""

    show_thinking: bool = False
