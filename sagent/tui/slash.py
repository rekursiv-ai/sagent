"""Slash commands: every setting and action a user reaches, harvested from its owner.

``/NAME ARGS`` runs the ``Setting`` ``NAME`` matches: exactly, by its last
segments, or by its letters in order (``/effort``, ``/eff`` and
``/model.thinking.effort`` are one setting). A bare setting shows its value
and what it may take; a bare action runs. The owners, in the order a name
several match picks from:

::

    (actions)        quit, exit, help, clear, compact, halt, kill, send, ...
    model.*          the agent's model: AgentModel
    tool.NAME.*      each tool's display: ToolDisplaySettings
    tool.Recall.*    the server and the session Recall searches: RecallSettings
    runtime.*        when a call detaches, how a rate limit waits: RuntimeSettings
    screen.*         whether reasoning shows: ScreenSettings
    mcp.*            the MCP servers, added, removed, signed in: McpSettings
    host, host.*     this machine's tool server, and its strings: HostSettings
    remote.*         other machines' tool servers, saved and forgotten: RemoteSettings

A compaction or a clear runs as a task, so the prompt stays live: ``/halt``
still reaches a long one.

A setting an agent chooses rolls down: each child that has not chosen it
takes it too, and passes it on. ``default`` on a child gives its choice up and
takes its parent's again; on a root it is a fresh model's.

``/LABEL.NAME ARGS`` is ``/send LABEL /NAME ARGS``, for a label or relation:
``/children.effort high``, ``/parent.watcher off``. ``/send parent`` from a
root with no parent starts its watcher first.

Commands made with ``allowed`` run only the settings and actions it names, on this
agent and on each it sends a line to; every other is refused with one line, and
``/help`` lists only what they run.

Typical usage example:

  commands = Commands(agent, catalog=catalog, print_output=scrollback.show, screen=printer,
                      panes=panes)
  done = await commands("/compact keep the API design")
"""

from __future__ import annotations

from collections.abc import Callable, Coroutine
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING, Literal, cast

import argparse
import asyncio
import fnmatch
import logging
import os
import re

from sagent.host.settings import HostSettings
from sagent.host.strings import ServeDirs
from sagent.journal.types import AgentIdle, UserMessage
from sagent.lib.userdirs import config_dir, state_dir
from sagent.providers.login import SIGN_IN_ERRORS, headless_wanted
from sagent.providers.saved_key import HasSavedKey
from sagent.providers.types import HasLogin, HasLogins
from sagent.runtime import types
from sagent.settings.exceptions import SettingError
from sagent.settings.flags import ActionParser
from sagent.settings.harvest import harvest
from sagent.settings.match import match
from sagent.settings.types import Setting
from sagent.tools.agent_spawn import AgentSpawn
from sagent.tools.mcp_settings import McpSettings
from sagent.tools.recall import Recall
from sagent.tools.remote_settings import RemoteSettings
from sagent.tui.prompt import Panes
from sagent.tui.render import error_text
from sagent.tui.settings.model import AgentModel
from sagent.tui.settings.recall import RecallSettings
from sagent.tui.settings.runtime import RuntimeSettings
from sagent.tui.settings.screen import ScreenSettings
from sagent.tui.settings.tool import ToolDisplaySettings
from sagent.tui.theme import ThemeState
from sagent.tui.types import CommandOutput


if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from sagent.agent.team import Team
    from sagent.agent.types import Agent
    from sagent.providers.types import ModelCatalog, Provider
    from sagent.settings.types import HasSettings
    from sagent.tui.types import ThinkingView


__all__ = [
    "Action",
    "Allowed",
    "Commands",
    "apply_setting",
    "help_text",
    "owners_without_agent",
]


logger = logging.getLogger(__name__)


# Relations ``/send`` and ``/LABEL.NAME`` resolve from the agent the commands act on.
_RELATIONS = frozenset({"parent", "children", "ancestors", "descendants"})

# Settings of one agent or terminal alone, never rolled down to its children.
_OWN = frozenset({("watcher",), ("screen", "theme")})


class Commands:
    """Runs typed lines: a setting or action, or a message to the agent.

    Args:
      agent: What the commands change.
      catalog: Where the model's settings find models.
      print_output: Where each command says what it did.
      screen: Whether reasoning shows; ``/screen.thinking`` flips it.
      panes: What waits, emptied by ``/kill all``.
      team: The session's agents, reachable by label; a lone agent's holds it alone.
      focus: Shows the agent a label names, for ``/focus``; ``None`` where
        there is no screen to show it.
      screens: Each agent's screen settings, by label; ``None`` shares ``screen``.
      theme: The terminal's color theme, shared across agent views.
      allowed: The only settings and actions a line runs; ``None`` runs every one.

    """

    def __init__(
        self,
        agent: Agent,
        *,
        catalog: ModelCatalog,
        print_output: Callable[[CommandOutput], None],
        screen: ThinkingView,
        panes: Panes,
        team: Team,
        focus: Callable[[str], None] | None = None,
        screens: Callable[[str], ThinkingView] | None = None,
        theme: ThemeState | None = None,
        allowed: Allowed | None = None,
    ) -> None:
        self.theme = theme if theme is not None else ThemeState()
        self.agent = agent
        self.team = team
        self.catalog = catalog
        self.print_output = print_output
        self.screen = screen
        self.panes = panes
        self.focus = focus
        self.screens = screens
        self.allowed = allowed
        self.done = False
        """Whether ``/quit`` or ``/exit`` ran."""
        self.provider_named = False
        """Whether the command line named the provider, as ``sagent login --provider``
        does: only then does ``login`` save an API key."""
        self._tasks: set[asyncio.Task[None]] = set()
        self._children: dict[str, Commands] = {}

    def owners(self) -> list[tuple[tuple[str, ...], HasSettings]]:
        """Return what exports settings, each after where it is mounted, in order.

        Returns:
          owners: These actions, the model, each tool, where Recall searches, the
            runtime, the screen, then the MCP servers.

        """
        tools = self.agent.runtime.tools
        return [
            ((), self),
            (("model",), AgentModel(agent=self.agent, catalog=self.catalog)),
            *(
                (("tool", name), ToolDisplaySettings(tools=tools, name=name))
                for name in tools
            ),
            *(
                (("tool", name), RecallSettings(tools=tools))
                for name, tool in tools.items()
                if isinstance(tool, Recall)
            ),
            (("runtime",), RuntimeSettings(runtime=self.agent.runtime)),
            (("screen",), ScreenSettings(view=self.screen, theme=self.theme)),
            *owners_without_agent(
                cwd=self.agent.runtime.tool_context.origin,
                print_output=self.print_output,
            ),
        ]

    def reachable(self) -> list[Setting]:
        """Return the settings and actions a line runs: every one, or those allowed.

        Returns:
          settings: Harvested from :meth:`owners`, in order, less what is not allowed.

        """
        allowed = self.allowed
        settings = harvest(self.owners())
        return (
            settings
            if allowed is None
            else [s for s in settings if allowed.allows(s.name)]
        )

    def settings(self) -> list[Setting]:
        """Return the actions, first, so a short name reaches them before a setting.

        Returns:
          settings: Each of ``actions``, run on this agent, then ``watcher``.

        """
        return (
            [
                Setting(
                    name=a.name,
                    help_short=a.help_short,
                    help_long=a.help_long,
                    usage=a.usage,
                    value=None if a.value is None else partial(a.value, self),
                    apply=partial(a.run, self),
                    cli=a.cli,
                    flags=a.flags,
                    prose=a.prose,
                )
                for a in self.actions()
            ]
            + self._watching()
            + self._peer_messaging()
        )

    def _peer_messaging(self) -> list[Setting]:
        team, own = self.team, self._label
        if own not in team:
            return []

        def value() -> str:
            return "on" if team.peer_messaging(own) else "off"

        async def apply(args: str) -> str:
            if args not in ("on", "off", "default"):
                raise SettingError(f"{args!r} is not one of: on, off, default")
            team.choose(own, "peer-messaging", None if args == "default" else args)
            return value()

        async def inherit(args: str) -> str:
            del args
            return value()

        return [
            Setting(
                name=("peer-messaging",),
                help_short="participate in cross-session discovery and messaging",
                usage="on|off|default",
                value=value,
                options=lambda: ("on", "off", "default"),
                apply=apply,
                inherit=inherit,
                cli=True,
            ),
        ]

    # Listed with no agent, so the shell knows a command before it builds a model.
    # Each runs ``Commands``' own method, never a subclass's override: the shell lists
    # these before any instance exists.
    @classmethod
    def actions(cls) -> list[Action]:
        """Return each action ``quit`` to ``login``, as yet run on no agent.

        Returns:
          actions: Each action's name, help, and what runs it.

        """
        login = _login_parser()
        return [
            Action(name=("quit",), help_short="end the session", run=Commands._quit),
            Action(name=("exit",), help_short="end the session", run=Commands._quit),
            Action(
                name=("help",),
                help_short="this list, or all one setting says",
                usage="[NAME]",
                run=Commands._help,
            ),
            Action(
                name=("clear",),
                help_short="wipe context (the journal keeps it)",
                run=Commands._clear,
            ),
            Action(
                name=("compact",),
                help_short="compact history",
                usage="[hints]",
                run=Commands._compact,
            ),
            Action(
                name=("recompact",),
                help_short="compact history",
                usage="[hints]",
                run=Commands._compact,
            ),
            Action(
                name=("halt",),
                help_short="stop the model call (Ctrl+C), or the agents'",
                usage="[AGENTS]",
                run=Commands._halt,
            ),
            Action(
                name=("kill",),
                help_short="cancel tool calls, or kill a persistent child",
                usage="ID|LABEL|all",
                run=Commands._kill,
            ),
            Action(
                name=("send",),
                help_short="message agents, or run a /COMMAND on them",
                help_long="AGENTS: a label, parent, children, ancestors, descendants,"
                " all, a*glob, {a,b}, or /regex/. /send parent from a root with no"
                " parent starts its watcher.",
                usage="AGENTS TEXT",
                run=Commands._send,
            ),
            Action(
                name=("focus",),
                help_short="show another agent; what you type goes to it",
                help_long="Left on an empty line picks one from the tree.",
                usage="LABEL",
                run=Commands._focus,
            ),
            Action(
                name=("defer",),
                help_short="send once the agent idles (Tab)",
                usage="TEXT",
                run=Commands._defer,
            ),
            Action(
                name=("tasks",),
                help_short="list running tool calls",
                run=Commands._jobs,
                prose=False,
            ),
            Action(
                name=("login",),
                help_short="sign in to the model's provider",
                help_long=login.format_help(),
                usage="[--headless|--no-headless]",
                run=Commands._login,
                cli=True,
                flags=login.options,
            ),
            Action(
                name=("login", "precedence"),
                help_short="the order a provider's logins take the model, as quotas run out",
                help_long="ACCOUNTs, comma separated; default is the default login."
                " The first with quota left signs in, at each turn's start and"
                " when a call spends a window; an account chosen with"
                " /model.provider.account comes first. off orders default, then"
                " each account as added. PROVIDER is the model's when left out.",
                usage="[PROVIDER] ACCOUNT,...|off",
                value=Commands._precedence_value,
                run=Commands._precedence,
            ),
        ]

    def _watching(self) -> list[Setting]:
        """Return ``watcher``, for a watcher: whether it is sent what it watches."""
        team, own = self.team, self.agent.runtime.tool_context.label
        if team.watched(own) is None:
            return []

        def value() -> str:
            return "on" if team.watching(own) else "off"

        async def apply(args: str) -> str:
            if args not in ("on", "off"):
                raise SettingError(f"{args!r} is not one of: on, off")
            team.set_watching(own, sent=args == "on")
            return value()

        return [
            Setting(
                name=("watcher",),
                help_short=f"whether {own} is sent what {team.watched(own)} does",
                usage="on|off",
                value=value,
                options=lambda: ("on", "off"),
                apply=apply,
            ),
        ]

    async def __call__(self, line: str) -> bool:
        """Run ``line``.

        Args:
          line: What was typed.

        Returns:
          quit: Whether the session should end.

        """
        text = line.strip()
        if not text:
            return False
        if not text.startswith("/"):
            self.agent.runtime.push(UserMessage(content=text))
            return False
        typed, _, args = text[1:].partition(" ")
        head, dot, rest = typed.partition(".")
        if dot and rest and (head in _RELATIONS or head in self.team):
            send = next(s for s in self.settings() if s.name == ("send",))
            await self._run(send, f"{head} /{rest} {args.strip()}".strip())
            return self.done
        # Matched against every setting, so a line is refused by the name it means,
        # not run as whatever allowed setting its letters happen to spell.
        setting = match(harvest(self.owners()), typed)
        if setting is None:
            self._print_output("error", f"unknown command: /{typed}; see /help")
            return self.done
        await self._run(setting, args.strip())
        return self.done

    async def aclose(self) -> None:
        """Cancel the commands still running, and those run on the team; wait for them."""
        for child in self._children.values():
            await child.aclose()
        for task in self._tasks:
            task.cancel()
        await asyncio.gather(*self._tasks, return_exceptions=True)

    async def _run(self, setting: Setting, args: str) -> None:
        """Show ``setting``, or apply ``args`` to it; say what came of it."""
        key = ".".join(setting.name)
        shown = f"/{key}"
        if self.allowed is not None and not self.allowed.allows(setting.name):
            self._print_output("error", f"{shown} {self.allowed.refusal}")
            return
        if not args and setting.value is not None:
            self._print_output(
                "note",
                _valued(setting.value, setting.options),
                command=shown,
            )
            return
        rolls = setting.value is not None and not any(
            setting.name[: len(own)] == own for own in _OWN
        )
        given = self._given(key) if rolls and args == "default" else None
        chosen = args if given is None else given
        if not await apply_setting(setting, chosen, print_output=self.print_output):
            return
        if rolls and self._label in self.team:
            self.team.choose(self._label, key, None if args == "default" else args)
            await self._roll(self.team, key, chosen)

    @property
    def _label(self) -> str:
        return self.agent.runtime.tool_context.label

    def _given(self, key: str) -> str | None:
        """Return what ``key`` is above this agent, if an ancestor chose it."""
        if self._label not in self.team:
            return None
        return self.team.inherited(self._label).get(key)

    async def _roll(self, team: Team, key: str, args: str) -> None:
        """Set ``key`` to ``args`` on each child that has not chosen it, and below."""
        for child in team.children(self._label):
            if key in team.choices.get(child, {}):
                continue
            await (await self.child_commands(team, child)).take(key, args)

    async def take(self, key: str, args: str) -> None:
        """Take ``args`` for ``key`` from an ancestor: apply it, then pass it on.

        Args:
          key: The setting's dotted name.
          args: What was typed above.

        """
        setting = next((s for s in self.reachable() if ".".join(s.name) == key), None)
        if setting is None:
            return
        take = setting.inherit if setting.inherit is not None else setting.apply
        try:
            _ = await take(args)
        except ValueError as e:
            self._print_output("error", error_text(e), command=f"{self._label} /{key}")
            return
        await self._roll(self.team, key, args)

    async def inherit(self) -> None:
        """Take each setting an ancestor chose and this agent has not."""
        team = self.team
        if self._label not in team:
            return
        mine = team.choices.get(self._label, {})
        for key, args in team.inherited(self._label).items():
            if key not in mine:
                await self.take(key, args)

    def _print_output(
        self,
        tone: Literal["line", "note", "error"],
        text: str,
        *,
        command: str = "",
    ) -> None:
        self.print_output(CommandOutput(text=text, tone=tone, command=command))

    def _spawn(self, name: str, work: Coroutine[object, object, None]) -> None:
        """Run ``work`` as a task; a failure prints under ``name``."""
        task = asyncio.create_task(work)
        self._tasks.add(task)

        def done(t: asyncio.Task[None]) -> None:
            self._tasks.discard(t)
            if not t.cancelled() and (e := t.exception()) is not None:
                self._print_output("error", error_text(e), command=name)

        task.add_done_callback(done)

    async def _quit(self, args: str) -> str:
        del args
        self.done = True
        return ""

    async def _help(self, args: str) -> str:
        return help_text(self.reachable(), args)

    async def _clear(self, args: str) -> str:
        del args
        self._spawn("/clear", self.agent.session.clear())
        return "history cleared"

    async def _compact(self, args: str) -> str:
        self._spawn("/compact", self.agent.session.compactor.run(args))
        return f"queued{f' ({args})' if args else ''}"

    async def _halt(self, args: str) -> str:
        if not args:
            self.agent.runtime.halt()
            return ""
        targets = self._targets(args)
        for _, target in targets:
            target.runtime.halt()
        return f"halted {', '.join(label for label, _ in targets)}"

    async def _send(self, args: str) -> str:
        pattern, _, text = args.partition(" ")
        text = text.strip()
        if not text:
            raise SettingError("needs AGENTS TEXT")
        team = self.team
        sent: list[str] = []
        said: list[str] = []
        if pattern == "parent":
            said.extend(await self._watcher())
        for label, _ in self._targets(pattern):
            if not text.startswith("/"):
                team.send("user", label, text)
                sent.append(label)
                continue
            commands = await self.child_commands(team, label)
            if not await commands(text):
                continue
            # Its quit asks for its kill. Its commands go, quit held, whether the kill
            # is refused or not: kept, each later line sent it would ask again.
            del self._children[label]
            await commands.aclose()
            # One refused kills none of the others named.
            try:
                said.append(self._kill_agent(team, label))
            except SettingError as e:
                self._print_output("error", str(e), command="/send")
        return "\n".join(
            [*said, *([f"user→{', '.join(sent)}: {text}"] if sent else [])],
        )

    async def _watcher(self) -> list[str]:
        """Start this root's watcher, if it has no parent yet; say so."""
        team, own = self.team, self.agent.runtime.tool_context.label
        if own not in team or team.above(own) is not None:
            return []
        label = await AgentSpawn(team=team).start_watcher(own)
        return [f"started {label}, watching {own}"]

    async def child_commands(self, team: Team, label: str) -> Commands:
        """Return the commands of ``team``'s agent ``label``, made once, inherited.

        Args:
          team: Where ``label`` is.
          label: The agent.

        Returns:
          commands: Its commands, which took up its ancestors' choices once made.

        """
        # A label left free is given again (``Team.child_label``): the agent it names
        # now may not be the one whose commands were made for it.
        commands = self._children.get(label)
        if commands is not None and commands.agent is not team[label]:
            del self._children[label]
            await commands.aclose()
            commands = None
        if commands is None:
            commands = self._children[label] = Commands(
                team[label],
                catalog=self.catalog,
                print_output=self.print_output,
                screen=self.screens(label) if self.screens is not None else self.screen,
                panes=Panes(),
                team=team,
                focus=self.focus,
                screens=self.screens,
                theme=self.theme,
                allowed=self.allowed,
            )
            await commands.inherit()
        return commands

    async def _focus(self, args: str) -> str:
        if self.focus is None:
            raise SettingError("there is no screen to show another agent on")
        label = args.strip()
        team = self.team
        if label not in team:
            known = ", ".join(sorted(team)) or "none"
            raise SettingError(f"no agent {label!r}; agents: {known}")
        self.focus(label)
        return ""

    # Never this agent: a bare ``/halt`` halts it, and a message to itself would
    # wait on its own turn. Patterns are a label, ``all``, a glob, ``{a,b}``, or
    # ``/regex/``; a regex of two characters or fewer matches everything.
    def _targets(self, pattern: str) -> list[tuple[str, Agent]]:
        """Return the team's agents ``pattern`` names; raise if there are none."""
        team = self.team
        own = self.agent.runtime.tool_context.label
        labels = [label for label in team if label != own]
        if pattern == "all":
            matched = labels
        elif pattern in _RELATIONS:
            matched = team.resolve(pattern, by=own)
        elif pattern.startswith("{") and pattern.endswith("}"):
            wanted = {part.strip() for part in pattern[1:-1].split(",")}
            matched = [label for label in labels if label in wanted]
        elif len(pattern) >= 3 and pattern.startswith("/") and pattern.endswith("/"):
            try:
                regex = re.compile(pattern[1:-1])
            except re.error as e:
                raise SettingError(f"invalid target regex: {e}") from e
            matched = [label for label in labels if regex.search(label)]
        else:
            # A plain label matches only itself; one holding *, ?, or [ reads as a glob.
            matched = [label for label in labels if fnmatch.fnmatchcase(label, pattern)]
        if not matched:
            known = ", ".join(sorted(labels)) or "none"
            raise SettingError(f"no agent {pattern!r}; agents: {known}")
        return [(label, team[label]) for label in matched]

    async def _kill(self, args: str) -> str:
        jobs = self.agent.runtime.jobs
        if not args:
            raise SettingError("needs an ID, a LABEL, or all")
        if args == "all":
            self.agent.runtime.push(types.ToolHalt())
            self.panes.clear()
            return "cancelled all tool calls"
        if args in jobs:
            jobs[args].cancel()
            return f"cancelled {args}"
        if args in self.team:
            return self._kill_agent(self.team, args)
        raise SettingError(f"no running call {args!r}; see /tasks")

    def _kill_agent(self, team: Team, label: str) -> str:
        """Kill ``team``'s agent ``label``, as a task; say so, or why it will not."""
        try:
            killing = team.kill(label)
        except ValueError as e:
            raise SettingError(str(e)) from e
        self._spawn(f"/kill {label}", killing)
        return f"killing {label}"

    async def _login(self, args: str) -> str:
        parser = _login_parser()
        parsed = parser.read(args)
        if parsed is None:
            return parser.format_help()
        provider = self.agent.model.provider
        # A key saved from the provider a session merely started on would bill
        # every later session that finds it, unasked.
        keyed = isinstance(provider, HasSavedKey) and provider.signs_in_by_key()
        if not isinstance(provider, HasLogin) or (keyed and not self.provider_named):
            raise SettingError(_no_sign_in(provider))
        if self.catalog.account is not None and not isinstance(provider, HasLogins):
            raise SettingError(
                f"{provider.name} supports only the default account; use /account default",
            )
        given = cast("bool | None", parsed.headless)
        headless = headless_wanted(os.environ, given=given)
        # A pasted code from another sign-in, or no answer at the prompt at all.
        try:
            await provider.login(headless=headless)
        except SIGN_IN_ERRORS as e:
            raise SettingError(error_text(e)) from e
        self.panes.send_deferred(self.agent.runtime)
        # The model is the same, so nothing else sends the turn a failure stopped.
        self.agent.runtime.retry()
        account = self.catalog.account
        return f"{provider.name} signed in{'' if account is None else f' as {account}'}"

    def _precedence_value(self) -> str:
        provider = self.agent.model.provider
        if not isinstance(provider, HasLogins):
            return ""
        return ",".join(provider.logins.order())

    # By shape alone, never by asking the catalog: an account a provider's name
    # abbreviates (``gs``) is still an account.
    async def _precedence(self, args: str) -> str:
        usage = SettingError("give [PROVIDER] ACCOUNT,... or [PROVIDER] off")
        first, _, rest = args.strip().partition(" ")
        named = bool(rest.strip()) and "," not in first and rest.lstrip()[:1] != ","
        listed = (rest if named else args).strip()
        accounts = tuple(a for a in (w.strip() for w in listed.split(",")) if a)
        if (
            not accounts
            or any(" " in a for a in accounts)
            or ("off" in accounts and accounts != ("off",))
        ):
            raise usage
        # ``work default``, its comma forgotten, names no provider: say how to write it.
        try:
            provider = (
                self.catalog[self.catalog.name(first)]
                if named
                else self.agent.model.provider
            )
        except ValueError as e:
            raise SettingError(f"{e}; {usage}") from e
        if not isinstance(provider, HasLogins):
            raise SettingError(f"{provider.name} keeps no logins to order")
        await provider.logins.prefer(None if accounts == ("off",) else accounts)
        order = provider.logins.order()
        saved = ("default", *provider.logins.accounts())
        unsaved = [a for a in accounts if a not in saved and a != "off"]
        missing = f" (no login saved: {','.join(unsaved)})" if unsaved else ""
        return f"{provider.name}: {','.join(order)}{missing}"

    async def _jobs(self, args: str) -> str:
        del args
        jobs = self.agent.runtime.jobs
        children = self.team.persistent()
        return "\n".join(
            [
                f"{len(jobs)} running tool call(s), {len(children)} persistent agent(s)",
                *(
                    f"  {call_id:<28s}  {job.call.name:<16s}  {job.status:<9s}"
                    f"  {job.elapsed_sec:.0f}s"
                    for call_id, job in jobs.items()
                ),
                *(f"  {label:<28s}  persistent agent" for label in children),
            ],
        )

    async def _defer(self, args: str) -> str:
        if not args:
            raise SettingError("needs TEXT")
        self.agent.runtime.push(UserMessage(content=args, due_after=AgentIdle))
        return ""


@dataclass(frozen=True, slots=True, kw_only=True)
class Action:
    """One of ``Commands``' own actions, before it is bound to an agent's commands."""

    name: tuple[str, ...]
    help_short: str
    help_long: str = ""
    usage: str = ""
    run: Callable[[Commands, str], Coroutine[object, object, str]]
    value: Callable[[Commands], str] | None = None
    cli: bool = False
    flags: frozenset[str] = frozenset()
    prose: bool = True


@dataclass(frozen=True, slots=True, kw_only=True)
class Allowed:
    """The only settings and actions a line runs; the rest are refused, saying why."""

    names: frozenset[str]
    """Each a pattern of dotted names, ``*`` for any run of letters or dots:
    ``compact``, ``tool.*.display.*``."""

    refusal: str
    """What a refused line is told after its name: ``is not available here``."""

    def allows(self, name: tuple[str, ...]) -> bool:
        """Say whether a line may run the setting or action ``name``.

        Args:
          name: Its segments, as harvested.

        Returns:
          allowed: Whether a pattern of :attr:`names` matches the dotted name.

        """
        dotted = ".".join(name)
        return any(fnmatch.fnmatchcase(dotted, pattern) for pattern in self.names)


def owners_without_agent(
    *,
    cwd: Path,
    print_output: Callable[[CommandOutput], None],
) -> list[tuple[tuple[str, ...], HasSettings]]:
    """Return the owners that need no agent, so run from the shell with no model.

    Args:
      cwd: The working directory, which names the project.
      print_output: Where they say what they do along the way, such as a sign-in's page.

    Returns:
      owners: Each owner, after where it is mounted.

    """
    show = partial(_print_note, print_output)
    serve = ServeDirs(
        secrets=config_dir() / "rekursiv-ai" / "secrets" / "sagent" / "serve",
        state=state_dir() / "rekursiv-ai" / "sagent" / "serve",
    )
    return [
        (("mcp",), McpSettings(cwd=cwd, show=show)),
        (("host",), HostSettings(dirs=serve, show=show)),
        (("remote",), RemoteSettings()),
    ]


async def apply_setting(
    setting: Setting,
    args: str,
    *,
    print_output: Callable[[CommandOutput], None],
) -> bool:
    """Apply ``args`` to ``setting``; say what it did, or why it could not.

    Args:
      setting: What was named.
      args: What followed its name.
      print_output: Where it is printed, each output naming ``/NAME`` as its command.

    Returns:
      done: Whether it applied.

    """
    shown = f"/{'.'.join(setting.name)}"
    try:
        applied = await setting.apply(args)
    except ValueError as e:
        print_output(CommandOutput(text=error_text(e), tone="error", command=shown))
        return False
    if applied:
        print_output(
            CommandOutput(
                text=applied.rstrip(),
                tone="note",
                command=shown,
                prose=setting.prose,
            ),
        )
    return True


def help_text(
    settings: Sequence[Setting],
    args: str,
    *,
    spell: Callable[[tuple[str, ...]], str] = lambda name: f"/{'.'.join(name)}",
) -> str:
    """Return what ``/help ARGS`` says: every setting, a group's, or all of one.

    Args:
      settings: Every setting, in order.
      args: Nothing, a group's name such as ``mcp``, or a setting's name.
      spell: How a setting's name is typed where the help shows: ``/mcp.add``
        at the prompt, ``sagent mcp add`` at the shell.

    Returns:
      text: The list, or the one setting's usage, help, and value.

    Raises:
      SettingError: ``args`` names nothing.

    """
    if not args:
        return _listing("sagent commands", settings, spell=spell)
    parts = tuple(args.split("."))
    under = [s for s in settings if s.name[: len(parts)] == parts and s.name != parts]
    if under and not any(s.name == parts for s in settings):
        return _listing(f"{args} commands", under, spell=spell)
    setting = match(settings, args)
    if setting is None:
        raise SettingError(f"no setting {args!r}")
    value = setting.value
    return "\n".join(
        [
            f"{spell(setting.name)} {setting.usage}".rstrip(),
            setting.help_short,
            *([setting.help_long] if setting.help_long else []),
            *([] if value is None else [f"now: {_valued(value, setting.options)}"]),
        ],
    )


def _print_note(print_output: Callable[[CommandOutput], None], text: str) -> None:
    print_output(CommandOutput(text=text, tone="note"))


def _no_sign_in(provider: Provider) -> str:
    """Return why ``login`` refuses ``provider``, and how an API key is saved instead."""
    refusal = f"{provider.name} has no interactive sign-in"
    if not isinstance(provider, HasSavedKey) or not provider.key_variable:
        return refusal
    return (
        f"{refusal}; save an API key with `sagent login --provider {provider.name}`,"
        ' or sign in to a subscription (docs/providers.md, "Subscriptions and API'
        ' keys")'
    )


def _login_parser() -> ActionParser:
    """Return how ``login`` reads its arguments, at the prompt or the shell."""
    parser = ActionParser(
        ("login",),
        description=(
            "Sign in to the model's provider, as --provider, --account and"
            " --allow-providers say."
        ),
    )
    parser.add_argument(
        "--headless",
        action=argparse.BooleanOptionalAction,
        help="authorize in another machine's browser; default: over ssh, or"
        " on Linux with no display",
    )
    return parser


def _valued(value: Callable[[], str], options: Callable[[], Sequence[str]]) -> str:
    """Return a setting's value, then what it may take: ``high   (none, high)``."""
    offered = ", ".join(options())
    return value() + (f"   ({offered})" if offered else "")


# Names only: a usage beside each name pushed what it does onto a line of its
# own; ``/help NAME`` shows the usage.
def _listing(
    title: str,
    settings: Sequence[Setting],
    *,
    spell: Callable[[tuple[str, ...]], str],
) -> str:
    """Return ``title``, then one row per setting: its name, and what it does."""
    named = [(spell(s.name), s.help_short) for s in settings]
    column = min(max(len(name) for name, _ in named) + 2, 40)
    rows = [
        f"  {name:<{column}s}{says}"
        if len(name) < column
        else f"  {name}\n  {'':<{column}s}{says}"
        for name, says in named
    ]
    return "\n".join([title, *rows])
