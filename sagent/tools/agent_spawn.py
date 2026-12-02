"""AgentSpawn: start a child agent on a task, and return what it says.

A child inherits its parent's model, settings, tools, system prompt,
compactor, and directory, each overridable, and waits out a long rate limit
when its parent does. It joins the team under its
parent, so ``AgentSend`` reaches it and the depth cap holds. It runs its prompt
to idle, whose last text is the spawn's result, then stays, its inbox open,
until the team kills it; a message its parent sends it later is owed a reply.

Its events reach the parent's observers as ``ChildEvent``s, so the parent's
screen shows its work; the call's ``AgentSpawnResult`` says what it used. What its
model calls cost is charged to its parent and each agent above, journaled, and
held to their spend caps; it may spend no more than the least of them has left.

A child of a parent with a journal file stands in that journal until it is
killed; ``resume`` starts such children again, each from its own
journal, when the parent's session is resumed. With ``watch``, the call starts
the caller's watcher instead, ``prompt`` its first request. With ``kill``, it
kills a persistent descendant of the caller, and its children, as ``/kill`` does.

Typical usage example:

  spawn = AgentSpawn(team=team)
  result = await settled(spawn.call(context, {"prompt": "list the TODOs in src/", "tools": ["Grep"]}))
  await spawn.resume("Agent")          # After resuming the root's session.
"""

from __future__ import annotations

from collections.abc import Mapping
from contextlib import AsyncExitStack
from dataclasses import dataclass, field, replace
from functools import partial
from importlib.resources import files
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Literal

import asyncio
import logging
import re
import time

from treekle import from_plain

from sagent.agent.agent import Agent
from sagent.agent.team import RESERVED, ChildSpec, Team
from sagent.journal.jsonl import JsonlJournal
from sagent.journal.projects import child_journal, session_file
from sagent.journal.types import (
    AgentMessage,
    AgentSpawnResult,
    AssistantMessage,
    Failed,
    ModelIdle,
    Succeeded,
    ToolCall,
    ToolMessage,
)
from sagent.model.capability import (
    ModelSettingName,
    ThinkingBudget,
    ThinkingEffort,
    ThinkingOutput,
)
from sagent.model.cost import TokenCost, TokenCount
from sagent.model.types import Request
from sagent.providers.catalog import counterpart, successor
from sagent.runtime import types
from sagent.runtime.exceptions import describe
from sagent.tools.agent_send import AgentSend
from sagent.tools.agent_session import AgentSession
from sagent.tools.agent_tool import target_agent
from sagent.tools.display import ToolDisplay
from sagent.tools.skill import Skill
from sagent.tools.types import (
    Arg,
    FileTracker,
    Stream,
    Tool,
    ToolOutput,
    ToolStreamingResult,
    json_schema,
    parse,
    settled,
    whole_output,
)
from sagent.tools.watch import Feed


if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Sequence

    from treekle import PlainTree

    from sagent.providers.types import Model, Provider
    from sagent.tools.types import ToolContext


__all__ = ["AgentSpawn"]


# The owners of slash settings: ``/<label>.<setting>`` must not read as one of them.
_TAKEN = RESERVED | {"model", "tool", "runtime", "screen", "sagent"}


logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True, kw_only=True)
class AgentSpawn:
    """Start a child agent on a task."""

    @dataclass(frozen=True, slots=True, kw_only=True)
    class Arguments:
        """What the model passes."""

        prompt: Annotated[str, "Self-contained instruction for the child."] = ""
        system: Annotated[
            str | None,
            "System prompt for the child; omit to inherit yours.",
        ] = None
        provider: Annotated[
            str | None,
            "Catalog provider, such as openai-sub; omit to inherit yours.",
        ] = None
        model: Annotated[
            str | None,
            "Model name or role (best, default, everyday, utility), with any"
            " +CONTEXT or +EFFORT tag; omit to inherit yours, window included.",
        ] = None
        account: Annotated[
            str | None,
            "Named sign-in account for the child's provider, such as work; omit"
            " to inherit yours.",
        ] = None
        effort: Annotated[
            ThinkingEffort | None,
            "Reasoning effort; omit to inherit yours.",
        ] = None
        budget: Annotated[
            ThinkingBudget | None,
            "Reasoning budget: none, auto, or fixed; omit to inherit yours.",
        ] = None
        output: Annotated[
            ThinkingOutput | None,
            "What of the reasoning comes back: none, text, or redacted; omit to"
            " inherit yours.",
        ] = None
        tools: Annotated[
            tuple[str, ...] | None,
            "Which of your work tools the child gets; omit for all, [] for none."
            " AgentSend is always included.",
        ] = None
        max_tool_call_rounds: Annotated[
            int | None,
            "Cap on the child's tool-call rounds.",
            Arg(minimum=1),
        ] = None
        max_depth: Annotated[
            int | None,
            "Generations the child may spawn below it; 0 makes it a leaf.",
            Arg(minimum=0),
        ] = None
        label: Annotated[
            str,
            "Label for the child: 1 to 64 letters, digits, _ or -; omit for"
            " <your label>_<n>.",
        ] = ""
        watch: Annotated[
            bool,
            "Start your watcher instead of a child: prompt is its policy, its"
            " first request.",
        ] = False
        kill: Annotated[
            str,
            "Kill this child or other descendant, and its children, instead of"
            " spawning; given alone.",
        ] = ""

    name = "AgentSpawn"
    description = (files(__package__) / "assets" / "agentspawn.md").read_text(
        encoding="utf-8",
    )
    schema = json_schema(Arguments)

    team: Team = field(repr=False)
    """Who spawns, and where the child joins."""

    display: ToolDisplay = field(default=ToolDisplay())

    def summary(self, arguments: Mapping[str, PlainTree]) -> str:
        """Return how a call reads in the screen's list of calls.

        Args:
          arguments: What the model passed.

        Returns:
          summary: ``AgentSpawn <label>: <first words>``, or ``AgentSpawn kill
            <label>``.

        """
        kill = str(arguments.get("kill") or "")
        if kill:
            return f"AgentSpawn kill {kill}"
        label = str(arguments.get("label") or "")
        prompt = " ".join(str(arguments.get("prompt", "")).split())
        head = f"AgentSpawn{f' {label}' if label else ''}"
        return f"{head}: {prompt}" if prompt else head

    def serialize_key(
        self,
        context: ToolContext,
        arguments: Mapping[str, PlainTree],
    ) -> str | None:
        """Return ``parent`` for a watcher's start, as AgentSend's; else ``None``."""
        del context
        return "parent" if arguments.get("watch") is True else None

    def reminder(self, context: ToolContext) -> str:
        """Return the caller's children, who owes whom, and whether it is a leaf.

        Args:
          context: The calling agent's state.

        Returns:
          text: Such as ``Your children: reviewer (owes you a reply), kid.``;
            ``""`` outside a team, or with no children and spawning allowed.

        """
        me = context.label
        if me not in self.team:
            return ""
        mine = self.team.owes(me)
        kids = [
            label
            + (" (owes you a reply)" if me in self.team.owes(label) else "")
            + (" (you owe it a reply)" if label in mine else "")
            for label in self.team.children(me)
        ]
        return " ".join(
            part
            for part in (
                f"Your children: {', '.join(kids)}." if kids else "",
                ""
                if self.team.can_spawn(me)
                else "Spawn budget: you are a leaf agent; AgentSpawn will refuse.",
            )
            if part
        )

    def call(
        self,
        context: ToolContext,
        arguments: Mapping[str, PlainTree],
    ) -> ToolStreamingResult[AgentSpawnResult, str, str]:
        """Build the child, join it to the team, and run or start it; or kill one.

        Args:
          context: The calling agent's state; its label names the parent.
          arguments: What the model passed, as ``AgentSpawn.Arguments``.

        Returns:
          streaming_result: The child's last text, or why it failed; with ``watch``, the
            caller's new watcher, sent ``prompt`` as a request after the
            ``watch`` skill; with ``kill``, the descendant killed. What the
            child says, and each call it makes, is written as it works; the
            model reads only the reply.

        Raises:
          ValueError: The caller is in no team or may not spawn, the prompt is
            empty, a tool or model is unknown, or the label is malformed, taken
            or reserved; with ``watch``, the caller is no unwatched root; with
            ``kill``, anything else is given too, or it names no persistent
            descendant of the caller, or one already being killed.

        """
        stdout = Stream[str]()
        return whole_output(self._spawn(context, arguments, stdout), stdout=stdout)

    async def _spawn(
        self,
        context: ToolContext,
        arguments: Mapping[str, PlainTree],
        stdout: Stream[str],
    ) -> ToolOutput[AgentSpawnResult, str, str]:
        a = parse(arguments, AgentSpawn.Arguments)
        if a.kill:
            if a != AgentSpawn.Arguments(kill=a.kill):
                raise ValueError("Give kill alone, or a prompt to spawn.")
            return await self._kill(context, a.kill)
        parent_label = context.label
        parent = self._parent(parent_label)
        if a.watch:
            if parent_label not in self.team:
                raise ValueError("A watcher watches an agent of this machine.")
            if not a.prompt.strip():
                raise ValueError("A watcher needs a policy in prompt.")
            label = await self.start_watcher(parent_label)
            self.team.send(parent_label, recipient=label, content=a.prompt)
            return ToolOutput(
                stdout=(f"Started your watcher, {label}; it owes you a reply.",),
                result=AgentSpawnResult(
                    agent_id=label,
                    agent_kind="watcher",
                    state="running",
                ),
            )
        if not a.prompt.strip():
            raise ValueError("A spawn needs a prompt.")
        if not self.team.can_spawn(parent_label):
            raise ValueError(
                "Your depth cap is reached: you are a leaf and cannot spawn.",
            )
        if a.label and re.fullmatch(r"[A-Za-z0-9_-]{1,64}", a.label) is None:
            raise ValueError(
                f"A label is 1 to 64 letters, digits, '_' or '-'; got {a.label!r}.",
            )
        if a.label and a.label in self.team:
            raise ValueError(f"An agent is already labelled {a.label!r}.")
        if a.label in _TAKEN:
            raise ValueError(f"{a.label!r} is reserved: {', '.join(sorted(_TAKEN))}.")
        label = a.label or self.team.child_label(parent_label)
        allowed = _allowed(parent, a.tools)
        model = await self._model(
            parent,
            provider=a.provider,
            name=a.model,
            account=a.account,
            effort=a.effort,
            budget=a.budget,
            output=a.output,
        )
        path = parent.session.journal.path
        journal = child_journal(path) if path is not None else None
        spec = (
            ChildSpec(
                label=label,
                journal=str(journal),
                tools=tuple(sorted(allowed if allowed is not None else parent.tools)),
                max_rounds=a.max_tool_call_rounds,
                max_depth=a.max_depth,
            )
            # A far caller's journal is on its own machine: nothing stands there.
            if journal is not None and parent_label in self.team
            else None
        )
        told = a.account if a.account is not None else self.team.catalog.account
        child = await self._start(
            parent,
            label=label,
            parent_label=parent_label,
            model=model,
            account=None if told in ("", "default") else told,
            allowed=allowed,
            system=a.system,
            journal=journal,
            max_rounds=a.max_tool_call_rounds,
            max_depth=a.max_depth,
            spec=spec,
        )
        return await self._run(child, label=label, parent=parent, a=a, stdout=stdout)

    # Never the caller: its own kill would cancel this call, as its runtime quits,
    # before the call could say so.
    async def _kill(
        self,
        context: ToolContext,
        name: str,
    ) -> ToolOutput[AgentSpawnResult, str, str]:
        """Kill the descendant ``name`` names, and its children; say so."""
        label = target_agent(
            self.team,
            context=context,
            name=self.name,
            agent=name,
        ).runtime.tool_context.label
        if label == context.label:
            raise ValueError("An agent cannot kill itself.")
        await self.team.kill(label)
        return ToolOutput(
            stdout=(f"Killed {label}.",),
            result=AgentSpawnResult(
                agent_id=label,
                agent_kind="persistent",
                state="killed",
            ),
        )

    async def watch(
        self,
        watched: str,
        *,
        label: str = "",
        journal: Path | None = None,
        before: str = "",
        tools: tuple[str, ...] | None = None,
    ) -> str:
        """Start a watcher of the root ``watched``: its ``parent`` by name.

        It runs on ``watched``'s model, settings, tools, and system prompt, so
        its requests open with the same cached prefix, and is sent what
        ``watched`` does: at once ``before``, then each time it idles.

        Args:
          watched: A root of the team.
          label: The watcher's; ``""`` is ``watcher``, or ``watcher_<n>`` once taken.
          journal: The watcher's journal to resume; ``None`` starts one beside
            ``watched``'s, if it keeps one.
          before: What the first message leads with, such as how to watch.
          tools: Which of ``watched``'s tools it may call, as a spawn's ``tools``:
            ``None`` for those ``watched`` may, ``()`` for none but AgentSend.

        Returns:
          label: The watcher's.

        Raises:
          ValueError: ``watched`` is no root, or is watched already, or ``tools``
            names one it lacks.

        """
        target = self.team[watched]
        if self.team.above(watched) is not None:
            raise ValueError(f"{watched!r} is no unwatched root.")
        label = label or (
            "watcher"
            if "watcher" not in self.team
            else self.team.child_label("watcher")
        )
        resumed = journal is not None
        path = target.session.journal.path
        if journal is None and path is not None:
            journal = child_journal(path)
        model = await self._model(
            target,
            provider=None,
            name=None,
            account=None,
            effort=None,
            budget=None,
            output=None,
        )
        stack = AsyncExitStack()
        opened = JsonlJournal(journal) if journal is not None else None
        extra = (
            (AgentSession(team=self.team),)
            if AgentSession.name in (tools or ())
            else ()
        )
        agent = _agent_from_parent(
            target,
            team=self.team,
            model=model,
            journal=opened,
            allowed=_allowed(
                target,
                tools,
                extra=frozenset(tool.name for tool in extra),
            ),
            system_prompt=target.system_prompt,
            account=target.account,
            extra=extra,
        )
        self.team.join(agent, label=label, closing=stack)
        try:
            if opened is not None:
                await stack.enter_async_context(opened)
            if resumed:
                await agent.recall(self.team.catalog)
            await stack.enter_async_context(agent)
        except BaseException:
            await self.team.kill(label)
            await model.aclose()
            raise
        self.team.restore(label)
        self.team.watch(
            label,
            watched,
            journal=str(journal) if journal is not None else None,
        )
        # A new watcher is sent the window its root sees: a long session's earlier
        # windows would not fit one message, and AgentSession reads them by number.
        kept = target.session.journal
        feed = Feed(
            team=self.team,
            watched=watched,
            watcher=label,
            sent=len(kept) if resumed else len(kept) - len(list(kept)),
        )
        target.runtime.observers.append(feed)
        # The feed is the watcher's: once it stops, a watcher started under its
        # label would be sent each update twice.
        stack.callback(target.runtime.observers.remove, feed)
        feed.send(before)
        return label

    async def start_watcher(
        self,
        watched: str,
        *,
        tools: tuple[str, ...] | None = None,
    ) -> str:
        """Start the watcher of the root ``watched``, first sent the ``watch`` skill.

        The TUI's ``/send parent`` and ``AgentSend(to="parent")`` from a root
        both start one so; headless ``--watch`` starts one with
        ``tools=("AgentSession",)``.

        Args:
          watched: A root of the team.
          tools: Which of its tools the watcher may call, as :meth:`watch` takes.

        Returns:
          label: The watcher's.

        Raises:
          ValueError: ``watched`` is no root, or is watched already, or ``tools``
            names one it lacks.

        """
        target = self.team[watched]
        skill = target.tools.get("Skill")
        # Read from the tiers the watched agent reads, its own Skill tool's or none.
        loader = (
            skill if isinstance(skill, Skill) else Skill(tiers=target.agents_md.tiers)
        )
        how = await settled(
            loader.call(
                target.runtime.tool_context,
                {"skill": "watch", "args": watched},
            ),
        )
        return await self.watch(watched, before=how.text(), tools=tools)

    async def resume(self, parent_label: str) -> list[str]:
        """Start again each persistent descendant the journals hold as running.

        Each resumes its own journal, on the model, settings, and prompt it
        stood there, then its own children from that journal, and waits for a
        message; one whose model, tools, or journal can no longer be had is
        skipped, with its children, and a warning.

        Args:
          parent_label: The resumed agent, already in the team.

        Returns:
          labels: Each descendant started, a parent before its children, under
            its old label, or a new one when that is taken.

        """
        parent = self.team[parent_label]
        started: list[str] = []
        for spec in self.team.standing(parent_label):
            label = (
                spec.label
                if spec.label not in self.team
                else self.team.child_label(parent_label)
            )
            try:
                allowed = _allowed(parent, spec.tools)
                model = (
                    self.team.catalog.model(
                        spec.model,
                        current=parent.model.provider.name,
                    )
                    if spec.model
                    else await self._model(
                        parent,
                        provider=None,
                        name=None,
                        account=None,
                        effort=None,
                        budget=None,
                        output=None,
                    )
                )
                await self._start(
                    parent,
                    label=label,
                    parent_label=parent_label,
                    model=model,
                    account=self.team.catalog.account,
                    allowed=allowed,
                    system=None,
                    journal=session_file(Path(spec.journal).parent),
                    max_rounds=spec.max_rounds,
                    max_depth=spec.max_depth,
                    spec=spec,
                    recall=True,
                )
            except (OSError, RuntimeError, ValueError) as e:
                logger.warning("not resuming agent %r: %s", spec.label, e)
                continue
            started.append(label)
            started.extend(await self.resume(label))
        for record in parent.session.standing():
            label, journal = record.payload.get("label"), record.payload.get("journal")
            if record.kind != "watcher" or not isinstance(label, str):
                continue
            try:
                tools = record.payload.get("tools")
                started.append(
                    await self.watch(
                        parent_label,
                        label=label if label not in self.team else "",
                        journal=Path(journal) if isinstance(journal, str) else None,
                        tools=None
                        if tools is None
                        else from_plain(tools, tuple[str, ...]),
                    ),
                )
            except (OSError, RuntimeError, ValueError) as e:
                logger.warning("not resuming watcher %r: %s", label, e)
        return started

    # The child joins before anything is awaited, so a label chosen for it cannot be
    # taken by a spawn running beside this one. Parent tools are retained, with
    # mandatory messaging added when absent; ``allowed`` gates what it may call.
    # A child given ``recall`` takes the model, settings, and prompt its journal stood,
    # once the journal is open and before the child opens.
    async def _start(
        self,
        parent: Agent,
        *,
        label: str,
        parent_label: str,
        model: Model,
        account: str | None,
        allowed: frozenset[str] | None,
        system: str | None,
        journal: Path | None,
        max_rounds: int | None,
        max_depth: int | None,
        spec: ChildSpec | None,
        # Recalling a fresh spawn's journal finds nothing: it is a new uuid path.
        recall: bool = False,  # pragma: no mutate -- A fresh spawn's journal is empty, so recall changes nothing.
    ) -> Agent:
        """Join a child of ``parent`` to the team, then open it and its journal."""
        stack = AsyncExitStack()
        opened = JsonlJournal(journal) if journal is not None else None
        payers = self._payers(parent_label)
        left = [
            payer.max_spend_usd - payer.spend_usd
            for payer in payers
            if payer.max_spend_usd is not None
        ]
        child = _agent_from_parent(
            parent,
            team=self.team,
            model=model,
            journal=opened,
            allowed=allowed,
            system_prompt=system if system is not None else parent.system_prompt,
            account=account,
            max_rounds=max_rounds,
            max_spend_usd=min(left, default=None),
        )
        # One conversation to vendors: the child keeps its own id, from its
        # journal, and takes its root's.
        above, below = parent.runtime, child.runtime
        below.agent = below.conversation
        below.conversation = above.conversation
        below.parent = above.agent or above.conversation
        below.parent_turn = above.turns
        below.root_prompt = (
            above.root_prompt or Request(agent=below.parent, turn=above.turns).prompt_id
        )
        below.name = f"{above.name}/{label}"
        self.team.join(
            child,
            label=label,
            parent=parent_label,
            max_depth=max_depth,
            closing=stack,
            spec=spec,
        )
        try:
            if opened is not None:
                await stack.enter_async_context(opened)
            if recall:
                await child.recall(self.team.catalog)
            await stack.enter_async_context(child)
            # Its journal's standing records are read as it opens.
            self.team.restore(label)
        except BaseException:
            await self.team.kill(label)
            # The child never opened, so it will not close the model it owns.
            await model.aclose()
            raise
        child.runtime.observers.extend(
            (_Forward(label=label, parent=parent), _Charge(label=label, payers=payers)),
        )
        return child

    async def _run(
        self,
        child: Agent,
        *,
        label: str,
        parent: Agent,
        a: AgentSpawn.Arguments,
        stdout: Stream[str],
    ) -> ToolOutput[AgentSpawnResult, str, str]:
        """Run ``child`` on the prompt to idle; it stays, its inbox open."""
        started = time.monotonic()
        tally = _Tally()
        waits = _DetachOnWait(parent=parent, task=asyncio.current_task())
        reply_writer = _ReplyWriter(stdout=stdout, tools=child.tools)
        child.runtime.observers.extend((tally, waits, reply_writer))
        self.team.awaited.add(label)
        try:
            reply, state = await _answer(child, a.prompt)
        except asyncio.CancelledError:
            # The spawn is cancelled, not the child: it stops its turn and stays.
            child.runtime.halt(sender=parent.runtime.tool_context.label)
            child.runtime.push(types.ToolHalt())
            raise
        finally:
            self.team.awaited.discard(label)
            for observer in (tally, waits, reply_writer):
                if observer in child.runtime.observers:
                    child.runtime.observers.remove(observer)
        kept = child.session.journal.path
        return ToolOutput(
            # A reply the child said last is written already.
            stdout=() if reply_writer.last == f"{reply}\n" else (reply,),
            shown=reply,
            result=AgentSpawnResult(
                agent_id=label,
                agent_kind="persistent",
                prompt=a.prompt,
                model=child.model.capability.model_id,
                state=state,
                tokens=tally.tokens.total,
                spend=tally.spend,
                duration_sec=time.monotonic() - started,
                tool_calls=tally.calls,
                output_file=str(kept) if kept else None,
                exit_code=int(state != "completed"),
            ),
        )

    # A member's own; for an outside member, this machine's, as sagent here would run.
    def _parent(self, label: str) -> Agent:
        """Return the agent a child of ``label`` takes after."""
        if label in self.team:
            return self.team[label]
        if label in self.team.outside and self.team.stand_in is not None:
            return self.team.stand_in()
        raise ValueError("AgentSpawn needs a calling agent in the team.")

    # An outside member's caps are kept on its own machine, as its spending is.
    def _payers(self, label: str) -> tuple[Agent, ...]:
        """Return ``label``'s agent and each above it, whose caps a child spends against."""
        payers: list[Agent] = []
        above: str | None = label
        while above is not None and above in self.team:
            payers.append(self.team[above])
            above = self.team.parent(above)
        return tuple(payers)

    # A named ``account`` signs in the provider named, else the parent's, as that
    # account; the catalog's own account stays as it was.
    async def _model(
        self,
        parent: Agent,
        *,
        provider: str | None,
        name: str | None,
        account: str | None,
        effort: ThinkingEffort | None,
        budget: ThinkingBudget | None,
        output: ThinkingOutput | None,
    ) -> Model:
        """Return a model of its own for the child, the parent's choices kept."""
        current = parent.model
        catalog = self.team.catalog
        chosen: Provider | None = None
        if account is not None:
            chosen = catalog.signed_in(
                provider or current.provider.name,
                account=account,
            )
        elif provider is not None:
            chosen = catalog[provider]
        build: Callable[[str], Model]
        if chosen is None:
            build = partial(catalog.model, current=current.provider.name)
        else:
            build = chosen.__getitem__
            name = name or await counterpart(chosen, current)
        model = await successor(
            build,
            name or current.capability.model_id,
            current=current,
            model_cache=parent.model_cache,
        )
        given: dict[ModelSettingName, object | None] = {
            "thinking_effort": effort,
            "thinking_budget": budget,
            "thinking_output": output,
        }
        try:
            model.settings = model.capability.with_choices(
                model.settings,
                {name: value for name, value in given.items() if value is not None},
            )
        except ValueError:
            await model.aclose()
            raise
        return model


def _allowed(
    parent: Agent,
    names: tuple[str, ...] | None,
    *,
    extra: frozenset[str] = frozenset(),
) -> frozenset[str] | None:
    """Return what a child of ``parent`` may call: ``names``, or the parent's own."""
    if names is None:
        return parent.allowed
    mine = parent.allowed if parent.allowed is not None else frozenset(parent.tools)
    unknown = sorted(set(names) - mine - {AgentSend.name} - extra)
    if unknown:
        raise ValueError(
            f"Unknown tools {', '.join(unknown)}; yours: {', '.join(sorted(mine))}",
        )
    return frozenset(names) if extra or set(names) != set(parent.tools) else None


# The one list of what an agent derived from another inherits; a child and a
# watcher differ only in what they are given.
def _agent_from_parent(
    parent: Agent,
    *,
    team: Team,
    model: Model,
    journal: JsonlJournal | None,
    allowed: Collection[str] | None,
    system_prompt: str | None,
    account: str | None,
    max_rounds: int | None = None,
    max_spend_usd: float | None = None,
    extra: Sequence[Tool] = (),
) -> Agent:
    """Return a derived agent with communication always available."""
    tools = dict(parent.tools)
    for tool in (AgentSend(team=team), *extra):
        if tool.name not in tools:
            tools[tool.name] = tool
    agent = Agent(
        model=model,
        tools=list(tools.values()),
        allowed=None if allowed is None else frozenset(allowed) | {AgentSend.name},
        system_prompt=system_prompt,
        journal=journal,
        compactor=parent.compactor_factory,
        pruner=parent.pruner_factory,
        # All of the parent's but what one agent alone keeps: a field added later
        # is inherited unless it is reset here. The team sets ``label`` as the
        # agent joins, and the agent its ``spill_dir`` from its journal.
        tool_context=replace(parent.runtime.tool_context, files=FileTracker()),
        max_rounds=max_rounds,
        max_spend_usd=max_spend_usd,
        agents_md=parent.agents_md,
        environment=parent.environment,
        user=parent.user,
        account=account,
        persistent_retry=parent.runtime.persistent_retry,
    )
    agent.runtime.wake_schedules = parent.runtime.wake_schedules
    agent.model_cache = dict(parent.model_cache)
    return agent


async def _answer(
    child: Agent,
    prompt: str,
) -> tuple[str, Literal["completed", "failed"]]:
    """Return what ``child`` replies to ``prompt``, or why it failed, and which."""
    try:
        return await child.send(prompt), "completed"
    except Exception as e:  # noqa: BLE001 -- A child's failure is its spawn's result, not the parent's.
        return describe(e), "failed"


@dataclass(slots=True, kw_only=True)
class _Tally:
    """What a child's model calls cost, counted as they finish."""

    tokens: TokenCount = field(default_factory=TokenCount)
    spend: TokenCost = field(default_factory=TokenCost)
    calls: int = 0

    def __call__(self, event: types.RuntimeEvent) -> None:
        """Count a finished model call."""
        if isinstance(event, types.ModelResponseCompleted) and isinstance(
            event.outcome,
            Succeeded,
        ):
            response = event.outcome.value
            self.tokens += response.tokens
            self.spend += response.spend
            self.calls += sum(isinstance(r, ToolCall) for r in response.records)


@dataclass(slots=True, kw_only=True)
class _ReplyWriter:
    """Writes what a child says, and the first line of each call it makes, as it works."""

    stdout: Stream[str]
    tools: Mapping[str, Tool]
    last: str = ""
    """The last line written."""

    def __call__(self, event: types.RuntimeEvent) -> None:
        """Write each text and call of a finished model call."""
        if not (
            isinstance(event, types.ModelResponseCompleted)
            and isinstance(event.outcome, Succeeded)
        ):
            return
        for record in event.outcome.value.records:
            if isinstance(record, AssistantMessage) and record.content not in {
                None,
                "",
            }:
                self._write(f"{record.content}\n")
            elif isinstance(record, ToolCall):
                tool = self.tools.get(record.name)
                named = tool.summary(record.arguments) if tool else record.name
                self._write(f"{named.partition('\n')[0]}\n")

    def _write(self, line: str) -> None:
        self.stdout.write(line)
        self.last = line


@dataclass(frozen=True, slots=True, kw_only=True)
class _DetachOnWait:
    """Frees the parent of a spawn whose child began waiting out a spent quota.

    The wait may last days, and a parent blocked in the call never reads its
    child's reports: detached, it reads the wait now and the reply when it comes.
    """

    parent: Agent
    task: asyncio.Future[object] | None

    def __call__(self, event: types.RuntimeEvent) -> None:
        """Detach the spawn's call at the child's first quota wait."""
        if isinstance(event, types.ModelResponseSuspended) and event.opens_a_quota_wait:
            self.parent.runtime.detach(self.task)


@dataclass(frozen=True, slots=True, kw_only=True)
class _Forward:
    """Passes a child's events to its parent's observers, wrapped with its label."""

    label: str
    parent: Agent

    def __call__(self, event: types.RuntimeEvent) -> None:
        """Republish ``event`` on the parent's runtime."""
        match event:
            # A child's halt, a call of its that failed while its turn went on, and a
            # compaction of its that did not happen, are its own.
            case (
                types.ModelResponseCompleted(outcome=Succeeded())
                | ModelIdle(outcome=Failed())
                | types.ModelResponseSuspended()
                | types.LoginSwitched()
                | types.SessionCompactCompleted(outcome=Succeeded())
                | AgentMessage()
                | ToolMessage()
            ):
                self.parent.runtime.publish(
                    types.ChildEvent(label=self.label, event=event),
                )
            case _:
                pass


@dataclass(frozen=True, slots=True, kw_only=True)
class _Charge:
    """Charges what a child's model calls cost to its parent and each agent above.

    Its replies, and what it charges itself, as its compactions; what its own
    children charge it, their observers charge each payer already.
    """

    label: str
    payers: tuple[Agent, ...]

    def __call__(self, event: types.RuntimeEvent) -> None:
        """Charge a finished model call to each payer."""
        if isinstance(event, types.ModelResponseCompleted) and isinstance(
            event.outcome,
            Succeeded,
        ):
            spend = event.outcome.value.spend
        elif isinstance(event, types.SessionSpendCharged) and event.label == self.label:
            spend = event.spend
        else:
            return
        if spend.total:
            for payer in self.payers:
                payer.charge(spend, label=self.label)
