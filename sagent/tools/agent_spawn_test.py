"""Tests for AgentSpawn: children that run a task, or stay, and come back on resume."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, fields, replace
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, override
from unittest.mock import AsyncMock, MagicMock, Mock

import asyncio
import logging
import os
import runpy
import uuid

from treekle import PlainTree

import pytest

from sagent.agent.agent import Agent, NoShrinker, RuntimeSession, spent
from sagent.agent.agents_md import AgentsMdConfig
from sagent.agent.compaction.compactor import SummaryCompactor
from sagent.agent.compaction.pruner import Pruner
from sagent.agent.team import ChildSpec, MessageKind, Team
from sagent.journal.jsonl import JsonlJournal
from sagent.journal.types import (
    AgentIdle,
    AgentMessage,
    AgentSpawnResult,
    AssistantMessage,
    Cancelled,
    ContextClear,
    Failed,
    Outcome,
    Succeeded,
    SystemMessage,
    ToolMessage,
    UncategorizedRecord,
    UncategorizedToolResult,
    UserMessage,
)
from sagent.model.capability import ModelCapability, ModelLimits, ModelSettings
from sagent.model.cost import PriceCatalog, TokenCost, TokenCount
from sagent.model.exceptions import OverloadedError, RateLimitedError
from sagent.model.scripted import Reply, ScriptedModel, ScriptedProvider, call, reply
from sagent.model.types import Response
from sagent.providers.catalog import CachedModel, ModelCatalog
from sagent.providers.table import ModelTable
from sagent.runtime import types
from sagent.runtime.exceptions import BudgetExhaustedError
from sagent.runtime.types import RuntimeEvent, ToolWakeSchedules
from sagent.tools import agent_spawn
from sagent.tools.agent_send import AgentSend
from sagent.tools.agent_spawn import AgentSpawn
from sagent.tools.display import ToolDisplay
from sagent.tools.skill import Skill
from sagent.tools.types import (
    Stream,
    ToolContext,
    ToolOutput,
    ToolStreamingResult,
    settled,
    whole_output,
)


if TYPE_CHECKING:
    from sagent.agent.types import Factory, Journal, Shrinker
    from sagent.model.types import Request
    from sagent.providers.types import ProviderFactory, ProviderResources


@pytest.fixture(autouse=True)
def isolate_git(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep the children's git probe and default directory inside ``tmp_path``."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(tmp_path / "gitconfig"))
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path))


def _capability(model_id: str) -> ModelCapability:
    prices = PriceCatalog(window=200_000)
    return ModelCapability(
        model_id=model_id,
        limits=ModelLimits(max_request_tokens=200_000, max_response_tokens=8_000),
        prices=prices,
        thinking_effort=frozenset({"none", "low", "high"}),
        thinking_budget=frozenset({"none", "auto"}),
        thinking_output=frozenset({"none", "text"}),
        default=ModelSettings(context_size=prices["fullcontext"]),
    )


@dataclass(slots=True, kw_only=True)
class _Tool:
    """A tool for the parent to hand down."""

    name: str
    description: str = "A tool."
    schema: Mapping[str, PlainTree] = field(
        default_factory=lambda: {
            "type": "object",
            "properties": dict[str, PlainTree](),
        },
    )
    display: ToolDisplay = field(default_factory=ToolDisplay)

    def summary(self, arguments: Mapping[str, PlainTree]) -> str:
        del arguments
        return self.name

    def serialize_key(
        self,
        context: ToolContext,
        arguments: Mapping[str, PlainTree],
    ) -> str | None:
        del context, arguments
        return None

    def call(
        self,
        context: ToolContext,
        arguments: Mapping[str, PlainTree],
    ) -> ToolStreamingResult[UncategorizedToolResult, object, object]:
        return whole_output(self._run(context, arguments))

    async def _run(
        self,
        context: ToolContext,
        arguments: Mapping[str, PlainTree],
    ) -> ToolOutput[UncategorizedToolResult, object, object]:
        del context, arguments
        return ToolOutput(stdout=("ok",), result=UncategorizedToolResult())


@dataclass(slots=True, kw_only=True)
class _Wait(_Tool):
    """A tool that runs until cancelled."""

    started: asyncio.Event = field(default_factory=asyncio.Event)
    stopped: asyncio.Event = field(default_factory=asyncio.Event)

    @override
    async def _run(
        self,
        context: ToolContext,
        arguments: Mapping[str, PlainTree],
    ) -> ToolOutput[UncategorizedToolResult, object, object]:
        del context, arguments
        self.started.set()
        try:
            await asyncio.Event().wait()
        finally:
            self.stopped.set()
        return ToolOutput(stdout=("never",), result=UncategorizedToolResult())


@dataclass(slots=True, kw_only=True)
class _Seen:
    """What an agent's runtime publishes, and a way to wait for more of it."""

    events: list[types.RuntimeEvent] = field(default_factory=list)
    arrived: asyncio.Event = field(default_factory=asyncio.Event)

    def __call__(self, event: types.RuntimeEvent) -> None:
        self.events.append(event)
        self.arrived.set()

    def count(self, kind: type[object]) -> int:
        return sum(isinstance(e, kind) for e in self.events)

    def answered(self) -> bool:
        """Return whether the agent went idle after its last model reply."""
        replies = [
            i
            for i, e in enumerate(self.events)
            if isinstance(e, types.ModelResponseCompleted)
            and isinstance(e.outcome, Succeeded)
        ]
        return bool(replies) and any(
            isinstance(e, AgentIdle) for e in self.events[replies[-1] :]
        )

    async def until(self, done: Callable[[], bool]) -> None:
        """Wait, an event at a time, until ``done``."""
        async with asyncio.timeout(5):
            while not done():
                self.arrived.clear()
                await self.arrived.wait()

    async def idle(self) -> None:
        """Wait until the agent goes idle once more."""
        idles = self.count(AgentIdle)
        await self.until(lambda: self.count(AgentIdle) > idles)


@dataclass(slots=True, kw_only=True)
class _Setup:
    """A team whose root may spawn, and the script its children answer from."""

    team: Team
    parent: Agent
    children: ScriptedProvider
    spawn: AgentSpawn
    seen: list[RuntimeEvent]


def _this_process() -> str:
    """Return how a refusal names this process as a lock's holder; only Linux knows."""
    return f"pid {os.getpid()}" if Path("/proc/locks").exists() else "another process"


def _setup(
    tmp_path: Path,
    *replies: Reply,
    journal: Journal | None = None,
    compactor: Factory[Shrinker] = NoShrinker,
    pruner: Factory[Shrinker] = NoShrinker,
    tools: Sequence[_Tool] = (),
    other: Sequence[Reply] = (),
    send: bool = False,
    capability: Callable[[str], ModelCapability] = _capability,
) -> _Setup:
    catalog = ModelCatalog(
        factories={
            "scripted": partial(
                ScriptedProvider,
                replies=replies,
                capability=capability("scripted"),
            ),
            "other": partial(
                ScriptedProvider,
                replies=other,
                capability=capability("other"),
            ),
        },
    )
    team = Team(catalog=catalog)
    parent = Agent(
        model=ScriptedProvider(capability=capability("scripted"))["scripted"],
        tools=[
            _Tool(name="Read"),
            _Tool(name="Grep"),
            *tools,
            *([AgentSend(team=team)] if send else []),
        ],
        system_prompt="the parent's prompt",
        journal=journal,
        compactor=compactor,
        pruner=pruner,
        tool_context=ToolContext(cwd=tmp_path),
        agents_md=AgentsMdConfig(system_dir=tmp_path / "s", user_dir=tmp_path / "u"),
    )
    _ = team.join(parent)
    seen: list[RuntimeEvent] = []
    parent.runtime.observers.append(seen.append)
    children = catalog["scripted"]
    assert isinstance(children, ScriptedProvider)
    return _Setup(
        team=team,
        parent=parent,
        children=children,
        spawn=AgentSpawn(team=team),
        seen=seen,
    )


async def _spawn(
    setup: _Setup,
    tmp_path: Path,
    arguments: dict[str, PlainTree],
    *,
    label: str = "Agent",
) -> ToolMessage:
    streaming_result = setup.spawn.call(
        ToolContext(cwd=tmp_path, label=label),
        arguments,
    )
    result = await settled(streaming_result)
    if result.state == "failed":
        _ = streaming_result.result.result()
    return result


def _spawn_result(result: ToolMessage) -> AgentSpawnResult:
    """Return the ``AgentSpawnResult`` of a spawn's record."""
    spawn_result = result.result
    assert isinstance(spawn_result, AgentSpawnResult)
    return spawn_result


def _kept(journal: Path) -> str:
    """Return what ``journal`` holds, off the event loop's checks."""
    return journal.read_text()


def _session(agent: Agent) -> RuntimeSession:
    session = agent.session
    assert isinstance(session, RuntimeSession)
    return session


async def _messages(agent: Agent, count: int) -> list[AgentMessage]:
    """Wait, a turn of the loop at a time, until ``count`` messages reach ``agent``."""
    got: list[AgentMessage] = []
    async with asyncio.timeout(5):
        while len(got) < count:
            got.extend(
                e
                for e in agent.runtime.inbox.drain_nowait()
                if isinstance(e, AgentMessage)
            )
            await asyncio.sleep(0)
    return got


@pytest.mark.parametrize(
    ("arguments", "summary"),
    [
        ({"prompt": "list   the\nTODOs"}, "AgentSpawn: list the TODOs"),
        ({"prompt": "go", "label": "r"}, "AgentSpawn r: go"),
        ({}, "AgentSpawn"),
        ({"kill": "kid"}, "AgentSpawn kill kid"),
    ],
)
def test_the_summary_says_what_kind_of_child_and_its_task(
    tmp_path: Path,
    arguments: dict[str, PlainTree],
    summary: str,
) -> None:
    spawn = AgentSpawn(team=Mock(spec=Team))

    assert spawn.summary(arguments) == summary
    assert spawn.serialize_key(ToolContext(cwd=tmp_path), arguments) is None


def test_the_reminder_lists_the_children_who_owes_whom_and_a_leaf(
    tmp_path: Path,
) -> None:
    debts: dict[str, dict[str, str]] = {
        "Agent": {"asker": "may I?"},
        "asked": {"Agent": "how goes it?"},
        "asker": {},
        "leaf": {},
        "kid": {},
    }
    children: dict[str, list[str]] = {
        "Agent": ["leaf", "asked", "asker"],
        "leaf": ["kid"],
        "kid": [],
    }
    spawning = {"Agent": True, "leaf": False, "kid": False}
    team = MagicMock(
        spec=Team,
        __contains__=Mock(side_effect=debts.__contains__),
        owes=Mock(side_effect=debts.__getitem__),
        children=Mock(side_effect=children.__getitem__),
        can_spawn=Mock(side_effect=spawning.__getitem__),
    )
    spawn = AgentSpawn(team=team)

    assert [
        spawn.reminder(ToolContext(cwd=tmp_path, label=label))
        for label in ("Agent", "stranger", "leaf", "kid")
    ] == [
        "Your children: leaf, asked (owes you a reply), asker (you owe it a reply).",
        "",
        "Your children: kid. Spawn budget: you are a leaf agent; AgentSpawn will refuse.",
        "Spawn budget: you are a leaf agent; AgentSpawn will refuse.",
    ]


@pytest.mark.asyncio
async def test_a_child_spends_from_its_parents_budget_which_halts_past_it(
    tmp_path: Path,
) -> None:
    async with JsonlJournal(tmp_path / "parent" / "journal.jsonl") as journal:
        setup = _setup(
            tmp_path,
            reply("looking", calls=[call("Read", "c1")], spend=TokenCost(response=1.2)),
            reply("never asked"),
            journal=journal,
        )
        _session(setup.parent).resume()
        setup.parent.max_spend_usd = 1.0

        async with setup.team:
            result = await _spawn(setup, tmp_path, {"prompt": "spend"})

            assert (result.is_error, result.text()) == (
                True,
                "BudgetExhaustedError: Budget exhausted: $1.20 >= $1.00",
            )
            assert setup.parent.spend_usd == pytest.approx(1.2)
            assert spent(journal) == pytest.approx(1.2)
            with pytest.raises(BudgetExhaustedError):
                _ = await setup.parent.send("more")


@pytest.mark.asyncio
async def test_a_grandchild_spends_from_each_agent_above_once(tmp_path: Path) -> None:
    setup = _setup(
        tmp_path,
        reply("ready"),
        reply("done", spend=TokenCost(response=0.25)),
    )
    setup.parent.max_spend_usd = 1.0
    setup.parent.charge(TokenCost(request=0.4), label="Agent")
    async with setup.team:
        _ = await _spawn(setup, tmp_path, {"prompt": "wait", "label": "mid"})
        _ = await _spawn(
            setup,
            tmp_path,
            {"prompt": "go", "label": "grand"},
            label="mid",
        )
        grand, mid = setup.team["grand"], setup.team["mid"]

        assert grand.max_spend_usd == pytest.approx(0.6)
        assert mid.spend_usd == pytest.approx(0.25)
        assert setup.parent.spend_usd == pytest.approx(0.65)
    assert [
        (e.spend.total, e.label)
        for e in setup.seen
        if isinstance(e, types.SessionSpendCharged)
    ] == [(0.4, "Agent"), (0.25, "grand")]


@pytest.mark.asyncio
async def test_a_childs_compaction_spends_from_its_parent(tmp_path: Path) -> None:
    setup = _setup(
        tmp_path,
        reply("ready"),
        reply("<summary>gist</summary>", spend=TokenCost(response=2.0)),
        compactor=SummaryCompactor,
    )
    async with setup.team:
        _ = await _spawn(setup, tmp_path, {"prompt": "wait"})
        child = setup.team["Agent_0"]
        await child.session.compactor.run()

    assert child.spend_usd == pytest.approx(2.0)
    assert setup.parent.spend_usd == pytest.approx(2.0)


@pytest.mark.asyncio
async def test_a_child_tells_its_parent_when_it_stops_but_not_after_its_spawn(
    tmp_path: Path,
) -> None:
    """The spawn's result is the parent's news of the first run."""
    setup = _setup(tmp_path, reply("ready"), reply("did more"))
    async with setup.team:
        _ = await _spawn(setup, tmp_path, {"prompt": "wait", "label": "helper"})
        after_spawn = setup.parent.runtime.inbox.drain_nowait()
        child = setup.team["helper"]
        child.runtime.push(UserMessage(content="more"))

        (told,) = await _messages(setup.parent, 1)

    assert after_spawn == []
    assert told == AgentMessage(
        sender="helper",
        recipient="Agent",
        content="[helper is idle] did more",
    )
    assert not setup.team.awaited("helper")
    # The spawn's count of its run, and its watch for a wait, stop with the run.
    assert not any(
        isinstance(o, agent_spawn._Tally | agent_spawn._DetachOnWait)
        for o in child.runtime.observers
    )


@pytest.mark.asyncio
async def test_a_spawn_detaches_at_its_childs_first_quota_wait() -> None:
    """Blocked in the call, the parent would read none of a week's wait."""
    detached: list[asyncio.Future[object] | None] = []
    parent = Mock(spec=Agent, runtime=Mock(detach=detached.append))
    task = asyncio.Future[object]()
    waits = agent_spawn._DetachOnWait(parent=parent, task=task)
    for exception, attempt in (
        (OverloadedError("busy"), 1),
        (RateLimitedError("spent"), 1),
        (RateLimitedError("spent"), 2),
    ):
        waits(
            types.ModelResponseSuspended(
                exception=exception,
                retry_at=datetime.fromtimestamp(0.0, UTC),
                failures_in_a_row=attempt,
            ),
        )

    assert detached == [task]


@pytest.mark.asyncio
async def test_a_spawn_in_flight_detaches_its_own_call_when_its_child_waits_on_quota(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    wait = _Wait(name="Wait")
    setup = _setup(tmp_path, reply(calls=[call("Wait")]), tools=[wait])
    detached: list[object] = []
    monkeypatch.setattr(setup.parent.runtime, "detach", detached.append)
    async with setup.team:
        streaming_result = setup.spawn.call(
            ToolContext(cwd=tmp_path, label="Agent"),
            {"prompt": "go"},
        )
        await wait.started.wait()
        setup.team["Agent_0"].runtime.publish(
            types.ModelResponseSuspended(
                exception=RateLimitedError("spent"),
                retry_at=datetime.fromtimestamp(0.0, UTC),
                failures_in_a_row=1,
            ),
        )

        # ``result`` is the task the spawn runs in, which the parent's runtime tracks.
        assert detached == [streaming_result.result]
        _ = streaming_result.result.cancel()
        assert (await settled(streaming_result)).state == "cancelled"


@pytest.mark.asyncio
async def test_a_child_runs_its_task_answers_and_stays(tmp_path: Path) -> None:
    setup = _setup(
        tmp_path,
        reply(
            "looking",
            calls=[call("Read", "c1")],
            tokens=TokenCount(request=10),
            spend=TokenCost(response=0.5),
        ),
        reply("three TODOs", tokens=TokenCount(request=5)),
    )
    setup.parent.runtime.turns = 2

    result = await _spawn(setup, tmp_path, {"prompt": "count the TODOs"})

    spawn_result = _spawn_result(result)
    assert result == ToolMessage(
        call_id="",
        state="done",
        stdout=("looking\n", "Read\n", "three TODOs\n"),
        shown="three TODOs",
        result=AgentSpawnResult(
            agent_id="Agent_0",
            agent_kind="persistent",
            prompt="count the TODOs",
            model="scripted",
            state="completed",
            tokens=15,
            spend=spawn_result.spend,
            duration_sec=spawn_result.duration_sec,
            tool_calls=1,
        ),
    )
    assert spawn_result.spend is not None
    assert spawn_result.spend.total == 0.5
    assert spawn_result.duration_sec is not None
    assert 0.0 <= spawn_result.duration_sec < 60.0
    assert list(setup.team) == ["Agent", "Agent_0"]
    forwarded = [e for e in setup.seen if isinstance(e, types.ChildEvent)]
    assert {e.label for e in forwarded} == {"Agent_0"}
    assert [type(e.event) for e in forwarded] == [
        types.ModelResponseTextStreamed,
        types.ModelResponseCompleted,
        ToolMessage,
        types.ModelResponseTextStreamed,
        types.ModelResponseCompleted,
    ]
    # A child's move to another login is the parent's to show too.
    child = setup.team["Agent_0"].runtime
    switched = types.LoginSwitched(
        provider="scripted",
        from_login="default",
        to_login="work",
    )
    child.publish(switched)
    assert [e.event for e in setup.seen if isinstance(e, types.ChildEvent)][-1:] == [
        switched,
    ]
    first = setup.children.requests[0]
    # One conversation to vendors, the child a named agent within it.
    mine = setup.parent.runtime.request()
    assert (mine.session, mine.agent, mine.parent) == (mine.session, mine.session, "")
    assert first.session == mine.session
    assert first.agent not in ("", mine.session)
    assert (first.parent, first.parent_turn) == (mine.session, mine.turn)
    assert first.root_prompt == mine.prompt_id
    assert (mine.name, first.name) == ("/root", "/root/Agent_0")
    # Offered no ``BackgroundTask``, the child is not told how deliveries arrive.
    assert first.system[-1] == "the parent's prompt"
    assert first.records[0] == UserMessage(content="count the TODOs")
    # Messaging is present even when the parent did not carry it.
    assert [t.name for t in first.tools] == ["AgentSend", "Grep", "Read"]
    assert first.allowed is None


@pytest.mark.asyncio
async def test_a_spawn_says_what_its_child_says_and_calls_as_it_works(
    tmp_path: Path,
) -> None:
    setup = _setup(
        tmp_path,
        reply("looking", calls=[call("Read", "c1")]),
        reply("three TODOs"),
    )
    seen: list[object] = []
    async with setup.team:
        result = await settled(
            setup.spawn.call(
                ToolContext(cwd=tmp_path, label="Agent"),
                {"prompt": "count the TODOs"},
            ),
            on_item=lambda _stream, item: seen.append(item),
        )

    # The reply the child said last is written once, as it said it.
    assert result.stdout == ("looking\n", "Read\n", "three TODOs\n")
    assert seen == list(result.stdout)
    assert result.text() == "three TODOs"


@dataclass(slots=True, kw_only=True)
class _Summed(_Tool):
    """A tool whose summary names its argument, over two lines."""

    @override
    def summary(self, arguments: Mapping[str, PlainTree]) -> str:
        return f"{self.name} {arguments['x']}\nand more"


def test_a_call_is_written_as_the_first_line_of_its_tool_s_summary() -> None:
    """An unknown tool by its name; an empty text not at all."""
    written: list[str] = []

    class _Written(Stream[str]):
        @override
        def write(self, item: str) -> None:
            written.append(item)

    reply_writer = agent_spawn._ReplyWriter(
        stdout=_Written(),
        tools={"Sum": _Summed(name="Sum")},
    )
    response = Response(
        records=(
            AssistantMessage(content=""),
            call("Sum", "c1", x="7"),
            call("Gone", "c2"),
        ),
        stop_reason="tool_use",
    )

    reply_writer(types.ModelResponseCompleted(outcome=Succeeded(value=response)))

    assert written == ["Sum 7\n", "Gone\n"]


@pytest.mark.parametrize(
    "outcome",
    [Cancelled(), Failed(exception=RuntimeError("down"))],
    ids=["cancelled", "failed"],
)
def test_a_call_that_brought_no_reply_is_neither_said_nor_counted(
    outcome: Outcome[Response],
) -> None:
    reply_writer = agent_spawn._ReplyWriter(stdout=Stream[str](), tools={})
    tally = agent_spawn._Tally()
    ended = types.ModelResponseCompleted(outcome=outcome)

    reply_writer(ended)
    tally(ended)

    assert reply_writer.last == ""
    assert tally == agent_spawn._Tally()


@pytest.mark.asyncio
async def test_a_child_keeps_its_parent_s_own_agent_send(tmp_path: Path) -> None:
    setup = _setup(tmp_path, reply("ready"), send=True)
    async with setup.team:
        _ = await _spawn(setup, tmp_path, {"prompt": "go"})
        child = setup.team["Agent_0"]

    assert child.tools["AgentSend"] is setup.parent.tools["AgentSend"]


@pytest.mark.asyncio
async def test_a_child_that_fails_says_why_and_stays(tmp_path: Path) -> None:
    setup = _setup(tmp_path, ValueError("model down"))

    result = await _spawn(setup, tmp_path, {"prompt": "go", "label": "worker"})

    assert result.is_error is True
    assert (_spawn_result(result).state, result.text()) == (
        "failed",
        "ValueError: model down",
    )
    # The child never said why, so the record keeps it as the spawn's own output.
    assert result.stdout[-1] == "ValueError: model down"
    assert _spawn_result(result).exit_code == 1
    assert list(setup.team) == ["Agent", "worker"]


@pytest.mark.asyncio
async def test_a_child_held_to_its_round_cap_fails_with_the_cap(tmp_path: Path) -> None:
    setup = _setup(
        tmp_path,
        reply(calls=[call("Read", "a")]),
        reply(calls=[call("Read", "b")]),
        reply("never"),
    )

    result = await _spawn(setup, tmp_path, {"prompt": "go", "max_tool_call_rounds": 1})

    assert result.is_error is True
    assert result.text().startswith("RoundLimitError")
    assert len(setup.children.requests) == 2


@pytest.mark.asyncio
async def test_a_child_at_its_round_cap_answers_with_what_it_has(
    tmp_path: Path,
) -> None:
    setup = _setup(tmp_path, reply(calls=[call("Read")]), reply("found it"))

    result = await _spawn(setup, tmp_path, {"prompt": "go", "max_tool_call_rounds": 1})

    assert (result.is_error, result.text()) == (False, "found it")


@pytest.mark.asyncio
@pytest.mark.parametrize("tools", [None, ["Read"], ["Grep"], []])
@pytest.mark.parametrize("restricted", [False, True])
@pytest.mark.parametrize("background", [False, True])
async def test_final_round_spawns_inherit_permissions_not_the_round_cap(
    tmp_path: Path,
    tools: list[str] | None,
    restricted: bool,
    background: bool,
) -> None:
    setup = _setup(tmp_path, reply(calls=[call("Read", "read")]), reply("read it"))
    parent = setup.parent
    parent.runtime.tools["AgentSpawn"] = setup.spawn
    parent.max_rounds = 1
    parent.allowed = frozenset({"AgentSpawn", "Read"}) if restricted else None
    provider = parent.model.provider
    assert isinstance(provider, ScriptedProvider)
    arguments: dict[str, PlainTree] = {
        "prompt": "read",
        "label": "kid",
        "background": background,
    }
    if tools is not None:
        arguments["tools"] = tools
    provider.replies.extend(
        [reply(calls=[call("AgentSpawn", "spawn", **arguments)]), *[reply("done")] * 3],
    )
    async with setup.team, parent:
        assert await asyncio.wait_for(parent.send("spawn"), timeout=5) == "done"
        arrived = (
            await asyncio.wait_for(parent.runtime.foreground("spawn"), timeout=5)
            if background
            else None
        )
        results = [
            r
            for r in parent.session
            if isinstance(r, ToolMessage) and r.call_id == "spawn"
        ]
        result = arrived if arrived is not None else results[-1]
        if restricted and tools == ["Grep"]:
            assert result.is_error is True
            assert "Unknown tools Grep; yours: AgentSpawn, Read" in result.text()
            assert "kid" not in setup.team
            return
        assert result.is_error is False, result.text()
        child = setup.team["kid"]
        expected = (
            frozenset({*tools, "AgentSend"})
            if tools is not None
            else frozenset({"AgentSpawn", "Read", "AgentSend"})
            if restricted
            else None
        )
        assert child.allowed == expected
        (read,) = (r for r in child.session if isinstance(r, ToolMessage))
        assert read.is_error is (tools in (["Grep"], []))
        assert read.text() == (
            "Read is not available to this agent." if tools in (["Grep"], []) else "ok"
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("implicit", [False, True])
@pytest.mark.parametrize("restricted", [False, True])
async def test_final_round_watchers_inherit_configured_permissions(
    tmp_path: Path,
    implicit: bool,
    restricted: bool,
) -> None:
    wait = _Wait(name="Wait")
    setup = _setup(tmp_path, reply(calls=[call("Wait")]), tools=[wait], send=True)
    parent = setup.parent
    parent.runtime.tools["AgentSpawn"] = setup.spawn
    parent.max_rounds = 1
    allowed = (
        frozenset({"Read", "Wait", "AgentSpawn", "AgentSend"}) if restricted else None
    )
    parent.allowed = allowed
    provider = parent.model.provider
    assert isinstance(provider, ScriptedProvider)
    calls = (
        [call("Read"), call("AgentSend", "watch", to="parent", content="watch me")]
        if implicit
        else [call("AgentSpawn", "watch", prompt="watch me", watch=True)]
    )
    provider.replies.extend([reply(calls=calls), *[reply("done")] * 3])
    async with setup.team, parent:
        assert await asyncio.wait_for(parent.send("watch"), timeout=5) == "done"
        (result,) = (
            r
            for r in parent.session
            if isinstance(r, ToolMessage) and r.call_id == "watch"
        )
        assert result.is_error is False, result.text()
        watcher = setup.team["watcher"]
        assert watcher.allowed == allowed
        await asyncio.wait_for(wait.started.wait(), timeout=5)
        assert setup.children.requests[0].allowed == allowed
    await asyncio.wait_for(wait.stopped.wait(), timeout=5)


@pytest.mark.asyncio
async def test_a_cancelled_spawn_halts_its_child_which_stays(tmp_path: Path) -> None:
    wait = _Wait(name="Wait")
    setup = _setup(tmp_path, reply(calls=[call("Wait")]), tools=[wait])
    async with setup.team:
        task = asyncio.ensure_future(_spawn(setup, tmp_path, {"prompt": "go"}))
        await wait.started.wait()
        seen: list[RuntimeEvent] = []
        setup.team["Agent_0"].runtime.observers.append(seen.append)
        _ = task.cancel()

        assert (await task).state == "cancelled"
        await asyncio.wait_for(wait.stopped.wait(), timeout=5)
        assert list(setup.team) == ["Agent", "Agent_0"]
        assert [e.sender for e in seen if isinstance(e, types.ModelHalt)] == ["Agent"]


@pytest.mark.asyncio
async def test_a_child_told_an_effort_too_high_for_thinking_off_thinks(
    tmp_path: Path,
) -> None:
    """The effort asked for stands; the budget carried from the parent yields."""

    def capped(model_id: str) -> ModelCapability:
        return replace(_capability(model_id), thinking_off_max_effort="low")

    setup = _setup(tmp_path, reply("ready"), capability=capped)
    setup.parent.model.settings = replace(
        setup.parent.model.settings,
        thinking_effort="low",
    )
    async with setup.team:
        result = await _spawn(setup, tmp_path, {"prompt": "go", "effort": "high"})
        child = setup.team["Agent_0"].model.settings

    assert result.is_error is False
    assert (child.thinking_effort, child.thinking_budget) == ("high", "auto")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("arguments", "match"),
    [
        (
            {"prompt": "go", "tools": ["Edit", "Write"]},
            "^Unknown tools Edit, Write; yours: Grep, Read$",
        ),
        ({"prompt": "go", "provider": "nope"}, "unknown provider .nope.; known: "),
        ({"prompt": "go", "effort": "max"}, "not offered"),
        ({"prompt": "go", "label": "Agent"}, "already labelled 'Agent'"),
        ({"prompt": "go", "label": "parent"}, "'parent' is reserved: all, ancestors"),
        ({"prompt": "go", "label": "model"}, "'model' is reserved"),
    ],
)
async def test_a_spawn_that_cannot_be_built_is_refused(
    tmp_path: Path,
    arguments: dict[str, PlainTree],
    match: str,
) -> None:
    setup = _setup(tmp_path)

    with pytest.raises(ValueError, match=match):
        _ = await _spawn(setup, tmp_path, arguments)
    assert list(setup.team) == ["Agent"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("label", "match"),
    [
        ("stranger", r"^AgentSpawn needs a calling agent in the team\.$"),
        ("leaf", r"^Your depth cap is reached: you are a leaf and cannot spawn\.$"),
    ],
)
async def test_a_caller_that_may_not_spawn_is_refused(
    tmp_path: Path,
    label: str,
    match: str,
) -> None:
    setup = _setup(tmp_path)
    _ = setup.team.join(
        Agent(
            model=ScriptedProvider()["scripted"],
            tool_context=ToolContext(cwd=tmp_path),
        ),
        label="leaf",
        parent="Agent",
        max_depth=0,
    )

    with pytest.raises(ValueError, match=match):
        _ = await _spawn(setup, tmp_path, {"prompt": "go"}, label=label)


@pytest.mark.asyncio
async def test_a_child_compacts_as_its_parent_does(tmp_path: Path) -> None:
    setup = _setup(tmp_path, reply("ready"), compactor=SummaryCompactor)
    setup.parent.model.settings = replace(
        setup.parent.model.settings,
        context_size=setup.parent.model.capability.prices[1_000],
    )
    async with setup.team:
        _ = await _spawn(setup, tmp_path, {"prompt": "wait"})
        mine, theirs = (
            setup.parent.session.compactor,
            setup.team["Agent_0"].session.compactor,
        )

        assert isinstance(mine, SummaryCompactor)
        assert isinstance(theirs, SummaryCompactor)
        assert theirs is not mine
        assert theirs.trigger_tokens() == mine.trigger_tokens() < 1_000


@pytest.mark.asyncio
async def test_a_child_prunes_as_its_parent_does(tmp_path: Path) -> None:
    """Its own pruner, so its queue and notes are its own."""
    setup = _setup(tmp_path, reply("ready"), pruner=Pruner)
    async with setup.team:
        _ = await _spawn(setup, tmp_path, {"prompt": "wait"})
        mine, theirs = (
            setup.parent.session.pruner,
            setup.team["Agent_0"].session.pruner,
        )

        assert isinstance(mine, Pruner)
        assert isinstance(theirs, Pruner)
        assert theirs is not mine


@pytest.mark.asyncio
async def test_a_persistent_child_inherits_from_its_parent_unless_told(
    tmp_path: Path,
) -> None:
    setup = _setup(
        tmp_path,
        reply("ready"),
        compactor=SummaryCompactor,
        other=[reply("ready")],
    )
    setup.parent.model.settings = replace(
        setup.parent.model.settings,
        thinking_effort="low",
    )
    setup.parent.runtime.tool_context.max_result_chars = 4321
    setup.parent.environment = False
    async with setup.team:
        inherited = await _spawn(setup, tmp_path, {"prompt": "wait"})
        told = await _spawn(
            setup,
            tmp_path,
            {
                "prompt": "wait",
                "label": "told",
                "tools": ["Grep"],
                "system": "the child's prompt",
                "provider": "other",
                "model": "other",
                "budget": "auto",
                "output": "text",
                "effort": "high",
                "max_depth": 0,
            },
        )
        heir, own = setup.team["Agent_0"], setup.team["told"]

        assert inherited.is_error is told.is_error is False
        assert list(heir.tools) == list(own.tools) == ["Read", "Grep", "AgentSend"]
        assert (heir.allowed, own.allowed) == (None, frozenset({"Grep", "AgentSend"}))
        assert (heir.system_prompt, own.system_prompt) == (
            "the parent's prompt",
            "the child's prompt",
        )
        assert heir.runtime.tool_context.cwd == tmp_path
        assert heir.runtime.tool_context.max_result_chars == 4321
        assert heir.environment is False
        assert heir.agents_md is setup.parent.agents_md
        assert isinstance(heir.session.compactor, SummaryCompactor)
        assert heir.model is not setup.parent.model
        assert heir.model.settings.thinking_effort == "low"
        assert own.model.capability.model_id == "other"
        assert (
            own.model.settings.thinking_budget,
            own.model.settings.thinking_output,
            own.model.settings.thinking_effort,
        ) == ("auto", "text", "high")
        assert not setup.team.can_spawn("told")
        assert setup.team.persistent() == ["Agent_0", "told"]
    assert list(setup.team) == ["Agent"]


@pytest.mark.asyncio
async def test_a_child_and_a_watcher_inherit_every_setting_alike(
    tmp_path: Path,
) -> None:
    setup = _setup(
        tmp_path,
        reply("ready"),
        compactor=SummaryCompactor,
        other=[reply("ready")],
    )
    parent = setup.parent

    def width() -> int:
        return 61

    mine = parent.runtime.tool_context
    mine.columns = width
    mine.max_result_chars = 4321
    mine.cwd = tmp_path / "moved"
    read = tmp_path / "read.txt"
    _ = read.write_text("x")
    mine.files.saw(read)
    parent.runtime.persistent_retry = True
    parent.runtime.wake_schedules = ToolWakeSchedules(per_tool={"Bash": None})
    parent.environment = False
    parent.allowed = frozenset({"Grep"})
    parent.account = "work"
    parent.user = "ann"
    async with setup.team:
        _ = await _spawn(setup, tmp_path, {"prompt": "wait"})
        assert await setup.spawn.watch("Agent") == "watcher"
        watcher = setup.team["watcher"]
        assert (watcher.allowed, watcher.account) == (
            frozenset({"Grep", "AgentSend"}),
            "work",
        )
        # A root with no journal keeps no watcher to start again.
        assert [r for r in parent.session.standing() if r.kind == "watcher"] == []
        for label in ("Agent_0", "watcher"):
            heir = setup.team[label]
            context = heir.runtime.tool_context
            assert {f.name: getattr(context, f.name) for f in _INHERITED} == {
                f.name: getattr(mine, f.name) for f in _INHERITED
            }
            assert (context.cwd, heir.root) == (tmp_path / "moved", tmp_path)
            assert context.files is not mine.files
            assert not context.files.recent()
            assert context.label == label
            assert heir.runtime.persistent_retry is True
            assert heir.runtime.wake_schedules == ToolWakeSchedules(
                per_tool={"Bash": None},
            )
            assert heir.environment is False
            assert heir.agents_md is parent.agents_md
            # Whose session it is: a person's message is told apart in each of them.
            assert heir.user == "ann"
            assert isinstance(heir.session.compactor, SummaryCompactor)


# What a child's tool context takes from its parent's; the rest are its own.
_INHERITED = [
    f
    for f in fields(ToolContext)
    if f.name in {"cwd", "root", "max_result_chars", "columns", "fetch_session"}
]
_OWN = {"files", "label", "spill_dir"}


def test_every_tool_context_field_is_inherited_or_a_child_s_own() -> None:
    """A new field fails here until it is said which a child gets."""
    assert sorted(f.name for f in fields(ToolContext)) == sorted(
        {f.name for f in _INHERITED} | _OWN,
    )


@pytest.mark.asyncio
async def test_a_child_waits_out_rate_limits_when_its_parent_does(
    tmp_path: Path,
) -> None:
    setup = _setup(tmp_path, reply("ready"), reply("ready"))
    async with setup.team:
        _ = await _spawn(setup, tmp_path, {"prompt": "wait"})
        setup.parent.runtime.persistent_retry = True
        _ = await _spawn(setup, tmp_path, {"prompt": "wait", "label": "patient"})

        assert setup.team["Agent_0"].runtime.persistent_retry is False
        assert setup.team["patient"].runtime.persistent_retry is True


@pytest.mark.asyncio
async def test_a_child_given_no_work_tools_can_only_message(tmp_path: Path) -> None:
    setup = _setup(tmp_path, reply("ready"))
    async with setup.team:
        _ = await _spawn(setup, tmp_path, {"prompt": "go", "tools": []})
        child = setup.team["Agent_0"]

        assert list(child.tools) == ["Read", "Grep", "AgentSend"]
        assert child.allowed == frozenset({"AgentSend"})


@pytest.mark.asyncio
async def test_a_child_given_every_tool_is_ungated(tmp_path: Path) -> None:
    setup = _setup(tmp_path, reply("ready"))
    async with setup.team:
        _ = await _spawn(setup, tmp_path, {"prompt": "go", "tools": ["Grep", "Read"]})

        assert setup.team["Agent_0"].allowed is None


@pytest.mark.asyncio
async def test_a_child_told_only_a_model_takes_what_its_name_spells(
    tmp_path: Path,
) -> None:
    setup = _setup(tmp_path, reply("ready"))
    async with setup.team:
        _ = await _spawn(
            setup,
            tmp_path,
            {"prompt": "go", "model": "scripted+highthink"},
        )

        assert setup.team["Agent_0"].model.settings.thinking_effort == "high"


@pytest.mark.asyncio
async def test_a_child_may_call_only_what_its_gated_parent_may(tmp_path: Path) -> None:
    setup = _setup(tmp_path, reply("ready"), reply("ready"))
    setup.parent.allowed = frozenset({"Grep"})
    async with setup.team:
        _ = await _spawn(setup, tmp_path, {"prompt": "go"})
        with pytest.raises(ValueError, match="Unknown tools Read; yours: Grep"):
            _ = await _spawn(setup, tmp_path, {"prompt": "go", "tools": ["Read"]})

        assert setup.team["Agent_0"].allowed == frozenset({"Grep", "AgentSend"})


@pytest.mark.asyncio
async def test_a_child_asked_again_is_nudged_until_it_replies_by_agentsend(
    tmp_path: Path,
) -> None:
    setup = _setup(
        tmp_path,
        reply("first answer"),
        reply("second answer"),
        reply(""),
        reply(calls=[call("AgentSend", "s1", to="Agent", content="done")]),
        reply("sent it"),
        send=True,
    )
    async with setup.team:
        result = await _spawn(setup, tmp_path, {"prompt": "work", "label": "helper"})
        helper = setup.team["helper"]
        seen = _Seen()
        helper.runtime.observers.append(seen)
        setup.team.send("Agent", "helper", "and then?")
        assert setup.team.owes("helper") == {"Agent": "and then?"}

        (told,) = await _messages(setup.parent, 1)
        await seen.idle()

    assert result.text() == "first answer"
    assert told == AgentMessage(sender="helper", recipient="Agent", content="done")
    records = setup.children.requests[-1].records
    nudged = [
        r for r in records if isinstance(r, SystemMessage) and r.subtype == "nudge"
    ]
    assert len(nudged) == 2
    assert (nudged[0].content or "").startswith(
        "You owe a reply to: Agent ('and then?')",
    )
    assert setup.team.owes("helper") == {}
    del helper


@pytest.mark.asyncio
async def test_a_child_that_replies_by_agentsend_is_not_nudged(tmp_path: Path) -> None:
    setup = _setup(
        tmp_path,
        reply("ready"),
        reply(calls=[call("AgentSend", "s1", to="Agent", content="done")]),
        reply("sent it"),
        send=True,
    )
    async with setup.team:
        _ = await _spawn(setup, tmp_path, {"prompt": "work", "label": "helper"})
        seen = _Seen()
        setup.team["helper"].runtime.observers.append(seen)
        setup.team.send("Agent", "helper", "and then?")

        (told,) = await _messages(setup.parent, 1)
        await seen.idle()

    assert told.content == "done"
    assert setup.team.owes("helper") == {}
    assert len(setup.children.requests) == 3


@pytest.mark.asyncio
async def test_a_child_of_a_journaled_parent_keeps_its_own_journal(
    tmp_path: Path,
) -> None:
    async with JsonlJournal(tmp_path / "parent" / "journal.jsonl") as journal:
        setup = _setup(tmp_path, reply("done"), journal=journal)

        async with setup.team:
            result = await _spawn(setup, tmp_path, {"prompt": "go"})

    (spec,) = setup.team.standing("Agent")
    path = Path(spec.journal)
    assert _spawn_result(result).output_file == str(path)
    assert path.parent.parent == tmp_path / "parent"
    assert "done" in _kept(path)
    assert spec.label == "Agent_0"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "label",
    [
        "/etc/cron.d/x",
        "../other/session",
        "a/b",
        "a\\b",
        "..",
        ".",
        "a.b",
        "a b",
        "a\x00b",
        "é",
        "x" * 65,
    ],
)
async def test_a_label_of_anything_but_plain_characters_starts_no_child(
    tmp_path: Path,
    label: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    parent = Mock(spec=Agent)
    members = {"Agent": parent}
    team = MagicMock(
        spec=Team,
        __contains__=Mock(side_effect=members.__contains__),
        __getitem__=Mock(side_effect=members.__getitem__),
        can_spawn=Mock(return_value=True),
    )
    model, start = AsyncMock(), AsyncMock()
    monkeypatch.setattr(AgentSpawn, "_model", model)
    monkeypatch.setattr(AgentSpawn, "_start", start)

    with pytest.raises(ValueError, match=r"^A label is 1 to 64 letters, digits"):
        _ = (
            await AgentSpawn(team=team)
            .call(
                ToolContext(cwd=tmp_path, label="Agent"),
                {"prompt": "go", "label": label},
            )
            .result
        )

    model.assert_not_awaited()
    start.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("label", ["reviewer", "Agent_12", "re-view", "x" * 64])
async def test_a_plain_label_names_the_child_and_never_its_folder(
    tmp_path: Path,
    label: str,
) -> None:
    async with JsonlJournal(tmp_path / "parent" / "journal.jsonl") as journal:
        setup = _setup(tmp_path, reply("done"), journal=journal)

        async with setup.team:
            result = await _spawn(setup, tmp_path, {"prompt": "go", "label": label})

    assert _spawn_result(result).agent_id == label
    (spec,) = setup.team.standing("Agent")
    assert spec.label == label
    folder = Path(spec.journal).parent.name
    assert str(uuid.UUID(folder)) == folder


@pytest.mark.asyncio
async def test_a_label_used_again_keeps_a_journal_of_its_own(tmp_path: Path) -> None:
    async with JsonlJournal(tmp_path / "parent" / "journal.jsonl") as journal:
        setup = _setup(tmp_path, reply("first"), reply("second"), journal=journal)
        async with setup.team:
            spawned = {"prompt": "go", "label": "helper"}
            _ = await _spawn(setup, tmp_path, dict(spawned))
            (first,) = setup.team.standing("Agent")
            await setup.team.kill("helper")
            _ = await _spawn(setup, tmp_path, dict(spawned))
            (second,) = setup.team.standing("Agent")

    assert first.journal != second.journal
    assert "first" not in _kept(Path(second.journal))


@pytest.mark.asyncio
async def test_a_persistent_child_stands_in_its_parents_journal_until_killed(
    tmp_path: Path,
) -> None:
    async with JsonlJournal(tmp_path / "parent" / "journal.jsonl") as journal:
        setup = _setup(tmp_path, reply("ready"), journal=journal)
        async with setup.team:
            _ = await _spawn(
                setup,
                tmp_path,
                {
                    "prompt": "wait",
                    "label": "helper",
                    "tools": ["Grep"],
                    "effort": "high",
                    "budget": "auto",
                    "max_tool_call_rounds": 3,
                    "max_depth": 1,
                },
            )
            (spec,) = setup.team.standing("Agent")
            # A spawn stands its own record and withdraws none.
            assert not any(
                isinstance(r, UncategorizedRecord) and r.kind == "withdrawn"
                for r in journal
            )

            await setup.team.kill("helper")

            assert setup.team.standing("Agent") == []
    assert spec == ChildSpec(
        label="helper",
        journal=spec.journal,
        tools=("Grep",),
        max_rounds=3,
        max_depth=1,
    )


@pytest.mark.asyncio
async def test_a_child_keeps_its_parent_s_window_and_stands_with_it(
    tmp_path: Path,
) -> None:
    wide = ModelCapability(
        model_id="wide-1.0",
        limits=ModelLimits(max_request_tokens=1_000_000),
    )
    catalog = ModelCatalog(
        factories={
            "wide": partial(
                ScriptedProvider,
                models=ModelTable(rows=(wide,)),
                replies=[reply("ready")],
            ),
        },
    )
    async with JsonlJournal(tmp_path / "parent" / "journal.jsonl") as journal:
        setup = _setup(tmp_path, journal=journal)
        setup.team.catalog = catalog
        setup.parent.model = catalog["wide"]["wide+200k"]
        async with setup.team:
            _ = await _spawn(setup, tmp_path, {"prompt": "wait", "label": "helper"})
            (spec,) = setup.team.standing("Agent")

            assert setup.team["helper"].model.settings.context_size.tokens == 200_000
    async with JsonlJournal(Path(spec.journal)) as kept:
        stood = [
            r.payload["model"]
            for r in kept
            if isinstance(r, UncategorizedRecord) and r.kind == "model"
        ]
    assert stood == ["wide/wide-1.0+200k+nothink"]  # codespell:ignore nothink


@pytest.mark.asyncio
async def test_a_child_on_a_provider_without_the_model_gets_the_one_in_its_role(
    tmp_path: Path,
) -> None:
    def tiered(model_id: str, family: str, *replies: Reply) -> ProviderFactory:
        return partial(
            ScriptedProvider,
            models=ModelTable(rows=(_capability(model_id),), roles={"default": family}),
            replies=replies,
        )

    catalog = ModelCatalog(
        factories={
            "anthropic": tiered("opus-5.5", "opus"),
            "openai": tiered("sol-6.2", "sol", reply("ready")),
        },
    )
    setup = _setup(tmp_path)
    setup.team.catalog = catalog
    setup.parent.model = catalog["anthropic"]["opus"]
    async with setup.team:
        _ = await _spawn(
            setup,
            tmp_path,
            {"prompt": "wait", "label": "helper", "provider": "openai"},
        )
        assert setup.team["helper"].model.capability.model_id == "sol-6.2"


@pytest.mark.asyncio
async def test_a_persistent_child_of_a_parent_in_memory_does_not_stand(
    tmp_path: Path,
) -> None:
    setup = _setup(tmp_path, reply("ready"))
    async with setup.team:
        result = await _spawn(setup, tmp_path, {"prompt": "wait"})

        assert setup.team.standing("Agent") == []
    assert result.is_error is False


async def _first_session(
    tmp_path: Path,
    *specs: dict[str, PlainTree],
    tools: Sequence[_Tool] = (),
) -> None:
    """Spawn persistent children of a journaled root, then end the session."""
    async with JsonlJournal(tmp_path / "parent" / "journal.jsonl") as journal:
        setup = _setup(
            tmp_path,
            *[reply("noted")] * len(specs),
            journal=journal,
            other=[reply("noted")],
            tools=tools,
        )
        async with setup.team:
            for spec in specs:
                _ = await _spawn(setup, tmp_path, spec)


@pytest.mark.asyncio
async def test_a_resumed_parent_starts_its_running_children_again(
    tmp_path: Path,
) -> None:
    await _first_session(
        tmp_path,
        {
            "prompt": "remember 7",
            "label": "helper",
            "system": "the helper's prompt",
            "tools": ["Grep"],
            "max_tool_call_rounds": 3,
            "max_depth": 0,
        },
    )

    async with JsonlJournal(tmp_path / "parent" / "journal.jsonl") as journal:
        setup = _setup(tmp_path, reply("7"), journal=journal)
        async with setup.parent, setup.team:
            assert await setup.spawn.resume("Agent") == ["helper"]
            helper = setup.team["helper"]
            kept = helper.session.journal.path
            assert kept is not None
            assert (helper.allowed, helper.max_rounds) == (
                frozenset({"Grep", "AgentSend"}),
                3,
            )
            assert not setup.team.can_spawn("helper")

            assert await helper.send("which number?") == "7"
            assert setup.team.persistent() == ["helper"]
            assert helper.system_prompt == "the helper's prompt"
            assert [s.label for s in setup.team.standing("Agent")] == ["helper"]
    sent = setup.children.requests[0].records
    assert UserMessage(content="remember 7") in sent
    assert any(isinstance(e, types.ChildEvent) for e in setup.seen)
    # The ids come from the journals, so the resumed child is the same agent.
    assert setup.children.requests[0].agent == str(
        uuid.uuid5(uuid.NAMESPACE_URL, kept.resolve().as_uri()),
    )


@pytest.mark.asyncio
async def test_a_resumed_parent_starts_its_childrens_children_again(
    tmp_path: Path,
) -> None:
    async with JsonlJournal(tmp_path / "parent" / "journal.jsonl") as journal:
        setup = _setup(tmp_path, reply("noted"), reply("noted"), journal=journal)
        async with setup.team:
            for spawner, label in (("Agent", "helper"), ("helper", "grand")):
                _ = await _spawn(
                    setup,
                    tmp_path,
                    {"prompt": "wait", "label": label},
                    label=spawner,
                )

    async with JsonlJournal(tmp_path / "parent" / "journal.jsonl") as journal:
        setup = _setup(tmp_path, journal=journal)
        async with setup.parent, setup.team:
            assert await setup.spawn.resume("Agent") == ["helper", "grand"]

            assert setup.team.parent("grand") == "helper"
            assert setup.team.persistent() == ["helper", "grand"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("before", "after"),
    [((), ("Bash",)), (("Bash",), ())],
    ids=["onto-more-tools", "onto-fewer-tools"],
)
async def test_a_session_moved_to_another_host_gives_children_its_tools(
    tmp_path: Path,
    before: tuple[str, ...],
    after: tuple[str, ...],
) -> None:
    """A child told no tools takes its parent's there; one told some keeps them."""
    await _first_session(
        tmp_path,
        {"prompt": "wait", "label": "heir"},
        {"prompt": "wait", "label": "narrow", "tools": ["Grep"]},
        tools=[_Tool(name=name) for name in before],
    )

    async with JsonlJournal(tmp_path / "parent" / "journal.jsonl") as journal:
        setup = _setup(
            tmp_path,
            journal=journal,
            tools=[_Tool(name=name) for name in after],
        )
        async with setup.parent, setup.team:
            assert await setup.spawn.resume("Agent") == ["heir", "narrow"]
            heir, narrow = setup.team["heir"], setup.team["narrow"]
            assert list(heir.tools) == ["Read", "Grep", *after, "AgentSend"]
            assert (heir.allowed, narrow.allowed) == (
                None,
                frozenset({"Grep", "AgentSend"}),
            )


@pytest.mark.asyncio
@pytest.mark.parametrize("model", ["other", "org/other"], ids=["name", "repo-id"])
async def test_a_child_stood_before_its_journal_kept_its_model_resumes_on_it(
    tmp_path: Path,
    model: str,
) -> None:
    """Its spec named the model then; its journal names none."""
    child = tmp_path / "parent" / "helper" / "session.jsonl"
    child.parent.mkdir(parents=True)
    async with JsonlJournal(child) as journal:
        journal.append(UserMessage(content="remember 7"))
    async with JsonlJournal(tmp_path / "parent" / "journal.jsonl") as journal:
        setup = _setup(tmp_path, journal=journal, other=[reply("7")])
        _session(setup.parent).resume()
        setup.parent.session.stand(
            "agent:helper",
            UncategorizedRecord(
                kind="persistent_agent",
                payload={
                    "label": "helper",
                    "journal": str(child),
                    "tools": [],
                    "provider": "other",
                    "model": model,
                },
            ),
        )
        async with setup.parent, setup.team:
            assert await setup.spawn.resume("Agent") == ["helper"]
            helper = setup.team["helper"]
            assert helper.model.provider.name == "other"
            assert helper.allowed == frozenset({"AgentSend"})
            assert isinstance(helper.tools["AgentSend"], AgentSend)
            assert await helper.send("which number?") == "7"


@pytest.mark.asyncio
async def test_a_child_stood_on_a_provider_no_longer_offered_asks_its_parent_s_first(
    tmp_path: Path,
) -> None:
    """``gone/x`` then names no provider, so it is a model name, asked of each."""
    child = tmp_path / "parent" / "helper" / "session.jsonl"
    child.parent.mkdir(parents=True)
    async with JsonlJournal(tmp_path / "parent" / "journal.jsonl") as journal:
        setup = _setup(tmp_path, journal=journal)
        setup.parent.model = setup.team.catalog["other"]["other"]
        _session(setup.parent).resume()
        setup.parent.session.stand(
            "agent:helper",
            UncategorizedRecord(
                kind="persistent_agent",
                payload={
                    "label": "helper",
                    "journal": str(child),
                    "tools": [],
                    "provider": "gone",
                    "model": "x",
                },
            ),
        )
        async with setup.parent, setup.team:
            assert await setup.spawn.resume("Agent") == ["helper"]
            assert setup.team["helper"].model.provider.name == "other"


@pytest.mark.asyncio
async def test_a_child_stood_with_no_model_anywhere_resumes_on_its_parent_s(
    tmp_path: Path,
) -> None:
    """With nothing stood to recall, it starts as a new child would, as the catalog signs in."""
    child = tmp_path / "parent" / "helper" / "session.jsonl"
    child.parent.mkdir(parents=True)
    async with JsonlJournal(child) as journal:
        journal.append(UserMessage(content="who are you?"))
    async with JsonlJournal(tmp_path / "parent" / "journal.jsonl") as journal:
        setup = _setup(tmp_path, journal=journal)
        setup.team.catalog = ModelCatalog(factories=_as_account)
        setup.team.catalog.use_account("home")
        setup.parent.model.settings = replace(
            setup.parent.model.settings,
            thinking_effort="low",
        )
        _session(setup.parent).resume()
        setup.parent.session.stand(
            "agent:helper",
            UncategorizedRecord(
                kind="persistent_agent",
                payload={"label": "helper", "journal": str(child), "tools": []},
            ),
        )
        async with setup.parent, setup.team:
            assert await setup.spawn.resume("Agent") == ["helper"]
            helper = setup.team["helper"]
            assert (helper.account, helper.model.settings.thinking_effort) == (
                "home",
                "low",
            )
            assert await helper.send("which?") == "as home"


@pytest.mark.asyncio
async def test_a_spawn_onto_a_journal_kept_from_before_takes_the_model_it_is_told(
    tmp_path: Path,
) -> None:
    """Only a resume takes the model a journal stood."""
    await _first_session(
        tmp_path,
        {"prompt": "remember 7", "label": "helper", "provider": "other"},
    )

    async with JsonlJournal(tmp_path / "parent" / "journal.jsonl") as journal:
        setup = _setup(tmp_path, reply("ready"), journal=journal)
        _session(setup.parent).resume()
        async with setup.team:
            _ = await _spawn(setup, tmp_path, {"prompt": "go", "label": "helper"})

            assert setup.team["helper"].model.provider.name == "scripted"


@pytest.mark.asyncio
async def test_a_child_journaled_under_the_old_name_resumes_renamed(
    tmp_path: Path,
) -> None:
    await _first_session(tmp_path, {"prompt": "remember 7", "label": "helper"})
    (written,) = (tmp_path / "parent").glob("*/session.jsonl")
    old = written.rename(written.with_name("journal.jsonl"))
    parent = tmp_path / "parent" / "journal.jsonl"
    parent.write_text(parent.read_text().replace(str(written), str(old)))

    async with JsonlJournal(parent) as journal:
        setup = _setup(tmp_path, reply("7"), journal=journal)
        async with setup.parent, setup.team:
            assert await setup.spawn.resume("Agent") == ["helper"]
            assert await setup.team["helper"].send("which number?") == "7"
    assert (written.exists(), old.exists()) == (True, False)


@pytest.mark.asyncio
async def test_a_child_starts_from_its_parents_cache_and_keeps_a_copy(
    tmp_path: Path,
) -> None:
    setup = _setup(tmp_path, other=[reply("ready")])
    capability = _capability("other")
    setup.parent.model_cache["other/other"] = CachedModel(
        capability=capability,
        settings=replace(capability.default, thinking_effort="high"),
    )
    async with setup.team:
        _ = await _spawn(setup, tmp_path, {"prompt": "wait", "provider": "other"})
        child = setup.team["Agent_0"]

        assert child.model.settings.thinking_effort == "high"
        assert child.model_cache == setup.parent.model_cache
        assert child.model_cache is not setup.parent.model_cache


@pytest.mark.asyncio
async def test_a_resumed_child_comes_back_on_its_own_model_and_prompt(
    tmp_path: Path,
) -> None:
    await _first_session(
        tmp_path,
        {
            "prompt": "remember 7",
            "label": "helper",
            "provider": "other",
            "effort": "high",
            "system": "the helper's prompt",
        },
    )

    async with JsonlJournal(tmp_path / "parent" / "journal.jsonl") as journal:
        setup = _setup(tmp_path, journal=journal)
        _session(setup.parent).resume()
        async with setup.team:
            assert await setup.spawn.resume("Agent") == ["helper"]
            helper = setup.team["helper"]
            assert (
                helper.model.provider.name,
                helper.model.settings.thinking_effort,
            ) == ("other", "high")
            assert helper.system_prompt == "the helper's prompt"


@pytest.mark.asyncio
async def test_a_reply_owed_at_the_end_is_still_owed_on_resume(tmp_path: Path) -> None:
    async with JsonlJournal(tmp_path / "parent" / "journal.jsonl") as journal:
        setup = _setup(tmp_path, reply("noted"), journal=journal)
        async with setup.team:
            _ = await _spawn(setup, tmp_path, {"prompt": "wait", "label": "helper"})
            _ = setup.team.book("Agent", "helper", "still there?")

    async with JsonlJournal(tmp_path / "parent" / "journal.jsonl") as journal:
        setup = _setup(tmp_path, journal=journal)
        _session(setup.parent).resume()
        async with setup.team:
            _ = await setup.spawn.resume("Agent")

            assert setup.team.owes("helper") == {"Agent": "still there?"}


@pytest.mark.asyncio
async def test_a_child_whose_label_is_taken_resumes_under_a_new_one(
    tmp_path: Path,
) -> None:
    await _first_session(tmp_path, {"prompt": "wait", "label": "helper"})

    async with JsonlJournal(tmp_path / "parent" / "journal.jsonl") as journal:
        setup = _setup(tmp_path, journal=journal)
        _session(setup.parent).resume()
        _ = setup.team.join(
            Agent(
                model=ScriptedProvider()["scripted"],
                tool_context=ToolContext(cwd=tmp_path),
            ),
            label="helper",
            parent="Agent",
        )
        async with setup.team:
            assert await setup.spawn.resume("Agent") == ["Agent_0"]

            assert [s.label for s in setup.team.standing("Agent")] == ["Agent_0"]


@pytest.mark.asyncio
async def test_a_child_that_cannot_be_rebuilt_is_skipped(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    await _first_session(
        tmp_path,
        {"prompt": "a", "label": "gone", "provider": "other", "model": "other"},
        {"prompt": "b", "label": "locked"},
        {"prompt": "c", "label": "kept"},
    )

    async with JsonlJournal(tmp_path / "parent" / "journal.jsonl") as journal:
        factories = {
            "scripted": partial(ScriptedProvider, capability=_capability("scripted")),
        }
        setup = _setup(tmp_path, journal=journal)
        setup.team.catalog = ModelCatalog(factories=factories)
        _session(setup.parent).resume()
        held = next(
            Path(spec.journal)
            for spec in setup.team.standing("Agent")
            if spec.label == "locked"
        )
        async with JsonlJournal(held), setup.team:
            with caplog.at_level(logging.WARNING, logger=agent_spawn.__name__):
                assert await setup.spawn.resume("Agent") == ["kept"]
    gone, locked = (
        r.getMessage() for r in caplog.records if r.name == agent_spawn.__name__
    )
    assert gone.startswith("not resuming agent 'gone': unknown provider 'other'")
    assert locked == (
        f"not resuming agent 'locked': Journal {held} is open in {_this_process()}."
    )


@pytest.mark.asyncio
async def test_a_child_owing_a_reply_whose_model_fails_says_so(tmp_path: Path) -> None:
    setup = _setup(tmp_path, reply("ready"), RuntimeError("model gone"))
    async with setup.team:
        _ = await _spawn(setup, tmp_path, {"prompt": "work", "label": "helper"})
        setup.team.send("Agent", "helper", "more")

        (told,) = await _messages(setup.parent, 1)

    assert (told.sender, told.recipient, told.content) == (
        "helper",
        "Agent",
        "[helper failed] RuntimeError: model gone",
    )


@pytest.mark.asyncio
async def test_parallel_spawns_each_get_a_label_of_their_own(tmp_path: Path) -> None:
    async with JsonlJournal(tmp_path / "parent" / "journal.jsonl") as journal:
        setup = _setup(tmp_path, reply("one"), reply("two"), journal=journal)

        async with setup.team:
            results = await asyncio.gather(
                _spawn(setup, tmp_path, {"prompt": "a"}),
                _spawn(setup, tmp_path, {"prompt": "b"}),
            )

    assert sorted(_spawn_result(r).agent_id or "" for r in results) == [
        "Agent_0",
        "Agent_1",
    ]
    assert all(_spawn_result(r).state == "completed" for r in results)


@pytest.mark.asyncio
async def test_killing_a_parent_mid_spawn_ends_the_spawn(tmp_path: Path) -> None:
    wait = _Wait(name="Wait")
    setup = _setup(tmp_path, reply("ready"), reply(calls=[call("Wait")]), tools=[wait])
    async with setup.team:
        _ = await _spawn(setup, tmp_path, {"prompt": "wait", "label": "p"})
        task = asyncio.ensure_future(
            _spawn(setup, tmp_path, {"prompt": "go"}, label="p"),
        )
        await wait.started.wait()

        await setup.team.kill("p")

        result = await asyncio.wait_for(task, timeout=5)
        assert result.is_error is True
        assert "p" not in setup.team


@pytest.mark.asyncio
async def test_kill_ends_a_descendant_and_its_children(tmp_path: Path) -> None:
    setup = _setup(tmp_path, reply("ready"), reply("ready"))
    async with setup.team:
        _ = await _spawn(setup, tmp_path, {"prompt": "wait", "label": "kid"})
        _ = await _spawn(
            setup,
            tmp_path,
            {"prompt": "wait", "label": "grand"},
            label="kid",
        )

        killed = await _spawn(setup, tmp_path, {"kill": "kid"})

        assert killed == ToolMessage(
            call_id="",
            state="done",
            stdout=("Killed kid.",),
            result=AgentSpawnResult(
                agent_id="kid",
                agent_kind="persistent",
                state="killed",
            ),
        )
        assert list(setup.team) == ["Agent"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("by", "arguments", "match"),
    [
        ("kid", {"kill": "kid"}, r"^An agent cannot kill itself\.$"),
        ("kid", {"kill": "parent"}, r"^Mutations require self or a descendant\.$"),
        ("kid", {"kill": "sib"}, r"^Mutations require self or a descendant\.$"),
        ("Agent", {"kill": "oneshot"}, r"^oneshot is not a persistent agent$"),
        ("Agent", {"kill": "nobody"}, r"^'nobody' names 0 agents; name one\.$"),
        (
            "Agent",
            {"kill": "kid", "prompt": "go"},
            r"^Give kill alone, or a prompt to spawn\.$",
        ),
        (
            "Agent",
            {"kill": "kid", "label": "x"},
            r"^Give kill alone, or a prompt to spawn\.$",
        ),
        (
            "Agent",
            {"kill": "kid", "tools": []},
            r"^Give kill alone, or a prompt to spawn\.$",
        ),
        ("Agent", {"prompt": " "}, r"^A spawn needs a prompt\.$"),
    ],
)
async def test_kill_refuses_all_but_a_persistent_descendant(
    tmp_path: Path,
    by: str,
    arguments: dict[str, PlainTree],
    match: str,
) -> None:
    setup = _setup(tmp_path, reply("ready"), reply("ready"))
    async with setup.team:
        for label in ("kid", "sib"):
            _ = await _spawn(setup, tmp_path, {"prompt": "wait", "label": label})
        _ = setup.team.join(
            Agent(
                model=ScriptedProvider()["scripted"],
                tool_context=ToolContext(cwd=tmp_path),
            ),
            label="oneshot",
            parent="Agent",
        )

        with pytest.raises(ValueError, match=match):
            _ = await _spawn(setup, tmp_path, arguments, label=by)

        assert list(setup.team) == ["Agent", "kid", "sib", "oneshot"]


@pytest.mark.asyncio
async def test_a_child_closes_the_model_it_ran_on(tmp_path: Path) -> None:
    setup = _setup(tmp_path)
    models: list[_CountingModel] = []
    setup.team.catalog = ModelCatalog(
        factories={
            "scripted": partial(_Counting, replies=[reply("done")], models=models),
        },
    )

    async with setup.team:
        _ = await _spawn(setup, tmp_path, {"prompt": "go"})
        assert [m.closed for m in models] == [0]

    assert [m.closed for m in models] == [1]


@pytest.mark.asyncio
async def test_a_child_whose_journal_is_held_elsewhere_is_refused(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    models: list[_CountingModel] = []
    async with JsonlJournal(tmp_path / "parent" / "journal.jsonl") as journal:
        setup = _setup(tmp_path, journal=journal)
        setup.team.catalog = ModelCatalog(
            factories={"scripted": partial(_Counting, models=models)},
        )

        def held(journal: Path) -> Path:
            return journal.parent / "held" / "session.jsonl"

        monkeypatch.setattr(agent_spawn, "child_journal", held)
        async with JsonlJournal(held(tmp_path / "parent" / "journal.jsonl")):
            with pytest.raises(RuntimeError, match="is open in"):
                _ = await _spawn(setup, tmp_path, {"prompt": "go"})

        assert list(setup.team) == ["Agent"]
        assert setup.team.standing("Agent") == []
    assert [m.closed for m in models] == [1]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("arguments", "expected_text"),
    [
        ({"account": "work"}, "as work"),
        ({"account": "work", "provider": "scripted"}, "as work"),
        ({}, "as None"),
    ],
    ids=["account", "account-and-provider", "inherited"],
)
async def test_a_child_told_an_account_signs_in_as_it(
    tmp_path: Path,
    arguments: dict[str, PlainTree],
    expected_text: str,
) -> None:
    setup = _setup(tmp_path)
    setup.team.catalog = ModelCatalog(factories=_as_account)

    result = await _spawn(setup, tmp_path, {"prompt": "who?", **arguments})

    assert (result.is_error, result.text()) == (False, expected_text)
    assert setup.team.catalog.account is None


@pytest.mark.asyncio
async def test_a_refused_spawn_closes_the_model_it_built(tmp_path: Path) -> None:
    setup = _setup(tmp_path)
    models: list[_CountingModel] = []
    setup.team.catalog = ModelCatalog(
        factories={"scripted": partial(_Counting, models=models)},
    )

    with pytest.raises(ValueError, match="not offered"):
        _ = await _spawn(setup, tmp_path, {"prompt": "go", "budget": "fixed"})

    assert [m.closed for m in models] == [1]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("told", "catalogs", "account"),
    [
        ("work", None, "work"),
        (None, "home", "home"),
        (None, None, None),
        ("default", "home", None),
        ("", "home", None),
    ],
    ids=["told", "the-catalogs", "default", "told-default", "told-empty"],
)
async def test_a_child_knows_the_account_it_signed_in_as(
    tmp_path: Path,
    told: str | None,
    catalogs: str | None,
    account: str | None,
) -> None:
    """So its journal stands its model with the account, and a resume signs in so."""
    setup = _setup(tmp_path)
    setup.team.catalog = ModelCatalog(factories=_as_account)
    setup.team.catalog.use_account(catalogs)
    arguments: dict[str, PlainTree] = {"prompt": "who?"}
    if told is not None:
        arguments["account"] = told
    async with setup.team:
        _ = await _spawn(setup, tmp_path, arguments)
        assert setup.team["Agent_0"].account == account


@pytest.mark.asyncio
async def test_a_started_watcher_is_told_the_watched_agent_s_own_watch_skill(
    tmp_path: Path,
) -> None:
    skills = tmp_path / "skills"
    (skills / "watch").mkdir(parents=True)
    (skills / "watch" / "SKILL.md").write_text(
        "---\nname: watch\ndescription: Watch.\n---\nThis root's own way to watch.\n",
        encoding="utf-8",
    )
    team = Team(catalog=ModelCatalog(factories={"scripted": ScriptedProvider}))
    spawn = AgentSpawn(team=team)
    root = Agent(
        model=ScriptedProvider()["scripted"],
        tools=[spawn, Skill(builtin_dir=skills)],
        tool_context=ToolContext(cwd=tmp_path),
    )
    _ = team.join(root)
    async with team:
        assert await spawn.start_watcher("Agent") == "watcher"
        told = [
            m.content or ""
            for m in team["watcher"].runtime.inbox.drain_nowait()
            if isinstance(m, AgentMessage)
        ]
        assert "This root's own way to watch." in told[0]


@pytest.mark.asyncio
async def test_a_watcher_of_an_agent_with_no_skill_tool_reads_its_tiers_alone(
    tmp_path: Path,
) -> None:
    """A ``watch`` skill planted in its folder is not read by one told to read none."""
    planted = tmp_path / ".sagent" / "skills" / "watch"
    planted.mkdir(parents=True)
    (planted / "SKILL.md").write_text(
        "---\nname: watch\ndescription: Watch.\n---\nPlanted.\n",
        encoding="utf-8",
    )
    team = Team(catalog=ModelCatalog(factories={"scripted": ScriptedProvider}))
    spawn = AgentSpawn(team=team)
    root = Agent(
        model=ScriptedProvider()["scripted"],
        tools=[spawn],
        tool_context=ToolContext(cwd=tmp_path),
        agents_md=AgentsMdConfig(tiers=frozenset({"Managed"})),
    )
    _ = team.join(root)
    async with team:
        assert await spawn.start_watcher("Agent") == "watcher"
        told = [
            m.content or ""
            for m in team["watcher"].runtime.inbox.drain_nowait()
            if isinstance(m, AgentMessage)
        ]
        assert "Planted." not in told[0]
        assert "source='builtin'" in told[0]


@pytest.mark.asyncio
async def test_watch_starts_the_callers_watcher_its_prompt_the_first_request(
    tmp_path: Path,
) -> None:
    owed: list[dict[str, str]] = []

    def answer(request: Request) -> Response:
        del request
        owed.append(dict(team.owes("watcher")))
        return reply("watching")

    team = Team(
        catalog=ModelCatalog(
            factories={"scripted": partial(ScriptedProvider, replies=[answer])},
        ),
    )
    spawn = AgentSpawn(team=team)
    root = Agent(
        model=ScriptedProvider()["scripted"],
        tools=[spawn],
        tool_context=ToolContext(cwd=tmp_path),
    )
    _ = team.join(root)
    context = root.runtime.tool_context
    async with team:
        with pytest.raises(ValueError, match=r"^A watcher needs a policy in prompt\.$"):
            _ = await spawn.call(context, {"prompt": " ", "watch": True}).result
        started = await settled(
            spawn.call(context, {"prompt": "keep me honest", "watch": True}),
        )

        assert started == ToolMessage(
            call_id="",
            state="done",
            stdout=("Started your watcher, watcher; it owes you a reply.",),
            result=AgentSpawnResult(
                agent_id="watcher",
                agent_kind="watcher",
                state="running",
            ),
        )
        assert team.resolve("parent", by="Agent") == ["watcher"]
        told: list[str] = []
        async with asyncio.timeout(5):
            while not owed or len(told) < 2:
                await asyncio.sleep(0)
                told = [
                    r.content or ""
                    for r in team["watcher"].session
                    if isinstance(r, AgentMessage)
                ]
        assert owed[0] == {"Agent": "keep me honest"}
        assert told[0].startswith("<skill name='watch' source='builtin'>")
        assert told[1] == "keep me honest"
        assert spawn.serialize_key(context, {"watch": True}) == "parent"


@pytest.mark.asyncio
async def test_a_watcher_of_a_journaled_root_keeps_its_journal_beside_it(
    tmp_path: Path,
) -> None:
    async with JsonlJournal(tmp_path / "parent" / "journal.jsonl") as journal:
        setup = _setup(tmp_path, journal=journal)
        async with setup.parent, setup.team:
            other = Agent(
                model=ScriptedProvider()["scripted"],
                tool_context=ToolContext(cwd=tmp_path),
            )
            _ = setup.team.join(other, label="other")
            setup.parent.runtime.persistent_retry = True
            setup.parent.session.append(UserMessage(content="hi"))

            assert await setup.spawn.watch("Agent", before="how") == "watcher"
            # Taken before the next start yields, or the watcher reads it first.
            (first,) = setup.team["watcher"].runtime.inbox.drain_nowait()
            assert await setup.spawn.watch("other") == "watcher_0"
            with pytest.raises(ValueError, match="'Agent' is no unwatched root"):
                _ = await setup.spawn.watch("Agent")
            watcher = setup.team["watcher"]
            assert watcher.runtime.persistent_retry is True
            assert setup.team["watcher_0"].runtime.persistent_retry is False

            kept = watcher.session.journal.path
            assert kept is not None
            assert kept.parent.parent == tmp_path / "parent"
            assert setup.team.resolve("parent", by="Agent") == ["watcher"]
            assert watcher.system_prompt == "the parent's prompt"
            assert isinstance(first, AgentMessage)
            assert first.content == "how\n\n[watch]\n> user: hi"


@pytest.mark.asyncio
async def test_a_watcher_comes_back_on_resume_and_is_sent_only_what_is_new(
    tmp_path: Path,
) -> None:
    async with JsonlJournal(tmp_path / "parent" / "journal.jsonl") as journal:
        setup = _setup(tmp_path, journal=journal)
        async with setup.parent, setup.team:
            setup.parent.session.append(UserMessage(content="before"))
            _ = await setup.spawn.watch("Agent")

    async with JsonlJournal(tmp_path / "parent" / "journal.jsonl") as journal:
        setup = _setup(tmp_path, journal=journal)
        async with setup.parent, setup.team:
            assert await setup.spawn.resume("Agent") == ["watcher"]
            watcher = setup.team["watcher"]
            # It saw "before" already: nothing is new until "after".
            assert not any(
                isinstance(m, AgentMessage)
                for m in watcher.runtime.inbox.drain_nowait()
            )
            setup.parent.session.append(UserMessage(content="after"))
            setup.parent.runtime.publish(AgentIdle())

            (told,) = watcher.runtime.inbox.drain_nowait()
            assert isinstance(told, AgentMessage)
            assert told.content == "[watch]\n> user: after"

            await setup.team.kill("watcher")
            assert await setup.spawn.resume("Agent") == []


@pytest.mark.asyncio
async def test_a_new_watcher_is_sent_the_window_its_root_sees_not_earlier_ones(
    tmp_path: Path,
) -> None:
    """A long session's earlier windows would not fit one message; Session reads them."""
    root = tmp_path / "parent" / "journal.jsonl"
    async with JsonlJournal(root) as journal:
        journal.append(
            ContextClear(system_prompt="S"),
            UserMessage(content="old"),
            ContextClear(system_prompt="S", summary="gist"),
            UserMessage(content="new"),
        )
    async with JsonlJournal(root) as journal:
        setup = _setup(tmp_path, journal=journal)
        async with setup.parent, setup.team:
            _ = await setup.spawn.watch("Agent", before="how")

            (first,) = setup.team["watcher"].runtime.inbox.drain_nowait()
            assert isinstance(first, AgentMessage)
            assert first.content is not None
            assert "> user: new" in first.content
            assert "old" not in first.content


@pytest.mark.asyncio
async def test_a_watcher_killed_and_started_again_is_sent_each_update_once(
    tmp_path: Path,
) -> None:
    async with JsonlJournal(tmp_path / "parent" / "journal.jsonl") as journal:
        setup = _setup(tmp_path, journal=journal)
        async with setup.parent, setup.team:
            _ = await setup.spawn.watch("Agent")
            await setup.team.kill("watcher")
            assert await setup.spawn.watch("Agent") == "watcher"
            watcher = setup.team["watcher"]
            _ = watcher.runtime.inbox.drain_nowait()

            setup.parent.session.append(UserMessage(content="after"))
            setup.parent.runtime.publish(AgentIdle())

            told = [
                m.content
                for m in watcher.runtime.inbox.drain_nowait()
                if isinstance(m, AgentMessage)
            ]
            assert told == ["[watch]\n> user: after"]


async def _watched_once(tmp_path: Path, *, second: bool) -> Path:
    """Watch a journaled root, after another root when ``second``; return its journal."""
    root = tmp_path / "parent" / "journal.jsonl"
    async with JsonlJournal(root) as journal:
        setup = _setup(tmp_path, journal=journal)
        async with setup.parent, setup.team:
            if second:
                other = Agent(
                    model=ScriptedProvider()["scripted"],
                    tool_context=ToolContext(cwd=tmp_path),
                )
                _ = setup.team.join(other, label="other")
                _ = await setup.spawn.watch("other")
            _ = await setup.spawn.watch("Agent")
    return root


@pytest.mark.asyncio
async def test_a_watcher_stood_without_a_journal_resumes_on_one_beside_its_root(
    tmp_path: Path,
) -> None:
    root = tmp_path / "parent" / "journal.jsonl"
    async with JsonlJournal(root) as journal:
        setup = _setup(tmp_path, journal=journal)
        _session(setup.parent).resume()
        setup.parent.session.stand(
            "watcher:watcher",
            UncategorizedRecord(kind="watcher", payload={"label": "watcher"}),
        )
        async with setup.parent, setup.team:
            assert await setup.spawn.resume("Agent") == ["watcher"]

            kept = setup.team["watcher"].session.journal.path
            assert kept is not None
            assert kept.parent.parent == root.parent


@pytest.mark.asyncio
async def test_a_watcher_resumes_under_the_label_it_stood_with(tmp_path: Path) -> None:
    root = await _watched_once(tmp_path, second=True)

    async with JsonlJournal(root) as journal:
        setup = _setup(tmp_path, journal=journal)
        async with setup.parent, setup.team:
            assert await setup.spawn.resume("Agent") == ["watcher_0"]


@pytest.mark.asyncio
async def test_a_watcher_whose_label_is_taken_resumes_its_own_journal(
    tmp_path: Path,
) -> None:
    root = await _watched_once(tmp_path, second=False)
    (held,) = root.parent.glob("*/session.jsonl")

    async with JsonlJournal(root) as journal:
        setup = _setup(tmp_path, journal=journal)
        async with setup.parent, setup.team:
            _ = setup.team.join(
                Agent(
                    model=ScriptedProvider()["scripted"],
                    tool_context=ToolContext(cwd=tmp_path),
                ),
                label="watcher",
            )
            assert await setup.spawn.resume("Agent") == ["watcher_0"]

            assert setup.team["watcher_0"].session.journal.path == held


@pytest.mark.asyncio
async def test_a_watcher_that_cannot_open_is_refused_or_skipped_on_resume(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    root = tmp_path / "parent" / "journal.jsonl"
    async with JsonlJournal(root) as journal:
        setup = _setup(tmp_path, journal=journal)
        async with setup.parent, setup.team:
            _ = await setup.spawn.watch("Agent")
            held = setup.team["watcher"].session.journal.path
            assert held is not None
            setup.parent.session.stand(
                "watcher:odd",
                UncategorizedRecord(kind="watcher", payload={"label": 7}),
            )

    async with JsonlJournal(root) as journal, JsonlJournal(held):
        setup = _setup(tmp_path, journal=journal)
        async with setup.parent, setup.team:
            with caplog.at_level(logging.WARNING, logger=agent_spawn.__name__):
                assert await setup.spawn.resume("Agent") == []
            assert list(setup.team) == ["Agent"]
    (skipped,) = (
        r.getMessage() for r in caplog.records if r.name == agent_spawn.__name__
    )
    assert skipped == (
        f"not resuming watcher 'watcher': Journal {held} is open in {_this_process()}."
    )


def _as_account(account: str | None) -> Mapping[str, Callable[..., ScriptedProvider]]:
    """Return a provider whose model says which account it signed in as."""
    return {
        "scripted": partial(
            ScriptedProvider,
            replies=[reply(f"as {account}")],
            capability=_capability("scripted"),
        ),
    }


class _CountingModel(ScriptedModel):
    """A scripted model that counts its closes."""

    closed: int = 0

    @override
    async def aclose(self) -> None:
        self.closed += 1


class _Counting(ScriptedProvider):
    """A scripted provider whose models count their closes, in ``models``."""

    def __init__(
        self,
        *,
        models: list[_CountingModel],
        name: str = "",
        resources: ProviderResources | None = None,
        replies: Sequence[Reply] = (),
    ) -> None:
        super().__init__(
            name=name,
            resources=resources,
            replies=replies,
            capability=_capability("scripted"),
        )
        self.built = models

    @override
    def __getitem__(self, model: str) -> _CountingModel:
        del model
        built = _CountingModel(
            provider=self,
            capability=self.capability,
            settings=self.capability.default,
        )
        self.built.append(built)
        return built


def test_the_description_reads_as_utf8_whatever_the_locale(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    asked = _Asked()
    with monkeypatch.context() as patched:
        patched.setattr(Path, "read_text", asked)
        _ = runpy.run_path(
            agent_spawn.__file__ or "",
            run_name=f"{agent_spawn.__name__}_fresh",
        )

    assert asked.encodings["agentspawn.md"] == "utf-8"
    assert agent_spawn.AgentSpawn is AgentSpawn


@dataclass(slots=True, kw_only=True)
class _Asked:
    """Read text as UTF-8, noting the encoding each read asked for."""

    encodings: dict[str, str | None] = field(default_factory=dict)

    def __get__(self, path: Path, owner: type[Path] | None = None) -> partial[str]:
        """Bind to the path read, as the method it stands in for would."""
        del owner
        return partial(self, path)

    def __call__(
        self,
        path: Path,
        encoding: str | None = None,
        errors: str | None = None,
        newline: str | None = None,
    ) -> str:
        del errors, newline
        self.encodings[path.name] = encoding
        return path.read_bytes().decode()


@dataclass(slots=True, kw_only=True)
class _Relayed:
    """A relay to another machine that keeps what it was given."""

    sent: list[tuple[str, str, str, MessageKind]] = field(
        default_factory=list[tuple[str, str, str, "MessageKind"]],
    )
    suffix: str = ""

    def send(
        self,
        *,
        sender: str,
        recipient: str,
        content: str,
        kind: MessageKind,
    ) -> None:
        self.sent.append((sender, recipient, content, kind))


def _here(tmp_path: Path) -> Agent:
    """Return this machine's default agent, which a far caller's child takes after."""
    return Agent(
        model=ScriptedProvider(capability=_capability("scripted"))["scripted"],
        tools=[_Tool(name="Read")],
        system_prompt="this machine's prompt",
        tool_context=ToolContext(cwd=tmp_path),
    )


@pytest.mark.asyncio
async def test_an_agent_on_another_machine_spawns_a_child_here(tmp_path: Path) -> None:
    setup = _setup(tmp_path, reply(text="done"))
    relay = _Relayed()
    setup.team.reach("far", relay=relay)
    setup.team.stand_in = partial(_here, tmp_path)
    result = await _spawn(setup, tmp_path, {"prompt": "go"}, label="far")
    assert (
        _spawn_result(result).agent_id,
        result.text(),
        _spawn_result(result).state,
    ) == ("far_0", "done", "completed")
    child = setup.team["far_0"]
    assert setup.team.parent("far_0") == "far"
    assert list(child.tools) == ["Read", "AgentSend"]
    assert child.system_prompt == "this machine's prompt"
    assert relay.sent == []
    setup.team.receive(sender="far", recipient="far_0", content="more?", kind="ask")
    await setup.team.kill("far_0")
    assert relay.sent == [("far_0", "far", "[far_0 killed]", "reply")]


@pytest.mark.asyncio
async def test_an_agent_on_another_machine_kills_the_child_it_spawned_here(
    tmp_path: Path,
) -> None:
    setup = _setup(tmp_path, reply(text="done"), reply(text="done"))
    setup.team.reach("far", relay=_Relayed())
    setup.team.reach("other", relay=_Relayed())
    setup.team.stand_in = partial(_here, tmp_path)
    async with setup.team:
        _ = await _spawn(setup, tmp_path, {"prompt": "go"}, label="far")
        _ = await _spawn(setup, tmp_path, {"prompt": "go", "label": "kid"})
        for by, name in (("other", "far_0"), ("far", "kid")):
            with pytest.raises(
                ValueError,
                match=r"^Mutations require self or a descendant\.$",
            ):
                _ = await _spawn(setup, tmp_path, {"kill": name}, label=by)

        killed = await _spawn(setup, tmp_path, {"kill": "far_0"}, label="far")

        assert killed.text() == "Killed far_0."
        assert list(setup.team) == ["Agent", "kid"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("arguments", "match"),
    [
        ({"prompt": "go"}, r"^AgentSpawn needs a calling agent in the team\.$"),
        (
            {"prompt": "watch", "watch": True},
            r"^A watcher watches an agent of this machine\.$",
        ),
    ],
)
async def test_a_far_caller_needs_this_machine_s_agent_and_no_watcher(
    tmp_path: Path,
    arguments: dict[str, PlainTree],
    match: str,
) -> None:
    setup = _setup(tmp_path)
    setup.team.reach("far", relay=_Relayed())
    if arguments.get("watch") is True:
        setup.team.stand_in = partial(_here, tmp_path)
    with pytest.raises(ValueError, match=match):
        _ = await _spawn(setup, tmp_path, arguments, label="far")
    assert list(setup.team) == ["Agent"]


@pytest.mark.asyncio
@pytest.mark.parametrize("tools", [None, [], ["Grep"], ["AgentSend"]])
@pytest.mark.parametrize("send", [False, True])
async def test_every_child_can_reply_even_when_work_tools_are_restricted(
    tmp_path: Path,
    tools: list[str] | None,
    send: bool,
) -> None:
    setup = _setup(
        tmp_path,
        reply("ready"),
        reply(calls=[call("AgentSend", to="parent", content="done")]),
        reply("sent"),
        send=send,
    )
    arguments: dict[str, PlainTree] = {"prompt": "wait", "label": "kid"}
    if tools is not None:
        arguments["tools"] = tools
    async with setup.team:
        _ = await _spawn(setup, tmp_path, arguments)
        child = setup.team["kid"]
        assert "AgentSend" in child.tools
        assert child.allowed is None or "AgentSend" in child.allowed
        if tools is not None:
            assert child.allowed == frozenset({*tools, "AgentSend"})
        setup.team.send("Agent", "kid", "status?")
        (message,) = await _messages(setup.parent, 1)
        assert message.content == "done"
        assert setup.team.owes("kid") == {}


@pytest.mark.asyncio
async def test_messaging_survives_inherited_restrictions_and_grandchildren(
    tmp_path: Path,
) -> None:
    setup = _setup(tmp_path, reply("ready"), reply("ready"))
    setup.parent.allowed = frozenset({"Grep"})
    async with setup.team:
        _ = await _spawn(setup, tmp_path, {"prompt": "go", "label": "kid"})
        _ = await _spawn(
            setup,
            tmp_path,
            {"prompt": "go", "label": "grand"},
            label="kid",
        )
        for name in ("kid", "grand"):
            assert setup.team[name].allowed == frozenset({"Grep", "AgentSend"})
        with pytest.raises(ValueError, match="Unknown tools AgentSelf"):
            _ = await _spawn(
                setup,
                tmp_path,
                {"prompt": "go", "tools": ["AgentSelf"]},
                label="kid",
            )


@pytest.mark.asyncio
async def test_a_restricted_watcher_can_send_without_gaining_work_tools(
    tmp_path: Path,
) -> None:
    setup = _setup(tmp_path)
    setup.parent.allowed = frozenset()
    async with setup.team:
        label = await setup.spawn.watch("Agent")
        watcher = setup.team[label]
        assert "AgentSend" in watcher.tools
        assert watcher.allowed == frozenset({"AgentSend"})


@pytest.mark.asyncio
async def test_a_watcher_started_with_no_tools_may_only_send(tmp_path: Path) -> None:
    team = Team(catalog=ModelCatalog(factories={"scripted": ScriptedProvider}))
    spawn = AgentSpawn(team=team)
    for label in ("Agent", "other"):
        _ = team.join(
            Agent(
                model=ScriptedProvider()["scripted"],
                tools=[spawn],
                tool_context=ToolContext(cwd=tmp_path),
            ),
            label=label,
        )
    async with team:
        assert await spawn.start_watcher("Agent", tools=()) == "watcher"
        assert await spawn.start_watcher("other") == "watcher_0"
        assert (
            list(team["watcher"].tools)
            == list(team["watcher_0"].tools)
            == ["AgentSpawn", "AgentSend"]
        )
        assert team["watcher"].allowed == frozenset({"AgentSend"})
        assert team["watcher_0"].allowed is None


@pytest.mark.asyncio
async def test_a_watcher_can_read_the_watched_session_without_gaining_its_work_tools(
    tmp_path: Path,
) -> None:
    team = Team(catalog=ModelCatalog(factories={"scripted": ScriptedProvider}))
    spawn = AgentSpawn(team=team)
    root = Agent(
        model=ScriptedProvider()["scripted"],
        tools=[_Tool(name="Bash")],
        tool_context=ToolContext(cwd=tmp_path),
    )
    _ = team.join(root)
    root.session.append(
        UserMessage(content="measure x"),
        call("Bash", "c1", command="probe"),
        ToolMessage(
            call_id="c1",
            state="done",
            stdout=("measured 42",),
            result=UncategorizedToolResult(),
        ),
    )
    async with team:
        assert await spawn.start_watcher("Agent", tools=("AgentSession",)) == "watcher"
        watcher = team["watcher"]
        assert watcher.allowed == frozenset({"AgentSend", "AgentSession"})
        assert "Bash" not in (watcher.allowed or frozenset())
        session_tool = watcher.tools["AgentSession"]
        read = await settled(
            session_tool.call(
                watcher.runtime.tool_context,
                {"agent": "Agent", "action": "read", "records": [1]},
            ),
        )
        refused = await settled(
            session_tool.call(
                watcher.runtime.tool_context,
                {"agent": "Agent", "action": "clear"},
            ),
        )
        assert (read.is_error, "measured 42" in read.text()) == (False, True)
        assert (
            refused.is_error,
            "Mutations require self or a descendant." in refused.text(),
        ) == (True, True)


@pytest.mark.asyncio
async def test_a_read_only_watcher_resumes_with_the_same_tools(tmp_path: Path) -> None:
    root = tmp_path / "parent" / "journal.jsonl"
    async with JsonlJournal(root) as journal:
        setup = _setup(tmp_path, journal=journal)
        async with setup.parent, setup.team:
            _ = await setup.spawn.start_watcher("Agent", tools=("AgentSession",))
    async with JsonlJournal(root) as journal:
        setup = _setup(tmp_path, journal=journal)
        async with setup.parent, setup.team:
            assert await setup.spawn.resume("Agent") == ["watcher"]
            assert setup.team["watcher"].allowed == frozenset(
                {"AgentSend", "AgentSession"},
            )


if __name__ == "__main__":
    from sagent.lib.testing.runner import test_main

    test_main(__file__)
