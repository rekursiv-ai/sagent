"""Tests for the agent: its turns, its caps, the session it keeps, what it restates."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime, timedelta, timezone
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Final, Literal, override

import asyncio
import contextlib
import threading
import uuid

from treekle import PlainTree, immutable

import pytest

from sagent.agent import agent as agent_module
from sagent.agent.agent import (
    Agent,
    NoShrinker,
    RuntimeSession,
    calls_by_model,
    default_system_prompt,
    spent,
    spent_by_model,
)
from sagent.agent.agents_md import AgentsMdConfig, Directives, directives
from sagent.agent.compaction.compactor import SummaryCompactor
from sagent.journal.jsonl import JsonlJournal
from sagent.journal.recording import RecordingJournal
from sagent.journal.types import (
    AgentIdle,
    AgentMessage,
    AssistantMessage,
    Attachment,
    Cancelled,
    ContextClear,
    ContextCompaction,
    ModelIdle,
    Outcome,
    RequestMeasurement,
    SessionContext,
    SessionRecord,
    Succeeded,
    SystemMessage,
    Thinking,
    TokenUsage,
    ToolCall,
    ToolMessage,
    UncategorizedRecord,
    UncategorizedToolResult,
    UserMessage,
    now_timestamp,
    record_classes,
    stored_plain,
    stored_record,
)
from sagent.model.capability import ModelCapability, ModelLimits, ModelSettings
from sagent.model.cost import PriceCatalog, TokenCost, TokenCount
from sagent.model.exceptions import ContextOverflowError, OverloadedError
from sagent.model.scripted import Reply, ScriptedModel, ScriptedProvider, call, reply
from sagent.model.types import Request, Response
from sagent.providers.catalog import ModelCatalog
from sagent.providers.table import ModelTable
from sagent.runtime import runtime, types
from sagent.runtime.exceptions import BudgetExhaustedError, RoundLimitError
from sagent.runtime.tape import MaskRange, SpliceEdits, full_tape_mask, sent_records
from sagent.tools.display import ToolDisplay
from sagent.tools.skill import Skill
from sagent.tools.types import (
    ToolContext,
    ToolOutput,
    ToolStreamingResult,
    whole_output,
)


_CWD: Final[Path] = Path(__file__).resolve().parent

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Iterator

    from sagent.agent.types import (
        Agent as AgentProtocol,
        Journal,
    )
    from sagent.providers.types import Model
    from sagent.runtime.tape import ContextSplice, TapeRecord, TapeRef
    from sagent.runtime.types import ModelContextEvent


@pytest.fixture(autouse=True)
def isolate_git(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep the environment's git probe off the user's config and above ``tmp_path``."""
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(tmp_path / "gitconfig"))
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path))


def _agent(
    tmp_path: Path,
    *replies: Reply,
    provider: ScriptedProvider | None = None,
    tools: Sequence[_Tool] = (),
    journal: Journal | None = None,
    max_rounds: int | None = None,
    max_spend_usd: float | None = None,
    system_prompt: str | None = "S",
) -> tuple[ScriptedProvider, Agent]:
    provider = provider if provider is not None else ScriptedProvider(replies=replies)
    agent = Agent(
        model=provider["scripted"],
        tools=tools,
        journal=journal,
        tool_context=ToolContext(cwd=tmp_path),
        system_prompt=system_prompt,
        max_rounds=max_rounds,
        max_spend_usd=max_spend_usd,
        agents_md=_config(tmp_path),
    )
    return provider, agent


def _config(tmp_path: Path) -> AgentsMdConfig:
    return AgentsMdConfig(system_dir=tmp_path / "system", user_dir=tmp_path / "user")


def _own(journal: Journal) -> list[SessionRecord]:
    """Return ``journal``'s window less the model and prompt the agent stands itself."""
    return [
        r
        for r in journal
        if not (
            isinstance(r, UncategorizedRecord) and r.kind in ("model", "system_prompt")
        )
    ]


def _session(agent: Agent) -> RuntimeSession:
    session = agent.session
    assert isinstance(session, RuntimeSession)
    return session


def _texts(records: Sequence[SessionRecord]) -> list[str]:
    return [
        r.content or ""
        for r in records
        if isinstance(r, (UserMessage, AssistantMessage))
    ]


def _capability(
    model_id: str = "scripted",
    cutoff: str | None = None,
) -> ModelCapability:
    prices = PriceCatalog(window=200_000)
    return ModelCapability(
        model_id=model_id,
        knowledge_cutoff=cutoff,
        limits=ModelLimits(max_request_tokens=200_000, max_response_tokens=8_000),
        prices=prices,
        default=ModelSettings(context_size=prices["fullcontext"]),
    )


@dataclass(slots=True, kw_only=True)
class _Tool:
    """A tool to give an agent: it answers ``ok``."""

    name: str = "_Tool"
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
class _Reminding(_Tool):
    """A tool with something to tell the model each round."""

    told: str = ""

    def reminder(self, context: ToolContext) -> str:
        del context
        return self.told


@dataclass(slots=True, kw_only=True)
class _Briefing(_Tool):
    """A tool with standing context, read each time the agent asks."""

    standing_text: str = ""

    def briefing(self, context: ToolContext) -> str:
        del context
        return self.standing_text


class _CountingModel(ScriptedModel):
    """A scripted model that counts its closes."""

    closed: int = 0

    @override
    async def aclose(self) -> None:
        self.closed += 1


class _Counting(ScriptedProvider):
    """A scripted provider whose models count their closes."""

    @override
    def __getitem__(self, model: str) -> _CountingModel:
        del model
        return _CountingModel(
            provider=self,
            capability=self.capability,
            settings=self.capability.default,
        )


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


class _LoopCrash(BaseException):
    """What kills the runtime's loop: nothing in it catches a ``BaseException``."""


async def _crash(agent: Agent, text: str, raised: list[BaseException]) -> None:
    """Send ``text`` to ``agent`` with its loop set to die on it; note what ``send`` raised."""
    async with agent:
        agent.runtime.observers.append(_crash_on_user)
        try:
            _ = await agent.send(text)
        except (_LoopCrash, RuntimeError) as e:
            raised.append(e)
            raise


def _crash_on_user(event: types.RuntimeEvent) -> None:
    if isinstance(event, UserMessage):
        raise _LoopCrash


@pytest.mark.asyncio
async def test_send_returns_what_the_model_said_last(tmp_path: Path) -> None:
    provider, agent = _agent(
        tmp_path,
        reply("looking", calls=[call("Nope", "c1")]),
        reply("done"),
    )
    async with agent:
        assert await agent.send("go") == "done"

    second = provider.requests[1].records
    results = [r for r in second if isinstance(r, ToolMessage) and r.state == "failed"]
    assert [r.text() for r in results] == ["Unknown tool: Nope"]


@pytest.mark.asyncio
async def test_send_includes_work_completed_while_waiting_at_idle(
    tmp_path: Path,
) -> None:
    provider, agent = _agent(tmp_path, reply("first"), reply("revised"))
    observed = _Seen()
    agent.runtime.observers.append(observed)

    async def settle() -> bool:
        if len(provider.requests) == 1:
            agent.runtime.push(AgentMessage(sender="reviewer", content="revise"))
            await observed.idle()
        return True

    async with agent, asyncio.timeout(1):
        assert await agent.send_until("go", settled=settle) == "revised"


@pytest.mark.asyncio
async def test_a_wordless_last_turn_keeps_what_was_said_before(tmp_path: Path) -> None:
    _, agent = _agent(tmp_path, reply("looking", calls=[call("Nope")]), reply(""))
    async with agent:
        assert await agent.send("go") == "looking"


@pytest.mark.asyncio
async def test_stream_yields_the_words_as_they_are_written(tmp_path: Path) -> None:
    _, agent = _agent(tmp_path, reply("one ", calls=[call("Nope")]), reply("two"))
    async with agent:
        assert [words async for words in agent.stream("go")] == ["one ", "two"]


@pytest.mark.asyncio
async def test_attachments_go_with_the_message(tmp_path: Path) -> None:
    image = Attachment(mime_descriptor="image/png", data=b"png")
    provider, agent = _agent(tmp_path, reply("seen"))
    async with agent:
        _ = await agent.send("look", attachments=[image])

    first = provider.requests[0].records[0]
    assert first == UserMessage(content="look", attachments=(image,))


@pytest.mark.asyncio
async def test_a_model_error_is_raised_from_the_turn(tmp_path: Path) -> None:
    _, agent = _agent(tmp_path, ValueError("boom"))
    async with agent:
        with pytest.raises(ValueError, match="boom"):
            _ = [words async for words in agent.stream("go")]


@pytest.mark.asyncio
async def test_a_halt_from_outside_cancels_the_turn(tmp_path: Path) -> None:
    provider = ScriptedProvider()
    _, agent = _agent(tmp_path, provider=provider)
    provider.replies.append(lambda request: _halted(agent, request))
    async with agent:
        with pytest.raises(asyncio.CancelledError):
            _ = await agent.send("go")


def _halted(agent: Agent, request: Request) -> Response:
    del request
    agent.runtime.halt()
    return reply(calls=[call("Nope")])


def _interrupts(journal: Journal) -> int:
    return sum(
        isinstance(r, UncategorizedRecord) and r.kind == "interrupted"
        for r in journal.history()
    )


@pytest.mark.asyncio
async def test_a_halt_that_stops_work_is_journaled_and_never_read_back(
    tmp_path: Path,
) -> None:
    """The journal says the turn was interrupted; a resume does not tell the model."""
    journal = RecordingJournal()
    provider = ScriptedProvider()
    _, agent = _agent(tmp_path, provider=provider, journal=journal)
    provider.replies.append(lambda request: _halted(agent, request))
    async with agent:
        with pytest.raises(asyncio.CancelledError):
            _ = await agent.send("go")
    assert _interrupts(journal) == 1
    assert isinstance(_own(journal)[-1], UncategorizedRecord)

    provider = ScriptedProvider(replies=[reply("answered")])
    _, resumed = _agent(tmp_path, provider=provider, journal=journal)
    async with resumed:
        _ = await resumed.send("next")
    (asked,) = provider.requests
    assert _texts(asked.records) == ["go\n\nnext"]
    assert not any(isinstance(r, UncategorizedRecord) for r in asked.records)


@pytest.mark.asyncio
async def test_a_halt_of_an_idle_agent_journals_nothing(tmp_path: Path) -> None:
    journal = RecordingJournal()
    _, agent = _agent(tmp_path, reply("hello"), journal=journal)
    seen = _Seen()
    async with agent:
        _ = await agent.send("hi")
        agent.runtime.observers.append(seen)
        agent.runtime.halt()
        await seen.until(lambda: seen.count(types.ModelHalt) > 0)
    assert _interrupts(journal) == 0


# Only the runtime knows whether a halt stops a turn. What is at work as the halt is
# heard does not say: nothing is, in a wait to call again.
@pytest.mark.asyncio
async def test_a_halt_during_a_wait_to_call_again_is_journaled(tmp_path: Path) -> None:
    journal = RecordingJournal()
    _, agent = _agent(tmp_path, OverloadedError("busy"), journal=journal)
    agent.runtime.persistent_retry = True

    def halt_the_wait(event: types.RuntimeEvent) -> None:
        if isinstance(event, types.ModelResponseSuspended):
            agent.runtime.halt()

    async with agent:
        agent.runtime.observers.append(halt_the_wait)
        with pytest.raises(asyncio.CancelledError):
            _ = await agent.send("go")
    assert _interrupts(journal) == 1


@pytest.mark.parametrize(
    ("event", "under_way", "journaled"),
    [
        (types.ModelHalt(), True, 1),
        # A halt of a compaction asked for at rest stops no turn, whatever is at work.
        (types.ModelHalt(), False, 0),
        # A clear stops a turn too, and starts a window no interrupt belongs in.
        (ModelIdle(outcome=Cancelled()), True, 0),
    ],
    ids=["a-halt-of-a-turn", "a-halt-at-rest", "a-turn-a-clear-stopped"],
)
@pytest.mark.asyncio
async def test_only_a_halt_of_a_turn_under_way_is_journaled_as_interrupted(
    tmp_path: Path,
    event: types.RuntimeEvent,
    under_way: bool,
    journaled: int,
) -> None:
    journal = RecordingJournal()
    _, agent = _agent(tmp_path, journal=journal)
    running = asyncio.create_task(asyncio.wait_for(asyncio.Future[None](), None))
    agent.runtime._calls["t1"] = runtime._Call(
        call=ToolCall(call_id="t1", name="echo", arguments={}),
        key=None,
        task=running,
        background=False,
        status="waited",
        refusal=None,
    )
    agent.runtime.turn_under_way = under_way
    assert agent.runtime.at_work

    before = now_timestamp()
    agent._observe(event)
    _ = running.cancel()

    assert _interrupts(journal) == journaled
    # The record says when: Chat orders its Stop among the session's lines by it.
    stamps = [
        r.timestamp
        for r in journal.history()
        if isinstance(r, UncategorizedRecord) and r.kind == "interrupted"
    ]
    assert all(at is not None and at >= before for at in stamps)


# A clear drops what waits behind a reply being written, and tells of each: a send
# of one must not wait for a turn that will never take it.
@pytest.mark.asyncio
async def test_a_send_whose_message_a_clear_dropped_ends_cancelled(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, agent = _agent(tmp_path)
    writing, release = asyncio.Event(), asyncio.Event()

    async def held(request: Request) -> AsyncIterator[Response]:
        del request
        writing.set()
        _ = await release.wait()
        yield reply("unused")

    async with agent:
        monkeypatch.setattr(agent.runtime.model, "stream", held)
        agent.runtime.push(UserMessage(content="first"))
        _ = await writing.wait()
        sending = asyncio.ensure_future(agent.send("typed as it streamed"))
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        agent.runtime.push(types.SessionClear())
        done, _ = await asyncio.wait({sending}, timeout=2)
        _ = sending.cancel()
        release.set()
    assert done == {sending}
    assert sending.cancelled()


@pytest.mark.asyncio
async def test_a_send_halted_before_its_call_began_ends_cancelled(
    tmp_path: Path,
) -> None:
    _, agent = _agent(tmp_path, reply("never"))
    async with agent:
        sending = asyncio.ensure_future(agent.send("go"))
        await asyncio.sleep(0)
        # In the batch that takes the message in: no call for it has started.
        agent.runtime.halt()
        done, _ = await asyncio.wait({sending}, timeout=2)
        _ = sending.cancel()
    assert done == {sending}
    assert sending.cancelled()


@pytest.mark.asyncio
async def test_a_halt_taken_before_the_turn_s_message_is_not_the_turn_s(
    tmp_path: Path,
) -> None:
    # It stopped whatever ran before: the message sent after it is still answered.
    _, agent = _agent(tmp_path, reply("done"))
    async with agent:
        agent.runtime.halt()
        assert await agent.send("go") == "done"


@pytest.mark.asyncio
async def test_a_failure_before_the_turn_s_message_is_not_the_turn_s(
    tmp_path: Path,
) -> None:
    provider = ScriptedProvider()
    _, agent = _agent(tmp_path, provider=provider)
    sent = asyncio.Future[asyncio.Task[str]]()

    def fails(request: Request) -> Response:
        # A turn starts as the call another message started is about to fail.
        del request
        sent.set_result(asyncio.ensure_future(agent.send("second")))
        raise ValueError("boom")

    provider.replies.extend([fails, reply("done")])
    async with agent, asyncio.timeout(5):
        agent.runtime.push(UserMessage(content="first"))
        assert await (await sent) == "done"


@pytest.mark.asyncio
async def test_a_turn_needs_an_open_agent(tmp_path: Path) -> None:
    _, agent = _agent(tmp_path)

    with pytest.raises(
        RuntimeError,
        match=r"^The agent is not open: use it with 'async with'\.$",
    ):
        _ = await agent.send("go")


@pytest.mark.asyncio
async def test_an_agent_runs_from_its_open_until_its_loop_stops(tmp_path: Path) -> None:
    _, agent = _agent(tmp_path, reply("done"))
    seen = [agent.running]
    async with agent:
        seen.append(agent.running)
        _ = await agent.send("go")
        seen.append(agent.running)
        agent.runtime.push(types.SessionQuit())
        with pytest.raises(RuntimeError, match="runtime stopped"):
            _ = await agent.send("again")
        seen.append(agent.running)
    seen.append(agent.running)

    assert seen == [False, True, True, False, False]


@pytest.mark.asyncio
async def test_an_agent_whose_loop_died_is_not_running(tmp_path: Path) -> None:
    _, agent = _agent(tmp_path)
    running: list[bool] = []

    async def crash() -> None:
        async with agent:
            agent.runtime.observers.append(_crash_on_user)
            try:
                _ = await agent.send("go")
            finally:
                running.append(agent.running)

    with pytest.raises(_LoopCrash):
        await crash()

    assert running == [False]


@pytest.mark.asyncio
async def test_a_turn_ends_when_the_loop_stops_first(tmp_path: Path) -> None:
    _, agent = _agent(tmp_path)
    async with agent:
        agent.runtime.push(types.SessionQuit())

        async with asyncio.timeout(5):
            with pytest.raises(RuntimeError, match=r"^The agent's runtime stopped\.$"):
                _ = await agent.send("go")


@pytest.mark.asyncio
async def test_a_loop_that_dies_raises_from_the_turn_and_the_journal_is_kept(
    tmp_path: Path,
) -> None:
    journal = RecordingJournal()
    _, agent = _agent(tmp_path, journal=journal)

    raised: list[BaseException] = []
    async with asyncio.timeout(5):
        with pytest.raises(_LoopCrash):
            await _crash(agent, "remember me", raised)

    assert [type(e) for e in raised] == [_LoopCrash]
    assert UserMessage(content="remember me") in list(journal)
    assert agent.runtime.observers == [_crash_on_user]


@pytest.mark.asyncio
async def test_closing_twice_or_unopened_is_harmless(tmp_path: Path) -> None:
    journal = RecordingJournal()
    _, agent = _agent(tmp_path, journal=journal)
    async with agent:
        pass

    await agent.aclose()
    await _agent(tmp_path)[1].aclose()

    assert len(_own(journal)) == 1


@pytest.mark.asyncio
async def test_at_the_round_cap_the_model_answers_with_no_tools(tmp_path: Path) -> None:
    provider, agent = _agent(
        tmp_path,
        reply(calls=[call("Nope")]),
        reply("what I found"),
        tools=[_Tool(name="Nope")],
        max_rounds=1,
    )
    async with agent:
        assert await agent.send("go") == "what I found"

    last = provider.requests[1]
    assert last.allowed == frozenset()
    told = [r for r in last.records if isinstance(r, SessionContext)][-1]
    assert "Tools you may call: none" in told.text()


@pytest.mark.asyncio
async def test_the_round_that_reaches_the_cap_runs_its_calls(tmp_path: Path) -> None:
    provider, agent = _agent(
        tmp_path,
        reply(calls=[call("Nope")]),
        reply("done"),
        tools=[_Tool(name="Nope")],
        max_rounds=1,
    )
    async with agent:
        _ = await agent.send("go")

    answered = [r for r in provider.requests[1].records if isinstance(r, ToolMessage)]
    assert [r.text() for r in answered] == ["ok"]


@pytest.mark.asyncio
@pytest.mark.parametrize("allowed", [None, frozenset({"Work"})])
async def test_round_caps_preserve_configured_permissions(
    tmp_path: Path,
    allowed: frozenset[str] | None,
) -> None:
    provider, agent = _agent(
        tmp_path,
        reply(calls=[call("Work")]),
        tools=[_Reminding(name="Work", told="use Work")],
        max_rounds=1,
    )
    agent.allowed = allowed
    provider.replies.append(partial(_check_capped_permissions, agent, allowed=allowed))
    async with agent:
        assert await agent.send("go") == "done"
    assert agent.allowed == allowed
    assert agent.runtime.allowed == allowed


def _check_capped_permissions(
    agent: Agent,
    request: Request,
    *,
    allowed: frozenset[str] | None,
) -> Response:
    assert agent.allowed == allowed
    assert agent.runtime.allowed == request.allowed == frozenset()
    assert [r for r in request.records if isinstance(r, SessionContext)][-1].tools == ()
    assert any(
        isinstance(r, SystemMessage) and r.content == "No longer in force: use Work"
        for r in request.records
    )
    return reply("done")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "allowed",
    [None, frozenset[str](), frozenset({"AgentSend"}), frozenset({"Work"})],
)
async def test_permission_changes_during_a_round_cap_survive_the_next_turn(
    tmp_path: Path,
    allowed: frozenset[str] | None,
) -> None:
    provider, agent = _agent(
        tmp_path,
        reply(calls=[call("Work")]),
        tools=[_Tool(name="Work"), _Tool(name="AgentSend")],
        max_rounds=1,
    )
    provider.replies.extend(
        [partial(_change_capped_permissions, agent, allowed=allowed), reply("again")],
    )
    async with agent:
        assert await agent.send("go") == "done"
        assert agent.allowed == agent.runtime.allowed == allowed
        assert await agent.send("next") == "again"
    assert provider.requests[2].allowed == allowed


def _change_capped_permissions(
    agent: Agent,
    request: Request,
    *,
    allowed: frozenset[str] | None,
) -> Response:
    assert request.allowed == frozenset({"AgentSend"})
    agent.allowed = allowed
    assert agent.allowed == allowed
    assert agent.runtime.allowed == (
        frozenset({"AgentSend"}) if allowed is None else allowed & {"AgentSend"}
    )
    return reply("done")


@pytest.mark.asyncio
async def test_a_message_from_another_agent_mid_turn_keeps_the_round_cap(
    tmp_path: Path,
) -> None:
    """A persistent child's idle ping arriving mid-turn starts no turn of its own."""
    agents: list[Agent] = []

    def pinged(request: Request) -> Response:
        del request
        agents[0].runtime.push(AgentMessage(sender="kid", content="[kid is idle]"))
        return reply("what I found")

    provider = ScriptedProvider(
        replies=[
            reply(calls=[call("Nope", "a")]),
            pinged,
            reply(calls=[call("Nope", "b")]),
            reply("never"),
        ],
    )
    _, agent = _agent(
        tmp_path,
        provider=provider,
        tools=[_Tool(name="Nope")],
        max_rounds=1,
    )
    agents.append(agent)
    async with agent:
        with contextlib.suppress(RoundLimitError):
            _ = await agent.send("go")

    assert [r.allowed for r in provider.requests[1:]] == [frozenset()] * (
        len(provider.requests) - 1
    )


@pytest.mark.asyncio
async def test_a_call_past_the_round_cap_halts_the_turn(tmp_path: Path) -> None:
    provider, agent = _agent(
        tmp_path,
        reply(calls=[call("Nope", "a")]),
        reply(calls=[call("Nope", "b")]),
        reply("never"),
        tools=[_Tool(name="Nope")],
        max_rounds=1,
    )
    agent.runtime.tool_context.label = "Agent"
    seen = _Seen()
    agent.runtime.observers.append(seen)
    async with agent:
        with pytest.raises(RoundLimitError) as raised:
            _ = await agent.send("go")

    assert (raised.value.rounds, raised.value.max_rounds) == (1, 1)
    assert len(provider.requests) == 2
    assert [e.sender for e in seen.events if isinstance(e, types.ModelHalt)] == [
        "Agent",
    ]


@pytest.mark.asyncio
async def test_agentsend_is_outside_the_round_cap(tmp_path: Path) -> None:
    provider, agent = _agent(
        tmp_path,
        reply(calls=[call("Nope", "a")]),
        reply(calls=[call("AgentSend", "s1")]),
        reply(calls=[call("AgentSend", "s2")]),
        reply("replied"),
        tools=[_Tool(name="Nope"), _Tool(name="AgentSend")],
        max_rounds=1,
    )
    async with agent:
        assert await agent.send("go") == "replied"

    assert [r.allowed for r in provider.requests[1:]] == [frozenset({"AgentSend"})] * 3


@pytest.mark.asyncio
async def test_the_round_count_starts_over_with_each_message(tmp_path: Path) -> None:
    _, agent = _agent(
        tmp_path,
        reply(calls=[call("Nope", "a")]),
        reply("one"),
        reply(calls=[call("Nope", "b")]),
        reply("two"),
        max_rounds=2,
    )
    async with agent:
        assert await agent.send("first") == "one"
        assert await agent.send("second") == "two"


@pytest.mark.asyncio
async def test_a_turn_stopped_at_its_cap_lets_the_next_one_run(tmp_path: Path) -> None:
    provider, agent = _agent(
        tmp_path,
        reply(calls=[call("Nope", "a")]),
        reply(calls=[call("Nope", "b")]),
        reply("again"),
        tools=[_Tool(name="Nope")],
        max_rounds=1,
    )
    async with agent:
        with pytest.raises(RoundLimitError):
            _ = await agent.send("go")

        assert await agent.send("go on") == "again"

    # The next message gives back every tool.
    assert provider.requests[2].allowed is None


@pytest.mark.asyncio
async def test_a_cap_lowered_mid_turn_is_the_cap_the_error_names(
    tmp_path: Path,
) -> None:
    provider, agent = _agent(
        tmp_path,
        reply(calls=[call("Nope", "a")]),
        reply(calls=[call("Nope", "b")]),
        tools=[_Tool(name="Nope")],
        max_rounds=3,
    )
    provider.replies.append(partial(_lowering_the_cap, agent))
    async with agent:
        with pytest.raises(RoundLimitError) as raised:
            _ = await agent.send("go")

    assert (raised.value.rounds, raised.value.max_rounds) == (2, 1)


def _lowering_the_cap(agent: Agent, request: Request) -> Response:
    del request
    agent.max_rounds = 1
    return reply(calls=[call("Nope", "c")])


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("spends", "raises"),
    [((0.6, 0.6), True), ((0.5, 0.5), True), ((0.5, 0.4), False)],
    ids=["over", "exactly", "under"],
)
async def test_the_spend_cap_halts_once_reached(
    tmp_path: Path,
    spends: tuple[float, float],
    raises: bool,
) -> None:
    first, second = (TokenCost(response=s) for s in spends)
    _, agent = _agent(
        tmp_path,
        reply("a", calls=[call("Nope")], spend=first),
        reply("b", spend=second),
        max_spend_usd=1.0,
    )
    async with agent:
        if not raises:
            assert await agent.send("go") == "b"
            return
        with pytest.raises(BudgetExhaustedError) as raised:
            _ = await agent.send("go")

    assert raised.value.total_cost_usd == pytest.approx(sum(spends))
    assert raised.value.max_budget_usd == 1.0


@pytest.mark.asyncio
async def test_spend_adds_up_across_turns(tmp_path: Path) -> None:
    _, agent = _agent(
        tmp_path,
        reply("a", spend=TokenCost(response=0.6)),
        reply("b", spend=TokenCost(response=0.6)),
        max_spend_usd=1.0,
    )
    async with agent:
        assert await agent.send("first") == "a"
        with pytest.raises(BudgetExhaustedError):
            _ = await agent.send("second")


@pytest.mark.asyncio
async def test_the_spend_cap_is_named_when_both_caps_are_reached(
    tmp_path: Path,
) -> None:
    _, agent = _agent(
        tmp_path,
        reply(calls=[call("Nope")], spend=TokenCost(response=2.0)),
        max_rounds=1,
        max_spend_usd=1.0,
    )
    async with agent:
        with pytest.raises(BudgetExhaustedError):
            _ = await agent.send("go")


@pytest.mark.asyncio
async def test_a_charge_past_the_cap_halts_and_refuses_the_next_turn(
    tmp_path: Path,
) -> None:
    """A child's spend, charged between turns, trips the cap its parent holds."""
    provider, agent = _agent(tmp_path, reply("unsent"), max_spend_usd=1.0)
    agent.runtime.tool_context.label = "Agent"
    seen = _Seen()
    async with agent:
        agent.runtime.observers.append(seen)
        agent.charge(TokenCost(request=0.5), label="kid")
        assert agent.spend_usd == 0.5
        agent.charge(TokenCost(request=0.75), label="kid")
        with pytest.raises(BudgetExhaustedError) as raised:
            _ = await agent.send("go")
    assert raised.value.total_cost_usd == pytest.approx(1.25)
    assert provider.requests == []
    assert [e.sender for e in seen.events if isinstance(e, types.ModelHalt)] == [
        "Agent",
    ]


@pytest.mark.asyncio
async def test_a_session_with_no_journal_keeps_its_history_numbered_past_a_clear(
    tmp_path: Path,
) -> None:
    """A watcher numbers what it was sent by the history; a clear must not renumber it."""
    _, agent = _agent(tmp_path, reply("hi"))
    async with agent:
        assert await agent.send("go") == "hi"
        before = list(agent.session.history())
        await agent.session.clear()
        after = list(agent.session.history())

    assert after[: len(before)] == before
    assert "go" in [r.content for r in after if isinstance(r, UserMessage)]
    assert list(agent.session.history(start=1)) == list(agent.session.history())[1:]


@pytest.mark.asyncio
async def test_the_system_prompt_is_sent_and_can_be_changed(tmp_path: Path) -> None:
    provider, agent = _agent(tmp_path, reply("1"), reply("2"), reply("3"))
    async with agent:
        _ = await agent.send("one")
        agent.system_prompt = "T"
        assert agent.system_prompt == "T"
        _ = await agent.send("two")
        agent.system_prompt = None
        _ = await agent.send("three")

    assert [r.system for r in provider.requests] == [
        ("S",),
        ("T",),
        (default_system_prompt(),),
    ]
    assert default_system_prompt().strip()


def test_no_system_prompt_is_the_default_one(tmp_path: Path) -> None:
    _, agent = _agent(tmp_path, system_prompt=None)

    assert agent.system_prompt is None
    assert agent.runtime.system == (default_system_prompt(),)


@pytest.mark.asyncio
async def test_a_new_model_answers_the_next_call_and_is_named(tmp_path: Path) -> None:
    first, agent = _agent(tmp_path, reply("from the first"))
    other = ScriptedProvider(
        replies=[reply("from the other")],
        capability=_capability(model_id="other"),
    )
    async with agent:
        assert await agent.send("one") == "from the first"
        agent.model = other["other"]
        assert await agent.send("two") == "from the other"

    assert len(first.requests) == 1
    stated = [r for r in other.requests[0].records if isinstance(r, SessionContext)]
    assert [s.model for s in stated] == ["scripted+fullcontext", "other+fullcontext"]


def test_the_agent_hands_its_settings_to_the_runtime(tmp_path: Path) -> None:
    provider = ScriptedProvider()
    agent = Agent(
        model=provider["scripted"],
        tools=[_Tool(name="A"), _Tool(name="B")],
        tool_context=ToolContext(cwd=tmp_path, max_result_chars=1234, columns=99),
        persistent_retry=True,
    )

    assert list(agent.tools) == ["A", "B"]
    assert agent.runtime.persistent_retry is True
    context = agent.runtime.tool_context
    assert (context.cwd, context.max_result_chars, context.columns) == (
        tmp_path,
        1234,
        99,
    )
    default = Agent(model=provider["scripted"])
    assert default.runtime.persistent_retry is False
    assert default.runtime.tool_context.max_result_chars == 50_000
    assert default.runtime.tool_context.spill_dir is None


def test_an_agent_fixes_where_it_started_on_a_copy_of_the_context_given(
    tmp_path: Path,
) -> None:
    given = ToolContext(cwd=tmp_path)
    agent = Agent(model=ScriptedProvider()["scripted"], tool_context=given)
    context = agent.runtime.tool_context
    context.cwd = tmp_path / "elsewhere"
    assert (context.root, agent.root) == (tmp_path, tmp_path)
    assert (given.cwd, given.root) == (tmp_path, None)


def test_a_journaled_agent_spills_cut_output_beside_its_journal(tmp_path: Path) -> None:
    provider = ScriptedProvider()
    journal = JsonlJournal(tmp_path / "s1" / "session.jsonl")
    agent = Agent(
        model=provider["scripted"],
        journal=journal,
        tool_context=ToolContext(cwd=tmp_path, spill_dir=tmp_path / "other"),
    )
    assert agent.runtime.tool_context.spill_dir == tmp_path / "s1"


def test_tools_must_have_distinct_names(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Duplicate tool name"):
        _ = _agent(tmp_path, tools=[_Tool(), _Tool()])


@pytest.mark.asyncio
async def test_without_a_compactor_nothing_shrinks(tmp_path: Path) -> None:
    _, agent = _agent(tmp_path)

    for shrinker in (agent.session.compactor, agent.session.pruner):
        assert isinstance(shrinker, NoShrinker)
        assert not shrinker.should_run()
        with pytest.raises(
            NotImplementedError,
            match=r"^This agent has no compactor or pruner\.$",
        ):
            await shrinker.run()
    assert agent.runtime.compactor is None
    assert agent.runtime.compact_due is None
    assert agent.runtime.reply_room is None
    assert agent.runtime.prune is None


class _Dropper(NoShrinker):
    """A pruner the runtime can ask before each round."""

    def prune(self) -> bool:
        return False


def test_a_pruner_that_prunes_is_asked_by_the_runtime(tmp_path: Path) -> None:
    agent = Agent(
        model=ScriptedProvider()["scripted"],
        tool_context=ToolContext(cwd=tmp_path),
        pruner=_Dropper,
    )

    pruner = agent.session.pruner
    assert isinstance(pruner, _Dropper)
    assert agent.runtime.prune == pruner.prune


class _UnsizedCompactor(NoShrinker):
    """A compactor that leaves reply sizing to the model."""

    async def compact(
        self,
        tape: Sequence[TapeRecord],
        context: Sequence[ModelContextEvent],
        model: Model,
        mint_ref: Callable[[], TapeRef],
        custom_instructions: str | None = None,
    ) -> ContextSplice:
        del tape, context, model, mint_ref, custom_instructions
        raise AssertionError("Construction must not compact the session.")


@pytest.mark.parametrize("factory", [SummaryCompactor, _UnsizedCompactor])
def test_a_compactor_is_wired_with_optional_reply_sizing(
    tmp_path: Path,
    factory: type[SummaryCompactor | _UnsizedCompactor],
) -> None:
    agent = Agent(
        model=ScriptedProvider()["scripted"],
        tool_context=ToolContext(cwd=tmp_path),
        compactor=factory,
    )

    compactor = agent.session.compactor
    assert isinstance(compactor, (SummaryCompactor, _UnsizedCompactor))
    assert agent.runtime.compactor is compactor
    assert agent.runtime.compact_due == compactor.should_run
    assert agent.runtime.reply_room == (
        compactor.reply_room if isinstance(compactor, SummaryCompactor) else None
    )


@pytest.mark.asyncio
async def test_an_overflow_is_compacted_and_called_again(tmp_path: Path) -> None:
    provider = ScriptedProvider(
        replies=[
            ContextOverflowError("too long"),
            reply("<summary>the gist</summary>"),
            reply("ok"),
        ],
    )
    agent = Agent(
        model=provider["scripted"],
        tool_context=ToolContext(cwd=tmp_path),
        system_prompt="S",
        compactor=SummaryCompactor,
        agents_md=_config(tmp_path),
    )
    async with agent:
        agent.session.append(UserMessage(content="old"), AssistantMessage(content="ok"))
        assert await agent.send("go") == "ok"

    lead = provider.requests[2].records[0]
    assert isinstance(lead, UserMessage)
    assert "Summary:\nthe gist" in (lead.content or "")


@pytest.mark.asyncio
async def test_an_overflow_without_a_compactor_is_raised(tmp_path: Path) -> None:
    _, agent = _agent(tmp_path, ContextOverflowError("too long"))
    async with agent:
        with pytest.raises(ContextOverflowError):
            _ = await agent.send("go")


@pytest.mark.asyncio
async def test_an_agent_given_no_journal_keeps_its_records_in_memory(
    tmp_path: Path,
) -> None:
    _, agent = _agent(tmp_path, reply("hi"))
    async with agent:
        assert await agent.send("go") == "hi"

    journal = agent.session.journal
    assert isinstance(journal, RecordingJournal)
    assert journal.path is None
    assert list(journal.history()) == list(agent.session.history())
    assert len(journal) == len(list(journal.history()))


@pytest.mark.asyncio
async def test_a_session_is_named_by_its_directory(tmp_path: Path) -> None:
    _, first = _agent(tmp_path)
    _, second = _agent(tmp_path)
    async with JsonlJournal(tmp_path / "the-session" / "journal.jsonl") as journal:
        _, named = _agent(tmp_path, journal=journal)

    assert named.session.id == "the-session"
    assert len(first.session.id) == 32
    assert int(first.session.id, 16) >= 0
    assert first.session.id != second.session.id


@pytest.mark.asyncio
async def test_a_new_session_starts_its_journal_with_the_prompt(tmp_path: Path) -> None:
    journal = RecordingJournal()
    _, agent = _agent(tmp_path, journal=journal)
    async with agent:
        pass

    (start,) = _own(journal)
    assert isinstance(start, ContextClear)
    assert start.system_prompt == "S"
    assert start.history == ()


@pytest.mark.asyncio
async def test_a_resumed_session_is_what_the_model_sees_and_is_not_rewritten(
    tmp_path: Path,
) -> None:
    journal = RecordingJournal()
    window: list[SessionRecord] = [
        ContextClear(system_prompt="S"),
        UserMessage(content="remember 42"),
        AssistantMessage(content="noted"),
    ]
    journal.append(*window)
    provider, agent = _agent(tmp_path, reply("42"), journal=journal)
    async with agent:
        assert _own(journal) == window

        assert await agent.send("what was it?") == "42"

    assert _texts(provider.requests[0].records)[:3] == [
        "remember 42",
        "noted",
        "what was it?",
    ]


_BOOKKEEPING: Final = UncategorizedRecord(kind="queue-operation", payload=immutable({}))
_SIGNED: Final = Thinking(content="read both", encrypted="c2ln")


def _resumed_request(tmp_path: Path, *records: SessionRecord) -> list[SessionRecord]:
    """Return what the model is sent after a session of ``records`` resumes."""
    journal = RecordingJournal()
    journal.append(ContextClear(system_prompt="S"), *records)
    provider, agent = _agent(tmp_path, reply("ok"), journal=journal)

    async def resumed() -> None:
        async with agent:
            _ = await agent.send("next")

    asyncio.run(resumed())
    return list(provider.requests[0].records)


def _resumed_context(tmp_path: Path, *records: SessionRecord) -> list[SessionRecord]:
    """Return the records of the context a session of ``records`` resumes to."""
    journal = RecordingJournal()
    journal.append(ContextClear(system_prompt="S"), *records)
    _, agent = _agent(tmp_path, journal=journal)

    async def resumed() -> list[SessionRecord]:
        async with agent:
            return sent_records(
                agent.runtime.tape.context().messages,
                provider=agent.model.provider.name,
            )

    return asyncio.run(resumed())


def _done(call_id: str) -> ToolMessage:
    return ToolMessage(call_id=call_id, state="done", stdout=(call_id,))


def test_resumed_thinking_that_cannot_say_what_it_followed_is_not_sent(
    tmp_path: Path,
) -> None:
    """A journal from before digests: the vendor may refuse the block, so it stays home."""
    sent = _resumed_request(
        tmp_path,
        UserMessage(content="think"),
        _SIGNED,
        AssistantMessage(content="done"),
    )

    assert _SIGNED not in sent
    assert AssistantMessage(content="done") in sent


def test_a_reply_written_a_line_per_block_resumes_as_one_turn(tmp_path: Path) -> None:
    sent = _resumed_context(
        tmp_path,
        UserMessage(content="read a and b"),
        _SIGNED,
        TokenUsage(info=immutable({"output_tokens": 1})),
        ToolCall(call_id="a", name="Read"),
        _BOOKKEEPING,
        SessionContext(),
        ToolCall(call_id="b", name="Read"),
        TokenUsage(info=immutable({"output_tokens": 2})),
        _done("a"),
        _done("b"),
        AssistantMessage(content="both read"),
    )

    assert [r for r in sent if not isinstance(r, SessionContext)][:7] == [
        UserMessage(content="read a and b"),
        _SIGNED,
        ToolCall(call_id="a", name="Read"),
        ToolCall(call_id="b", name="Read"),
        _done("a"),
        _done("b"),
        AssistantMessage(content="both read"),
    ]


def test_a_result_logged_while_its_reply_still_calls_follows_the_reply(
    tmp_path: Path,
) -> None:
    sent = _resumed_context(
        tmp_path,
        UserMessage(content="read a, b and c"),
        _SIGNED,
        ToolCall(call_id="a", name="Read"),
        ToolCall(call_id="b", name="Read"),
        _done("a"),
        ToolCall(call_id="c", name="Read"),
        _done("b"),
        _done("c"),
        AssistantMessage(content="all read"),
    )

    assert sent[1:8] == [
        _SIGNED,
        ToolCall(call_id="a", name="Read"),
        ToolCall(call_id="b", name="Read"),
        ToolCall(call_id="c", name="Read"),
        _done("a"),
        _done("b"),
        _done("c"),
    ]


def test_a_call_left_unanswered_does_not_hold_the_next_reply_open(
    tmp_path: Path,
) -> None:
    sent = _resumed_request(
        tmp_path,
        UserMessage(content="go"),
        ToolCall(call_id="a", name="Read"),
        UserMessage(content="again"),
        AssistantMessage(content="hi"),
    )

    assert _texts(sent)[:3] == ["go", "again", "hi"]
    [answer] = [r for r in sent if isinstance(r, ToolMessage)]
    assert (answer.call_id, answer.state) == ("a", "failed")


def test_a_user_who_spoke_while_a_call_ran_is_heard_after_its_result(
    tmp_path: Path,
) -> None:
    """Claude logs a skill's text as the user's as soon as its call ends."""
    calls = (ToolCall(call_id="a", name="Skill"), ToolCall(call_id="b", name="Skill"))
    sent = _resumed_request(
        tmp_path,
        UserMessage(content="go"),
        *calls,
        _done("a"),
        UserMessage(content="skill a"),
        _done("b"),
        UserMessage(content="skill b"),
        AssistantMessage(content="after"),
    )

    assert sent[:7] == [
        UserMessage(content="go"),
        *calls,
        _done("a"),
        _done("b"),
        UserMessage(content="skill a\n\nskill b"),
        AssistantMessage(content="after"),
    ]


def test_a_note_before_a_reply_stays_before_it(tmp_path: Path) -> None:
    sent = _resumed_request(
        tmp_path,
        UserMessage(content="go"),
        SystemMessage(content="a note"),
        AssistantMessage(content="done"),
    )

    assert sent[:3] == [
        UserMessage(content="go"),
        SystemMessage(content="a note"),
        AssistantMessage(content="done"),
    ]


@pytest.mark.parametrize(
    "note",
    [
        SystemMessage(content="you owe a reply", subtype="nudge"),
        SystemMessage(content="z", subtype="reminder"),
        SessionContext(model="opus"),
    ],
    ids=["nudge", "reminder", "settings"],
)
def test_a_note_with_text_parts_the_replies_either_side(
    tmp_path: Path,
    note: SystemMessage | SessionContext,
) -> None:
    """The wire sends it on the user side, as the runtime woke the model with it."""
    _, agent = _agent(tmp_path)

    agent.session.append(
        UserMessage(content="go"),
        AssistantMessage(content="waiting"),
        note,
        AssistantMessage(content="still"),
    )

    assert [
        entry.records if isinstance(entry, Response) else entry
        for entry in agent.runtime.tape.context().messages
    ] == [
        UserMessage(content="go"),
        (AssistantMessage(content="waiting"),),
        note,
        (AssistantMessage(content="still"),),
    ]


@pytest.mark.parametrize(
    "note",
    [SystemMessage(content=""), SessionContext()],
    ids=["empty", "no-settings"],
)
def test_a_note_without_text_leaves_its_reply_whole(
    tmp_path: Path,
    note: SystemMessage | SessionContext,
) -> None:
    """No wire sends it, so the blocks either side are one reply."""
    _, agent = _agent(tmp_path)

    agent.session.append(
        UserMessage(content="go"),
        _SIGNED,
        note,
        AssistantMessage(content="done"),
    )

    assert [
        entry.records if isinstance(entry, Response) else entry
        for entry in agent.runtime.tape.context().messages
    ] == [UserMessage(content="go"), (_SIGNED, AssistantMessage(content="done")), note]


def test_a_reply_after_a_cli_s_own_error_line_resumes_with_its_thinking(
    tmp_path: Path,
) -> None:
    """Claude logs an API error as a reply of its own, and the retry under its model."""
    error = AssistantMessage(content="API Error: an image could not be processed")
    sent = _resumed_context(
        tmp_path,
        UserMessage(content="think"),
        error,
        SessionContext(model="claude-opus-5-5"),
        _SIGNED,
        AssistantMessage(content="done"),
    )

    assert [r for r in sent if not isinstance(r, SessionContext)][:4] == [
        UserMessage(content="think"),
        error,
        _SIGNED,
        AssistantMessage(content="done"),
    ]


def test_a_codex_reply_between_its_events_is_one_turn(tmp_path: Path) -> None:
    """Codex logs an event beside each item, and echoes a result under its own id."""
    reasoning = Thinking(
        content="",
        encrypted="gAAAA",
        extra=immutable({"type": "reasoning"}),
    )
    run = ToolCall(call_id="call_1", name="Bash")
    _, agent = _agent(tmp_path)

    agent.session.append(
        UserMessage(content="run it"),
        UncategorizedRecord(kind="event_msg/item_completed/Reasoning"),
        reasoning,
        UncategorizedRecord(kind="event_msg/item_completed/AgentMessage"),
        AssistantMessage(content="running it"),
        run,
        _done("exec-1"),
        _done("call_1"),
        AssistantMessage(content="ran"),
    )

    assert [
        entry.records if isinstance(entry, Response) else entry
        for entry in agent.runtime.tape.context().messages
    ] == [
        UserMessage(content="run it"),
        (reasoning, AssistantMessage(content="running it"), run),
        _done("exec-1"),
        _done("call_1"),
        (AssistantMessage(content="ran"),),
    ]


@pytest.mark.parametrize(
    ("records", "costs"),
    [
        (
            (
                AssistantMessage(content="a"),
                TokenUsage(info=immutable({"request": 1})),
                UserMessage(content="u"),
            ),
            [1],
        ),
        (
            (
                ToolCall(call_id="c", name="Read"),
                TokenUsage(info=immutable({"request": 1})),
                _done("c"),
                AssistantMessage(content="b"),
            ),
            [1, 0],
        ),
        (
            (AssistantMessage(content="a"), TokenUsage(info=immutable({"request": 1}))),
            [1],
        ),
        (
            (
                AssistantMessage(content="a"),
                TokenUsage(info=immutable({"request": 1})),
                _BOOKKEEPING,
                TokenUsage(info=immutable({"request": 7})),
                UserMessage(content="u"),
            ),
            [1],
        ),
        (
            (
                TokenUsage(info=immutable({"request": 9})),
                AssistantMessage(content="a"),
                UserMessage(content="u"),
            ),
            [0],
        ),
    ],
    ids=["a-user-turn", "the-next-reply", "the-end", "a-childs-after", "one-before"],
)
def test_a_reply_costs_the_first_usage_after_its_last_block(
    tmp_path: Path,
    records: tuple[SessionRecord, ...],
    costs: list[int],
) -> None:
    _, agent = _agent(tmp_path)

    agent.session.append(*records)

    assert [
        entry.tokens.request
        for entry in agent.runtime.tape.context().messages
        if isinstance(entry, Response)
    ] == costs


@pytest.mark.asyncio
async def test_a_call_still_running_when_its_session_ended_resumes_killed(
    tmp_path: Path,
) -> None:
    stubs = types.Stubs()
    journal = RecordingJournal()
    journal.append(
        ContextClear(system_prompt="S"),
        UserMessage(content="go"),
        ToolCall(call_id="c1", name="Echo"),
        ToolMessage(call_id="c1", state="pending", stdout=(stubs.detached,)),
        AssistantMessage(content="waiting"),
    )
    provider, agent = _agent(tmp_path, reply("ok"), journal=journal)
    async with agent:
        _ = await agent.send("and?")

    killed = [
        (r.text(), r.state)
        for r in journal
        if isinstance(r, ToolMessage) and r.call_id == "c1" and r.state != "pending"
    ]
    assert killed == [(stubs.cancelled, "cancelled")]
    # Its stub answered the call: the model reads the cancellation as news.
    assert any(
        isinstance(r, UserMessage) and r.content and stubs.cancelled in r.content
        for r in provider.requests[0].records
    )


@pytest.mark.asyncio
async def test_each_turn_is_journaled_with_what_it_cost(tmp_path: Path) -> None:
    journal = RecordingJournal()
    tokens = TokenCount(
        request=10,
        response=5,
        cache_write=3,
        cache_write_1h=2,
        cache_read=1,
    )
    _, agent = _agent(
        tmp_path,
        reply("hello", tokens=tokens, spend=TokenCost(response=0.25)),
        journal=journal,
    )
    async with agent:
        _ = await agent.send("hi")

    records = _own(journal)
    assert [type(r) for r in records] == [
        ContextClear,
        UserMessage,
        SessionContext,
        AssistantMessage,
        TokenUsage,
    ]
    usage = records[-1]
    assert isinstance(usage, TokenUsage)
    assert dict(usage.info) == {
        "request": 10,
        "response": 5,
        "cache_write": 3,
        "cache_write_1h": 2,
        "cache_read": 1,
        "spend_usd": 0.25,
        "stop_reason": "end_turn",
        "stop_details": "",
    }


def test_a_reply_journals_the_measurement_it_was_made_with() -> None:
    measured = RequestMeasurement(
        tokenizer="tokenizer",
        model="scripted/scripted",
        frame="frame",
        prefix="prefix",
        records=2,
        prompt=37,
    )
    made = Response(
        records=(AssistantMessage(content="hi"),),
        stop_reason="end_turn",
        measurement=measured,
    )

    (_, usage) = agent_module._journaled([made])
    assert isinstance(usage, TokenUsage)
    assert usage.measurement is measured


def test_a_meter_the_provider_left_unreported_is_journaled_as_unknown(
    tmp_path: Path,
) -> None:
    made = Response(
        records=(AssistantMessage(content="hi"),),
        tokens=TokenCount(response=5),
        stop_reason="end_turn",
        unreported=("request", "cache_read"),
    )

    (_, usage) = agent_module._journaled([made])
    assert isinstance(usage, TokenUsage)
    # Left out, not zero: a zero would read as a measured count.
    assert "request" not in usage.info
    assert "cache_read" not in usage.info
    assert usage.info["response"] == 5
    _, agent = _agent(tmp_path)
    agent.session.append(AssistantMessage(content="hi"), usage)
    (restored,) = agent.runtime.tape.context().messages
    assert isinstance(restored, Response)
    assert restored.unreported == ("request", "cache_read")
    assert restored.tokens == TokenCount(response=5)


def test_a_credit_charge_is_journaled_and_restored(tmp_path: Path) -> None:
    made = Response(
        records=(AssistantMessage(content="hi"),),
        stop_reason="end_turn",
        credits=0.25,
        unreported=(
            "request",
            "response",
            "cache_write",
            "cache_write_1h",
            "cache_read",
        ),
    )

    (_, usage) = agent_module._journaled([made])
    assert isinstance(usage, TokenUsage)
    assert usage.info["credits"] == 0.25
    _, agent = _agent(tmp_path)
    agent.session.append(AssistantMessage(content="hi"), usage)
    (restored,) = agent.runtime.tape.context().messages
    assert isinstance(restored, Response)
    assert restored.credits == 0.25


@pytest.mark.parametrize("served", ["k3.1-pro-2026-11", ""])
def test_a_reply_journals_the_model_that_served_it_and_resumes_with_it(
    tmp_path: Path,
    served: str,
) -> None:
    made = Response(
        records=(AssistantMessage(content="hi"),),
        stop_reason="end_turn",
        model=served,
    )

    (_, usage) = agent_module._journaled([made])
    assert isinstance(usage, TokenUsage)
    # A provider that reports none writes none: an empty id would read as known.
    assert usage.info.get("model") == (served or None)
    _, agent = _agent(tmp_path)
    agent.session.append(AssistantMessage(content="hi"), usage)
    (restored,) = agent.runtime.tape.context().messages
    assert isinstance(restored, Response)
    assert restored.model == served


@pytest.mark.asyncio
async def test_a_compaction_starts_a_new_window_in_the_journal(tmp_path: Path) -> None:
    journal = RecordingJournal()
    provider = ScriptedProvider(
        replies=[reply("<summary>the gist</summary>"), reply("resumed")],
    )
    agent = Agent(
        model=provider["scripted"],
        tool_context=ToolContext(cwd=tmp_path),
        journal=journal,
        compactor=SummaryCompactor,
        agents_md=_config(tmp_path),
    )
    seen = tmp_path / "seen.txt"
    _ = seen.write_text("x")
    async with agent:
        agent.session.append(UserMessage(content="old"), AssistantMessage(content="ok"))
        agent.runtime.tool_context.files.saw(seen)
        await agent.session.compactor.run()

        start = next(iter(journal))
        assert seen not in agent.runtime.tool_context.files
    assert isinstance(start, ContextClear)
    lead = start.history[0]
    assert isinstance(lead, ContextCompaction)
    assert "Summary:\nthe gist" in (lead.summary or "")
    assert all(type(r).__name__ in record_classes() for r in journal)


@pytest.mark.asyncio
async def test_a_session_resumes_from_its_journal_file(tmp_path: Path) -> None:
    path = tmp_path / "s.jsonl"
    async with JsonlJournal(path) as journal:
        _, agent = _agent(tmp_path, reply("noted"), journal=journal)
        async with agent:
            _ = await agent.send("remember 42")

    async with JsonlJournal(path) as journal:
        provider, agent = _agent(tmp_path, reply("42"), journal=journal)
        async with agent:
            assert await agent.send("what was it?") == "42"

    assert _texts(provider.requests[0].records)[:2] == ["remember 42", "noted"]


@pytest.mark.asyncio
async def test_a_resumed_session_tells_vendors_it_is_the_same_conversation(
    tmp_path: Path,
) -> None:
    path, other = tmp_path / "a" / "session.jsonl", tmp_path / "b" / "session.jsonl"
    sessions: list[str] = []
    for journaled in (path, path, other):
        async with JsonlJournal(journaled) as journal:
            provider, agent = _agent(tmp_path, reply("ok"), journal=journal)
            async with agent:
                _ = await agent.send("hi")
        sessions.append(provider.requests[0].session)
    first, resumed, elsewhere = sessions
    assert first == resumed != elsewhere
    assert str(uuid.UUID(first)) == first


def test_appended_turn_restores_usage_and_request_measurement(tmp_path: Path) -> None:
    _, agent = _agent(tmp_path)
    measurement = RequestMeasurement(
        tokenizer="tokenizer",
        model="scripted/scripted",
        frame="frame",
        prefix="prefix",
        records=2,
        prompt=37,
    )
    turn = (AssistantMessage(content="reading"), ToolCall(call_id="c1", name="Read"))
    usage = TokenUsage(
        info={
            "request": 11,
            "response": 13,
            "cache_write": 17,
            "cache_write_1h": 19,
            "cache_read": 23,
            "spend_usd": 0.25,
            "stop_reason": "refusal",
            "stop_details": "cyber: Blocked.",
            "agent": "worker",
        },
        measurement=measurement,
    )
    agent.session.append(*turn, usage)

    (restored,) = agent.runtime.tape.context().messages
    assert isinstance(restored, Response)
    assert restored.records == turn
    assert restored.tokens == TokenCount(
        request=11,
        response=13,
        cache_write=17,
        cache_write_1h=19,
        cache_read=23,
    )
    assert restored.spend == TokenCost(request=0.25)
    assert (restored.stop_reason, restored.stop_details) == (
        "refusal",
        "cyber: Blocked.",
    )
    assert restored.measurement is measurement


def test_appended_records_are_turns_and_what_no_turn_holds_is_dropped(
    tmp_path: Path,
) -> None:
    _, agent = _agent(tmp_path)
    turn = (AssistantMessage(content="reading"), ToolCall(call_id="c1", name="Read"))
    result = ToolMessage(
        call_id="c1",
        state="done",
        stdout=("text",),
        result=UncategorizedToolResult(),
    )

    agent.session.append(
        ContextClear(summary="the gist", history=(UserMessage(content="kept"),)),
        *turn,
        result,
        TokenUsage(info={"request": 1}),
        AssistantMessage(content="done"),
    )

    assert list(agent.session) == [
        ContextCompaction(summary="the gist"),
        UserMessage(content="kept"),
        *turn,
        result,
        AssistantMessage(content="done"),
    ]
    entries = agent.runtime.tape.context().messages
    assert len(entries) == 5
    # A stored turn says nothing of how it ended or what it cost.
    assert entries[2] == Response(records=turn, stop_reason="")


@pytest.mark.parametrize("kind", ["event_msg/item_completed", "restated"])
def test_a_record_the_model_never_reads_does_not_split_its_turn(
    tmp_path: Path,
    kind: str,
) -> None:
    _, agent = _agent(tmp_path)
    turn = (Thinking(content="plan"), AssistantMessage(content="reading"))

    agent.session.append(
        UserMessage(content="go"),
        turn[0],
        UncategorizedRecord(kind=kind),
        turn[1],
    )

    (_, response) = agent.runtime.tape.context().messages
    assert isinstance(response, Response)
    assert response.records == turn


@pytest.mark.asyncio
async def test_clear_starts_over_and_reads_the_window_prompt_afresh(
    tmp_path: Path,
) -> None:
    journal = RecordingJournal()
    briefing = _Briefing(name="Briefing", standing_text="index v1")
    provider, agent = _agent(
        tmp_path,
        reply("first"),
        reply("second"),
        tools=[_Tool(name="Plain"), briefing],
        journal=journal,
    )
    seen = tmp_path / "seen.txt"
    _ = seen.write_text("x")
    async with agent:
        _ = await agent.send("old news")
        agent.runtime.tool_context.files.saw(seen)
        briefing.standing_text = "index v2"
        await agent.session.clear()

        assert list(agent.session) == []
        (start,) = _own(journal)
        assert isinstance(start, ContextClear)
        assert seen not in agent.runtime.tool_context.files
        assert agent.runtime.system == ("S", "index v2")
        _ = await agent.send("fresh")

    assert provider.requests[0].system[-1] == "index v1"
    assert provider.requests[1].system[-1] == "index v2"
    assert "old news" not in _texts(provider.requests[1].records)


@pytest.mark.asyncio
async def test_a_window_prompt_holds_the_prompt_then_agents_md_and_briefings(
    tmp_path: Path,
) -> None:
    """Read once at the start: a byte changed mid-window rewrites the whole cache."""
    _ = (tmp_path / "AGENTS.md").write_text("be terse\n")
    briefing = _Briefing(name="Briefing", standing_text="index")
    _, agent = _agent(tmp_path, reply("1"), tools=[briefing, _Briefing(name="Quiet")])
    async with agent:
        framed = agent.runtime.system
        briefing.standing_text = "index, saved since"
        _ = await agent.send("one")
        (turn,) = (r for r in agent.session if isinstance(r, SessionContext))

    text = directives(tmp_path, config=_config(tmp_path))
    assert "be terse" in text
    assert framed == ("S", f"{text}\n\nindex")
    assert agent.runtime.system == framed
    assert turn.agents_md is None


@pytest.mark.asyncio
async def test_with_nothing_standing_the_window_prompt_is_the_prompt(
    tmp_path: Path,
) -> None:
    _, agent = _agent(tmp_path, system_prompt="")
    async with agent:
        assert agent.runtime.system == ()
        agent.system_prompt = None
        assert agent.runtime.system == (default_system_prompt(),)


@pytest.mark.asyncio
async def test_a_clear_asks_the_runtime_and_waits_for_it_to_end(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, agent = _agent(tmp_path)
    asked: list[types.RuntimeEvent] = []
    ended = asyncio.Event()

    async def ask(request: types.SessionClear) -> Outcome[None]:
        asked.append(request)
        _ = await ended.wait()
        return Succeeded(value=None)

    monkeypatch.setattr(agent.runtime, "ask", ask)

    clearing = asyncio.ensure_future(agent.session.clear())
    await asyncio.sleep(0)
    assert asked == [types.SessionClear()]
    assert not clearing.done()
    ended.set()
    await clearing


@pytest.mark.asyncio
async def test_a_clear_the_runtime_quit_before_is_raised_as_cancelled(
    tmp_path: Path,
) -> None:
    _, agent = _agent(tmp_path)
    async with agent:
        agent.runtime.push(types.SessionQuit())
        await asyncio.sleep(0)
        with pytest.raises(asyncio.CancelledError):
            await agent.session.clear()


@pytest.mark.asyncio
async def test_a_compaction_reads_the_window_prompt_afresh(tmp_path: Path) -> None:
    briefing = _Briefing(name="Briefing", standing_text="before")
    _, agent = _agent(tmp_path, tools=[briefing])
    async with agent:
        briefing.standing_text = "after"
        assert agent.runtime.system == ("S", "before")
        agent.runtime.publish(
            types.SessionCompactCompleted(
                outcome=Succeeded(value=types.SessionCompacted()),
            ),
        )
        assert agent.runtime.system == ("S", "after")


# Only one that happened starts a window: the files read, the directory and the
# prompt are the old window's until then.
@pytest.mark.parametrize(
    "ended",
    [
        types.SessionClearCompleted(outcome=Cancelled()),
        types.SessionCompactCompleted(outcome=Cancelled(), tape_len_before=1),
    ],
    ids=["clear", "compaction"],
)
@pytest.mark.asyncio
async def test_a_clear_or_compaction_that_did_not_happen_starts_no_new_window(
    tmp_path: Path,
    ended: types.SessionClearCompleted | types.SessionCompactCompleted,
) -> None:
    briefing = _Briefing(name="Briefing", standing_text="before")
    _, agent = _agent(tmp_path, tools=[briefing])
    seen = tmp_path / "seen.txt"
    _ = seen.write_text("x")
    async with agent:
        agent.runtime.tool_context.files.saw(seen)
        briefing.standing_text = "after"
        agent.runtime.publish(ended)
        assert agent.runtime.system == ("S", "before")
        assert seen in agent.runtime.tool_context.files


def test_a_new_session_restates_where_and_as_what_it_runs(tmp_path: Path) -> None:
    _ = (tmp_path / "AGENTS.md").write_text("be terse\n")
    provider = ScriptedProvider(capability=_capability(cutoff="June 2026"))
    agent = Agent(
        model=provider["scripted"],
        tool_context=ToolContext(cwd=tmp_path),
        agents_md=_config(tmp_path),
    )

    (turn,) = _updated(_session(agent))

    assert isinstance(turn, SessionContext)
    assert turn.cwd == tmp_path
    assert turn.model == "scripted+fullcontext"
    # The root's AGENTS.md is the window's prompt, never a restated setting.
    assert turn.agents_md is None
    assert "be terse" in agent.runtime.system[-1]
    assert turn.environment is not None
    assert "Git repository: false" in turn.environment
    assert turn.environment.endswith("Knowledge cutoff: June 2026.")


def test_an_agent_without_the_environment_is_told_only_its_model(
    tmp_path: Path,
) -> None:
    """An agent serving outsiders tells them nothing of the host it runs on."""
    _ = (tmp_path / "AGENTS.md").write_text("be terse\n")
    provider = ScriptedProvider(capability=_capability(cutoff="June 2026"))
    agent = Agent(
        model=provider["scripted"],
        tool_context=ToolContext(cwd=tmp_path),
        agents_md=AgentsMdConfig(tiers=frozenset()),
        environment=False,
    )
    session = _session(agent)

    (turn,) = _updated(session)
    session.append(turn)

    assert isinstance(turn, SessionContext)
    assert (turn.cwd, turn.environment, turn.agents_md) == (None, None, None)
    assert turn.model == "scripted+fullcontext"
    assert str(tmp_path) not in turn.text()
    assert _updated(session) == []


def test_a_context_update_is_timed_as_the_context_it_puts_in_force(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, agent = _agent(tmp_path)
    when = datetime(2026, 10, 24, 13, tzinfo=UTC)
    monkeypatch.setattr(agent_module, "now_timestamp", lambda: when)

    (update,) = _session(agent).updates()

    assert isinstance(update, types.SessionContextUpdate)
    assert update.timestamp == when == update.context.timestamp


def test_settings_already_stated_are_not_stated_again(tmp_path: Path) -> None:
    _, agent = _agent(tmp_path)
    session = _session(agent)
    session.append(*_updated(session))

    assert _updated(session) == []


def test_each_setting_is_stated_again_only_when_it_changes(tmp_path: Path) -> None:
    (tmp_path / "sub").mkdir()
    _, agent = _agent(tmp_path)
    session = _session(agent)
    session.append(*_updated(session))

    agent.runtime.tool_context.cwd = tmp_path / "sub"
    (moved,) = _updated(session)
    session.append(moved)
    agent.model = ScriptedProvider(capability=_capability(model_id="other"))["other"]
    (switched,) = _updated(session)

    assert isinstance(moved, SessionContext)
    assert (moved.cwd, moved.environment, moved.model) == (tmp_path / "sub", None, None)
    assert isinstance(switched, SessionContext)
    assert (switched.cwd, switched.model) == (None, "other+fullcontext")


def test_a_directorys_agents_md_is_given_once_where_the_model_works(
    tmp_path: Path,
) -> None:
    _ = (tmp_path / "AGENTS.md").write_text("be terse\n")
    own = tmp_path / "own"
    own.mkdir()
    _ = (own / "AGENTS.md").write_text("be thorough\n")
    _ = (tmp_path / "x.py").write_text("x")
    _, agent = _agent(tmp_path)
    session = _session(agent)
    session.append(*_updated(session))

    agent.runtime.tool_context.cwd = own
    moved, given = _updated(session)
    session.append(moved, given)
    agent.runtime.tool_context.cwd = tmp_path
    back = _updated(session)
    agent.runtime.tool_context.files.saw(tmp_path / "x.py")
    agent.runtime.tool_context.cwd = own
    again = [u for u in _updated(session) if isinstance(u, SystemMessage)]

    assert isinstance(given, SystemMessage)
    assert given.subtype == "rules"
    assert "be thorough" in (given.content or "")
    assert "be terse" not in (given.content or "")
    assert [u for u in back if isinstance(u, SystemMessage)] == []
    assert again == []


def test_a_file_read_below_brings_its_directorys_agents_md(tmp_path: Path) -> None:
    deep = tmp_path / "pkg" / "deep"
    deep.mkdir(parents=True)
    _ = (tmp_path / "pkg" / "AGENTS.md").write_text("pkg-rule\n")
    _ = (deep / "a.py").write_text("x")
    _, agent = _agent(tmp_path)
    session = _session(agent)
    session.append(*_updated(session))

    agent.runtime.tool_context.files.saw(deep / "a.py")
    (given,) = _updated(session)

    assert isinstance(given, SystemMessage)
    assert "pkg-rule" in (given.content or "")


def test_the_hour_rolling_over_states_the_time_again(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, agent = _agent(tmp_path)
    session = _session(agent)
    monkeypatch.setattr(
        agent_module,
        "now_timestamp",
        lambda: datetime(2026, 10, 24, 13, tzinfo=UTC),
    )
    session.append(*_updated(session))
    monkeypatch.setattr(
        agent_module,
        "now_timestamp",
        lambda: datetime(2026, 10, 24, 13, 59, 59, tzinfo=UTC),
    )
    same_hour = _updated(session)
    monkeypatch.setattr(
        agent_module,
        "now_timestamp",
        lambda: datetime(2026, 10, 24, 14, tzinfo=UTC),
    )
    (later,) = _updated(session)

    assert same_hour == []
    assert isinstance(later, SessionContext)
    assert later.timestamp == datetime(2026, 10, 24, 14, tzinfo=UTC)
    # The time alone: nothing else changed.
    assert later.text().startswith("Current time: ")
    assert "\n" not in later.text()


def test_the_hour_is_the_same_across_offsets_and_a_time_stored_with_none(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A journal mixes times: a source that spelled no offset, and this clock's."""
    _, agent = _agent(tmp_path)
    session = _session(agent)
    monkeypatch.setattr(
        agent_module,
        "now_timestamp",
        lambda: datetime(2026, 10, 24, 13, tzinfo=UTC),
    )
    (stated,) = _updated(session)
    stored = {**stored_plain(stated), "timestamp": "2026-10-24T13:00:00"}
    session.append(stored_record(stored, SessionContext))
    west = timezone(timedelta(hours=-7))
    monkeypatch.setattr(
        agent_module,
        "now_timestamp",
        lambda: datetime(2026, 10, 24, 6, 59, 59, tzinfo=west),
    )
    same_hour = _updated(session)
    monkeypatch.setattr(
        agent_module,
        "now_timestamp",
        lambda: datetime(2026, 10, 24, 7, tzinfo=west),
    )
    (later,) = _updated(session)

    assert same_hour == []
    assert isinstance(later, SessionContext)
    assert later.timestamp == datetime(2026, 10, 24, 14, tzinfo=UTC)


def test_the_tools_allowed_are_stated_and_again_when_they_change(
    tmp_path: Path,
) -> None:
    _, agent = _agent(tmp_path, tools=[_Tool(name="a"), _Tool(name="b")])
    session = _session(agent)
    (everything,) = _updated(session)
    session.append(everything)
    agent.allowed = frozenset({"b"})
    (gated,) = _updated(session)
    session.append(gated)
    unchanged = _updated(session)
    agent.allowed = frozenset()

    assert isinstance(everything, SessionContext)
    assert everything.tools is None
    assert isinstance(gated, SessionContext)
    assert gated.tools == ("b",)
    assert "Tools you may call: b" in gated.text()
    assert unchanged == []
    assert agent.runtime.allowed == frozenset()
    (none,) = _updated(session)
    assert isinstance(none, SessionContext)
    assert "Tools you may call: none" in none.text()
    session.append(none)
    agent.allowed = None
    (lifted,) = _updated(session)
    assert isinstance(lifted, SessionContext)
    assert "Tools you may call: a, b" in lifted.text()


def test_allowing_a_tool_the_agent_lacks_is_refused() -> None:
    provider = ScriptedProvider()
    with pytest.raises(ValueError, match=r"Unknown tools: Absent\."):
        _ = Agent(model=provider["scripted"], tools=[_Tool()], allowed=["Absent"])
    agent = Agent(model=provider["scripted"], tools=[_Tool()], allowed=["_Tool"])
    assert agent.allowed == frozenset({"_Tool"})
    agent.allowed = None
    assert agent.allowed is None


def test_a_later_context_naming_no_skipped_file_keeps_the_last_named() -> None:
    named = (Path("/a/AGENTS.md"),)

    last = agent_module._last_stated(
        [SessionContext(skipped_instruction_files=named), SessionContext()],
        offered=frozenset(),
    )

    assert last.skipped_instruction_files == named


def test_the_context_names_each_file_skipped_once_it_is(tmp_path: Path) -> None:
    _ = (tmp_path / "AGENTS.md").write_text("---\na: 1\na: 2\n---\nroot\n")
    sub = tmp_path / "sub"
    sub.mkdir()
    _ = (sub / "AGENTS.md").write_text("---\nb: 1\nb: 2\n---\nsub\n")
    skill = tmp_path / ".sagent" / "skills" / "twice" / "SKILL.md"
    skill.parent.mkdir(parents=True)
    _ = skill.write_text("---\nname: twice\nname: other\n---\nbody\n")
    agent = Agent(
        model=ScriptedProvider()["scripted"],
        tools=[Skill(user_dir=tmp_path / "u", builtin_dir=tmp_path / "b")],
        tool_context=ToolContext(cwd=tmp_path),
        agents_md=_config(tmp_path),
    )
    session = _session(agent)

    def skipped() -> list[tuple[Path, ...]]:
        stated = [u for u in _updated(session) if isinstance(u, SessionContext)]
        session.append(*stated)
        return [u.skipped_instruction_files for u in stated]

    at_start = skipped()
    again = skipped()
    agent.runtime.tool_context.cwd = sub
    _ = skipped()
    moved = skipped()

    root = (tmp_path / "AGENTS.md").resolve()
    assert at_start == [tuple(sorted((root, skill)))]
    assert again == []
    assert moved == [tuple(sorted((root, (sub / "AGENTS.md").resolve(), skill)))]


def test_the_context_says_once_that_no_file_is_skipped_any_more(tmp_path: Path) -> None:
    skill = tmp_path / ".sagent" / "skills" / "twice" / "SKILL.md"
    skill.parent.mkdir(parents=True)
    _ = skill.write_text("---\nname: twice\nname: other\n---\nbody\n")
    agent = Agent(
        model=ScriptedProvider()["scripted"],
        tools=[Skill(user_dir=tmp_path / "u", builtin_dir=tmp_path / "b")],
        tool_context=ToolContext(cwd=tmp_path),
        agents_md=_config(tmp_path),
    )
    session = _session(agent)

    def skipped() -> list[tuple[Path, ...]]:
        stated = [u for u in _updated(session) if isinstance(u, SessionContext)]
        session.append(*stated)
        return [u.skipped_instruction_files for u in stated]

    at_start = skipped()
    _ = skill.write_text("---\nname: twice\ndescription: fixed\n---\nbody fixed\n")
    emptied = skipped()
    after = skipped()

    assert at_start == [(skill,)]
    assert emptied == [()]
    assert after == []


def test_a_rule_is_given_once_when_a_file_it_governs_is_seen(tmp_path: Path) -> None:
    rules = tmp_path / ".sagent" / "rules"
    rules.mkdir(parents=True)
    py = rules / "py.md"
    md = rules / "md.md"
    _ = py.write_text("---\npaths: ['**/*.py']\n---\npy-rule\n")
    _ = md.write_text("---\npaths: ['**/*.md']\n---\nmd-rule\n")
    for name in ("a.py", "b.py", "c.md"):
        _ = (tmp_path / name).write_text("x")
    _, agent = _agent(tmp_path)
    session = _session(agent)
    files = agent.runtime.tool_context.files
    session.append(*_updated(session))

    files.saw(tmp_path / "a.py")
    (given,) = _updated(session)
    session.append(given)
    files.saw(tmp_path / "b.py")
    again = _updated(session)
    files.saw(tmp_path / "c.md")
    (second,) = _updated(session)

    assert isinstance(given, SystemMessage)
    assert given.subtype == "rules"
    assert "py-rule" in (given.content or "")
    assert given.extra == {"rules": (str(py.resolve()),)}
    assert again == []
    assert isinstance(second, SystemMessage)
    assert second.extra == {"rules": (str(md.resolve()),)}
    assert "py-rule" not in (second.content or "")


def test_a_tools_reminder_is_told_once_and_again_when_it_changes(
    tmp_path: Path,
) -> None:
    reminding = _Reminding(name="Peers")
    _, agent = _agent(tmp_path, tools=[_Tool(), reminding])
    session = _session(agent)
    session.append(*_updated(session))
    assert _updated(session) == []

    reminding.told = "peers: a"
    (told,) = _updated(session)
    session.append(told)
    unchanged = _updated(session)
    reminding.told = "peers: a, b"
    (changed,) = _updated(session)

    assert told == SystemMessage(
        timestamp=told.timestamp,
        content="peers: a",
        subtype="reminder",
        extra={"tool": "Peers"},
    )
    assert unchanged == []
    assert isinstance(changed, SystemMessage)
    assert changed.content == "peers: a, b"


def test_a_gated_off_tool_reminds_of_nothing(tmp_path: Path) -> None:
    reminding = _Reminding(name="Peers", told="reply by Peers")
    _, agent = _agent(tmp_path, tools=[_Tool(), reminding])
    agent.allowed = frozenset({"_Tool"})
    session = _session(agent)
    gated = _updated(session)
    agent.allowed = None
    opened = _updated(session)

    assert [u for u in gated if isinstance(u, SystemMessage)] == []
    assert [u.content for u in opened if isinstance(u, SystemMessage)] == [
        "reply by Peers",
    ]


@pytest.mark.parametrize("allowed", [frozenset[str](), frozenset({"_Tool"})])
def test_disabling_a_tool_withdraws_its_reminder_until_reenabled(
    tmp_path: Path,
    allowed: frozenset[str],
) -> None:
    reminding = _Reminding(name="Peers", told="reply by Peers")
    _, agent = _agent(tmp_path, tools=[_Tool(), reminding])
    session = _session(agent)
    session.append(*_updated(session))
    agent.allowed = allowed
    withdrawn = _updated(session)
    notes = [u for u in withdrawn if isinstance(u, SystemMessage)]
    assert len(notes) == 1
    assert notes[0].content == "No longer in force: reply by Peers"
    assert notes[0].extra == {"tool": "Peers", "withdrawn": True}
    session.append(*withdrawn)
    assert _updated(session) == []
    agent.allowed = None
    restored = _updated(session)
    assert [u.content for u in restored if isinstance(u, SystemMessage)] == [
        "reply by Peers",
    ]
    session.append(*restored)
    assert _updated(session) == []


def test_a_reminder_that_empties_is_withdrawn_once(tmp_path: Path) -> None:
    reminding = _Reminding(name="Peers", told="peers: a")
    _, agent = _agent(tmp_path, tools=[reminding])
    session = _session(agent)
    session.append(*_updated(session))

    reminding.told = ""
    (withdrawn,) = _updated(session)
    session.append(withdrawn)
    quiet = _updated(session)
    reminding.told = "peers: b"
    (back,) = _updated(session)

    assert withdrawn == SystemMessage(
        timestamp=withdrawn.timestamp,
        content="No longer in force: peers: a",
        subtype="reminder",
        extra={"tool": "Peers", "withdrawn": True},
    )
    assert quiet == []
    assert isinstance(back, SystemMessage)
    assert back.content == "peers: b"


@pytest.mark.asyncio
@pytest.mark.parametrize("ends", ["compaction", "clear"])
async def test_a_new_window_returns_to_where_the_session_started(
    tmp_path: Path,
    ends: str,
) -> None:
    (tmp_path / "elsewhere").mkdir()
    _, agent = _agent(tmp_path)
    async with agent:
        agent.runtime.tool_context.cwd = tmp_path / "elsewhere"
        window = agent.runtime.tool_context.files.window
        if ends == "clear":
            await agent.session.clear()
        else:
            agent.runtime.publish(
                types.SessionCompactCompleted(
                    outcome=Succeeded(value=types.SessionCompacted()),
                ),
            )
        notes = [
            r
            for r in agent.session
            if isinstance(r, SystemMessage) and r.subtype == "moved"
        ]

    assert agent.runtime.tool_context.files.window != window
    assert agent.runtime.tool_context.cwd == tmp_path
    assert [n.content for n in notes] == [
        f"Working directory reset to {tmp_path}; it was {tmp_path / 'elsewhere'}.",
    ]


@pytest.mark.asyncio
async def test_a_window_at_its_root_says_nothing_of_moving(tmp_path: Path) -> None:
    _, agent = _agent(tmp_path)
    async with agent:
        agent.runtime.publish(
            types.SessionCompactCompleted(
                outcome=Succeeded(value=types.SessionCompacted()),
            ),
        )

        assert [r for r in agent.session if isinstance(r, SystemMessage)] == []


def test_the_window_prompt_holds_the_roots_agents_md_wherever_the_model_went(
    tmp_path: Path,
) -> None:
    _ = (tmp_path / "AGENTS.md").write_text("root-rule\n")
    (tmp_path / "away").mkdir()
    _ = (tmp_path / "away" / "AGENTS.md").write_text("away-rule\n")
    _, agent = _agent(tmp_path)
    agent.runtime.tool_context.cwd = tmp_path / "away"

    _session(agent).frame()

    assert "root-rule" in agent.runtime.system[-1]
    assert "away-rule" not in agent.runtime.system[-1]


def test_the_model_is_named_with_its_window(tmp_path: Path) -> None:
    prices = PriceCatalog(window=1_000_000)
    capability = ModelCapability(
        model_id="opus",
        limits=ModelLimits(max_request_tokens=1_000_000, max_response_tokens=8_000),
        prices=prices,
        default=ModelSettings(context_size=prices["fullcontext"]),
    )
    provider = ScriptedProvider(capability=capability)
    _, agent = _agent(tmp_path, provider=provider)
    session = _session(agent)
    (first,) = _updated(session)
    session.append(first)
    agent.model.settings = replace(agent.model.settings, context_size=prices[258_000])
    (smaller,) = _updated(session)

    assert isinstance(first, SessionContext)
    assert first.model == "opus+fullcontext"
    assert isinstance(smaller, SessionContext)
    assert smaller.model == "opus+258k"


def _two_models() -> ModelCatalog:
    """Return a catalog whose one provider serves ``a`` and ``b``."""
    models = ModelTable(rows=(_capability("a"), _capability("b")))
    return ModelCatalog(
        factories={"scripted": partial(ScriptedProvider, models=models)},
    )


def test_a_model_switched_away_from_is_cached_as_it_was_left(tmp_path: Path) -> None:
    catalog = _two_models()
    agent = Agent(
        model=catalog["scripted"]["a+2k"],
        tool_context=ToolContext(cwd=tmp_path),
    )
    left = agent.model.settings

    agent.model = catalog["scripted"]["b"]
    agent.model = catalog["scripted"]["b"]

    assert list(agent.model_cache) == ["scripted/a"]
    assert agent.model_cache["scripted/a"].settings is left
    assert left.context_size.tokens == 2_000


@pytest.mark.asyncio
async def test_a_resumed_agent_recalls_its_model_its_cache_and_its_prompt(
    tmp_path: Path,
) -> None:
    catalog = _two_models()
    path = tmp_path / "s" / "session.jsonl"
    async with JsonlJournal(path) as journal:
        agent = Agent(
            model=catalog["scripted"]["a+1k"],
            journal=journal,
            system_prompt="mine",
            tool_context=ToolContext(cwd=tmp_path),
            agents_md=_config(tmp_path),
        )
        async with agent:
            agent.model = catalog["scripted"]["b+2k"]

    async with JsonlJournal(path) as journal:
        again = Agent(
            model=catalog["scripted"]["a"],
            journal=journal,
            tool_context=ToolContext(cwd=tmp_path),
            agents_md=_config(tmp_path),
        )
        await again.recall(catalog)

    assert (
        again.model.capability.model_id,
        again.model.settings.context_size.tokens,
    ) == ("b", 2_000)
    assert list(again.model_cache) == ["scripted/a"]
    assert again.model_cache["scripted/a"].settings.context_size.tokens == 1_000
    assert again.system_prompt == "mine"


@pytest.mark.asyncio
async def test_an_agent_with_nothing_stood_recalls_nothing(tmp_path: Path) -> None:
    catalog = _two_models()
    model = catalog["scripted"]["a"]
    async with JsonlJournal(tmp_path / "s" / "session.jsonl") as journal:
        agent = Agent(
            model=model,
            journal=journal,
            tool_context=ToolContext(cwd=tmp_path),
        )
        await agent.recall(catalog)
    assert (agent.model, agent.model_cache, agent.system_prompt) == (model, {}, None)


@pytest.mark.asyncio
async def test_the_prompt_stands_once_and_the_default_withdraws_it(
    tmp_path: Path,
) -> None:
    journal = RecordingJournal()
    agent = Agent(
        model=ScriptedProvider()["scripted"],
        journal=journal,
        system_prompt="mine",
        tool_context=ToolContext(cwd=tmp_path),
    )
    async with agent:
        _session(agent).persist()
        agent.system_prompt = None
        _session(agent).persist()
        _session(agent).persist()

    stood = [
        (r.kind, r.payload.get("text"))
        for r in journal.history()
        if isinstance(r, UncategorizedRecord)
        and r.payload.get("standing") == "system_prompt"
    ]
    assert stood == [("system_prompt", "mine"), ("withdrawn", None)]


@pytest.mark.asyncio
async def test_the_model_stands_once_until_it_changes(tmp_path: Path) -> None:
    catalog = _two_models()
    journal = RecordingJournal()
    agent = Agent(
        model=catalog["scripted"]["a"],
        journal=journal,
        tool_context=ToolContext(cwd=tmp_path),
    )
    async with agent:
        _session(agent).persist()
        agent.model.settings = replace(
            agent.model.settings,
            context_size=agent.model.capability.prices[3_000],
        )
        _session(agent).persist()

    stood = [
        r.payload["model"]
        for r in journal.history()
        if isinstance(r, UncategorizedRecord) and r.kind == "model"
    ]
    assert stood == [
        "scripted/a+fullcontext+nothink",  # codespell:ignore nothink
        "scripted/a+3k+nothink",  # codespell:ignore nothink
    ]


@pytest.mark.asyncio
async def test_the_journal_keeps_local_time_with_its_offset(tmp_path: Path) -> None:
    journal = RecordingJournal()
    _, agent = _agent(tmp_path, journal=journal)
    async with agent:
        pass

    (start,) = _own(journal)
    assert isinstance(start, ContextClear)
    assert start.timestamp is not None
    assert start.timestamp.utcoffset() is not None
    assert start.timestamp.microsecond == 0


@pytest.mark.asyncio
async def test_the_settings_ride_the_first_round_only(tmp_path: Path) -> None:
    provider, agent = _agent(tmp_path, reply("1"), reply("2"))
    async with agent:
        _ = await agent.send("one")
        _ = await agent.send("two")

    stated = [r for r in provider.requests[1].records if isinstance(r, SessionContext)]
    assert len(stated) == 1


@pytest.mark.asyncio
async def test_a_standing_record_outlives_a_new_window_until_withdrawn(
    tmp_path: Path,
) -> None:
    journal = RecordingJournal()
    _, agent = _agent(tmp_path, journal=journal)
    record = UncategorizedRecord(kind="note", payload={"what": "child"})
    async with agent:
        agent.session.stand("child", record)
        agent.session.stand("other", UncategorizedRecord(kind="note"))
        agent.session.stand("other", None)
        agent.session.append(UserMessage(content="before the clear"))
        await agent.session.clear()

    window = _own(journal)
    assert isinstance(window[0], ContextClear)
    assert window[1:] == [
        UncategorizedRecord(
            kind="note",
            payload={"what": "child", "standing": "child"},
        ),
    ]
    assert [r for r in agent.session.standing() if r.kind == "note"] == [record]


@pytest.mark.asyncio
async def test_a_resumed_session_reads_what_stands_and_what_was_withdrawn(
    tmp_path: Path,
) -> None:
    journal = RecordingJournal()
    _, first = _agent(tmp_path, journal=journal)
    async with first:
        first.session.stand("kept", UncategorizedRecord(kind="note", payload={"n": 1}))
        first.session.stand("gone", UncategorizedRecord(kind="note", payload={"n": 2}))
        first.session.stand("gone", None)
    journal.append(UncategorizedRecord(kind="note", payload={"n": 3}))

    _, resumed = _agent(tmp_path, journal=journal)
    async with resumed:
        assert [r for r in resumed.session.standing() if r.kind == "note"] == [
            UncategorizedRecord(kind="note", payload={"n": 1}),
        ]


@pytest.mark.asyncio
async def test_messages_from_other_agents_start_the_round_count_over(
    tmp_path: Path,
) -> None:
    _, agent = _agent(
        tmp_path,
        reply(calls=[call("Nope", "a")]),
        reply("one"),
        reply(calls=[call("Nope", "b")]),
        reply("two"),
        max_rounds=1,
    )
    seen = _Seen()
    async with agent:
        agent.runtime.observers.append(seen)
        for text in ("first", "second"):
            agent.runtime.push(AgentMessage(sender="peer", content=text))
            await seen.idle()

    assert seen.count(types.ModelHalt) == 0


@pytest.mark.parametrize(
    ("records", "usd"),
    [
        ((), 0.0),
        ((TokenUsage(),), 0.0),
        ((TokenUsage(info={"spend_usd": 0.5}), TokenUsage()), 0.5),
        ((TokenUsage(info={"spend_usd": 0.5}), ContextClear()), 0.0),
        (
            (
                ContextClear(extra={"spend_usd": 2.0}),
                TokenUsage(info={"spend_usd": 0.5}),
            ),
            2.5,
        ),
    ],
    ids=[
        "nothing",
        "unpriced",
        "priced-then-unpriced",
        "unstated-clear",
        "clear-then-turn",
    ],
)
def test_what_a_journal_says_was_spent(
    records: tuple[SessionRecord, ...],
    usd: float,
) -> None:
    got = spent(records)
    assert got == usd


@pytest.mark.parametrize(
    ("records", "usd"),
    [
        pytest.param((), {}, id="nothing"),
        pytest.param(
            (TokenUsage(info={"spend_usd": 0.5}),),
            {"": 0.5},
            id="before-any-model",
        ),
        pytest.param(
            (
                SessionContext(model="sol-6.1"),
                TokenUsage(info={"spend_usd": 0.5}),
                SessionContext(cwd=Path("/work")),
                TokenUsage(info={"spend_usd": 0.25}),
                SessionContext(model="luna-6.0"),
                TokenUsage(info={"spend_usd": 1.0}),
            ),
            {"sol-6.1": 0.75, "luna-6.0": 1.0},
            id="each-turn-on-the-model-in-force",
        ),
        pytest.param(
            (
                SessionContext(model="sol-6.1"),
                TokenUsage(info={"spend_usd": 0.5}),
                ContextClear(extra={"spend_usd": 2.0}),
                TokenUsage(info={"spend_usd": 0.5}),
            ),
            {"sol-6.1": 2.5},
            id="a-compactions-spend-on-the-model-in-force",
        ),
        pytest.param((ContextClear(),), {}, id="a-clear-that-spent-nothing"),
        pytest.param(
            (ContextClear(extra={"spend_usd": 0.5}),),
            {"": 0.5},
            id="a-clear-that-spent-half",
        ),
        pytest.param(
            (ContextClear(extra={"spend_usd": 2.0}),),
            {"": 2.0},
            id="a-clear-that-spent-two-before-any-model",
        ),
    ],
)
def test_what_a_journal_says_was_spent_on_each_model(
    records: tuple[SessionRecord, ...],
    usd: dict[str, float],
) -> None:
    assert spent_by_model(records) == usd
    assert sum(usd.values()) == spent(records)


def test_each_call_is_on_the_model_its_session_stated_when_it_was_made() -> None:
    """The model the session chose, whatever name, if any, the server gave it."""
    before = TokenUsage(info={"spend_usd": 0.5})
    # As Anthropic journals a call: no model of the server's.
    sol = TokenUsage(info={"request": 4, "spend_usd": 0.25})
    luna = TokenUsage(info={"request": 3, "spend_usd": 1.0, "model": "gpt-6-luna"})

    assert calls_by_model(
        (
            before,
            SessionContext(model="sol-6.1+fullcontext"),
            sol,
            SessionContext(cwd=Path("/work")),
            SessionContext(model="luna-6.0"),
            luna,
        ),
    ) == [("", before), ("sol-6.1+fullcontext", sol), ("luna-6.0", luna)]


@pytest.mark.asyncio
@pytest.mark.parametrize("carried", [False, True], ids=["usage", "new-window"])
async def test_a_resumed_session_keeps_what_it_spent(
    tmp_path: Path,
    carried: bool,
) -> None:
    journal = RecordingJournal()
    _, first = _agent(
        tmp_path,
        reply("a", spend=TokenCost(response=5.0)),
        reply("<summary>gist</summary>"),
        journal=journal,
    )
    async with first:
        _ = await first.send("spend")
        if carried:
            await first.session.clear()
    assert first.spend_usd == 5.0

    provider, resumed = _agent(tmp_path, reply("b"), journal=journal, max_spend_usd=5.0)
    async with resumed:
        assert resumed.spend_usd == 5.0
        with pytest.raises(BudgetExhaustedError):
            _ = await resumed.send("more")

    assert provider.requests == []


@pytest.mark.asyncio
async def test_coalesced_turns_grow_the_journal_linearly(tmp_path: Path) -> None:
    sizes: list[int] = []
    async with JsonlJournal(tmp_path / "s.jsonl") as journal:
        _, agent = _agent(tmp_path, *[reply("ok")] * 30, journal=journal)
        async with agent:
            seen = _Seen()
            agent.runtime.observers.append(seen)
            for i in range(30):
                agent.runtime.push(UserMessage(content=f"part one of {i}"))
                agent.runtime.push(UserMessage(content=f"part two of {i}"))
                await seen.idle()
                sizes.append((tmp_path / "s.jsonl").stat().st_size)

    first, second = sizes[14] - sizes[0], sizes[29] - sizes[15]
    assert second < 1.5 * first


@pytest.mark.asyncio
async def test_a_coalesced_turn_resumes_as_one_message(tmp_path: Path) -> None:
    journal = RecordingJournal()
    _, first = _agent(tmp_path, reply("ok"), journal=journal)
    async with first:
        seen = _Seen()
        first.runtime.observers.append(seen)
        first.runtime.push(UserMessage(content="part one"))
        first.runtime.push(UserMessage(content="part two"))
        await seen.idle()

    provider, resumed = _agent(tmp_path, reply("again"), journal=journal)
    async with resumed:
        _ = await resumed.send("next")

    assert _texts(provider.requests[0].records)[:3] == [
        "part one\n\npart two",
        "ok",
        "next",
    ]


@pytest.mark.asyncio
async def test_a_message_merged_into_an_unanswered_one_journals_only_itself(
    tmp_path: Path,
) -> None:
    journal = RecordingJournal()
    _, first = _agent(tmp_path, ValueError("model down"), reply("ok"), journal=journal)
    async with first:
        with pytest.raises(ValueError, match="model down"):
            _ = await first.send("part one")
        assert await first.send("part two") == "ok"

    assert sum(isinstance(r, ContextClear) for r in journal) == 1
    assert UserMessage(content="part two") in [
        replace(r, timestamp=None) for r in journal if isinstance(r, UserMessage)
    ]
    provider, resumed = _agent(tmp_path, reply("again"), journal=journal)
    async with resumed:
        _ = await resumed.send("next")

    assert _texts(provider.requests[0].records)[:3] == [
        "part one\n\npart two",
        "ok",
        "next",
    ]


@pytest.mark.asyncio
async def test_a_resumed_session_signs_in_as_the_account_it_stood(
    tmp_path: Path,
) -> None:
    def per_account(account: str | None) -> dict[str, partial[ScriptedProvider]]:
        del account
        return {"vendor": partial(ScriptedProvider, capability=_capability("wide"))}

    journal = RecordingJournal()
    catalog = ModelCatalog(factories=per_account)
    first = Agent(
        model=catalog.signed_in("vendor", account="work")["wide"],
        journal=journal,
        tool_context=ToolContext(cwd=tmp_path),
        agents_md=_config(tmp_path),
        account="work",
    )
    async with first:
        pass

    fresh = ModelCatalog(factories=per_account)
    again = Agent(
        model=fresh["vendor"]["wide"],
        journal=journal,
        tool_context=ToolContext(cwd=tmp_path),
        agents_md=_config(tmp_path),
    )
    await again.recall(fresh)

    assert again.account == "work"
    assert again.model.provider is fresh.signed_in("vendor", account="work")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "tail",
    [
        [
            reply(calls=[call("Nope", "c1")]),
            ToolMessage(call_id="c1", state="pending", stdout=("[detached]",)),
        ],
        [UserMessage(content="are you there?")],
        [
            reply(calls=[call("Nope", "c1")]),
            ToolMessage(
                call_id="c1",
                state="done",
                stdout=("ok",),
                result=UncategorizedToolResult(),
            ),
        ],
    ],
    ids=["job-running-at-quit", "unanswered-message", "unanswered-result"],
)
async def test_a_resumed_session_waits_for_the_user_before_answering(
    tmp_path: Path,
    tail: list[ModelContextEvent],
) -> None:
    """What the last process left unanswered is answered with the user's next message."""
    journal = RecordingJournal()
    _, first = _agent(tmp_path, reply("hello"), journal=journal)
    async with first:
        _ = await first.send("hi")
        for record in tail:
            _ = first.runtime.tape.append_history(record)

    provider = ScriptedProvider(replies=[reply("answered")])
    _, resumed = _agent(tmp_path, provider=provider, journal=journal)
    # As ``recall`` does: the model the session stood replaces the one built.
    resumed.model = provider["scripted"]
    async with resumed:
        assert resumed.runtime.inbox.gate_armed
        assert provider.requests == []
        assert await resumed.send("next") == "answered"

    (asked,) = provider.requests
    assert _texts(asked.records)[-1].endswith("next")


@pytest.mark.asyncio
async def test_a_cap_tripped_outside_a_turn_does_not_haunt_the_next(
    tmp_path: Path,
) -> None:
    provider = ScriptedProvider(
        replies=[reply(calls=[call("Nope", "a")]), reply(calls=[call("Nope", "b")])],
    )
    _, agent = _agent(tmp_path, provider=provider, max_rounds=1)
    provider.replies.append(lambda request: _halting(agent, request))
    seen = _Seen()
    async with agent:
        agent.runtime.observers.append(seen)
        agent.runtime.push(AgentMessage(sender="peer", content="work"))
        await seen.until(lambda: seen.count(types.ModelHalt) > 0)

        with pytest.raises(asyncio.CancelledError):
            _ = await agent.send("then this")


def _halting(agent: Agent, request: Request) -> Response:
    del request
    agent.runtime.halt()
    return reply("halted by the user")


@pytest.mark.asyncio
async def test_an_agent_closes_the_models_it_was_given(tmp_path: Path) -> None:
    provider = _Counting()
    first, second, third = (provider["scripted"] for _ in range(3))
    agent = Agent(
        model=first,
        tool_context=ToolContext(cwd=tmp_path),
        agents_md=_config(tmp_path),
    )
    agent.model = second
    async with agent:
        # Assigned away from before the loop started: closed as it starts.
        assert (first.closed, second.closed) == (1, 0)
        agent.model = third
        agent.model = third
        # Assigned away from while it runs: closed once no call can be on it.
        agent.runtime.publish(AgentIdle())
        await asyncio.sleep(0)
        assert (first.closed, second.closed, third.closed) == (1, 1, 0)
    assert third.closed == 1


@pytest.mark.asyncio
async def test_a_model_closed_in_the_background_leaves_the_closing_set(
    tmp_path: Path,
) -> None:
    provider = _Counting()
    first, second = (provider["scripted"] for _ in range(2))
    agent = Agent(
        model=first,
        tool_context=ToolContext(cwd=tmp_path),
        agents_md=_config(tmp_path),
    )
    async with agent:
        agent.model = second
        agent.runtime.publish(AgentIdle())
        await asyncio.sleep(0)
        assert first.closed == 1
        await asyncio.gather(*agent._closing)
        await asyncio.sleep(0)
        assert agent._closing == set()


@pytest.mark.asyncio
async def test_a_model_swapped_for_one_of_its_own_name_is_closed_by_the_next_call(
    tmp_path: Path,
) -> None:
    """The swap states no new context, so a context is no sign the old one is free."""
    provider = _Counting(replies=[reply("first"), reply("second")])
    first, second = (provider["scripted"] for _ in range(2))
    agent = Agent(
        model=first,
        tool_context=ToolContext(cwd=tmp_path),
        agents_md=_config(tmp_path),
    )
    async with agent:
        _ = await agent.send("hi")
        agent.model = second
        before = first.closed
        _ = await agent.send("again")
        assert (before, first.closed, second.closed) == (0, 1, 0)


def test_an_edit_of_earlier_history_writes_a_new_window(tmp_path: Path) -> None:
    journal = RecordingJournal()
    _, agent = _agent(tmp_path, journal=journal)
    session = _session(agent)
    session.resume()
    first = agent.runtime.tape.append_history(UserMessage(content="one"))
    session.persist()
    _ = agent.runtime.tape.append_history(reply("noted", spend=TokenCost(response=0.5)))
    session.persist()
    edited = UserMessage(content="one, edited")

    _ = agent.runtime.tape.append_splice(
        mask=(MaskRange(session_id="", lo=first.ordinal, hi=first.ordinal),),
        replacement=(edited,),
        strategy="edit",
        discards_content=True,
    )
    session.persist()

    (window,) = _own(journal)
    assert isinstance(window, ContextClear)
    assert window.history == (edited, AssistantMessage(content="noted"))


class _FailingJournal(RecordingJournal):
    """Raises on the next ``fails`` appends, as a full disk does."""

    def __init__(self) -> None:
        super().__init__()
        self.fails = 0

    @override
    def append(self, *records: SessionRecord) -> None:
        if self.fails:
            self.fails -= 1
            raise OSError("No space left on device")
        super().append(*records)


@pytest.mark.parametrize("edit", [False, True], ids=["append", "new-window"])
def test_what_a_failed_write_dropped_the_next_write_writes(
    tmp_path: Path,
    edit: bool,
) -> None:
    journal = _FailingJournal()
    _, agent = _agent(tmp_path, journal=journal)
    session = _session(agent)
    session.resume()
    first = agent.runtime.tape.append_history(UserMessage(content="one"))
    if edit:
        _ = agent.runtime.tape.append_splice(
            mask=(MaskRange(session_id="", lo=first.ordinal, hi=first.ordinal),),
            replacement=(UserMessage(content="one, edited"),),
            strategy="edit",
            discards_content=True,
        )
    journal.fails = 1

    with pytest.raises(OSError, match="No space left"):
        session.persist()
    session.persist()

    _, resumed = _agent(tmp_path, journal=journal)
    _session(resumed).resume()
    contents = [r.content for r in _session(resumed) if isinstance(r, UserMessage)]
    assert contents == (["one, edited"] if edit else ["one"])


def test_a_removal_from_earlier_history_writes_a_new_window(tmp_path: Path) -> None:
    journal = RecordingJournal()
    _, agent = _agent(tmp_path, journal=journal)
    session = _session(agent)
    session.resume()
    first = agent.runtime.tape.append_history(UserMessage(content="one"))
    _ = agent.runtime.tape.append_history(UserMessage(content="two"))
    session.persist()

    _ = agent.runtime.tape.append_splice(
        mask=(MaskRange(session_id="", lo=first.ordinal, hi=first.ordinal),),
        strategy="edit",
        discards_content=True,
    )
    session.persist()

    (window,) = _own(journal)
    assert isinstance(window, ContextClear)
    assert window.history == (UserMessage(content="two"),)


# What a splice says it changed is written as such, whatever produced it; one that
# says nothing, as a compaction, hiding the same records, starts a window.
@pytest.mark.parametrize("said", [True, False], ids=["said", "unsaid"])
def test_a_splice_that_says_what_it_hid_is_written_as_that(
    tmp_path: Path,
    *,
    said: bool,
) -> None:
    journal = RecordingJournal()
    _, agent = _agent(tmp_path, journal=journal)
    session = _session(agent)
    session.resume()
    _ = agent.runtime.tape.append_history(UserMessage(content="one"))
    _ = agent.runtime.tape.append_history(UserMessage(content="two"))
    session.persist()

    _ = agent.runtime.tape.append_splice(
        mask=full_tape_mask(agent.runtime.tape),
        replacement=(UserMessage(content="one"),),
        strategy="edit",
        edits=SpliceEdits(hidden_messages=1) if said else None,
        discards_content=True,
    )
    session.persist()

    windows = [r for r in journal.history() if isinstance(r, ContextClear)]
    assert len(windows) == (1 if said else 2)
    _, resumed = _agent(tmp_path, journal=journal)
    _session(resumed).resume()
    assert list(_session(resumed)) == [UserMessage(content="one")]


_OLDER_SUMMARY = (
    "Another language model was working on this task and produced the handoff"
    " summary below before its context window filled. Use it to build on the work"
    " already done and avoid duplication. Trust the summary's factual claims about"
    " prior work but verify any state on disk before acting.\n\nSummary:\nthe gist"
    "\n\nThe earlier messages appear above in their original form.\nResume work"
    " immediately without preamble. Do not reference or acknowledge this summary,"
    ' do not recap prior work, and do not use transition phrases ("I\'ll continue",'
    ' "picking up where we left off", etc.). Proceed as though no interruption'
    " occurred."
)
"""A summary as sagent last wrote one in a user message, whatever its templates say."""


# A sagent before summaries were their own record wrote one as a user message, the
# kept head before it and the user's unanswered turn after it merged in; a refusal
# right after resuming must withhold that turn, never the summary.
@pytest.mark.parametrize("direction", ["from", "up_to"])
def test_a_summary_an_older_sagent_wrote_resumes_as_a_summary_a_refusal_keeps(
    tmp_path: Path,
    direction: Literal["from", "up_to"],
) -> None:
    _, agent = _agent(tmp_path)
    text = _OLDER_SUMMARY
    head = (
        (UserMessage(content="kept ask"), AssistantMessage(content="kept answer"))
        if direction == "up_to"
        else ()
    )
    agent.session.append(
        ContextClear(history=(*head, UserMessage(content=f"{text}\n\nalso this"))),
        UserMessage(content="risky"),
        AssistantMessage(content="partial"),
        TokenUsage(info={"stop_reason": "refusal"}),
    )
    summary = ContextCompaction(summary=text)
    restored = list(agent.session)
    assert restored[len(head) :] == [
        summary,
        UserMessage(content="also this"),
        UserMessage(content="risky"),
        AssistantMessage(content="partial"),
    ]

    agent.runtime._withhold_refused()

    assert list(agent.session) == [*restored[: len(head)], summary]


def test_a_legacy_summary_is_split_from_the_kept_head() -> None:
    summary = _OLDER_SUMMARY
    head = UserMessage(content="kept ask")
    merged = UserMessage(content=f"kept ask\n\n{summary}")
    assert list(agent_module._summarized((merged,))) == [
        head,
        ContextCompaction(summary=summary),
    ]


# ``legacy_journal`` upgrades an experimental sagent's log to a window of the records
# after a ``ContextClear`` marked converted; its first message held the summary.
@pytest.mark.parametrize("converted", [True, False], ids=["upgraded", "fresh"])
def test_an_upgraded_old_log_s_summary_resumes_as_a_summary(
    tmp_path: Path,
    *,
    converted: bool,
) -> None:
    _, agent = _agent(tmp_path)
    text = (
        "This session resumes a prior conversation whose context window was"
        " exhausted. The recap below captures what happened during that earlier"
        " exchange.\n\nthe recap"
    )
    agent.session.append(
        ContextClear(extra={"converted_from": "old.jsonl"} if converted else {}),
        UserMessage(content=text),
    )
    assert list(agent.session) == [
        ContextCompaction(summary=text) if converted else UserMessage(content=text),
    ]


# A refusal withholds the turn it read, which a ``withheld`` record says: the window
# goes on, and no resume counts a compaction that did not happen.
@pytest.mark.asyncio
async def test_a_withheld_turn_is_journaled_in_its_window_and_resumes_withheld(
    tmp_path: Path,
) -> None:
    journal = RecordingJournal()
    _, agent = _agent(tmp_path, journal=journal)
    session = _session(agent)
    session.resume()
    for entry in (
        UserMessage(content="go"),
        reply(calls=[call("Echo", "c1")]),
        ToolMessage(
            call_id="c1",
            state="done",
            stdout=("out",),
            result=UncategorizedToolResult(),
        ),
        UserMessage(content="risky"),
        reply("partial", stop_reason="refusal"),
    ):
        _ = agent.runtime.tape.append_history(entry)
    session.persist()

    agent.runtime._withhold_refused()
    _ = agent.runtime.tape.append_history(UserMessage(content="fine"))
    session.persist()

    assert sum(isinstance(r, ContextClear) for r in journal.history()) == 1
    held = [r for r in session if isinstance(r, UserMessage | ToolMessage)]
    assert [r.text() if isinstance(r, ToolMessage) else r.content for r in held] == [
        "go",
        types.Stubs().withheld,
        "fine",
    ]
    _, resumed = _agent(tmp_path, journal=journal)
    await _session(resumed).aresume()
    assert list(_session(resumed)) == list(session)
    assert resumed.runtime.compactions == 0


def test_a_pruned_result_is_journaled_as_itself_and_resumes_pruned(
    tmp_path: Path,
) -> None:
    journal = RecordingJournal()
    _, agent = _agent(tmp_path, journal=journal)
    session = _session(agent)
    session.resume()
    _ = agent.runtime.tape.append_history(UserMessage(content="go"))
    _ = agent.runtime.tape.append_history(reply(calls=[call("Echo", "c1")]))
    _ = agent.runtime.tape.append_history(
        ToolMessage(
            call_id="c1",
            state="done",
            stdout=("long output " * 9,),
            result=UncategorizedToolResult(exit_code=1),
        ),
    )
    session.persist()

    agent.runtime.drop([2])
    _ = agent.runtime.tape.append_history(reply("done"))
    session.persist()

    assert sum(isinstance(r, ContextClear) for r in journal.history()) == 1
    # Each turn's usage is written once: the prune does not write the earlier again.
    assert sum(isinstance(r, TokenUsage) for r in journal.history()) == 2
    _, resumed = _agent(tmp_path, journal=journal)
    _session(resumed).resume()
    assert list(_session(resumed)) == list(session)
    assert ToolMessage(
        call_id="c1",
        state="done",
        stdout=("long output " * 9,),
        result=UncategorizedToolResult(exit_code=1),
        shown=types.Stubs().pruned,
    ) in list(session)


@pytest.mark.parametrize("delivery", ["BackgroundTask", "DetachedArrived"])
def test_a_journal_from_before_resumes_a_long_call_s_news_and_end_as_today_s(
    tmp_path: Path,
    delivery: str,
) -> None:
    """It told a wake in a note, and the end in a call it made itself, under ``<id>:detached``."""
    journal = RecordingJournal()
    news = "[echo c1 still running after 3s]\nhalf"
    when = datetime(2026, 1, 1, tzinfo=UTC)
    journal.append(
        UserMessage(content="go"),
        ToolCall(call_id="c1", name="echo", arguments={}),
        ToolMessage(call_id="c1", state="pending", shown=types.Stubs().detached),
        AssistantMessage(content="waiting"),
        SystemMessage(
            timestamp=when,
            content=news,
            subtype="wake",
            call_id="c1",
            extra={"kept": 1},
        ),
        UserMessage(content="[detached tool c1 completed]"),
        ToolCall(
            call_id="c1:detached",
            name=delivery,
            arguments={"operation": "foreground", "id": "c1"},
        ),
        ToolMessage(call_id="c1:detached", state="done", stdout=("out",)),
        # Then a prune named each result by the id it was written under.
        UncategorizedRecord(
            kind="restated",
            payload={"results": {"c1": "stubbed", "c1:detached": "gone"}},
        ),
    )
    _, agent = _agent(tmp_path, journal=journal)

    _session(agent).resume()

    stub = ToolMessage(call_id="c1", state="pending", shown=types.Stubs().detached)
    assert [r for r in _session(agent) if not isinstance(r, TokenUsage)] == [
        UserMessage(content="go"),
        ToolCall(call_id="c1", name="echo", arguments={}),
        stub.restated("stubbed"),
        AssistantMessage(content="waiting"),
        ToolMessage(
            timestamp=when,
            call_id="c1",
            state="pending",
            stdout=(news,),
            extra={"kept": 1},
        ),
        ToolMessage(call_id="c1", state="done", stdout=("out",)).restated("gone"),
    ]


def test_a_wake_with_no_text_resumes_as_an_empty_result(tmp_path: Path) -> None:
    journal = RecordingJournal()
    journal.append(
        ContextClear(system_prompt="S"),
        SystemMessage(content=None, subtype="wake", call_id="c1"),
    )
    _, agent = _agent(tmp_path, journal=journal)

    _session(agent).resume()

    stdouts = [
        r.stdout
        for r in _session(agent)
        if isinstance(r, ToolMessage) and r.call_id == "c1"
    ]
    assert ("",) in stdouts


def test_a_call_s_news_pruned_alone_resumes_with_its_late_result_whole(
    tmp_path: Path,
) -> None:
    """A call run apart has several messages under one id; a drop names one of them."""
    journal = RecordingJournal()
    _, agent = _agent(tmp_path, journal=journal)
    session = _session(agent)
    session.resume()
    for entry in (
        UserMessage(content="go"),
        reply(calls=[call("Echo", "c1")]),
        ToolMessage(call_id="c1", state="pending", shown="[detached]"),
        ToolMessage(call_id="c1", state="pending", stdout=("[news]\n" + "x" * 80,)),
        ToolMessage(call_id="c1", state="done", stdout=("late",)),
    ):
        _ = agent.runtime.tape.append_history(entry)
    session.persist()

    agent.runtime.drop([3])
    session.persist()
    assert [m.text() for m in session if isinstance(m, ToolMessage)] == [
        "[detached]",
        f"[news]\n{types.Stubs().pruned}",
        "late",
    ]

    _, resumed = _agent(tmp_path, journal=journal)
    _session(resumed).resume()
    assert list(_session(resumed)) == list(session)


def test_a_result_pruned_in_the_pass_it_came_is_journaled_whole(tmp_path: Path) -> None:
    journal = RecordingJournal()
    _, agent = _agent(tmp_path, journal=journal)
    session = _session(agent)
    session.resume()
    _ = agent.runtime.tape.append_history(UserMessage(content="go"))
    _ = agent.runtime.tape.append_history(reply(calls=[call("Echo", "c1")]))
    _ = agent.runtime.tape.append_history(
        ToolMessage(
            call_id=f"c{1}",
            state="done",
            stdout=(f"output {1} " * 9,),
            result=UncategorizedToolResult(exit_code=1),
        ),
    )
    agent.runtime.drop([2])
    _ = agent.runtime.tape.append_history(reply(calls=[call("Echo", "c2")]))
    _ = agent.runtime.tape.append_history(
        ToolMessage(
            call_id=f"c{2}",
            state="done",
            stdout=(f"output {2} " * 9,),
            result=UncategorizedToolResult(exit_code=1),
        ),
    )
    agent.runtime.drop([4])
    _ = agent.runtime.tape.append_history(reply("done"))
    session.persist()

    kept = list(journal.history())
    assert (
        ToolMessage(
            call_id=f"c{1}",
            state="done",
            stdout=(f"output {1} " * 9,),
            result=UncategorizedToolResult(exit_code=1),
        )
        in kept
    )
    assert (
        ToolMessage(
            call_id=f"c{2}",
            state="done",
            stdout=(f"output {2} " * 9,),
            result=UncategorizedToolResult(exit_code=1),
        )
        in kept
    )
    assert sum(isinstance(r, ContextClear) for r in kept) == 1
    _, resumed = _agent(tmp_path, journal=journal)
    _session(resumed).resume()
    assert list(_session(resumed)) == list(session)
    stubs = [
        r
        for r in session
        if isinstance(r, ToolMessage) and r.text() == types.Stubs().pruned
    ]
    assert [r.call_id for r in stubs] == ["c1", "c2"]


def test_a_result_edited_away_in_the_pass_it_came_is_journaled_whole(
    tmp_path: Path,
) -> None:
    journal = RecordingJournal()
    _, agent = _agent(tmp_path, journal=journal)
    session = _session(agent)
    session.resume()
    first = agent.runtime.tape.append_history(UserMessage(content="go"))
    _ = agent.runtime.tape.append_history(reply(calls=[call("Echo", "c1")]))
    last = agent.runtime.tape.append_history(
        ToolMessage(
            call_id=f"c{1}",
            state="done",
            stdout=(f"output {1}",),
            result=UncategorizedToolResult(exit_code=1),
        ),
    )
    _ = agent.runtime.tape.append_splice(
        mask=(MaskRange(session_id="", lo=first.ordinal, hi=last.ordinal),),
        replacement=(UserMessage(content="summary"),),
        strategy="edit",
        discards_content=True,
    )
    session.persist()

    assert ToolMessage(
        call_id=f"c{1}",
        state="done",
        stdout=(f"output {1}",),
        result=UncategorizedToolResult(exit_code=1),
    ) in list(journal.history())
    (window,) = _own(journal)
    assert isinstance(window, ContextClear)
    assert window.history == (UserMessage(content="summary"),)


def test_a_reply_in_an_appending_pass_still_journals_what_it_cost(
    tmp_path: Path,
) -> None:
    journal = RecordingJournal()
    _, agent = _agent(tmp_path, journal=journal)
    session = _session(agent)
    session.resume()
    _ = agent.runtime.tape.append_history(UserMessage(content="one"))
    session.persist()

    _ = agent.runtime.tape.append_history(reply("noted", spend=TokenCost(response=0.5)))
    last = agent.runtime.tape.append_history(UserMessage(content="two"))
    _ = agent.runtime.tape.append_splice(insert_after=last, strategy="note")
    session.persist()

    assert UserMessage(content="two") in list(journal)
    usage = [r for r in journal if isinstance(r, TokenUsage)]
    assert [u.info["spend_usd"] for u in usage] == [0.5]


@pytest.mark.asyncio
async def test_a_turn_says_what_its_messages_said_together(tmp_path: Path) -> None:
    both = Response(
        records=(AssistantMessage(content="one "), AssistantMessage(content="two")),
        stop_reason="",
    )
    wordless = Response(records=(AssistantMessage(content=None),), stop_reason="")
    _, agent = _agent(tmp_path, both, wordless)
    async with agent:
        assert await agent.send("go") == "one two"
        assert await agent.send("again") == ""


@pytest.mark.asyncio
async def test_stream_sends_the_text_it_is_given(tmp_path: Path) -> None:
    provider, agent = _agent(tmp_path, reply("ok"))
    async with agent:
        _ = [words async for words in agent.stream("go")]

    assert provider.requests[0].records[0] == UserMessage(content="go")


@pytest.mark.asyncio
async def test_rounds_are_counted_within_a_turn(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    provider, agent = _agent(
        tmp_path,
        reply(calls=[call("Nope", "a")]),
        reply(calls=[call("Nope", "b")]),
        reply(calls=[call("Nope", "c")]),
        reply("never"),
        tools=[_Tool(name="Nope")],
        max_rounds=2,
    )
    async with agent:
        with pytest.raises(RoundLimitError) as raised:
            _ = await agent.send("go")

    assert (raised.value.rounds, raised.value.max_rounds) == (2, 2)
    assert [r.allowed for r in provider.requests] == [None, None, frozenset()]
    assert "observer raised" not in caplog.text


@pytest.mark.asyncio
async def test_an_uncapped_agent_counts_calls_without_error(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    _, agent = _agent(tmp_path, reply(calls=[call("Nope")]), reply("done"))
    async with agent:
        assert await agent.send("go") == "done"

    assert "observer raised" not in caplog.text


@pytest.mark.asyncio
async def test_the_round_cap_leaves_only_agentsend_of_the_tools_allowed(
    tmp_path: Path,
) -> None:
    provider, agent = _agent(
        tmp_path,
        reply(calls=[call("Nope")]),
        reply("done"),
        tools=[_Tool(name="Nope"), _Tool(name="AgentSend")],
        max_rounds=1,
    )
    agent.allowed = frozenset({"Nope"})
    async with agent:
        _ = await agent.send("go")

    assert provider.requests[1].allowed == frozenset()


@pytest.mark.asyncio
async def test_a_turn_after_one_capped_may_call_tools_again(tmp_path: Path) -> None:
    provider, agent = _agent(
        tmp_path,
        reply(calls=[call("Nope", "a")]),
        reply("first"),
        reply(calls=[call("Nope", "b")]),
        reply("second"),
        tools=[_Tool(name="Nope")],
        max_rounds=1,
    )
    async with agent:
        assert await agent.send("one") == "first"
        assert await agent.send("two") == "second"

    assert [r.allowed for r in provider.requests] == [
        None,
        frozenset(),
        None,
        frozenset(),
    ]


@pytest.mark.asyncio
async def test_the_session_s_user_is_stated_once_and_again_only_when_it_changes(
    tmp_path: Path,
) -> None:
    (tmp_path / "sub").mkdir()
    provider = ScriptedProvider(replies=[reply(str(n)) for n in range(4)])
    agent = Agent(
        model=provider["scripted"],
        tool_context=ToolContext(cwd=tmp_path),
        system_prompt="S",
        agents_md=_config(tmp_path),
        user="ann",
    )
    async with agent:
        _ = await agent.send("go")
        # A move is stated, and the user, who is the same, is not.
        agent.runtime.tool_context.cwd = tmp_path / "sub"
        _ = await agent.send("on")
        _ = await agent.send("still")
        agent.user = "bob"
        _ = await agent.send("more")

    stated = [
        (r.user, r.cwd)
        for r in provider.requests[-1].records
        if isinstance(r, SessionContext) and (r.user is not None or r.cwd is not None)
    ]
    assert stated == [("ann", tmp_path), (None, tmp_path / "sub"), ("bob", None)]


@pytest.mark.asyncio
async def test_a_charge_is_journaled_and_told(tmp_path: Path) -> None:
    journal = RecordingJournal()
    _, agent = _agent(tmp_path, journal=journal)
    seen = _Seen()
    measured = RequestMeasurement(
        tokenizer="tokenizer",
        model="scripted/scripted",
        frame="frame",
        prefix="prefix",
        records=2,
        prompt=37,
    )
    async with agent:
        agent.runtime.observers.append(seen)
        agent.charge(TokenCost(request=0.5), label="kid", measurement=measured)

    (usage,) = (r for r in journal if isinstance(r, TokenUsage))
    assert usage.timestamp is not None
    assert dict(usage.info) == {"spend_usd": 0.5, "agent": "kid"}
    assert usage.measurement is measured
    assert [e for e in seen.events if isinstance(e, types.SessionSpendCharged)] == [
        types.SessionSpendCharged(spend=TokenCost(request=0.5), label="kid"),
    ]


@pytest.mark.asyncio
async def test_a_charge_past_the_cap_mid_turn_ends_it_with_the_cap(
    tmp_path: Path,
) -> None:
    agents: list[Agent] = []

    def charged(request: Request) -> Response:
        del request
        agents[0].charge(TokenCost(request=2.0), label="kid")
        return reply(calls=[call("Nope")])

    provider = ScriptedProvider(replies=[charged, reply("never")])
    _, agent = _agent(tmp_path, provider=provider, max_spend_usd=1.0)
    agents.append(agent)
    async with agent:
        with pytest.raises(BudgetExhaustedError):
            _ = await agent.send("go")


def test_each_shrinker_is_built_for_its_agent(tmp_path: Path) -> None:
    built: list[tuple[str, object]] = []

    def compactor(agent: AgentProtocol) -> NoShrinker:
        built.append(("compactor", agent))
        return NoShrinker(agent)

    def pruner(agent: AgentProtocol) -> NoShrinker:
        built.append(("pruner", agent))
        return NoShrinker(agent)

    agent = Agent(
        model=ScriptedProvider()["scripted"],
        tool_context=ToolContext(cwd=tmp_path),
        compactor=compactor,
        pruner=pruner,
    )

    assert built == [("compactor", agent), ("pruner", agent)]
    assert agent.compactor_factory is compactor
    assert agent.pruner_factory is pruner


def test_the_agents_md_config_given_is_the_one_kept(tmp_path: Path) -> None:
    _ = (tmp_path / "AGENTS.md").write_text("be terse\n")
    config = replace(_config(tmp_path), preamble="MINE")
    agent = Agent(
        model=ScriptedProvider()["scripted"],
        tool_context=ToolContext(cwd=tmp_path),
        system_prompt="S",
        agents_md=config,
    )

    assert agent.agents_md is config
    assert agent.runtime.system[-1].startswith("MINE\n\n")


def test_a_briefing_is_read_against_the_agents_context(tmp_path: Path) -> None:
    @dataclass(slots=True, kw_only=True)
    class Where(_Tool):
        def briefing(self, context: ToolContext) -> str:
            return f"in {context.cwd}"

    agent = Agent(
        model=ScriptedProvider()["scripted"],
        tools=[Where(name="Where")],
        tool_context=ToolContext(cwd=tmp_path),
        system_prompt="S",
        agents_md=_config(tmp_path),
    )

    assert agent.runtime.system == ("S", f"in {tmp_path}")


@pytest.mark.asyncio
async def test_a_window_s_start_keeps_each_block_of_its_prompt(tmp_path: Path) -> None:
    journal = RecordingJournal()
    _, agent = _agent(
        tmp_path,
        tools=[_Briefing(name="B", standing_text="index")],
        journal=journal,
    )
    async with agent:
        pass

    (start,) = _own(journal)
    assert isinstance(start, ContextClear)
    assert start.system_prompt == "S\n\nindex"


@pytest.mark.asyncio
async def test_the_default_prompt_never_stands(tmp_path: Path) -> None:
    journal = RecordingJournal()
    _, agent = _agent(tmp_path, journal=journal, system_prompt=None)
    async with agent:
        pass

    assert not [
        r
        for r in journal.history()
        if isinstance(r, UncategorizedRecord)
        and r.payload.get("standing") == "system_prompt"
    ]


@pytest.mark.asyncio
async def test_a_resume_stands_nothing_already_stood(tmp_path: Path) -> None:
    journal = RecordingJournal()
    _, first = _agent(tmp_path, reply("ok"), journal=journal)
    async with first:
        _ = await first.send("go")
    stood = len([r for r in journal.history() if isinstance(r, UncategorizedRecord)])

    _, resumed = _agent(tmp_path, journal=journal)
    resumed.model = first.model
    async with resumed:
        pass

    assert stood == 2
    assert (
        len([r for r in journal.history() if isinstance(r, UncategorizedRecord)]) == 2
    )


@pytest.mark.asyncio
async def test_a_resume_goes_on_counting_turns_and_windows(tmp_path: Path) -> None:
    journal = RecordingJournal()
    journal.append(
        ContextClear(system_prompt="S"),
        UserMessage(content="one"),
        AgentMessage(sender="peer", content="two"),
        ContextClear(system_prompt="S", history=(UserMessage(content="gist"),)),
        ContextClear(system_prompt="S", history=(UserMessage(content="gist 2"),)),
        ContextClear(system_prompt="S"),
        UserMessage(content="three"),
    )
    _, agent = _agent(tmp_path, journal=journal)
    async with agent:
        assert (agent.runtime.turns, agent.runtime.compactions) == (3, 2)


@pytest.mark.asyncio
async def test_a_resume_adds_its_counts_to_those_already_kept(tmp_path: Path) -> None:
    journal = RecordingJournal()
    journal.append(
        ContextClear(system_prompt="S"),
        UserMessage(content="one"),
        ContextClear(system_prompt="S", history=(UserMessage(content="gist"),)),
    )
    _, agent = _agent(tmp_path, journal=journal)
    agent.runtime.turns = 10
    agent.runtime.compactions = 20

    async with agent:
        assert (agent.runtime.turns, agent.runtime.compactions) == (11, 21)


@pytest.mark.asyncio
async def test_a_resume_counts_its_turns_off_the_loop(tmp_path: Path) -> None:
    """A long session's journal takes seconds to read; the loop must not wait on it."""
    journal = _Threaded()
    journal.append(ContextClear(system_prompt="S"), UserMessage(content="one"))
    _, agent = _agent(tmp_path, journal=journal)
    async with agent:
        assert agent.runtime.turns == 1

    assert journal.on_loop == [False]


class _Threaded(RecordingJournal):
    """A journal that notes whether each read of its history ran on the loop."""

    def __init__(self) -> None:
        super().__init__()
        self.on_loop: list[bool] = []

    @override
    def history(self, start: int = 0) -> Iterator[SessionRecord]:
        records = super().history(start)

        def read() -> Iterator[SessionRecord]:
            self.on_loop.append(threading.current_thread() is threading.main_thread())
            yield from records

        return read()


@pytest.mark.asyncio
async def test_a_journaled_session_s_history_is_its_journal_s(tmp_path: Path) -> None:
    journal = RecordingJournal()
    _, agent = _agent(tmp_path, reply("hi"), journal=journal)
    async with agent:
        _ = await agent.send("go")
        history = list(agent.session.history())
        later = list(agent.session.history(start=2))

    assert isinstance(history[0], ContextClear)
    assert history == list(journal.history())
    assert later == history[2:]


def test_a_window_s_directives_are_looked_for_once_until_something_moves(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, agent = _agent(tmp_path)
    session = _session(agent)
    looks: list[Path] = []
    real = Directives.found

    def found(
        self: Directives,
        directories: Sequence[Path],
        paths: Sequence[Path],
        *,
        given: set[str],
    ) -> tuple[str, set[str]]:
        looks.extend(directories)
        return real(self, directories, paths, given=given)

    monkeypatch.setattr(Directives, "found", found)
    (tmp_path / "sub").mkdir()
    # The window's start looked at the root with nothing seen.
    session.append(*_updated(session))
    agent.runtime.tool_context.cwd = tmp_path / "sub"
    session.append(*_updated(session))
    session.append(*_updated(session))

    assert looks == [tmp_path / "sub"]


def test_a_gate_kept_while_the_model_moves_is_not_stated_again(tmp_path: Path) -> None:
    (tmp_path / "sub").mkdir()
    _, agent = _agent(tmp_path, tools=[_Tool(name="a"), _Tool(name="b")])
    session = _session(agent)
    agent.allowed = frozenset({"b"})
    session.append(*_updated(session))
    agent.runtime.tool_context.cwd = tmp_path / "sub"
    session.append(*_updated(session))

    assert _updated(session) == []


def test_a_gate_on_every_tool_is_no_gate(tmp_path: Path) -> None:
    _, agent = _agent(tmp_path, tools=[_Tool(name="a"), _Tool(name="b")])
    session = _session(agent)
    agent.allowed = frozenset({"a", "b"})
    (first,) = _updated(session)
    session.append(first)
    agent.allowed = frozenset({"b"})
    session.append(*_updated(session))
    agent.allowed = None
    session.append(*_updated(session))

    assert isinstance(first, SessionContext)
    assert first.tools is None
    assert _updated(session) == []


def test_a_new_cutoff_states_the_environment_again(tmp_path: Path) -> None:
    _, agent = _agent(tmp_path)
    session = _session(agent)
    session.append(*_updated(session))
    agent.model = ScriptedProvider(capability=_capability("other", cutoff="May 2026"))[
        "other"
    ]

    (switched,) = _updated(session)

    assert isinstance(switched, SessionContext)
    assert switched.environment is not None
    assert switched.environment.endswith("Knowledge cutoff: May 2026.")


def test_a_setting_stated_with_no_time_is_stated_again(tmp_path: Path) -> None:
    _, agent = _agent(tmp_path)
    session = _session(agent)
    (turn,) = _updated(session)
    assert isinstance(turn, SessionContext)
    session.append(replace(turn, timestamp=None))

    (again,) = _updated(session)

    assert isinstance(again, SessionContext)
    assert again.text().startswith("Current time: ")


def test_a_tool_with_nothing_to_remind_says_nothing(tmp_path: Path) -> None:
    _, agent = _agent(tmp_path, tools=[_Reminding(name="Peers")])

    assert [u for u in _updated(_session(agent)) if isinstance(u, SystemMessage)] == []


def test_a_reminder_given_no_text_reads_as_none(tmp_path: Path) -> None:
    _, agent = _agent(tmp_path, tools=[_Reminding(name="Peers")])
    session = _session(agent)
    session.append(
        SystemMessage(subtype="reminder", content=None, extra={"tool": "Peers"}),
    )

    assert [u for u in _updated(session) if isinstance(u, SystemMessage)] == []


def test_each_tool_s_reminder_is_weighed_alone(tmp_path: Path) -> None:
    first = _Reminding(name="A", told="a")
    second = _Reminding(name="B", told="b")
    _, agent = _agent(tmp_path, tools=[first, second])
    session = _session(agent)
    session.append(*_updated(session))

    second.told = "b2"
    (told,) = _updated(session)

    assert isinstance(told, SystemMessage)
    assert told.content == "b2"


@pytest.mark.asyncio
async def test_every_record_the_agent_writes_is_timed(tmp_path: Path) -> None:
    rules = tmp_path / ".sagent" / "rules"
    rules.mkdir(parents=True)
    _ = (rules / "py.md").write_text("---\npaths: ['*.py']\n---\npy-rule\n")
    _ = (tmp_path / "a.py").write_text("x")
    (tmp_path / "elsewhere").mkdir()
    journal = RecordingJournal()
    reminding = _Reminding(name="Peers", told="peers: a")
    _, agent = _agent(tmp_path, reply("one"), journal=journal, tools=[reminding])
    async with agent:
        agent.runtime.tool_context.files.saw(tmp_path / "a.py")
        _ = await agent.send("go")
        agent.charge(TokenCost(request=0.5), label="kid")
        agent.runtime.tool_context.cwd = tmp_path / "elsewhere"
        await agent.session.clear()

    timed = (ContextClear, SystemMessage, TokenUsage, SessionContext)
    kinds = {type(r) for r in journal.history() if isinstance(r, timed)}
    assert kinds == set(timed)
    assert [
        r for r in journal.history() if isinstance(r, timed) and r.timestamp is None
    ] == []
    subtypes = {r.subtype for r in journal.history() if isinstance(r, SystemMessage)}
    assert subtypes == {"rules", "reminder"}
    (start,) = (
        r for r in journal.history() if isinstance(r, ContextClear) and r.history
    )
    (moved,) = start.history
    assert isinstance(moved, SystemMessage)
    assert moved.subtype == "moved"
    assert moved.timestamp is not None


@pytest.mark.parametrize(
    "splice",
    [
        ToolMessage(
            call_id="c1",
            state="done",
            stdout=("was a message",),
            result=UncategorizedToolResult(),
        ),
        UserMessage(content="was a result"),
    ],
    ids=["message-to-result", "result-to-message"],
)
def test_a_record_spliced_into_another_kind_writes_a_new_window(
    tmp_path: Path,
    splice: ToolMessage | UserMessage,
) -> None:
    journal = RecordingJournal()
    _, agent = _agent(tmp_path, journal=journal)
    session = _session(agent)
    session.resume()
    _ = agent.runtime.tape.append_history(reply(calls=[call("Echo", "c1")]))
    replaced = agent.runtime.tape.append_history(
        ToolMessage(
            call_id="c1",
            state="done",
            stdout=("out",),
            result=UncategorizedToolResult(),
        )
        if isinstance(splice, UserMessage)
        else UserMessage(content="go"),
    )
    session.persist()

    _ = agent.runtime.tape.append_splice(
        mask=(MaskRange(session_id="", lo=replaced.ordinal, hi=replaced.ordinal),),
        replacement=(splice,),
        strategy="edit",
        paired_externally=frozenset({"c1"}),
        discards_content=True,
    )
    session.persist()

    (window,) = _own(journal)
    assert isinstance(window, ContextClear)
    assert splice in window.history


def test_a_session_never_resumed_writes_all_it_holds(tmp_path: Path) -> None:
    journal = RecordingJournal()
    _, agent = _agent(tmp_path, journal=journal)
    session = _session(agent)
    agent.session.append(UserMessage(content="one"))

    session.persist()
    agent.session.append(UserMessage(content="two"))
    session.persist()

    assert [r.content for r in journal if isinstance(r, UserMessage)] == ["one", "two"]


def test_withdrawing_what_never_stood_is_harmless(tmp_path: Path) -> None:
    _, agent = _agent(tmp_path)

    agent.session.stand("never", None)

    assert agent.session.standing() == []


def test_a_reply_after_a_splice_in_one_pass_journals_what_it_cost(
    tmp_path: Path,
) -> None:
    journal = RecordingJournal()
    _, agent = _agent(tmp_path, journal=journal)
    session = _session(agent)
    session.resume()
    last = agent.runtime.tape.append_history(UserMessage(content="one"))
    session.persist()

    _ = agent.runtime.tape.append_splice(insert_after=last, strategy="note")
    _ = agent.runtime.tape.append_history(reply("noted", spend=TokenCost(response=0.5)))
    session.persist()

    usage = [r for r in journal if isinstance(r, TokenUsage)]
    assert [u.info["spend_usd"] for u in usage] == [0.5]


def test_a_splice_written_once_is_not_written_again(tmp_path: Path) -> None:
    journal = RecordingJournal()
    _, agent = _agent(tmp_path, journal=journal)
    session = _session(agent)
    session.resume()
    last = agent.runtime.tape.append_history(UserMessage(content="one"))
    _ = agent.runtime.tape.append_splice(insert_after=last, strategy="note")
    _ = agent.runtime.tape.append_history(UserMessage(content="two"))
    session.persist()

    _ = agent.runtime.tape.append_history(UserMessage(content="three"))
    session.persist()

    contents = [r.content for r in journal.history() if isinstance(r, UserMessage)]
    assert contents == ["one", "two", "three"]


def test_the_default_prompt_is_the_asset_beside_the_agent_module() -> None:
    asset = Path(agent_module.__file__).parent / "assets" / "system_prompt.md"

    assert default_system_prompt() == asset.read_text(encoding="utf-8")


def test_the_default_prompt_reads_as_utf8_whatever_the_locale(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    latin1 = _Latin1()
    monkeypatch.setattr(Path, "read_text", latin1)

    _ = default_system_prompt()

    assert latin1.asked == {"system_prompt.md": "utf-8"}


@dataclass(slots=True, kw_only=True)
class _Latin1:
    """Read text as a latin-1 locale would, and note the encodings asked for."""

    asked: dict[str, str | None] = field(default_factory=dict)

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
        self.asked[path.name] = encoding
        return path.read_bytes().decode(encoding or "latin-1")


def _updated(session: RuntimeSession) -> list[SessionContext | SystemMessage]:
    """Return what ``session`` restates next, each context as the record it puts in force."""
    return [
        u.context if isinstance(u, types.SessionContextUpdate) else u
        for u in session.updates()
    ]


if __name__ == "__main__":
    from sagent.lib.testing.runner import test_main

    test_main(__file__)
