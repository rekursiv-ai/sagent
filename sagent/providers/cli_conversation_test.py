"""Tests for what a CLI provider tells its CLI, and what a running CLI has heard."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, override
from unittest.mock import AsyncMock, Mock

import asyncio

import mcp.types as mcp_types
import pytest

from sagent.agent.agent import Agent
from sagent.agent.agents_md import AgentsMdConfig
from sagent.journal.types import (
    AgentMessage,
    AssistantMessage,
    Attachment,
    ContextClear,
    SessionContext,
    SystemMessage,
    Thinking,
    ToolCall,
    ToolMessage,
    UncategorizedToolResult,
    UserMessage,
)
from sagent.model import scripted
from sagent.model.cost import TokenCount
from sagent.model.exceptions import DisconnectedError
from sagent.model.types import Request, Response, TextChunk
from sagent.providers.amazon.cli import KiroCLI
from sagent.providers.cli_conversation import (
    Conversation,
    ConversationModel,
    Seen,
    Turn,
    answer_held,
    heard,
    line_object,
    prompt_line,
    tool_digest,
    transcript,
    unseen,
)
from sagent.providers.tool_server import McpMount
from sagent.providers.types import ToolMount
from sagent.tools.display import ToolDisplay
from sagent.tools.types import (
    Tool,
    ToolContext,
    ToolOutput,
    ToolStreamingResult,
    whole_output,
)


if TYPE_CHECKING:
    from asyncio.subprocess import Process
    from collections.abc import AsyncIterator, Mapping, Sequence

    from treekle import PlainTree

    from sagent.journal.types import SessionRecord


_HELLO: tuple[UserMessage, ...] = (UserMessage(content="hello"),)
_CALL = ToolCall(call_id="c1", name="Echo", arguments={"text": "x"})


def _seen(*records: AssistantMessage | ToolCall) -> Seen:
    return heard(
        None,
        _HELLO,
        response=Response(records=records, stop_reason="end_turn"),
        context_tokens=0,
    )


def test_a_fresh_cli_hears_the_whole_conversation_as_a_transcript() -> None:
    records = (
        ContextClear(summary="earlier", history=(UserMessage(content="before"),)),
        ContextClear(history=(UserMessage(content="kept"),)),
        AgentMessage(content="from a", sender="lead"),
        AgentMessage(content="anon"),
        Thinking(content="hmm"),
        AssistantMessage(content="ok"),
        ToolCall(call_id="c0", name="Echo", arguments={"text": "x"}),
        ToolMessage(
            call_id="c0",
            state="done",
            stdout=("x",),
            result=UncategorizedToolResult(),
        ),
        SessionContext(),
        SessionContext(cwd=Path("/w")),
        UserMessage(content="go"),
    )

    assert "\n\n".join(transcript(records, cli="agy")) == (
        "Summary of the conversation so far:\nearlier\n\n"
        "User: before\n\nUser: kept\n\nUser: [from lead]: from a\n\nUser: anon\n\n"
        "Assistant: ok\n\n"
        'Assistant called Echo as c0: {"text": "x"}\n\nc0 returned: x\n\n'
        "<system-reminder>\nWorking directory: /w\n</system-reminder>\n\n"
        "User: go"
    )


def test_the_next_turn_says_each_new_message_its_own_way() -> None:
    records = (
        AgentMessage(content="hi", sender="lead"),
        AgentMessage(content="plain"),
        SessionContext(),
        SessionContext(cwd=Path("/w")),
        SystemMessage(content="note"),
        UserMessage(content="go"),
    )

    assert [prompt_line(record, cli="agy") for record in records] == [
        "[from lead]: hi",
        "plain",
        "",
        "<system-reminder>\nWorking directory: /w\n</system-reminder>",
        "<system-reminder>\nnote\n</system-reminder>",
        "go",
    ]
    seen = _seen(AssistantMessage(content="one"))
    assert unseen((*seen.records, *records), seen=seen) == list(records)


def test_an_image_is_named_by_the_cli_that_cannot_send_it() -> None:
    image = Attachment(mime_descriptor="image/png", data=b"not sent")
    named = "[an image/png attachment, which kiro-cli cannot send]"
    person = UserMessage(content="look", attachments=(image,))
    signed = AgentMessage(sender="lead", content="see", attachments=(image,))
    assert transcript((person, signed), cli="kiro-cli") == [
        f"User: look\n{named}",
        f"User: [from lead]: see\n{named}",
    ]
    assert prompt_line(person, cli="kiro-cli") == f"look\n{named}"
    # A window's history names it the same way, summarized or not.
    for clear in (
        ContextClear(summary="gist", history=(person,)),
        ContextClear(history=(person,)),
    ):
        assert transcript((clear,), cli="kiro-cli")[-1] == f"User: look\n{named}"


@pytest.mark.parametrize(
    ("record", "line"),
    [
        (AgentMessage(sender="lead"), "[from lead]: "),
        (AgentMessage(), ""),
        (SystemMessage(), ""),
        (AssistantMessage(content="x"), ""),
    ],
)
def test_a_record_with_no_words_says_none(record: SessionRecord, line: str) -> None:
    assert prompt_line(record, cli="agy") == line


def test_a_person_who_is_not_the_session_s_user_is_named_as_an_agent_is() -> None:
    bob = UserMessage(sender="bob", content="hi")

    assert prompt_line(bob, cli="agy") == "[from user bob]: hi"
    assert transcript((bob, UserMessage(content="mine")), cli="agy") == [
        "User: [from user bob]: hi",
        "User: mine",
    ]


@pytest.mark.asyncio
async def test_a_split_call_answers_its_first_part_and_tells_the_rest() -> None:
    """Bash's rewrite splits one call into several; the CLI holds the one it made."""
    made = ToolCall(call_id="c1", name="Bash", arguments={"command": "ls a; ls b"})
    seen = _seen(AssistantMessage(content="ok"), made)
    parts = (
        ToolCall(call_id="c1", name="List", arguments={"path": "a"}),
        ToolCall(call_id="c1_1", name="List", arguments={"path": "b"}),
    )
    first, rest = _result("c1"), replace(_result("c1_1"), stdout=("b1",))
    records = (*_HELLO, AssistantMessage(content="ok"), *parts, first, rest)

    assert unseen(records, seen=seen) == [first, rest]
    answered = Mock()
    notes = answer_held((first, rest), held=seen.held, mount=Mock(answer=answered))
    answered.assert_called_once_with([(made, first)])
    assert notes == (rest,)
    assert prompt_line(rest, cli="x") == "c1_1 returned: b1"
    # Parts the CLI never made, with none of its own, are no reply of its.
    assert (
        unseen((*_HELLO, AssistantMessage(content="ok"), parts[1]), seen=seen) is None
    )


@pytest.mark.parametrize("held", [True, False], ids=["held", "idle"])
def test_a_late_result_of_a_call_no_longer_held_is_told_not_restarted(
    *,
    held: bool,
) -> None:
    """A detached call's news or result arrives after the CLI was answered for it."""
    seen = _seen(AssistantMessage(content="ok"), *((_CALL,) if held else ()))
    late = replace(_result("c0"), stdout=("finished",))
    now = (_result("c1"),) if held else (UserMessage(content="next"),)
    assert unseen((*seen.records, late, *now), seen=seen) == [late, *now]
    assert unseen((*seen.records, late), seen=seen) == (None if held else [late])


def test_a_history_it_never_said_cannot_continue() -> None:
    seen = _seen(AssistantMessage(content="one"))
    records = (
        *seen.records,
        AssistantMessage(content="put in"),
        UserMessage(content="again"),
    )
    assert unseen(records, seen=seen) is None
    # Nor a history rewritten under it, nor nothing new at all.
    assert unseen((UserMessage(content="other"),), seen=seen) is None
    assert unseen(seen.records, seen=seen) is None


def _result(call_id: str) -> ToolMessage:
    return ToolMessage(call_id=call_id, state="done", result=UncategorizedToolResult())


@pytest.mark.parametrize(
    ("additions", "accepted"),
    [
        ((_result("c1"),), True),
        (
            (
                SystemMessage(content="note"),
                _result("c1"),
                SessionContext(cwd=Path("/work")),
            ),
            True,
        ),
        ((_result("wrong"),), False),
        ((), False),
        ((_result("c1"), _result("c1")), False),
        # A late result the request tells as user text, or a message, waits too.
        ((_result("c1"), UserMessage(content="and this")), True),
        ((_result("c1"), AssistantMessage(content="put in")), False),
    ],
    ids=[
        "exact",
        "notes",
        "wrong-call",
        "missing",
        "duplicate",
        "new-message",
        "new-reply",
    ],
)
def test_a_held_turn_accepts_only_its_exact_results_and_notes(
    additions: tuple[SessionRecord, ...],
    accepted: bool,
) -> None:
    seen = _seen(ToolCall(call_id="c1", name="Echo"))
    assert seen.held == (ToolCall(call_id="c1", name="Echo"),)
    assert unseen((*seen.records, *additions), seen=seen) == (
        list(additions) if accepted else None
    )


_STAMPED = datetime(2026, 12, 9, tzinfo=UTC)


@pytest.mark.parametrize(
    ("restated", "accepted"),
    [
        ((AssistantMessage(content="ok"), replace(_CALL, timestamp=_STAMPED)), True),
        (
            (
                AssistantMessage(content="ok"),
                replace(_CALL, name="Read", arguments={"path": "x"}),
            ),
            True,
        ),
        ((AssistantMessage(content="edited"), _CALL), False),
        ((AssistantMessage(content="ok"), replace(_CALL, call_id="c1-2")), False),
        ((AssistantMessage(content="ok"),), False),
        ((_CALL, AssistantMessage(content="ok")), False),
    ],
    ids=[
        "stamped",
        "rewritten-call",
        "edited-text",
        "new-id",
        "call-gone",
        "reordered",
    ],
)
def test_a_held_turn_continues_only_while_its_reply_stays_in_place(
    restated: tuple[SessionRecord, ...],
    accepted: bool,
) -> None:
    """The runtime stamps and rewrites a call it records; the CLI holds the one it made."""
    seen = _seen(AssistantMessage(content="ok"), _CALL)
    result = _result("c1")
    assert unseen((*_HELLO, *restated, result), seen=seen) == (
        [result] if accepted else None
    )


def test_signed_reasoning_the_runtime_digests_continues() -> None:
    signed = Thinking(content="hmm", encrypted="sig")
    seen = heard(
        None,
        _HELLO,
        response=Response(records=(signed, _CALL), stop_reason="tool_use"),
        context_tokens=0,
    )
    digested = (replace(signed, prefix_digest="h:c"), _CALL)
    assert unseen((*_HELLO, *digested, _result("c1")), seen=seen) == [_result("c1")]
    rewritten = (replace(signed, content="other"), _CALL)
    assert unseen((*_HELLO, *rewritten, _result("c1")), seen=seen) is None
    # The same words, said as the other kind, are a rewrite either way round.
    spoken = (AssistantMessage(content="hmm"), _CALL)
    assert unseen((*_HELLO, *spoken, _result("c1")), seen=seen) is None
    said_aloud = _seen(*spoken)
    assert unseen((*_HELLO, *digested, _result("c1")), seen=said_aloud) is None


@pytest.mark.asyncio
async def test_a_cli_continues_every_request_a_real_agent_sends(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Each request extends the last, as a running CLI that made the calls heard it."""
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path))
    replies = (
        scripted.reply(calls=[scripted.call("Echo", "c1", text="a")]),
        scripted.reply("checking", calls=[scripted.call("Echo", "c2", text="b")]),
        scripted.reply("done"),
        scripted.reply("again"),
    )
    provider = scripted.ScriptedProvider(replies=replies)
    async with Agent(
        model=provider["scripted"],
        tools=[_Echo()],
        tool_context=ToolContext(cwd=tmp_path),
        system_prompt="S",
        agents_md=AgentsMdConfig(
            system_dir=tmp_path / "system",
            user_dir=tmp_path / "user",
        ),
    ) as agent:
        assert await agent.send("go") == "done"
        assert await agent.send("more") == "again"

    seen: Seen | None = None
    continued: list[bool] = []
    for request, response in zip(provider.requests, replies, strict=True):
        if seen is not None:
            continued.append(unseen(request.records, seen=seen) is not None)
        seen = heard(seen, request.records, response=response, context_tokens=0)
    assert continued == [True, True, True]


def test_answer_held_answers_each_result_in_record_order() -> None:
    first = ToolCall(call_id="c1", name="Echo")
    second = ToolCall(call_id="c2", name="Echo")
    answered = Mock()
    notes = answer_held(
        (
            SystemMessage(content="note"),
            _result("c2"),
            SessionContext(cwd=Path("/work")),
            _result("c1"),
            UserMessage(content="also"),
            AssistantMessage(content="never told"),
        ),
        held=(first, second),
        mount=Mock(answer=answered),
    )
    assert notes == (
        SystemMessage(content="note"),
        SessionContext(cwd=Path("/work")),
        UserMessage(content="also"),
    )
    answered.assert_called_once_with([(second, _result("c2")), (first, _result("c1"))])


@pytest.mark.asyncio
async def test_answer_held_answers_a_cli_that_sends_its_calls_one_at_a_time() -> None:
    # Claude sends a reply's calls in call order, each once the one before is
    # answered, while the runtime records results in the order they finish.
    mount = McpMount("http://127.0.0.1:9/token")
    calls = tuple(
        ToolCall(call_id=f"c{n}", name="Echo", arguments={"text": f"{n}"})
        for n in range(3)
    )

    async def one_at_a_time() -> list[str]:
        replies = [
            await mount.hold("Echo", arguments=dict(made.arguments)) for made in calls
        ]
        return [
            block.text
            for reply in replies
            for block in reply.content
            if isinstance(block, mcp_types.TextContent)
        ]

    cli = asyncio.create_task(one_at_a_time())
    finished = tuple(
        ToolMessage(
            call_id=call_id,
            state="done",
            stdout=(call_id,),
            result=UncategorizedToolResult(),
        )
        for call_id in ("c2", "c0", "c1")
    )
    answer_held(finished, held=calls, mount=mount)
    async with asyncio.timeout(1.0):
        assert await cli == ["c0", "c1", "c2"]


def test_a_cli_counts_each_turn_it_finishes() -> None:
    said = Response(records=(AssistantMessage(content="x"),), stop_reason="end_turn")
    calling = replace(said, records=(ToolCall(call_id="c", name="Echo"),))

    seen: Seen | None = None
    turns: list[int] = []
    for response in (said, calling, said, said):
        seen = heard(seen, _HELLO, response=response, context_tokens=7)
        turns.append(seen.turns)

    # A reply that stops at calls goes on in the next stream: it finishes no turn.
    assert turns == [1, 1, 2, 3]
    assert seen is not None
    assert seen.context_tokens == 7


def test_a_tool_schema_changes_the_digest() -> None:
    original = _Echo()
    wider = _Echo(schema=MappingProxyType({"type": "object"}))

    assert tool_digest((original,)) == tool_digest((_Echo(),))
    assert tool_digest((original,)) != tool_digest((wider,))


def test_turn_accumulates_and_costs_a_reply() -> None:
    capability = KiroCLI.models()["ergo-1.0"]
    call = ToolCall(call_id="c1", name="Echo")
    empty = Turn().response(capability=capability)
    full = Turn(
        text=["one", " two"],
        calls=[call],
        tokens=TokenCount(request=1),
        served="served",
        unreported=("request",),
    ).response(capability=capability)

    assert empty.records == ()
    assert empty.stop_reason == "end_turn"
    assert full.records == (AssistantMessage(content="one two"), call)
    assert full.stop_reason == "tool_use"
    assert full.model == "served"
    assert full.unreported == ("request",)


def test_line_object_accepts_only_json_objects() -> None:
    assert line_object(b'{"x": 1}') == {"x": 1}
    assert line_object(b"warning") == {}
    assert line_object(b"[1]") == {}


@pytest.mark.asyncio
async def test_conversation_tracks_its_history_and_pending_notes() -> None:
    session = _conversation()
    call = ToolCall(call_id="c1", name="Echo")
    session.saw(
        _HELLO,
        response=Response(records=(call,), stop_reason="tool_use"),
        context_tokens=7,
    )

    assert session.home == Path("/nowhere")
    assert session.held == (call,)
    assert session.seen.context_tokens == 7
    assert session.unseen(session.seen.records, started_with=("other",)) is None
    assert session.unseen(session.seen.records, started_with=()) is None
    session.pending = (SystemMessage(content="remember"),)
    assert session.unseen(session.seen.records, started_with=()) == []
    stamped = (*_HELLO, replace(call, timestamp=_STAMPED))
    assert session.unseen(stamped, started_with=()) == []
    assert session.unseen(_HELLO, started_with=()) is None
    session.pending = ()
    result = ToolMessage(call_id="c1", state="done", result=UncategorizedToolResult())
    assert session.unseen((*session.seen.records, result), started_with=()) == [result]
    await session.cancel()


@pytest.mark.asyncio
async def test_conversation_reads_objects_warnings_and_eof() -> None:
    stdout = asyncio.StreamReader()
    session = _conversation(stdout)
    stdout.feed_data(b'warning\n{"x": 1}\n')
    assert await session._next() == {}
    assert await session._next() == {"x": 1}
    stdout.feed_eof()
    with pytest.raises(DisconnectedError, match="fake stdout closed"):
        await session._next()


@pytest.mark.asyncio
async def test_a_line_whose_read_was_waited_on_elsewhere_is_read_once() -> None:
    stdout = asyncio.StreamReader()
    session = _conversation(stdout)
    line = session._reading()
    assert session._reading() is line
    stdout.feed_data(b'{"x": 1}\n')
    async with asyncio.timeout(1.0):
        _ = await asyncio.wait({line})
        assert await session._next() == {"x": 1}
    assert session._line is None
    session.close()


@pytest.mark.asyncio
async def test_closing_a_conversation_stops_its_read() -> None:
    session = _conversation()
    line = session._reading()
    session.close()
    with pytest.raises(asyncio.CancelledError):
        await line


@pytest.mark.asyncio
async def test_conversation_quiet_is_a_disconnect(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session = _conversation()
    waited = AsyncMock(return_value=(set(), set()))
    monkeypatch.setattr(asyncio, "wait", waited)
    with pytest.raises(DisconnectedError, match="fake went quiet"):
        await session._next()


@pytest.mark.asyncio
async def test_model_settings_and_shutdown() -> None:
    model, _, mount, tool_server = _model()
    assert model.provider.section == "kiro-cli"
    assert model.capability.model_id == "ergo-1.0"
    assert model.settings.thinking_effort == "none"
    assert model.cli == "fake"
    assert isinstance(model._turn(), Turn)
    model.settings = model.settings
    with pytest.raises(ValueError, match="thinking_effort"):
        model.settings = replace(model.settings, thinking_effort="high")

    model._mount = mount
    await model.aclose()
    assert model.stopped == 1
    assert tool_server.unmounted == [mount]

    other, _, _, other_server = _model()
    await other.aclose()
    assert other.stopped == 1
    assert other_server.unmounted == []


@pytest.mark.asyncio
async def test_model_starts_and_reuses_one_mount() -> None:
    model, fresh, mount, _ = _model()
    request = Request(system=("rules",), records=_HELLO)

    events = [event async for event in model._stream(request)]

    assert events[0] == TextChunk(text="reply")
    assert isinstance(events[-1], Response)
    assert model.started == [("rules", tool_digest(()), "fake", "none")]
    assert mount.offered == [()]
    assert fresh.seen.context_tokens == 17
    assert await model._mounted() is mount


@pytest.mark.asyncio
async def test_model_continues_with_pending_notes_and_held_results() -> None:
    model, old, mount, _ = _model()
    request = Request(records=_HELLO)
    old.started_with = model._started_with(request)
    old.saw(
        _HELLO,
        response=Response(
            records=(AssistantMessage(content="one"),),
            stop_reason="end_turn",
        ),
        context_tokens=1,
    )
    old.pending = (SystemMessage(content="remember"),)
    model._session = old
    records = (*old.seen.records, UserMessage(content="next"))

    _ = [event async for event in model._stream(replace(request, records=records))]

    assert old.prompts == ["<system-reminder>\nremember\n</system-reminder>\n\nnext"]

    held = ToolCall(call_id="c1", name="Echo")
    old.saw(
        records,
        response=Response(records=(held,), stop_reason="tool_use"),
        context_tokens=1,
    )
    result = ToolMessage(call_id="c1", state="done", result=UncategorizedToolResult())
    _ = [
        event
        async for event in model._stream(
            replace(request, records=(*old.seen.records, result)),
        )
    ]
    assert mount.answered == [(held, result)]


@pytest.mark.asyncio
async def test_model_restarts_for_changed_history_and_a_worn_session() -> None:
    model, old, _, _ = _model()
    old.started_with = ("other",)
    old.saw(
        _HELLO,
        response=Response(
            records=(AssistantMessage(content="one"),),
            stop_reason="end_turn",
        ),
        context_tokens=1,
    )
    model._session = old
    _ = [event async for event in model._stream(Request(records=_HELLO))]
    assert model.started

    worn, old_worn, _, _ = _model()
    request = Request(records=_HELLO)
    old_worn.started_with = worn._started_with(request)
    old_worn._seen = Seen(records=_HELLO, said=0, held=(), turns=100, context_tokens=0)
    worn._session = old_worn
    _ = [event async for event in worn._stream(request)]
    assert worn.started


@pytest.mark.asyncio
async def test_model_stops_a_failed_turn() -> None:
    model, old, _, _ = _model()
    request = Request(records=_HELLO)
    old.started_with = model._started_with(request)
    old.saw(
        _HELLO,
        response=Response(
            records=(AssistantMessage(content="one"),),
            stop_reason="end_turn",
        ),
        context_tokens=1,
    )
    old.error = RuntimeError("broken")
    model._session = old

    with pytest.raises(RuntimeError, match="broken"):
        _ = [
            event
            async for event in model._stream(
                replace(
                    request,
                    records=(*old.seen.records, UserMessage(content="next")),
                ),
            )
        ]
    assert model.stopped == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("turns", "context", "expected"),
    [(99, 0, False), (100, 0, True), (0, 500, False), (0, 501, True)],
)
async def test_model_retires_a_session_at_its_limits(
    turns: int,
    context: int,
    expected: bool,
) -> None:
    model, session, _, _ = _model()
    model._capability = replace(
        model.capability,
        limits=replace(model.capability.limits, max_request_tokens=1_000),
    )
    session._seen = Seen(
        records=(),
        said=0,
        held=(),
        turns=turns,
        context_tokens=context,
    )
    assert model._worn(session) is expected


def _conversation(stdout: asyncio.StreamReader | None = None) -> _ProcessConversation:
    return _ProcessConversation(
        Mock(stdout=stdout or asyncio.StreamReader(), returncode=0),
        home=Path("/nowhere"),
        cli="fake",
        started_with=(),
        quiet_sec=0.001,
    )


class _ProcessConversation(Conversation):
    def __init__(
        self,
        process: Process,
        *,
        home: Path,
        cli: str,
        started_with: tuple[str, ...],
        quiet_sec: float,
    ) -> None:
        super().__init__(
            process,
            home=home,
            cli=cli,
            started_with=started_with,
            quiet_sec=quiet_sec,
        )
        self.prompts: list[str] = []
        self.error: RuntimeError | None = None

    @override
    async def cancel(self) -> None:
        return None

    @override
    async def prompt(self, text: str) -> None:
        self.prompts.append(text)

    @override
    async def read(self, turn: Turn, *, mount: ToolMount) -> AsyncIterator[TextChunk]:
        del mount
        if self.error is not None:
            raise self.error
        turn.text.append("reply")
        yield TextChunk(text="reply")


class _Model(ConversationModel[KiroCLI]):
    cli = "fake"

    def __init__(self, provider: KiroCLI, fresh: _ProcessConversation) -> None:
        capability, settings = provider.models().resolve("ergo-1.0")
        super().__init__(provider=provider, capability=capability, settings=settings)
        self.fresh = fresh
        self.started: list[tuple[str, ...]] = []
        self.stopped = 0

    @override
    async def count(self, request: Request) -> int:
        del request
        return 17

    @override
    def _model_id(self) -> str:
        return "fake"

    @override
    async def _start(
        self,
        request: Request,
        *,
        started_with: tuple[str, ...],
    ) -> _ProcessConversation:
        del request
        self.started.append(started_with)
        self._session = self.fresh
        return self.fresh

    @override
    async def _stop(self) -> None:
        self.stopped += 1
        self._session = None


@dataclass(slots=True, kw_only=True)
class _Mount:
    offered: list[tuple[Tool, ...]] = field(default_factory=list[tuple["Tool", ...]])
    answered: list[tuple[ToolCall, ToolMessage]] = field(
        default_factory=list[tuple[ToolCall, ToolMessage]],
    )
    cancelled: int = 0
    url: str = "http://127.0.0.1:9/mount-token"

    def offer(self, tools: Sequence[Tool]) -> None:
        self.offered.append(tuple(tools))

    async def called(self) -> ToolCall:
        raise AssertionError("not used")

    def answer(self, answers: Sequence[tuple[ToolCall, ToolMessage]]) -> None:
        self.answered.extend(answers)

    def cancel(self) -> None:
        self.cancelled += 1


@dataclass(slots=True, kw_only=True)
class _ToolServer:
    mounted: _Mount
    unmounted: list[ToolMount] = field(default_factory=list[ToolMount])

    async def mount(self) -> _Mount:
        return self.mounted

    async def unmount(self, mount: ToolMount) -> None:
        self.unmounted.append(mount)


def _model() -> tuple[_Model, _ProcessConversation, _Mount, _ToolServer]:
    mount = _Mount()
    tool_server = _ToolServer(mounted=mount)
    fresh = _conversation()
    model = _Model(KiroCLI(resources=Mock(tool_server=tool_server)), fresh)
    return model, fresh, mount, tool_server


class _Echo:
    """A tool the model may call; the caller, not the CLI, would run it."""

    def __init__(self, *, schema: Mapping[str, PlainTree] | None = None) -> None:
        self.name = "Echo"
        self.description = "Say the text back."
        self.schema: Mapping[str, PlainTree] = schema or MappingProxyType(
            {"type": "object", "properties": {"text": {"type": "string"}}},
        )
        self.display = ToolDisplay()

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
        return ToolOutput(result=UncategorizedToolResult())


if __name__ == "__main__":
    from sagent.lib.testing.runner import test_main

    test_main(__file__)
