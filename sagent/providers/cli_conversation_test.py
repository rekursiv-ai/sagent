"""Tests for what a CLI provider tells its CLI, and what a running CLI has heard."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, Mock, call

import pytest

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
from sagent.model.types import Response
from sagent.providers.cli_conversation import (
    Seen,
    answer_held,
    heard,
    prompt_line,
    tool_digest,
    transcript,
    unseen,
)
from sagent.tools.display import ToolDisplay
from sagent.tools.types import ToolOutput, ToolStreamingResult, whole_output


if TYPE_CHECKING:
    from collections.abc import Mapping

    from treekle import PlainTree

    from sagent.journal.types import SessionRecord
    from sagent.tools.types import ToolContext


_HELLO: tuple[UserMessage, ...] = (UserMessage(content="hello"),)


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
        ((_result("c1"), UserMessage(content="and this")), False),
    ],
    ids=["exact", "notes", "wrong-call", "missing", "duplicate", "new-message"],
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


@pytest.mark.asyncio
async def test_answer_held_answers_each_result_in_record_order() -> None:
    first = ToolCall(call_id="c1", name="Echo")
    second = ToolCall(call_id="c2", name="Echo")
    answered = AsyncMock()
    notes = await answer_held(
        (
            SystemMessage(content="note"),
            _result("c2"),
            SessionContext(cwd=Path("/work")),
            _result("c1"),
        ),
        held=(first, second),
        mount=Mock(answer=answered),
        cli="agy",
    )
    assert notes == (SystemMessage(content="note"), SessionContext(cwd=Path("/work")))
    assert answered.await_args_list == [
        call(second, _result("c2")),
        call(first, _result("c1")),
    ]


@pytest.mark.asyncio
async def test_answer_held_refuses_to_replay_a_call_no_longer_waiting() -> None:
    held = ToolCall(call_id="c1", name="Echo")
    with pytest.raises(RuntimeError, match="refusing to replay"):
        await answer_held(
            (_result("c1"),),
            held=(held,),
            mount=Mock(answer=AsyncMock(side_effect=TimeoutError)),
            cli="kiro-cli",
        )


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
