"""Tests for Amazon's models through ``kiro-cli acp``, over a fake ACP process."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path
from types import MappingProxyType, SimpleNamespace
from typing import TYPE_CHECKING, cast
from unittest.mock import AsyncMock, Mock, call

import asyncio
import os
import stat
import tempfile
import time

from treekle import PlainTree, json_dumps, json_loads

import mcp.types as mcp_types
import pytest
import pytest_asyncio

from sagent.journal.types import (
    AssistantMessage,
    Attachment,
    SystemMessage,
    ToolCall,
    ToolMessage,
    UncategorizedToolResult,
    UserMessage,
)
from sagent.lib.userdirs import cache_dir, data_dir
from sagent.model.cost import TokenCount
from sagent.model.exceptions import (
    AuthError,
    DisconnectedError,
    RateLimitedError,
    RefusedError,
)
from sagent.model.types import Request, Response, TextChunk
from sagent.providers.amazon import cli
from sagent.providers.amazon.cli import KiroCLI, KiroCLIModel
from sagent.providers.catalog import ModelCatalog
from sagent.providers.cli_conversation import Turn, answer_held, tool_digest
from sagent.providers.resources import SharedResources
from sagent.providers.tool_server import McpMount
from sagent.runtime import runtime
from sagent.tools.display import ToolDisplay
from sagent.tools.types import ToolOutput, ToolStreamingResult, whole_output


if TYPE_CHECKING:
    from asyncio.subprocess import Process
    from collections.abc import AsyncIterator, Awaitable, Mapping

    from sagent.providers.types import ToolMount
    from sagent.tools.types import ToolContext


_HELLO: tuple[UserMessage, ...] = (UserMessage(content="hello"),)


@pytest.fixture(autouse=True)
def private_temp(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Make every kiro home under ``tmp_path``, not the shared temp directory."""
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))


@dataclass(slots=True, kw_only=True)
class _Pipe:
    """A process's stdin as a list of the JSON lines written to it."""

    sent: list[dict[str, object]] = field(default_factory=list[dict[str, object]])

    def write(self, data: bytes) -> None:
        self.sent.extend(
            json_loads(line, dict[str, object]) for line in data.splitlines() if line
        )

    async def drain(self) -> None:
        return None


@pytest_asyncio.fixture
async def kiro(
    tmp_path: Path,
) -> AsyncIterator[tuple[cli._Kiro, asyncio.StreamReader, _Pipe]]:
    stdout = asyncio.StreamReader()
    stdin = _Pipe()
    session = cli._Kiro(
        _process(stdin=stdin, stdout=stdout),
        home=tmp_path,
        started_with=(),
        quiet_sec=KiroCLIModel.quiet_sec,
    )
    session.session_id = "s1"
    try:
        yield session, stdout, stdin
    finally:
        tasks: list[Awaitable[object]] = [t for t in (session._line,) if t is not None]
        session.close()
        await asyncio.gather(*tasks, return_exceptions=True)


def _process(
    *,
    stdin: _Pipe,
    stdout: asyncio.StreamReader,
    returncode: int | None = None,
) -> Process:
    """Return a stand-in process whose pipes pass ``_Kiro``'s checks."""
    # ``_Kiro`` asserts its pipes' types; ``spec`` makes the fakes pass.
    writer = Mock(spec=asyncio.StreamWriter, write=stdin.write, drain=stdin.drain)
    return cast("Process", Mock(stdin=writer, stdout=stdout, returncode=returncode))


def _feed(stdout: asyncio.StreamReader, *messages: Mapping[str, object]) -> None:
    stdout.feed_data("".join(json_dumps(m) + "\n" for m in messages).encode())


def _update(kind: str, **fields: object) -> dict[str, object]:
    return {
        "jsonrpc": "2.0",
        "method": "session/update",
        "params": {"sessionId": "s1", "update": {"sessionUpdate": kind, **fields}},
    }


def _text(text: str) -> dict[str, object]:
    return _update("agent_message_chunk", content={"type": "text", "text": text})


def _completed(*, usage: float | None = None) -> dict[str, object]:
    """Return a ``turn_completion`` reporting ``usage`` credits, as Kiro 3.8.2 does."""
    summaries: list[dict[str, object]] = (
        [] if usage is None else [{"unit": "credit", "usage": usage}]
    )
    meta = {"kind": "turn_completion", "promptTurnSummaries": summaries}
    return _update("session_info_update", _meta={"kiro": meta})


def _announced(call_id: str, *, text: str) -> dict[str, object]:
    """Return Kiro's note of a call of our Echo, as kiro-cli 3.10.0 writes it."""
    return _update(
        "tool_call",
        toolCallId=call_id,
        title="@sagent/Echo",
        status="pending",
        rawInput={"text": text},
        _meta={"kiro": {"serverName": "sagent", "toolOrigin": "client"}},
    )


def _reply_ended() -> dict[str, object]:
    """Return the ``context_usage`` note Kiro writes once a model reply has ended."""
    return _update(
        "session_info_update",
        _meta={"kiro": {"kind": "context_usage", "usagePercentage": 0.5}},
    )


def _answered(asked: int, stop: str = "end_turn") -> dict[str, object]:
    return {"jsonrpc": "2.0", "id": asked, "result": {"stopReason": stop}}


async def _turn(
    session: cli._Kiro,
    *,
    mount: object = None,
) -> tuple[list[TextChunk], Turn]:
    turn = Turn()
    chunks = [
        c async for c in session.read(turn, mount=cast("ToolMount", mount or Mock()))
    ]
    return chunks, turn


@pytest.mark.asyncio
async def test_a_turn_streams_its_text_and_takes_its_usage_and_served_model(
    kiro: tuple[cli._Kiro, asyncio.StreamReader, _Pipe],
) -> None:
    session, stdout, stdin = kiro
    session.served = "ergo-1.0-20261201"
    await session.prompt("hi")
    assert stdin.sent == [
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "session/prompt",
            "params": {"sessionId": "s1", "prompt": [{"type": "text", "text": "hi"}]},
        },
    ]
    _feed(
        stdout,
        _text("good "),
        _update(
            "config_option_update",
            configOptions=[{"id": "model", "currentValue": "ergo-1.0-b"}],
        ),
        _text("day"),
        _completed(usage=0.5),
        _answered(3),
    )
    chunks, turn = await _turn(session)

    assert chunks == [TextChunk(text="good "), TextChunk(text="day")]
    response = turn.response(capability=KiroCLI.models()["ergo-1.0"])
    assert response.records == (AssistantMessage(content="good day"),)
    assert response.stop_reason == "end_turn"
    assert response.tokens == TokenCount()
    assert response.unreported == ("request", "response", "cache_write", "cache_read")
    assert response.credits == 0.5
    assert response.model == "ergo-1.0-b"
    assert response.spend.total == pytest.approx(0.5 * 0.04)


@pytest.mark.parametrize(
    "update",
    [
        {},
        {"configOptions": [{"id": "mode", "currentValue": "sagent"}]},
        {"configOptions": [{"id": "model", "currentValue": ""}]},
    ],
    ids=["no-options", "no-model", "blank-model"],
)
@pytest.mark.asyncio
async def test_an_update_that_names_no_model_keeps_the_one_served(
    kiro: tuple[cli._Kiro, asyncio.StreamReader, _Pipe],
    update: dict[str, object],
) -> None:
    session, _, _ = kiro
    session.served = "amazon-ergo"
    session._served(update)
    assert session.served == "amazon-ergo"


@pytest.mark.asyncio
async def test_a_credit_summary_is_a_charge_not_a_token_count(
    kiro: tuple[cli._Kiro, asyncio.StreamReader, _Pipe],
) -> None:
    session, stdout, _ = kiro
    await session.prompt("hi")
    _feed(stdout, _text("x"), _completed(usage=0.25), _answered(3))
    _, turn = await _turn(session)
    response = turn.response(capability=KiroCLI.models()["ergo-1.0"])
    assert response.tokens == TokenCount()
    assert response.credits == 0.25
    assert response.unreported == ("request", "response", "cache_write", "cache_read")
    assert response.model == ""


@pytest.mark.asyncio
async def test_a_turn_with_no_completion_reports_no_usage(
    kiro: tuple[cli._Kiro, asyncio.StreamReader, _Pipe],
) -> None:
    session, stdout, _ = kiro
    assert session._prompt_id is None
    await session.prompt("hi")
    _feed(stdout, _answered(3))
    _, turn = await _turn(session)
    response = turn.response(capability=KiroCLI.models()["ergo-1.0"])
    assert response.unreported == ("request", "response", "cache_write", "cache_read")
    assert response.credits is None


@pytest.mark.asyncio
async def test_a_summary_that_names_no_credit_is_not_a_charge(
    kiro: tuple[cli._Kiro, asyncio.StreamReader, _Pipe],
) -> None:
    session, stdout, _ = kiro
    await session.prompt("hi")
    summaries: list[dict[str, object]] = [
        {"unit": "token", "usage": 3},
        {"unit": "credit", "usage": "x"},
        {"unit": "credit", "usage": True},
    ]
    _feed(
        stdout,
        _text("x"),
        _update(
            "session_info_update",
            _meta={
                "kiro": {"kind": "turn_completion", "promptTurnSummaries": summaries},
            },
        ),
        _answered(3),
    )
    _, turn = await _turn(session)
    response = turn.response(capability=KiroCLI.models()["ergo-1.0"])
    assert response.credits is None
    assert response.spend.total == 0.0


@pytest.mark.asyncio
async def test_a_call_holds_the_turn_until_its_result_continues_it(
    kiro: tuple[cli._Kiro, asyncio.StreamReader, _Pipe],
) -> None:
    session, stdout, _ = kiro
    call = ToolCall(call_id="c1", name="Echo", arguments={"text": "x"})
    answered = Mock()
    mount = Mock(answer=answered)
    session.served = "amazon-ergo"
    await session.prompt("hi")
    _feed(stdout, _text("calling"), _announced("c1", text="x"), _reply_ended())
    async with asyncio.timeout(1.0):
        chunks, turn = await _turn(session, mount=mount)
    assert chunks == [TextChunk(text="calling")]
    held = turn.response(capability=KiroCLI.models()["ergo-1.0"])
    assert held.records == (AssistantMessage(content="calling"), call)
    assert held.stop_reason == "tool_use"
    assert held.model == "amazon-ergo"
    session.saw(_HELLO, response=held, context_tokens=1)
    assert session.held == (call,)

    result = ToolMessage(
        call_id="c1",
        state="done",
        stdout=("x",),
        result=UncategorizedToolResult(),
    )
    answer_held((result,), held=(call,), mount=mount)
    answered.assert_called_once_with([(call, result)])
    # The same prompt goes on: its answer settles the turn the call held.
    _feed(stdout, _text("done"), _completed(usage=0.25), _answered(3))
    chunks, turn = await _turn(session, mount=mount)
    assert chunks == [TextChunk(text="done")]
    assert (
        turn.response(capability=KiroCLI.models()["ergo-1.0"]).stop_reason == "end_turn"
    )


@pytest.mark.asyncio
async def test_a_reply_s_parallel_calls_are_all_held_before_the_turn_yields(
    kiro: tuple[cli._Kiro, asyncio.StreamReader, _Pipe],
) -> None:
    """Kiro waits on every call of a reply; one returned alone would leave it waiting.

    Its requests may reach our server after the reply ends and after the results
    are given, in any order; each still takes its own call's result.
    """
    session, stdout, _ = kiro
    mount = McpMount("http://127.0.0.1:9/mount")
    await session.prompt("hi")
    _feed(stdout, *(_announced(f"c{n}", text=str(n)) for n in range(3)), _reply_ended())
    async with asyncio.timeout(1.0):
        chunks, turn = await _turn(session, mount=mount)
        assert chunks == []
        assert turn.calls == [
            ToolCall(call_id=f"c{n}", name="Echo", arguments={"text": str(n)})
            for n in range(3)
        ]
        results = [
            ToolMessage(
                call_id=call.call_id,
                state="done",
                stdout=(f"echo {call.arguments['text']}",),
                result=UncategorizedToolResult(),
            )
            for call in turn.calls
        ]
        answer_held(results, held=turn.calls, mount=mount)
        replies: list[str] = []
        for tool_call in reversed(turn.calls):
            (block,) = (await mount.hold("Echo", arguments=tool_call.arguments)).content
            assert isinstance(block, mcp_types.TextContent)
            replies.append(block.text)
        assert replies == ["echo 2", "echo 1", "echo 0"]


@pytest.mark.asyncio
async def test_a_late_call_still_pairs_with_its_announcement(
    kiro: tuple[cli._Kiro, asyncio.StreamReader, _Pipe],
) -> None:
    """A call reaching our server after the reply ends is the one Kiro announced."""
    session, stdout, _ = kiro
    mount = McpMount("http://127.0.0.1:9/mount")
    await session.prompt("hi")
    _feed(stdout, _announced("c1", text="x"), _reply_ended())
    async with asyncio.timeout(1.0):
        _, turn = await _turn(session, mount=mount)
        (call,) = turn.calls
        result = ToolMessage(
            call_id="c1",
            state="done",
            stdout=("x",),
            result=UncategorizedToolResult(),
        )
        holding = asyncio.create_task(mount.hold("Echo", arguments={"text": "x"}))
        await asyncio.sleep(0)
        assert answer_held((result,), held=(call,), mount=mount) == ()
        reply = await holding
    (block,) = reply.content
    assert isinstance(block, mcp_types.TextContent)
    assert block.text == "x"


@pytest.mark.asyncio
async def test_a_call_s_restated_arguments_stand_and_only_our_tools_are_calls(
    kiro: tuple[cli._Kiro, asyncio.StreamReader, _Pipe],
) -> None:
    session, stdout, _ = kiro
    await session.prompt("hi")
    _feed(
        stdout,
        # A note of the reply's size before it calls anything does not end it.
        _reply_ended(),
        _announced("c1", text="draft"),
        _update(
            "tool_call_update",
            toolCallId="c1",
            status="in_progress",
            rawInput={"text": "final"},
        ),
        _update("tool_call_update", toolCallId="c1", status="in_progress"),
        _update("tool_call", toolCallId="k1", title="read", rawInput={}),
        _update("tool_call", title="@sagent/Echo", rawInput={}),
        _update("tool_call_update", toolCallId="c9", title="@sagent/Echo"),
        _reply_ended(),
    )
    async with asyncio.timeout(1.0):
        _, turn = await _turn(session)
    assert turn.calls == [
        ToolCall(call_id="c1", name="Echo", arguments={"text": "final"}),
    ]


@pytest.mark.asyncio
async def test_kiro_s_own_requests_are_answered_never_left_waiting(
    kiro: tuple[cli._Kiro, asyncio.StreamReader, _Pipe],
) -> None:
    session, stdout, stdin = kiro
    await session.prompt("hi")
    options = [
        {"optionId": "reject", "kind": "reject_once"},
        {"optionId": "accept", "kind": "allow_once"},
    ]
    _feed(
        stdout,
        {
            "jsonrpc": "2.0",
            "id": 90,
            "method": "session/request_permission",
            "params": {"sessionId": "s1", "options": options},
        },
        {"jsonrpc": "2.0", "id": 91, "method": "_kiro/unknown", "params": {}},
        _answered(3),
    )
    await _turn(session)
    assert stdin.sent[1:] == [
        {
            "jsonrpc": "2.0",
            "id": 90,
            "result": {"outcome": {"outcome": "selected", "optionId": "accept"}},
        },
        {
            "jsonrpc": "2.0",
            "id": 91,
            "error": {"code": -32_601, "message": "_kiro/unknown is not supported"},
        },
    ]


@pytest.mark.asyncio
async def test_kiro_s_question_is_answered_by_keeping_on(
    kiro: tuple[cli._Kiro, asyncio.StreamReader, _Pipe],
) -> None:
    session, stdout, stdin = kiro
    await session.prompt("hi")
    # As kiro-cli 3.10.2 sends it (captured on sf-b, 2026-12-12): both allow_once.
    question = [
        {"optionId": "cancel", "name": "Cancel", "kind": "allow_once"},
        {"optionId": "keep-iterating", "name": "Keep Iterating", "kind": "allow_once"},
    ]
    _feed(
        stdout,
        {
            "jsonrpc": "2.0",
            "id": 92,
            "method": "session/request_permission",
            "params": {"sessionId": "s1", "options": question},
        },
        {
            "jsonrpc": "2.0",
            "id": 93,
            "method": "session/request_permission",
            "params": {
                "sessionId": "s1",
                "options": [{"optionId": "no", "kind": "reject_once"}],
            },
        },
        # An ask with no options at all is answered too, not left waiting.
        {
            "jsonrpc": "2.0",
            "id": 94,
            "method": "session/request_permission",
            "params": {"sessionId": "s1"},
        },
        _answered(3),
    )
    await _turn(session)
    assert stdin.sent[1:] == [
        {
            "jsonrpc": "2.0",
            "id": 92,
            "result": {
                "outcome": {"outcome": "selected", "optionId": "keep-iterating"},
            },
        },
        {"jsonrpc": "2.0", "id": 93, "result": {"outcome": {"outcome": "cancelled"}}},
        {"jsonrpc": "2.0", "id": 94, "result": {"outcome": {"outcome": "cancelled"}}},
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("message", "kind", "said"),
    [
        (
            {
                "jsonrpc": "2.0",
                "id": 3,
                "error": {
                    "code": -32_000,
                    "message": "slow",
                    "data": {"errorType": "ThrottlingException"},
                },
            },
            RateLimitedError,
            "slow",
        ),
        (
            {
                "jsonrpc": "2.0",
                "id": 3,
                "error": {
                    "code": -32_000,
                    "message": "x",
                    "data": {"retryErrorType": "THROTTLING"},
                },
            },
            RateLimitedError,
            "x",
        ),
        (
            {
                "jsonrpc": "2.0",
                "method": "_kiro/error/rate_limit",
                "params": {"message": "Too many requests"},
            },
            RateLimitedError,
            "Too many requests",
        ),
        (
            {
                "jsonrpc": "2.0",
                "id": 3,
                "error": {"code": -32_000, "message": "Authentication required"},
            },
            AuthError,
            "run `sagent login --provider kiro-cli`",
        ),
        (
            {
                "jsonrpc": "2.0",
                "id": 3,
                "error": {"code": -32_000, "message": "Please sign in"},
            },
            AuthError,
            "Please sign in; run `sagent login --provider kiro-cli`",
        ),
        (_answered(3, stop="refusal"), RefusedError, "the model refused"),
        (
            {"jsonrpc": "2.0", "id": 3, "error": {"code": -32_603, "message": "boom"}},
            RuntimeError,
            "kiro-cli: boom",
        ),
        (
            {"jsonrpc": "2.0", "id": 3, "error": {"code": -32_603}},
            RuntimeError,
            "kiro-cli: kiro-cli failed",
        ),
    ],
    ids=[
        "throttling",
        "retry-type",
        "notification",
        "auth",
        "sign-in",
        "refusal",
        "other",
        "no-message",
    ],
)
async def test_a_failed_turn_raises_what_kiro_says(
    kiro: tuple[cli._Kiro, asyncio.StreamReader, _Pipe],
    message: dict[str, object],
    kind: type[Exception],
    said: str,
) -> None:
    session, stdout, _ = kiro
    await session.prompt("hi")
    _feed(stdout, message)
    with pytest.raises(kind) as raised:
        await _turn(session)
    assert type(raised.value) is kind
    assert said in str(raised.value)


@pytest.mark.asyncio
async def test_a_throttling_note_carries_what_kiro_said(
    kiro: tuple[cli._Kiro, asyncio.StreamReader, _Pipe],
) -> None:
    session, stdout, _ = kiro
    await session.prompt("hi")
    _feed(
        stdout,
        {
            "jsonrpc": "2.0",
            "method": "_kiro/error/rate_limit",
            "params": {"message": "Too many requests"},
        },
    )
    with pytest.raises(RateLimitedError) as raised:
        await _turn(session)
    assert str(raised.value) == "Too many requests"


_CONFIG_ERROR = {
    "jsonrpc": "2.0",
    "method": "_kiro/customAgent/config_error",
    "params": {
        "path": "/h/.kiro/agents/sagent.md",
        "reasonCode": "invalid_config",
        "error": "AgentFileFormatError: No front matter found",
    },
}
_NOT_FOUND = {
    "jsonrpc": "2.0",
    "method": "_kiro/customAgent/not_found",
    "params": {"requestedAgent": "sagent", "fallbackAgent": "vibe"},
}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("note", "said"),
    [(_CONFIG_ERROR, "No front matter found"), (_NOT_FOUND, "fell back to vibe")],
    ids=["config-error", "not-found"],
)
async def test_a_turn_without_our_agent_fails_rather_than_running_kiro_s(
    kiro: tuple[cli._Kiro, asyncio.StreamReader, _Pipe],
    note: dict[str, object],
    said: str,
) -> None:
    """Measured on 3.8.2: a rejected agent runs as ``vibe``, its own tools, silently."""
    session, stdout, _ = kiro
    await session.prompt("hi")
    _feed(stdout, note, _text("ok"), _answered(3))
    with pytest.raises(RuntimeError, match=f"our agent did not load.*{said}"):
        await _turn(session)


@pytest.mark.asyncio
async def test_opening_a_session_without_our_agent_fails() -> None:
    stdout = asyncio.StreamReader()
    _feed(stdout, _CONFIG_ERROR, {"jsonrpc": "2.0", "id": 2, "result": {}})
    session = cli._Kiro(
        _process(stdin=_Pipe(), stdout=stdout),
        home=Path("/nowhere"),
        started_with=(),
        quiet_sec=1.0,
    )
    with pytest.raises(RuntimeError, match="our agent did not load"):
        await session._result("session/new", {}, asked=2)


@pytest.mark.asyncio
async def test_opening_a_session_without_an_id_fails() -> None:
    stdout = asyncio.StreamReader()
    _feed(
        stdout,
        {"jsonrpc": "2.0", "id": 1, "result": {"protocolVersion": 1}},
        {"jsonrpc": "2.0", "id": 2, "result": {}},
    )
    session = cli._Kiro(
        _process(stdin=_Pipe(), stdout=stdout),
        home=Path("/nowhere"),
        started_with=(),
        quiet_sec=1.0,
    )
    with pytest.raises(DisconnectedError) as raised:
        await session.open(cwd=Path("/nowhere"), model="amazon-ergo", tools=())
    assert str(raised.value) == "kiro-cli returned no sessionId."


@pytest.mark.asyncio
async def test_kiro_offers_our_tools_to_the_model_rather_than_deferring_them() -> None:
    """Measured on 3.10.0: V3 defers every MCP tool unless the client pins it.

    Deferred, the model sees only load_resource and tool_call; neither the
    agent's ``tools`` nor cli.json's ``toolSearch`` keys change that.
    """
    stdout = asyncio.StreamReader()
    stdin = _Pipe()
    _feed(
        stdout,
        {"jsonrpc": "2.0", "id": 1, "result": {"protocolVersion": 1}},
        {"jsonrpc": "2.0", "id": 2, "result": {"sessionId": "s1"}},
    )
    session = cli._Kiro(
        _process(stdin=stdin, stdout=stdout),
        home=Path("/nowhere"),
        started_with=(),
        quiet_sec=1.0,
    )
    await session.open(
        cwd=Path("/nowhere"),
        model="amazon-ergo",
        tools=("Read", "Edit"),
    )
    assert stdin.sent[0]["params"] == {
        "protocolVersion": 1,
        "clientCapabilities": {
            "_meta": {
                "kiro": {
                    "settings": {
                        "toolSearch": {
                            "enabled": False,
                            "neverDefer": ["sagent::Read", "sagent::Edit"],
                        },
                    },
                },
            },
        },
    }


@pytest.mark.asyncio
async def test_kiro_exiting_mid_turn_is_a_disconnect(
    kiro: tuple[cli._Kiro, asyncio.StreamReader, _Pipe],
) -> None:
    session, stdout, _ = kiro
    await session.prompt("hi")
    process = _process(stdin=_Pipe(), stdout=stdout, returncode=0)
    session.process = process
    stdout.feed_eof()
    with pytest.raises(DisconnectedError, match=r"^kiro-cli stdout closed before"):
        await _turn(session)


@pytest.mark.asyncio
async def test_kiro_quiet_too_long_is_a_disconnect(tmp_path: Path) -> None:
    session = cli._Kiro(
        _process(stdin=_Pipe(), stdout=asyncio.StreamReader()),
        home=tmp_path,
        started_with=(),
        quiet_sec=0.001,
    )
    try:
        with pytest.raises(DisconnectedError, match=r"quiet for 0\.001 seconds$"):
            await session._next()
    finally:
        line = session._line
        session.close()
        await asyncio.gather(
            *(t for t in (line,) if t is not None),
            return_exceptions=True,
        )


@pytest.mark.asyncio
async def test_kiro_s_silence_past_its_answer_bound_is_a_rate_limit(
    tmp_path: Path,
) -> None:
    """A throttled kiro-cli says nothing at all; the turn must not wait quiet_sec."""
    session = cli._Kiro(
        _process(stdin=_Pipe(), stdout=asyncio.StreamReader()),
        home=tmp_path,
        started_with=(),
        quiet_sec=1.0,
        answer_sec=0.01,
    )
    try:
        with pytest.raises(RateLimitedError, match=r"answered nothing within 0\.01"):
            _ = [chunk async for chunk in session.read(Turn(), mount=Mock())]
    finally:
        line = session._line
        session.close()
        await asyncio.gather(
            *(t for t in (line,) if t is not None),
            return_exceptions=True,
        )


@pytest.mark.asyncio
async def test_a_first_message_within_the_answer_bound_reads_normally(
    tmp_path: Path,
) -> None:
    stdout = asyncio.StreamReader()
    session = cli._Kiro(
        _process(stdin=_Pipe(), stdout=stdout),
        home=tmp_path,
        started_with=(),
        quiet_sec=1.0,
        answer_sec=0.01,
    )
    session.session_id = "s1"
    session._prompt_id = 3
    _feed(stdout, _text("hi"), _answered(3))

    chunks, _ = await _turn(session)

    assert chunks == [TextChunk(text="hi")]


@pytest.mark.asyncio
async def test_a_gap_after_the_first_message_uses_the_quiet_bound(
    tmp_path: Path,
) -> None:
    """Only the turn's first message has the answer bound; its gaps keep quiet_sec."""
    stdout = asyncio.StreamReader()
    session = cli._Kiro(
        _process(stdin=_Pipe(), stdout=stdout),
        home=tmp_path,
        started_with=(),
        quiet_sec=1.0,
        answer_sec=0.01,
    )
    session.session_id = "s1"
    session._prompt_id = 3
    _feed(stdout, _text("first"))
    try:
        stream = session.read(Turn(), mount=Mock())
        assert await anext(stream) == TextChunk(text="first")
        await asyncio.sleep(
            0.05,
        )  # house-ignore[sleep] -- Outlast answer_sec, stay inside quiet_sec.
        _feed(stdout, _answered(3))
        assert [chunk async for chunk in stream] == []
    finally:
        line = session._line
        session.close()
        await asyncio.gather(
            *(t for t in (line,) if t is not None),
            return_exceptions=True,
        )


def test_a_silent_kiro_call_is_detached_before_its_measured_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A 150-second silent call was abandoned; detach it at 100 seconds instead."""
    engine = runtime.Runtime(model=KiroCLI()["ergo-1.0"])
    watch = runtime._Watch(name="Bash", started=1_000.0)
    loop = _Loop()
    monkeypatch.setattr(time, "monotonic", lambda: 1_060.0)
    monkeypatch.setattr(asyncio, "get_running_loop", lambda: loop)
    engine._arm("c1", watch)
    assert loop.calls == [(40.0, engine._wake, ("c1", watch, True))]


@pytest.mark.asyncio
async def test_kiro_runs_as_our_agent_in_a_home_of_its_own(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real = tmp_path / "real"
    work = real / ".kiro-work"
    (work / "settings").mkdir(parents=True)
    (work / "agents").mkdir()
    (work / "identities").mkdir()
    (work / "xdg-data").mkdir()
    signed_in = work / ".local/share" / "kiro-cli" / "data.sqlite3"
    signed_in.parent.mkdir(parents=True)
    signed_in.write_text("login")
    (signed_in.parent / "bun").mkdir()
    monkeypatch.setenv("HOME", str(real))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "default-data"))
    monkeypatch.setenv("KIRO_API_KEY", "leak")
    monkeypatch.setenv("KIRO_HOME", "/elsewhere")
    stdout = asyncio.StreamReader()
    # Measured on 3.8.2: the model's option arrives as a note before the answer.
    _feed(
        stdout,
        {"jsonrpc": "2.0", "id": 1, "result": {"protocolVersion": 1}},
        _update(
            "config_option_update",
            configOptions=[
                {"id": "mode", "currentValue": "sagent"},
                {"id": "model", "currentValue": "ergo-served"},
            ],
        ),
        {"jsonrpc": "2.0", "id": 2, "result": {"sessionId": "s9"}},
    )
    stdin = _Pipe()
    process = _process(stdin=stdin, stdout=stdout)
    acquired = AsyncMock(return_value=process)
    released = AsyncMock()
    pool = Mock(acquire=acquired, release=released)
    mount = Mock(url="http://127.0.0.1:1/m", cancel=Mock())
    pools = Mock(return_value=pool)
    resources = Mock(
        process_pool=pools,
        tool_server=Mock(mount=AsyncMock(return_value=mount), unmount=AsyncMock()),
    )
    provider = KiroCLI(resources=resources, account="work")
    model = provider["ergo-1.0"]
    picture = Attachment(mime_descriptor="image/png", data=b"not sent")
    request = Request(
        system=("Be terse.", "Rules."),
        records=(*_HELLO, UserMessage(content="see", attachments=(picture,))),
        tools=(_Echo(),),
    )
    session = await model._start(request, started_with=("x",))
    home = session.home
    try:
        assert acquired.await_args is not None
        assert acquired.await_args.args == (
            [
                "/bin/sh",
                "-c",
                'cd "$0" && exec "$@"',
                str(home / "workdir"),
                "kiro-cli",
                "acp",
                "--agent-engine=v3",
            ],
        )
        env = cast("dict[str, str]", acquired.await_args.kwargs["env"])
        assert "KIRO_API_KEY" not in env
        assert env["HOME"] == str(home)
        assert env["USERPROFILE"] == str(home)
        assert session.started_with == ("x",)
        assert session._quiet_sec == model.quiet_sec
        assert provider.logins.default == real / ".kiro" / "settings"
        # Set, not inherited: the inherited one would be another account's.
        assert env["KIRO_HOME"] == str(home / ".kiro")
        # The sign-in lives under XDG_DATA_HOME, not KIRO_HOME (measured, 3.8.2).
        assert env["XDG_DATA_HOME"] == str(home / ".local" / "share")
        # One extracted runtime, shared across turns.
        assert env["KIRO_RUNTIME_DIR"] == str(cache_dir() / "kiro-cli")
        # Without it each session asks a second model for a title (kiro-cli 3.10.0).
        assert env["KIRO_DISABLE_SESSION_TITLE_LLM"] == "true"
        assert acquired.await_args.kwargs["prestart"] is False
        assert (session.session_id, session.served) == ("s9", "ergo-served")
        initialize, new, prompt = stdin.sent
        assert initialize["method"] == "initialize"
        assert initialize["params"] == {
            "protocolVersion": 1,
            "clientCapabilities": {
                "_meta": {
                    "kiro": {
                        "settings": {
                            "toolSearch": {
                                "enabled": False,
                                "neverDefer": ["sagent::Echo"],
                            },
                        },
                    },
                },
            },
        }
        assert new["method"] == "session/new"
        assert new["params"] == {
            "cwd": str(home / "workdir"),
            "mcpServers": [],
            "_meta": {
                # No effortLevel: Ergo offers none (kiro-cli 3.8.2 warns
                # "model 'amazon-ergo' offers no effort levels").
                "kiro": {"modeId": "sagent", "modelId": "amazon-ergo"},
            },
        }
        assert prompt["method"] == "session/prompt"
        assert prompt["params"] == {
            "sessionId": "s9",
            "prompt": [
                {
                    "type": "text",
                    "text": "User: hello\n\nUser: see\n"
                    "[an image/png attachment, which kiro-cli cannot send]",
                },
            ],
        }
        agents = home / ".kiro" / "agents"
        # One Markdown agent: its front matter the config, its body the prompt.
        _, front, body = (agents / "sagent.md").read_text().split("---\n")
        assert body == "\nBe terse.\n\nRules.\n"
        assert json_loads(front) == {
            "name": "sagent",
            "description": "Answers as sagent asks, with sagent's tools.",
            "tools": ["@sagent"],
            "includeMcpJson": False,
            "includePowers": False,
            "mcpServers": {"sagent": {"type": "http", "url": "http://127.0.0.1:1/m"}},
            "permissions": {
                "rules": [
                    {"capability": "mcp", "match": ["sagent/*"], "effect": "allow"},
                ],
            },
        }
        assert json_loads((home / ".kiro" / "settings" / "cli.json").read_text()) == {
            "chat.defaultAgent": "sagent",
            "chat.disableInheritingDefaultResources": True,
            "chat.enableKnowledge": False,
            "chat.enableCodeIntelligence": False,
            "chat.disableAutoCompaction": True,
            "telemetry.enabled": False,
            "codeWhisperer.shareCodeWhispererContentWithAWS": False,
        }
        # The work account's sign-in alone is linked into the data home; its
        # runtime is not, nor its own agents or settings into the Kiro home.
        data = home / ".local" / "share" / "kiro-cli"
        assert (data / "data.sqlite3").readlink() == signed_in
        assert sorted(p.name for p in data.iterdir()) == ["data.sqlite3"]
        assert (home / ".kiro" / "identities").readlink() == work / "identities"
        assert not (home / ".kiro" / "xdg-data").exists()
        assert not (home / ".kiro" / "settings").is_symlink()
        assert sorted(p.name for p in agents.iterdir()) == ["sagent.md"]
        for private in (home / "workdir", agents, home / ".kiro" / "settings"):
            assert stat.S_IMODE(private.stat().st_mode) == 0o700
        assert provider._started == {model}
    finally:
        await provider.aclose()
    released.assert_awaited_once_with(process)
    # Started and stopped in one pool: another would never release it.
    assert pools.call_args_list == [call("kiro-cli"), call("kiro-cli")]
    assert stdin.sent[-1] == {
        "jsonrpc": "2.0",
        "method": "session/cancel",
        "params": {"sessionId": "s9"},
    }
    assert not home.exists()


def test_a_home_with_no_login_links_none(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path / "real"))
    home = tmp_path / "home"
    home.mkdir()
    provider = KiroCLI()
    assert provider.kiro_home == tmp_path / "real" / ".kiro"
    # The default account signs in where kiro-cli login puts it: the real data home.
    assert provider.signed_in == data_dir() / "kiro-cli" / "data.sqlite3"
    cli._furnish(
        home,
        system=(),
        url="http://x",
        kiro_home=provider.kiro_home,
        signed_in=provider.signed_in,
    )
    assert sorted(p.name for p in (home / ".kiro").iterdir()) == ["agents", "settings"]
    assert not (home / ".local").exists()


def test_a_named_account_signs_in_beside_its_kiro_home(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    work = KiroCLI(account="rekursiv")
    assert work.kiro_home == tmp_path / ".kiro-rekursiv"
    assert work.signed_in == (
        tmp_path / ".kiro-rekursiv" / ".local/share" / "kiro-cli" / "data.sqlite3"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("headless", [False, True])
async def test_login_delegates_to_the_shared_account_store(
    monkeypatch: pytest.MonkeyPatch,
    headless: bool,
) -> None:
    signed = AsyncMock()
    monkeypatch.setattr("sagent.providers.amazon.cli.kiro_login.sign_in", signed)
    provider = KiroCLI(account="work")
    if headless:
        await provider.login(headless=True)
    else:
        await provider.login()
    signed.assert_awaited_once_with("work", headless=headless)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("account", "key"),
    [(None, "kiro-cli@default/ergo-1.0"), ("work", "kiro-cli@work/ergo-1.0")],
)
async def test_stream_is_paced_by_its_login_and_stops_a_failed_turn(
    monkeypatch: pytest.MonkeyPatch,
    account: str | None,
    key: str,
) -> None:
    async def read(turn: Turn, *, mount: ToolMount) -> AsyncIterator[TextChunk]:
        del turn, mount
        yield TextChunk(text="partial")
        raise RateLimitedError("slow")

    async def pace(
        operation: Callable[[], AsyncIterator[TextChunk | Response]],
        **kwargs: object,
    ) -> AsyncIterator[TextChunk | Response]:
        paced.append(kwargs)
        async for event in operation():
            yield event

    paced: list[dict[str, object]] = []
    gate = Mock()
    model = KiroCLI(resources=Mock(gate=gate), account=account)["ergo-1.0"]
    started = AsyncMock(return_value=Mock(read=read))
    stopped = AsyncMock()
    monkeypatch.setattr(model, "_start", started)
    monkeypatch.setattr(model, "_stop", stopped)
    monkeypatch.setattr(model, "_mounted", AsyncMock(return_value=Mock()))
    monkeypatch.setattr(cli, "retried", pace)
    request = Request(system=("rules",), records=_HELLO, tools=(_Echo(),))
    stream = model.stream(request)
    assert await anext(stream) == TextChunk(text="partial")
    with pytest.raises(RateLimitedError):
        await anext(stream)
    stopped.assert_awaited_once_with()
    started.assert_awaited_once_with(
        request,
        started_with=("rules", tool_digest(request.tools), "amazon-ergo", "none"),
    )
    assert paced == [{"gate": gate, "key": key, "retries": 0, "recheck_quota": False}]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("same", "worn", "restart"),
    [(True, False, False), (False, False, True), (True, True, True)],
    ids=["continues", "other-prompt", "worn"],
)
async def test_stream_reuses_only_a_session_that_can_continue(
    monkeypatch: pytest.MonkeyPatch,
    *,
    same: bool,
    worn: bool,
    restart: bool,
) -> None:
    model = KiroCLI(resources=Mock())["ergo-1.0"]
    request = Request(system=("rules",), records=(*_HELLO, UserMessage(content="more")))
    identity = ("rules", tool_digest(()), "amazon-ergo", "none")
    looked = Mock(return_value=[UserMessage(content="more")] if same else None)
    prompted = AsyncMock()
    old_saw, fresh_saw = Mock(), Mock()
    old = Mock(
        held=(),
        unseen=looked,
        prompt=prompted,
        read=Mock(side_effect=_reply),
        saw=old_saw,
        pending=(),
    )
    fresh = Mock(read=Mock(side_effect=_reply), saw=fresh_saw)
    model._session = old
    started = AsyncMock(return_value=fresh)
    monkeypatch.setattr(model, "_start", started)
    monkeypatch.setattr(model, "_worn", Mock(return_value=worn))
    monkeypatch.setattr(model, "_mounted", AsyncMock(return_value=Mock()))

    events = [e async for e in model._stream(request)]

    assert events[0] == TextChunk(text="reply")
    assert isinstance(events[-1], Response)
    looked.assert_called_once_with(request.records, started_with=identity)
    assert started.await_count == int(restart)
    assert prompted.await_args_list == ([] if restart else [call("more")])
    (fresh_saw if restart else old_saw).assert_called_once()
    (old_saw if restart else fresh_saw).assert_not_called()


@pytest.mark.asyncio
async def test_a_held_result_continues_the_same_kiro_process(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = KiroCLI(resources=Mock())["ergo-1.0"]
    held = ToolCall(call_id="c1", name="Echo")
    result = ToolMessage(call_id="c1", state="done", result=UncategorizedToolResult())
    answered = Mock()
    saw = Mock()
    mount = Mock(offer=Mock(), answer=answered)
    session = Mock(
        held=(held,),
        unseen=Mock(return_value=[result]),
        read=Mock(side_effect=_reply),
        saw=saw,
        pending=(),
    )
    model._session = session
    model._mount = mount
    started = AsyncMock()
    monkeypatch.setattr(model, "_start", started)

    events = [e async for e in model._stream(Request(records=_HELLO))]

    assert events[0] == TextChunk(text="reply")
    assert isinstance(events[-1], Response)
    answered.assert_called_once_with([(held, result)])
    started.assert_not_awaited()
    saw.assert_called_once()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("first", "restart"),
    [("hello", False), ("rewritten", True)],
    ids=["stamped", "rewritten"],
)
async def test_a_tool_turn_the_runtime_recorded_goes_on_in_the_same_kiro_session(
    kiro: tuple[cli._Kiro, asyncio.StreamReader, _Pipe],
    monkeypatch: pytest.MonkeyPatch,
    *,
    first: str,
    restart: bool,
) -> None:
    """The runtime stamps the call it records; Kiro still holds it, and bills its turn."""
    session, stdout, _ = kiro
    model = KiroCLI(resources=Mock())["ergo-1.0"]
    request = Request(records=_HELLO, tools=(_Echo(),))
    called = ToolCall(call_id="c1", name="Echo", arguments={"text": "x"})
    session.started_with = model._started_with(request)
    session.saw(
        _HELLO,
        response=Response(records=(called,), stop_reason="tool_use"),
        context_tokens=1,
    )
    session._prompt_id = 3
    model._session = session
    answered = Mock()
    model._mount = Mock(offer=Mock(), answer=answered)
    started = AsyncMock(return_value=Mock(read=Mock(side_effect=_reply), saw=Mock()))
    monkeypatch.setattr(model, "_start", started)
    monkeypatch.setattr(model, "_stop", AsyncMock())
    result = ToolMessage(call_id="c1", state="done", result=UncategorizedToolResult())
    recorded = replace(called, timestamp=datetime(2026, 12, 9, tzinfo=UTC))
    _feed(stdout, _text("done"), _completed(usage=0.75), _answered(3))

    events = [
        event
        async for event in model._stream(
            replace(request, records=(UserMessage(content=first), recorded, result)),
        )
    ]

    assert started.await_count == int(restart)
    response = events[-1]
    assert isinstance(response, Response)
    if not restart:
        answered.assert_called_once_with([(called, result)])
        assert response.records == (AssistantMessage(content="done"),)
        assert response.credits == 0.75


@pytest.mark.asyncio
async def test_a_note_with_a_held_result_joins_the_next_kiro_prompt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = KiroCLI(resources=Mock())["ergo-1.0"]
    monkeypatch.setattr(model, "_worn", Mock(return_value=False))
    held = ToolCall(call_id="c1", name="Echo")
    note = SystemMessage(content="remember")
    result = ToolMessage(call_id="c1", state="done", result=UncategorizedToolResult())
    prompted = AsyncMock()
    session = Mock(
        held=(held,),
        unseen=Mock(side_effect=[[note, result], [UserMessage(content="next")]]),
        prompt=prompted,
        read=Mock(side_effect=_reply),
        saw=Mock(),
        pending=(),
    )
    model._session = session
    model._mount = Mock(offer=Mock(), answer=Mock())

    _ = [event async for event in model._stream(Request(records=_HELLO))]
    session.held = ()
    _ = [event async for event in model._stream(Request(records=_HELLO))]

    prompted.assert_awaited_once_with(
        "<system-reminder>\nremember\n</system-reminder>\n\nnext",
    )


@pytest.mark.parametrize(
    ("turns", "context", "worn"),
    [(99, 0, False), (100, 0, True), (0, 500, False), (0, 501, True)],
)
def test_a_session_is_worn_after_its_turns_or_half_its_window(
    turns: int,
    context: int,
    worn: bool,
) -> None:
    model = KiroCLI()["ergo-1.0"]
    model._capability = replace(
        model.capability,
        limits=replace(model.capability.limits, max_request_tokens=1_000),
    )
    seen = SimpleNamespace(seen=SimpleNamespace(turns=turns, context_tokens=context))
    assert model._worn(cast("cli._Kiro", seen)) is worn


def test_the_provider_serves_ergo_at_no_effort_with_its_card_s_limits() -> None:
    provider = KiroCLI(name="kiro-work", account="work")
    assert (provider.name, provider.account, provider.usage) == (
        "kiro-work",
        "work",
        (),
    )
    assert list(provider) == ["ergo-1.0"]
    ergo = provider["default"].capability
    assert ergo.model_id == "ergo-1.0"
    assert ergo.thinking_effort == {"none"}
    assert provider["default"].settings.thinking_effort == "none"
    assert ergo.limits.max_request_tokens == 1_048_576
    assert ergo.limits.max_response_tokens == 131_072
    assert ergo.max_held_call_sec == 100.0
    assert ModelCatalog().name("kiro-cli") == "kiro-cli"


@pytest.mark.asyncio
async def test_a_fake_kiro_cli_answers_a_whole_turn_through_the_pool(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    said = tmp_path / "said"
    replies = [
        {"jsonrpc": "2.0", "id": 1, "result": {"protocolVersion": 1}},
        {"jsonrpc": "2.0", "id": 2, "result": {"sessionId": "s1"}},
    ]
    turn = [_text("hi"), _completed(usage=0.5), _answered(3)]
    script = tmp_path / "bin" / "kiro-cli"
    script.parent.mkdir()
    lines = "".join(f"echo '{json_dumps(r)}'\n" for r in turn)
    script.write_text(
        "#!/bin/sh\n"
        f'echo "$HOME|${{KIRO_API_KEY:-none}}" > {said}\n'
        f"read a\necho '{json_dumps(replies[0])}'\n"
        f"read b\necho '{json_dumps(replies[1])}'\n"
        f"read c\n{lines}cat >/dev/null\n",
    )
    script.chmod(0o700)
    monkeypatch.setenv("PATH", f"{script.parent}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("KIRO_API_KEY", "leak")
    async with SharedResources() as shared:
        mount = Mock(url="http://127.0.0.1:1/m", offer=Mock(), cancel=Mock())
        server = Mock(
            mount=AsyncMock(return_value=mount),
            unmount=AsyncMock(),
            aclose=AsyncMock(),
        )
        monkeypatch.setattr(shared, "_tool_server", server)
        async with KiroCLI(resources=shared) as provider:
            events = [
                e async for e in provider["ergo-1.0"].stream(Request(records=_HELLO))
            ]
    assert events[0] == TextChunk(text="hi")
    response = events[-1]
    assert isinstance(response, Response)
    assert response.tokens == TokenCount()
    home, key = said.read_text().strip().split("|")
    assert key == "none"
    assert Path(home).name.startswith("sagent-kiro-")


@pytest.mark.asyncio
async def test_a_session_takes_only_what_it_was_started_for() -> None:
    session = cli._Kiro(
        _process(stdin=_Pipe(), stdout=asyncio.StreamReader()),
        home=Path("/nowhere"),
        started_with=("A",),
        quiet_sec=1.0,
    )
    assert session.pending == ()
    session.saw(
        _HELLO,
        response=Response(
            records=(AssistantMessage(content="one"),),
            stop_reason="end_turn",
        ),
        context_tokens=0,
    )
    records = (*session.seen.records, UserMessage(content="again"))
    assert session.unseen(records, started_with=("A",)) == [
        UserMessage(content="again"),
    ]
    assert session.unseen(records, started_with=("B",)) is None
    assert session.unseen(session.seen.records, started_with=("A",)) is None
    session.pending = (SystemMessage(content="remember"),)
    assert session.unseen(session.seen.records, started_with=("A",)) == []
    assert (
        session.unseen((UserMessage(content="rewritten"),), started_with=("A",)) is None
    )


@pytest.mark.asyncio
async def test_stopping_tolerates_a_home_already_gone(tmp_path: Path) -> None:
    released = AsyncMock()
    model = KiroCLI(
        resources=Mock(process_pool=Mock(return_value=Mock(release=released))),
    )["ergo-1.0"]
    process = _process(stdin=_Pipe(), stdout=asyncio.StreamReader())
    model._session = cli._Kiro(
        process,
        home=tmp_path / "already-gone",
        started_with=(),
        quiet_sec=1.0,
    )
    await model._stop()
    released.assert_awaited_once_with(process)
    assert model._session is None


@pytest.mark.asyncio
async def test_a_session_never_opened_is_sent_no_cancel() -> None:
    stdin = _Pipe()
    session = cli._Kiro(
        _process(stdin=stdin, stdout=asyncio.StreamReader()),
        home=Path("/nowhere"),
        started_with=(),
        quiet_sec=1.0,
    )
    await session.cancel()
    assert stdin.sent == []


@pytest.mark.asyncio
async def test_lines_that_are_no_turn_s_usage_or_no_json_are_passed_over(
    kiro: tuple[cli._Kiro, asyncio.StreamReader, _Pipe],
) -> None:
    session, stdout, _ = kiro
    await session.prompt("hi")
    stdout.feed_data(b"warning: not json\n")
    _feed(
        stdout,
        _update("session_info_update", _meta={"kiro": {"kind": "context_usage"}}),
        _update("agent_message_chunk", content={"type": "image", "text": "no"}),
        _completed(usage=2.0),
        _answered(3),
    )
    chunks, turn = await _turn(session)
    assert chunks == []
    assert turn.tokens == TokenCount()


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", [BrokenPipeError, ConnectionResetError])
async def test_a_failed_write_says_kiro_exited(failure: type[OSError]) -> None:
    writer = Mock(
        spec=asyncio.StreamWriter,
        write=Mock(side_effect=failure()),
        drain=AsyncMock(),
    )
    session = cli._Kiro(
        cast("Process", Mock(stdin=writer, stdout=None, returncode=9)),
        home=Path("/nowhere"),
        started_with=(),
        quiet_sec=1.0,
    )
    with pytest.raises(RuntimeError, match=r"^kiro-cli stdin write failed"):
        await session.prompt("hi")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("lines", "kind", "match"),
    [
        (
            [
                _update("available_commands_update"),
                {"jsonrpc": "2.0", "id": 1, "result": {"protocolVersion": 1}},
            ],
            None,
            "",
        ),
        (
            [{"jsonrpc": "2.0", "id": 1, "error": {"message": "please log in"}}],
            AuthError,
            r"please log in; run `sagent login --provider kiro-cli`$",
        ),
        ([], DisconnectedError, r"^kiro-cli stdout closed before it answered init"),
    ],
    ids=["answered-past-notes", "refused", "gone"],
)
async def test_a_request_of_kiro_returns_its_answer_or_why_none_came(
    lines: list[dict[str, object]],
    kind: type[Exception] | None,
    match: str,
) -> None:
    stdout = asyncio.StreamReader()
    _feed(stdout, *lines)
    stdout.feed_eof()
    session = cli._Kiro(
        _process(stdin=_Pipe(), stdout=stdout, returncode=0),
        home=Path("/nowhere"),
        started_with=(),
        quiet_sec=1.0,
    )
    if kind is None:
        assert await session._result("initialize", {}, asked=1) == {
            "protocolVersion": 1,
        }
        return
    with pytest.raises(kind, match=match):
        await session._result("initialize", {}, asked=1)


@pytest.mark.asyncio
async def test_a_request_counts_as_the_text_kiro_is_sent() -> None:
    model = KiroCLI()["ergo-1.0"]
    request = Request(system=("aaaa",), records=(UserMessage(content="cc"),))
    chars = model.capability.approx_chars_per_token
    assert await model.count(request) == int(len("aaaa\n\nUser: cc") / chars)
    picture = Attachment(mime_descriptor="image/png", data=b"not sent")
    named = "[an image/png attachment, which kiro-cli cannot send]"
    pictured = Request(
        system=("aaaa",),
        records=(UserMessage(content="cc", attachments=(picture,)),),
    )
    assert await model.count(pictured) == int(len(f"aaaa\n\nUser: cc\n{named}") / chars)
    assert model.attachment_tokens(picture) == int(len(named) / chars)
    model.settings = model.settings
    with pytest.raises(ValueError, match="thinking_effort"):
        model.settings = replace(model.settings, thinking_effort="high")


@pytest.mark.asyncio
@pytest.mark.parametrize("owned", [False, True], ids=["shared", "owned"])
async def test_a_provider_closes_only_resources_it_made(
    monkeypatch: pytest.MonkeyPatch,
    owned: bool,
) -> None:
    closed = AsyncMock()
    resources = Mock(aclose=closed)
    monkeypatch.setattr(cli, "SharedResources", Mock(return_value=resources))
    provider = KiroCLI() if owned else KiroCLI(resources=resources)
    await provider.aclose()
    assert closed.await_count == int(owned)


async def _reply(turn: Turn, *, mount: ToolMount) -> AsyncIterator[TextChunk]:
    del mount
    turn.text.append("reply")
    turn.tokens = TokenCount(request=1)
    yield TextChunk(text="reply")


@dataclass(slots=True, kw_only=True)
class _Loop:
    """Only the event loop's timer: each scheduled wake, with no clock running."""

    calls: list[tuple[float, Callable[..., None], tuple[object, ...]]] = field(
        default_factory=list,
    )

    def call_later(
        self,
        delay: float,
        callback: Callable[..., None],
        *args: object,
    ) -> None:
        self.calls.append((delay, callback, args))


class _Echo:
    """A tool the model may call; the caller, not kiro, would run it."""

    name = "Echo"
    description = "Say the text back."
    schema: Mapping[str, PlainTree] = MappingProxyType({"type": "object"})
    display = ToolDisplay()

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
