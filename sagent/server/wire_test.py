"""Contract tests for lossless native daemon envelopes."""

from __future__ import annotations

from typing import cast

from sagent.journal.types import (
    AssistantMessage,
    BashResult,
    Succeeded,
    Thinking,
    ToolCall,
    ToolMessage,
    UserMessage,
)
from sagent.model.cost import TokenCost, TokenCount
from sagent.model.types import Response
from sagent.runtime import types
from sagent.server.wire import runtime_event_message, session_record_message


def test_native_records_keep_values_and_add_only_native_semantics() -> None:
    user = UserMessage(content="hello")
    result = ToolMessage(
        call_id="call-1",
        state="done",
        stdout=("out\n",),
        stderr=("err\n",),
        result=BashResult(exit_code=7),
    )

    assert session_record_message(user) == {
        "recordType": "UserMessage",
        "category": "user-message",
        "value": user,
    }
    assert session_record_message(result)["category"] == "tool-result"
    assert session_record_message(result)["native"] == {
        "callId": "call-1",
        "text": "out\nerr\n\n[exit 7]",
    }


def test_tool_call_summary_and_detached_identity_are_native_metadata() -> None:
    call = ToolCall(call_id="call-1:detached", name="Read", arguments={})
    message = session_record_message(
        call,
        tool_summary=lambda record: f"native {record.name}",
    )

    assert message["category"] == "tool-call"
    assert message["native"] == {
        "callId": "call-1",
        "arrival": True,
        "summary": "native Read",
    }


def test_completed_response_uses_the_same_record_contract_as_replay() -> None:
    call = ToolCall(call_id="call-1", name="Read", arguments={})
    event = types.ModelResponseCompleted(
        outcome=Succeeded(
            value=Response(
                records=(
                    Thinking(content="considering"),
                    AssistantMessage(content="checking"),
                    call,
                ),
                tokens=TokenCount(),
                spend=TokenCost(),
                stop_reason="tool_use",
            ),
        ),
    )

    message = runtime_event_message(
        event,
        agent_label="Agent",
        session_id="session-1",
        sequence=4,
        tool_summary=lambda _: "Read a file",
    )

    assert message["category"] == "model-response"
    records = cast("list[dict[str, object]]", message["records"])
    assert [record["category"] for record in records] == [
        "thinking",
        "assistant-message",
        "tool-call",
    ]
    assert records[2]["native"] == {"callId": "call-1", "summary": "Read a file"}
    assert message["value"] is event


def test_runtime_categories_use_current_native_lifecycle_types() -> None:
    completed = runtime_event_message(
        types.ModelResponseCompleted(
            outcome=Succeeded(value=Response(records=(), stop_reason="end_turn")),
        ),
        agent_label="Agent",
    )
    idle = runtime_event_message(types.AgentIdle(), agent_label="Agent")
    halted = runtime_event_message(types.ModelHalt(), agent_label="Agent")

    assert completed["category"] == "model-response"
    assert idle["category"] == "lifecycle"
    assert halted["category"] == "lifecycle"
