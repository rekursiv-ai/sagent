"""Tests for the Responses API translation: request bodies and streamed replies."""

from __future__ import annotations

from dataclasses import replace
from datetime import UTC, date, datetime
from typing import TYPE_CHECKING

import io

from PIL import Image
from treekle import from_plain, mutable

import pytest

from sagent.journal.types import (
    AssistantMessage,
    Attachment,
    ContextClear,
    ContextCompaction,
    SystemMessage,
    Thinking,
    TokenUsage,
    ToolCall,
    ToolMessage,
    UncategorizedToolResult,
    UserMessage,
)
from sagent.model.capability import ModelLimits, ModelSettings, model_setting_names
from sagent.model.cost import PriceCatalog, PriceCondition, TokenCount, TokenPrice
from sagent.model.exceptions import DisconnectedError, RateLimitedError, RefusedError
from sagent.model.types import CallChunk, Request, TextChunk
from sagent.providers.openai import responses, wire
from sagent.providers.openai.api import OpenAI
from sagent.tools.read import Read


if TYPE_CHECKING:
    from collections.abc import Mapping

    from sagent.model.capability import ModelCapability
    from sagent.model.cost import ServiceTier


def _model(name: str = "luna-6.0") -> tuple[ModelCapability, ModelSettings]:
    table = OpenAI.models()
    return table.resolve(name)


def _png() -> bytes:
    out = io.BytesIO()
    Image.new("RGB", (2, 2), "blue").save(out, format="PNG")
    return out.getvalue()


def _encode(
    request: Request,
    name: str = "luna-6.0",
    **choices: object,
) -> dict[str, object]:
    capability, settings = _model(name)
    for field in model_setting_names():
        if field in choices:
            settings = settings.with_value(field, choices.pop(field))
    assert not choices, f"no such setting: {sorted(choices)}"
    capability.check(settings)
    return responses.encode(request, capability=capability, settings=settings)


def test_encode_sends_the_whole_conversation_statelessly() -> None:
    capability, settings = _model()
    settings = replace(settings, thinking_effort="none")
    request = Request(
        system=("Be terse.", "", "Mind the tests."),
        records=(UserMessage(content="hi"),),
    )
    assert responses.encode(request, capability=capability, settings=settings) == {
        "model": "gpt-6-luna",
        "input": [{"role": "user", "content": "hi"}],
        "instructions": "Be terse.\n\nMind the tests.",
        "stream": True,
        "store": False,
        "reasoning": {"effort": "none"},
        "max_output_tokens": 128_000,
        "prompt_cache_key": wire.cache_key(request),
    }


def test_encode_asks_no_more_than_the_room_the_request_leaves() -> None:
    body = _encode(Request(max_response_tokens=9_000))
    assert body["max_output_tokens"] == 9_000


def test_encode_renders_each_record_as_its_input_item() -> None:
    png = _png()
    url = wire.image_url(
        Attachment(mime_descriptor="image/png", data=png),
        limits=_model()[0].limits,
    )
    image = Attachment(mime_descriptor="image/png", data=png)
    pdf = Attachment(mime_descriptor="application/pdf", data=b"%PDF")
    records = (
        ContextClear(
            summary="Earlier: a bug.",
            history=(UserMessage(content="look", attachments=(image, pdf)),),
        ),
        UserMessage(attachments=(image,)),
        TokenUsage(),
        Thinking(summary="Plan.", encrypted="sealed-1", reasoning_id="rs_1"),
        Thinking(encrypted="sealed-2", reasoning_id="rs_2"),
        # Another vendor's thinking, and thinking that was never sealed.
        Thinking(content="Claude's", encrypted="signature"),
        Thinking(summary="unsealed", reasoning_id="rs_3"),
        Thinking(encrypted="sealed-3", reasoning_id=""),
        AssistantMessage(content="Reading."),
        AssistantMessage(content=""),
        ToolCall(call_id="toolu_a", name="Read", arguments={"file_path": "a.py"}),
        ToolCall(call_id="toolu_b", name="Read", arguments={"file_path": "b.py"}),
        SystemMessage(content="later", subtype="nudge"),
        ToolMessage(
            call_id="toolu_b",
            state="done",
            stdout=("missing",),
            result=UncategorizedToolResult(exit_code=1),
        ),
        ToolMessage(
            call_id="toolu_a",
            state="done",
            stdout=("x = 1", image, pdf),
            result=UncategorizedToolResult(),
        ),
        ToolMessage(
            call_id="toolu_c",
            state="done",
            stdout=(image,),
            result=UncategorizedToolResult(),
        ),
        ToolMessage(
            call_id="toolu_d",
            state="done",
            result=UncategorizedToolResult(exit_code=1),
        ),
    )
    assert _encode(Request(records=records))["input"] == [
        {"role": "user", "content": "Earlier: a bug."},
        {
            "role": "user",
            "content": [
                {"type": "input_text", "text": "look"},
                {"type": "input_image", "detail": "auto", "image_url": url},
            ],
        },
        {
            "role": "user",
            "content": [{"type": "input_image", "detail": "auto", "image_url": url}],
        },
        {
            "type": "reasoning",
            "id": "rs_1",
            "summary": [{"type": "summary_text", "text": "Plan."}],
            "encrypted_content": "sealed-1",
        },
        {
            "type": "reasoning",
            "id": "rs_2",
            "summary": [],
            "encrypted_content": "sealed-2",
        },
        {"role": "assistant", "content": "Reading."},
        {
            "type": "function_call",
            "id": "fc_0",
            "call_id": "fc_0",
            "name": "Read",
            "arguments": '{"file_path": "a.py"}',
            "status": "completed",
        },
        {
            "type": "function_call",
            "id": "fc_1",
            "call_id": "fc_1",
            "name": "Read",
            "arguments": '{"file_path": "b.py"}',
            "status": "completed",
        },
        {
            "type": "function_call_output",
            "call_id": "fc_0",
            "output": [
                {"type": "input_text", "text": "x = 1"},
                {"type": "input_image", "detail": "auto", "image_url": url},
            ],
            "status": "completed",
        },
        {
            "type": "function_call_output",
            "call_id": "fc_1",
            "output": "[Error] missing",
            "status": "completed",
        },
        {
            "type": "function_call_output",
            "call_id": "fc_2",
            "output": [{"type": "input_image", "detail": "auto", "image_url": url}],
            "status": "completed",
        },
        {
            "type": "function_call_output",
            "call_id": "fc_3",
            "output": "",
            "status": "completed",
        },
        {"role": "user", "content": "<system-reminder>\nlater\n</system-reminder>"},
    ]


def test_encode_offers_the_tools_and_gates_which_may_be_called() -> None:
    read = Read()
    offered = {
        "type": "function",
        "name": "Read",
        "description": read.description,
        "parameters": mutable(read.schema),
        "strict": False,
    }
    body = _encode(Request(tools=(read,)))
    assert body["tools"] == [offered]
    assert body["parallel_tool_calls"] is True
    assert "tool_choice" not in body
    assert _encode(Request(tools=(read,), allowed=frozenset({"Read", "Bash"})))[
        "tool_choice"
    ] == {
        "type": "allowed_tools",
        "mode": "auto",
        "tools": [{"type": "function", "name": "Read"}],
    }
    assert _encode(Request(tools=(read,), allowed=frozenset()))["tool_choice"] == "none"
    assert "tools" not in _encode(Request(allowed=frozenset({"Read"})))


def test_the_least_effort_is_sent_as_openai_names_it() -> None:
    """OpenAI's ``minimal`` is sagent's ``min``; ``min`` itself is a 400."""
    body = _encode(Request(), "gpt-5.0", thinking_effort="min")
    assert body["reasoning"] == {"effort": "minimal", "summary": "auto"}


def test_encode_asks_for_reasoning_at_the_effort_chosen() -> None:
    # ``none`` is said, not left out: left out, the model reasons at its default.
    stopped = _encode(Request(), thinking_effort="none", thinking_output="text")
    assert stopped["reasoning"] == {"effort": "none"}
    assert "include" not in stopped
    # A model that cannot reason is sent no reasoning at all.
    assert "reasoning" not in _encode(Request(), "gpt-4.1")
    # At its defaults a model is asked for its reasoning summary, so the session
    # keeps it.
    assert _encode(Request())["reasoning"] == {
        "effort": "medium",
        "summary": "auto",
        "context": "all_turns",
    }
    body = _encode(Request(), thinking_effort="high", thinking_output="text")
    assert body["reasoning"] == {
        "effort": "high",
        "summary": "auto",
        "context": "all_turns",
    }
    assert body["include"] == ["reasoning.encrypted_content"]
    # No summary unless one is asked for, and only GPT-5.6 on reasons over every turn.
    assert _encode(Request(), "gpt-5.5", thinking_effort="low", thinking_output="none")[
        "reasoning"
    ] == {"effort": "low"}


def test_encode_sends_the_tier_and_a_temperature_only_where_they_apply() -> None:
    capability, settings = _model("gpt-4.1")
    body = responses.encode(
        Request(),
        capability=capability,
        settings=settings,
        temperature=1.0,
    )
    assert body["temperature"] == 1.0
    assert "service_tier" not in body
    capability, settings = _model()
    settings = replace(settings, service_tier="priority")
    body = responses.encode(
        Request(),
        capability=capability,
        settings=settings,
        temperature=1.0,
    )
    # A model that can reason rejects a temperature.
    assert "temperature" not in body
    assert body["service_tier"] == "priority"


def _reader(
    name: str = "luna-6.0",
    tier: ServiceTier = "auto",
) -> responses.StreamReader:
    capability, settings = _model(name)
    settings = replace(settings, service_tier=tier)
    return responses.StreamReader(capability=capability, settings=settings)


def _completed(**response: object) -> dict[str, object]:
    return {
        "type": "response.completed",
        "response": {"status": "completed", **response},
    }


def _done(index: int, item: Mapping[str, object]) -> dict[str, object]:
    return {"type": "response.output_item.done", "output_index": index, "item": item}


def test_a_summarize_request_ends_on_the_compaction_trigger() -> None:
    body = _encode(Request(records=(UserMessage(content="q"),), summarize=True))
    items = from_plain(body["input"], list[dict[str, object]])
    assert items[-1] == {"type": "compaction_trigger"}


def test_the_compaction_item_is_the_summary() -> None:
    reader = _reader()
    item = {"type": "compaction", "id": "cmp_1", "encrypted_content": "gAAA"}
    reader.feed(_done(0, item))
    reader.feed(_completed())
    response = reader.response()
    assert (response.records, response.summary) == ((), item)
    plain = _reader()
    plain.feed(_completed())
    assert plain.response().summary == {}


def test_an_openai_summary_returns_as_its_compaction_item() -> None:
    summary = ContextCompaction(
        provider="openai",
        block={"type": "compaction", "id": "cmp_1", "encrypted_content": "gAAA"},
    )
    items = from_plain(
        _encode(Request(records=(summary,)))["input"],
        list[dict[str, object]],
    )
    assert items == [{"type": "compaction", "encrypted_content": "gAAA"}]


def test_feed_returns_the_text_and_reasoning_as_they_arrive() -> None:
    reader = _reader()
    assert reader.feed({"type": "response.output_text.delta", "delta": "Hi"}) == (
        TextChunk(text="Hi"),
    )
    for kind in (
        "response.reasoning_summary_text.delta",
        "response.reasoning_text.delta",
    ):
        assert reader.feed({"type": kind, "delta": "hmm"}) == (
            TextChunk(text="hmm", thinking=True),
        )
    assert reader.feed({"type": "response.created"}) == ()
    assert reader.feed({"type": "response.output_text.done", "text": "Hi"}) == ()


def test_a_refusal_is_shown_once_whether_streamed_or_sent_whole() -> None:
    reader = _reader()
    streamed = {"type": "response.refusal.delta", "item_id": "msg_1", "delta": "No."}
    assert reader.feed(streamed) == (TextChunk(text="No."),)
    assert (
        reader.feed(
            {"type": "response.refusal.done", "item_id": "msg_1", "refusal": "No."},
        )
        == ()
    )
    whole = {"type": "response.refusal.done", "item_id": "msg_2", "refusal": "Never."}
    assert reader.feed(whole) == (TextChunk(text="Never."),)


def test_a_function_call_streams_whole_as_soon_as_its_item_is_done() -> None:
    reader = _reader()
    said = {"type": "message", "content": [{"type": "output_text", "text": "Next."}]}
    assert reader.feed(_done(0, said)) == ()
    plan = {
        "type": "function_call",
        "call_id": "call_1",
        "name": "Plan",
        "arguments": '{"plan": []}',
    }
    call = ToolCall(call_id="call_1", name="Plan", arguments={"plan": []})
    assert reader.feed(_done(1, plan)) == (CallChunk(call=call, record=1),)
    assert reader.feed(_done(2, {"type": "web_search_call"})) == ()


def test_the_response_holds_each_finished_item_in_output_order() -> None:
    reader = _reader()
    reader.feed(
        _done(
            2,
            {
                "type": "function_call",
                "call_id": "call_9",
                "name": "Read",
                "arguments": '{"file_path": "a"}',
            },
        ),
    )
    reader.feed(
        _done(
            1,
            {
                "type": "message",
                "content": [
                    {"type": "output_text", "text": "Reading "},
                    {"type": "output_text", "text": "a."},
                ],
            },
        ),
    )
    reader.feed(
        _done(
            0,
            {
                "type": "reasoning",
                "id": "rs_7",
                "summary": [
                    {"type": "summary_text", "text": "First."},
                    {"type": "summary_text", "text": "Then."},
                ],
                "content": [{"type": "reasoning_text", "text": "raw"}],
                "encrypted_content": "sealed",
            },
        ),
    )
    reader.feed(
        _done(
            3,
            {
                "type": "function_call",
                "call_id": "call_8",
                "name": "Read",
                "arguments": "{not json",
            },
        ),
    )
    reader.feed(_done(7, {"type": "function_call", "call_id": "call_7", "name": "Ls"}))
    reader.feed(_done(4, {"type": "message", "content": []}))
    reader.feed(_done(5, {"type": "reasoning", "id": "rs_8", "summary": []}))
    reader.feed(_done(6, {"type": "web_search_call"}))
    reader.feed(_completed(usage={"input_tokens": 10, "output_tokens": 4}))
    response = reader.response()
    assert response.records == (
        Thinking(
            content="raw",
            summary="First.\n\nThen.",
            encrypted="sealed",
            reasoning_id="rs_7",
        ),
        AssistantMessage(content="Reading a."),
        ToolCall(call_id="call_9", name="Read", arguments={"file_path": "a"}),
        # Arguments that do not parse are none, so the tool reports the bad call.
        ToolCall(call_id="call_8", name="Read", arguments={}),
        ToolCall(call_id="call_7", name="Ls", arguments={}),
    )
    assert response.stop_reason == "tool_use"
    sealed_only = _reader()
    sealed_only.feed(
        _done(0, {"type": "reasoning", "id": "rs_9", "encrypted_content": "s"}),
    )
    sealed_only.feed(_completed())
    assert sealed_only.response().records == (
        Thinking(encrypted="s", reasoning_id="rs_9"),
    )


def test_the_tokens_split_the_cached_prompt_from_the_uncached() -> None:
    reader = _reader()
    usage = {
        "input_tokens": 1_000,
        "input_tokens_details": {"cached_tokens": 600, "cache_write_tokens": 300},
        "output_tokens": 50,
    }
    reader.feed(_completed(usage=usage))
    response = reader.response()
    assert response.tokens == TokenCount(
        request=100,
        response=50,
        cache_write=300,
        cache_read=600,
    )
    assert response.unreported == ("cache_write_1h",)


def test_kiro_usage_aliases_and_the_served_model_are_read() -> None:
    reader = _reader()
    reader.feed(
        _completed(
            model="amazon-ergo",
            usage={
                "input_tokens": 10,
                "output_tokens": 2,
                "input_token_details": {"cache_read": 4, "cache_creation": 1},
            },
        ),
    )
    response = reader.response()
    assert response.tokens == TokenCount(
        request=5,
        response=2,
        cache_write=1,
        cache_read=4,
    )
    assert response.model == "amazon-ergo"
    assert response.unreported == ("cache_write_1h",)


@pytest.mark.parametrize(
    ("events", "stop_reason"),
    [
        ([_completed()], "end_turn"),
        (
            [
                {
                    "type": "response.incomplete",
                    "response": {
                        "status": "incomplete",
                        "incomplete_details": {"reason": "max_output_tokens"},
                    },
                },
            ],
            "max_tokens",
        ),
        (
            [
                {
                    "type": "response.incomplete",
                    "response": {
                        "status": "incomplete",
                        "incomplete_details": {"reason": "content_filter"},
                    },
                },
            ],
            "refusal",
        ),
        (
            [
                _done(
                    0,
                    {
                        "type": "message",
                        "content": [{"type": "refusal", "refusal": "No."}],
                    },
                ),
                _completed(),
            ],
            "refusal",
        ),
    ],
)
def test_the_stop_reason_is_in_the_shared_vocabulary(
    events: list[dict[str, object]],
    stop_reason: str,
) -> None:
    reader = _reader()
    for event in events:
        reader.feed(event)
    assert reader.response().stop_reason == stop_reason


def test_a_refusal_is_kept_as_what_the_model_said() -> None:
    reader = _reader()
    reader.feed(
        _done(
            0,
            {
                "type": "message",
                "content": [{"type": "refusal", "refusal": "I can't."}],
            },
        ),
    )
    reader.feed(_completed())
    assert reader.response().records == (AssistantMessage(content="I can't."),)


@pytest.mark.parametrize(
    ("events", "details"),
    [
        (
            [
                _done(
                    0,
                    {
                        "type": "message",
                        "content": [{"type": "refusal", "refusal": "I can't."}],
                    },
                ),
                _completed(),
            ],
            "I can't.",
        ),
        (
            [
                {
                    "type": "response.incomplete",
                    "response": {
                        "status": "incomplete",
                        "incomplete_details": {"reason": "content_filter"},
                    },
                },
            ],
            "content_filter",
        ),
        ([_completed()], ""),
    ],
    ids=["said", "filtered", "answered"],
)
def test_a_refusal_says_why_in_its_stop_details(
    events: list[dict[str, object]],
    details: str,
) -> None:
    reader = _reader()
    for event in events:
        reader.feed(event)
    assert reader.response().stop_details == details


def _cost(name: str, tokens: TokenCount, tier: ServiceTier) -> float:
    price = _model(name)[0].prices[tier, tokens.prompt, datetime.now(UTC).date()]
    return (price * tokens).total


@pytest.mark.parametrize(
    ("name", "asked", "served", "billed"),
    [
        ("luna-6.0", "auto", "priority", "priority"),
        ("luna-6.0", "priority", "default", "auto"),
        ("luna-6.0", "auto", "fast", "priority"),
        ("luna-6.0", "flex", "brand-new-tier", "flex"),
        # Served at a tier the model has no card for: billed as asked.
        ("gpt-pro-5.5", "flex", "priority", "flex"),
        ("luna-6.0", "flex", None, "auto"),
        ("luna-6.0", "flex", 5, "auto"),
        ("luna-6.0", "flex", "auto", "auto"),
        ("luna-6.0", "flex", "scale", "auto"),
        ("luna-6.0", "priority", "flex", "flex"),
        ("astra-6.0", "auto", "ultrafast", "ultrafast"),
    ],
)
def test_the_reply_is_priced_at_the_tier_served(
    name: str,
    asked: ServiceTier,
    served: str | int | None,
    billed: ServiceTier,
) -> None:
    reader = _reader(name, tier=asked)
    usage = {"input_tokens": 1_000, "output_tokens": 1_000}
    reader.feed(_completed(usage=usage, service_tier=served))
    tokens = TokenCount(request=1_000, response=1_000)
    assert reader.response().spend.total == _cost(name, tokens, billed)
    assert _cost(name, tokens, billed) != _cost(
        name,
        tokens,
        "auto" if billed != "auto" else "flex",
    )


def test_a_reply_that_never_finished_is_a_disconnect() -> None:
    reader = _reader()
    reader.feed({"type": "response.output_text.delta", "delta": "Hal"})
    with pytest.raises(
        DisconnectedError,
        match=r"^The reply ended before it was finished\.$",
    ):
        reader.response()


def test_a_failed_reply_or_error_event_raises_what_it_means() -> None:
    failed = {
        "type": "response.failed",
        "response": {"error": {"code": "rate_limit_exceeded", "message": "Slow down."}},
    }
    with pytest.raises(RateLimitedError, match="Slow down"):
        _reader().feed(failed)
    error = {"type": "error", "code": "content_filter", "message": "Blocked."}
    with pytest.raises(RefusedError, match="Blocked"):
        _reader().feed(error)
    # An event has no HTTP status: it is ``0``.
    with pytest.raises(
        RuntimeError,
        match=r"^The server replied 0 : \{'status': 'failed'\}$",
    ):
        _reader().feed({"type": "response.failed", "response": {"status": "failed"}})
    with pytest.raises(RuntimeError, match=r"^The server replied 0 odd: Huh\.$"):
        _reader().feed({"type": "error", "code": "odd", "message": "Huh."})


def test_parts_that_say_nothing_add_nothing() -> None:
    reader = _reader()
    reader.feed(
        _done(
            0,
            {
                "type": "reasoning",
                "summary": [{"type": "summary_text"}, {"type": "summary_text"}],
                "content": [
                    {"type": "reasoning_text", "text": "a"},
                    {"type": "reasoning_text"},
                    {"type": "reasoning_text", "text": "b"},
                ],
                "encrypted_content": 5,
            },
        ),
    )
    reader.feed(
        _done(
            1,
            {
                "type": "message",
                "content": [
                    {"type": "output_text", "text": "x"},
                    {"type": "output_text"},
                ],
            },
        ),
    )
    reader.feed(_done(2, {"type": "function_call", "arguments": "[1]"}))
    reader.feed(_done(3, {"type": "function_call", "arguments": {"a": 1}}))
    reader.feed(_completed())

    assert reader.response().records == (
        Thinking(content="ab", summary=None, reasoning_id=""),
        AssistantMessage(content="x"),
        ToolCall(call_id="", name="", arguments={}),
        ToolCall(call_id="", name="", arguments={}),
    )


def test_reasoning_with_a_summary_alone_is_kept() -> None:
    reader = _reader()
    reader.feed(
        _done(0, {"type": "reasoning", "id": "rs", "summary": [{"text": "Why."}]}),
    )
    reader.feed(_completed())

    assert reader.response().records == (Thinking(summary="Why.", reasoning_id="rs"),)


@pytest.mark.parametrize(
    "usage",
    [None, {"kiro:credits": {"value": 0.125, "unit": "credit"}}],
    ids=["absent", "credits-only"],
)
def test_a_reply_without_token_usage_used_nothing(
    usage: dict[str, object] | None,
) -> None:
    reader = _reader()
    reader.feed(_completed(usage=usage))

    response = reader.response()
    assert response.tokens == TokenCount()
    assert response.unreported == (
        "request",
        "response",
        "cache_write",
        "cache_write_1h",
        "cache_read",
    )


def test_a_kiro_credit_charge_is_captured_and_the_tokens_stay_unknown() -> None:
    reader = _reader()
    reader.feed(_completed(usage={"kiro:credits": {"value": 0.5, "unit": "credit"}}))

    response = reader.response()

    assert response.credits == 0.5
    assert response.tokens == TokenCount()
    assert response.unreported == (
        "request",
        "response",
        "cache_write",
        "cache_write_1h",
        "cache_read",
    )
    assert response.spend.total == pytest.approx(0.5 * 0.04)


@pytest.mark.parametrize(
    ("usage", "expected"),
    [
        (
            {"input_tokens": 5},
            ("response", "cache_write", "cache_write_1h", "cache_read"),
        ),
        (
            {"output_tokens": 2},
            ("request", "cache_write", "cache_write_1h", "cache_read"),
        ),
        (
            {"input_tokens": 5, "output_tokens": 2},
            ("cache_write", "cache_write_1h", "cache_read"),
        ),
        (
            {
                "input_tokens": 5,
                "output_tokens": 2,
                "input_token_details": {"cache_read": 0},
            },
            ("cache_write", "cache_write_1h"),
        ),
    ],
)
def test_each_token_meter_the_provider_omitted_is_unreported(
    usage: dict[str, object],
    expected: tuple[str, ...],
) -> None:
    reader = _reader()
    reader.feed(_completed(usage=usage))

    assert reader.response().unreported == expected


def test_each_delta_names_the_record_its_item_becomes() -> None:
    reader = _reader()
    reader.feed(_done(0, {"type": "message", "content": [{"text": "a"}]}))
    reader.feed(_done(2, {"type": "message", "content": [{"text": "c"}]}))
    events = [
        {"type": "response.output_text.delta", "output_index": 1, "delta": "b"},
        {"type": "response.reasoning_text.delta", "output_index": 1, "delta": "b"},
        {
            "type": "response.refusal.delta",
            "output_index": 1,
            "item_id": "m",
            "delta": "b",
        },
        {"type": "response.refusal.done", "output_index": 1, "refusal": "b"},
        {"type": "response.output_text.delta", "output_index": 3},
        # Only the records before an item's own count.
        {"type": "response.output_text.delta", "output_index": 2, "delta": "c"},
    ]

    assert [chunk for event in events for chunk in reader.feed(event)] == [
        TextChunk(text="b", record=1),
        TextChunk(text="b", thinking=True, record=1),
        TextChunk(text="b", record=1),
        TextChunk(text="b", record=1),
        TextChunk(text="", record=2),
        TextChunk(text="c", record=1),
    ]


def test_a_refusal_with_no_item_id_is_shown_once() -> None:
    reader = _reader()

    assert reader.feed({"type": "response.refusal.delta", "delta": "No."}) == (
        TextChunk(text="No."),
    )
    assert reader.feed({"type": "response.refusal.done", "refusal": "No."}) == ()
    assert reader.feed({"type": "response.refusal.done", "item_id": "other"}) == (
        TextChunk(text=""),
    )


def test_an_item_with_no_index_follows_those_before_it() -> None:
    reader = _reader()
    reader.feed(_done(0, {"type": "message", "content": [{"text": "a"}]}))
    reader.feed(
        {
            "type": "response.output_item.done",
            "item": {"type": "message", "content": [{"text": "b"}]},
        },
    )
    reader.feed(_completed())

    assert reader.response().records == (
        AssistantMessage(content="a"),
        AssistantMessage(content="b"),
    )


class _Evening:
    """Stands in for ``datetime``: 6 October in the evening here, 7 October in UTC."""

    @classmethod
    def now(cls, tz: object = None) -> datetime:
        if tz is UTC:
            return datetime(2026, 10, 7, 1, tzinfo=UTC)
        return datetime(2026, 10, 6, 18)  # noqa: DTZ001 -- the local wall clock.


def test_a_reply_is_billed_at_the_card_of_its_utc_date(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    capability, settings = _model()
    capability = replace(
        capability,
        prices=PriceCatalog(
            prices={
                PriceCondition(): TokenPrice(response=1.0),
                PriceCondition(effective_date=date(2026, 10, 7)): TokenPrice(
                    response=2.0,
                ),
            },
            window=capability.prices.window,
        ),
    )
    monkeypatch.setattr(responses, "datetime", _Evening)
    reader = responses.StreamReader(capability=capability, settings=settings)
    reader.feed(_completed(usage={"output_tokens": 1_000_000}))

    assert reader.response().spend.response == 2.0


def test_a_model_of_unknown_reply_length_is_sent_no_cap() -> None:
    capability, _ = _model()
    capability = replace(capability, limits=ModelLimits())
    body = responses.encode(
        Request(),
        capability=capability,
        settings=capability.default,
    )
    assert "max_output_tokens" not in body


if __name__ == "__main__":
    from sagent.lib.testing.runner import test_main

    test_main(__file__)
