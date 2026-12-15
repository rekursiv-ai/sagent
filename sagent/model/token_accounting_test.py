"""Regression tests for request-bound token measurements and journal resume."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import TYPE_CHECKING

import sys

from treekle import PlainTree

import pytest

from sagent.agent.agent import Agent
from sagent.agent.agents_md import AgentsMdConfig
from sagent.journal.jsonl import JsonlJournal, read_record, record_line
from sagent.journal.recording import RecordingJournal
from sagent.journal.types import (
    AssistantMessage,
    Attachment,
    ContextCompaction,
    SessionContext,
    SessionRecord,
    SystemMessage,
    Thinking,
    TokenUsage,
    ToolCall,
    ToolMessage,
    UncategorizedToolResult,
    UserMessage,
    stored_plain,
)
from sagent.model.capability import ModelCapability
from sagent.model.cost import TokenCount
from sagent.model.scripted import ScriptedProvider, reply
from sagent.model.token_accounting import (
    TokenAccounting,
    _encoded,
    _prefix,
    _tools,
    bound,
    digest,
    request_chars,
    stamped,
)
from sagent.model.types import Request, Response
from sagent.tools.display import ToolDisplay
from sagent.tools.read import Read
from sagent.tools.types import (
    ToolContext,
    ToolOutput,
    ToolStreamingResult,
    whole_output,
)


if TYPE_CHECKING:
    from pathlib import Path

    from treekle import MutablePlainTree


def test_prompt_counts_include_all_cache_pools_and_not_output() -> None:
    model = ScriptedProvider()["scripted"]
    accounting = TokenAccounting()
    request = Request(system=("system",), records=(UserMessage(content="hi"),))
    accounting.observe(
        accounting.capture(request, model=model),
        tokens=TokenCount(
            request=10,
            cache_read=20,
            cache_write=30,
            cache_write_1h=40,
            response=900,
        ),
    )
    assert accounting.estimate_request(request, model=model) == 100


def test_appended_group_is_measured_whole_and_reused_after_prefix_removed() -> None:
    model = ScriptedProvider()["scripted"]
    accounting = TokenAccounting()
    first = Request(records=(UserMessage(content="prefix"),))
    block = (AssistantMessage(content="answer"), UserMessage(content="next"))
    accounting.observe(
        accounting.capture(first, model=model),
        tokens=TokenCount(request=100),
    )
    second = replace(first, records=(*first.records, *block))
    measured = accounting.observe(
        accounting.capture(second, model=model),
        tokens=TokenCount(request=157),
    )
    assert measured.block_tokens == 57
    assert accounting.estimate_block(block, model=model) == 57
    assert accounting.estimate_block(block[:1], model=model) != 57
    assert (
        accounting.estimate_block(
            (replace(block[0], content="changed"), block[1]),
            model=model,
        )
        != 57
    )
    assert (
        accounting.estimate_request(
            replace(second, records=(UserMessage(content="edited"), *block)),
            model=model,
        )
        != 157
    )


@pytest.mark.parametrize("change", ["system", "tools", "settings", "prefix"])
def test_changed_framing_or_prefix_never_produces_a_delta(change: str) -> None:
    model = ScriptedProvider()["scripted"]
    accounting = TokenAccounting()
    first = Request(records=(UserMessage(content="prefix"),))
    accounting.observe(
        accounting.capture(first, model=model),
        tokens=TokenCount(request=100),
    )
    second = replace(
        first,
        records=(*first.records, AssistantMessage(content="answer")),
    )
    if change == "system":
        second = replace(second, system=("new system",))
    elif change == "tools":
        second = replace(second, tools=(Read(),))
    elif change == "settings":
        model.settings = replace(model.settings, manage_context_server_side=True)
    else:
        second = replace(
            second,
            records=(UserMessage(content="different"), *second.records[1:]),
        )
    measured = accounting.observe(
        accounting.capture(second, model=model),
        tokens=TokenCount(request=157),
    )
    assert measured.block_tokens is None


def test_tokenizer_matches_win_over_newer_other_tokenizer_measurements() -> None:
    model = ScriptedProvider(
        name="one",
        capability=ModelCapability(model_id="m", tokenizer="shared"),
    )["m"]
    other = ScriptedProvider(
        name="two",
        capability=ModelCapability(model_id="n", tokenizer="other"),
    )["n"]
    shared = ScriptedProvider(
        name="three",
        capability=ModelCapability(model_id="o", tokenizer="shared"),
    )["o"]
    accounting = TokenAccounting()
    request = Request(records=(UserMessage(content="tiny"),))
    accounting.observe(
        accounting.capture(request, model=model),
        tokens=TokenCount(request=800),
    )
    assert accounting.estimate_request(request, model=other) == 800
    accounting.observe(
        accounting.capture(request, model=other),
        tokens=TokenCount(request=900),
    )
    assert accounting.estimate_request(request, model=shared) == 800
    assert accounting.estimate_request(request, model=other) == 900


def test_another_tokenizers_count_is_no_less_than_this_ones_characters() -> None:
    """Sol's 707k tokens were 1.38M to Opus: taken as is, the switch overflowed."""
    model = ScriptedProvider(
        name="one",
        capability=ModelCapability(model_id="m", tokenizer="dense"),
    )["m"]
    other = ScriptedProvider(
        name="two",
        capability=ModelCapability(model_id="n", tokenizer="sparse"),
    )["n"]
    accounting = TokenAccounting()
    first = Request(records=(UserMessage(content="x" * 400),))
    block = (AssistantMessage(content="y" * 400), UserMessage(content="z" * 400))
    second = replace(first, records=(*first.records, *block))
    for request, tokens in ((first, 10), (second, 30)):
        accounting.observe(
            accounting.capture(request, model=model),
            tokens=TokenCount(request=tokens),
        )

    assert accounting.estimate_request(second, model=model) == 30
    assert accounting.estimate_block(block, model=model) == 20
    assert accounting.estimate_request(second, model=other) == 300
    assert accounting.estimate_block(block, model=other) == 200


def test_another_tokenizers_reasoning_counts_nothing_in_the_floor() -> None:
    """Sol's reasoning, which no other provider is sent, put Opus's estimate 42% high."""
    sol = ScriptedProvider(
        name="one",
        capability=ModelCapability(model_id="m", tokenizer="sol"),
    )["m"]
    opus = ScriptedProvider(
        name="two",
        capability=ModelCapability(model_id="n", tokenizer="opus"),
    )["n"]
    accounting = TokenAccounting()
    first = Request(records=(UserMessage(content="x" * 400),))
    reasoning = Thinking(summary="r" * 4_000, encrypted="e" * 40, reasoning_id="rs_1")
    block = (reasoning, AssistantMessage(content="y" * 400))
    second = replace(first, records=(*first.records, *block))
    for request, tokens in ((first, 10), (second, 30)):
        accounting.observe(
            accounting.capture(request, model=sol),
            tokens=TokenCount(request=tokens),
        )

    assert accounting.estimate_block(block, model=sol) == 20
    assert accounting.estimate_block(block, model=opus) == 100


def test_a_switch_within_a_provider_keeps_the_reasoning_its_count_measured() -> None:
    """One model on two providers is two tokenizer keys, one wire.

    The floor leaves the reasoning out, so the measured count, which holds it,
    is what stands.
    """
    sub = ScriptedProvider(name="plan", capability=ModelCapability(model_id="opus"))[
        "opus"
    ]
    keys = ScriptedProvider(name="keys", capability=ModelCapability(model_id="opus"))[
        "opus"
    ]
    accounting = TokenAccounting()
    first = Request(records=(UserMessage(content="x" * 400),))
    thinking = Thinking(content="r" * 4_000, encrypted="sig")
    block = (thinking, AssistantMessage(content="y" * 400))
    second = replace(first, records=(*first.records, *block))
    for request, tokens in ((first, 100), (second, 1_200)):
        accounting.observe(
            accounting.capture(request, model=sub),
            tokens=TokenCount(request=tokens),
        )

    assert accounting.estimate_block(block, model=keys) == 1_100


def test_the_longest_group_measured_at_a_place_counts_whole() -> None:
    """A shorter group measured where a longer one starts is part of it, not its count."""
    model = ScriptedProvider()["scripted"]
    accounting = TokenAccounting()
    first = Request(records=(UserMessage(content="first"),))
    short = (AssistantMessage(content="a"), UserMessage(content="b"))
    long = (*short, AssistantMessage(content="c"), UserMessage(content="d"))
    for request, tokens in (
        (first, 100),
        (replace(first, records=(*first.records, *short)), 157),
        (first, 100),
        (replace(first, records=(*first.records, *long)), 300),
    ):
        accounting.observe(
            accounting.capture(request, model=model),
            tokens=TokenCount(request=tokens),
        )

    assert accounting.estimate_block(long, model=model) == 200


def test_snapshot_freezes_settings_and_records_before_streaming() -> None:
    model = ScriptedProvider()["scripted"]
    accounting = TokenAccounting()
    records = [UserMessage(content="before")]
    request = Request(records=records)
    snapshot = accounting.capture(request, model=model)
    records.append(UserMessage(content="during"))
    model.settings = replace(model.settings, manage_context_server_side=True)
    accounting.observe(snapshot, tokens=TokenCount(request=987))
    model.settings = replace(model.settings, manage_context_server_side=False)
    assert accounting.estimate_request(Request(records=records[:1]), model=model) == 987
    assert accounting.estimate_request(request, model=model) > 987


def test_measurement_round_trip_restores_delta_without_whole_history() -> None:
    model = ScriptedProvider()["scripted"]
    accounting = TokenAccounting()
    request = Request(records=(UserMessage(content="x" * 20_000),))
    measured = accounting.observe(
        accounting.capture(request, model=model),
        tokens=TokenCount(request=700),
    )
    line = record_line(TokenUsage(measurement=measured))
    assert len(line) < 2_000
    usage = read_record(line)
    assert isinstance(usage, TokenUsage)
    assert usage.measurement == measured
    restored = TokenAccounting()
    restored.restore(measured)
    block = (AssistantMessage(content="new"), UserMessage(content="again"))
    next_request = replace(request, records=(*request.records, *block))
    next_measurement = restored.observe(
        restored.capture(next_request, model=model),
        tokens=TokenCount(request=755),
    )
    assert next_measurement.block_tokens == 55
    assert restored.estimate_block(block, model=model) == 55
    assert read_record(
        b'{"py/object":"TokenUsage","info":{"request":42}}',
    ) == TokenUsage(info={"request": 42})


@pytest.mark.asyncio
async def test_runtime_persists_measurements_and_resumes_across_windows(
    tmp_path: Path,
) -> None:
    provider = ScriptedProvider(
        replies=[reply("answer", tokens=TokenCount(request=654))],
    )
    config = AgentsMdConfig(system_dir=tmp_path / "system", user_dir=tmp_path / "user")
    async with (
        JsonlJournal(tmp_path / "session.jsonl") as journal,
        Agent(
            model=provider["scripted"],
            journal=journal,
            agents_md=config,
            system_prompt="S",
            environment=False,
            tool_context=ToolContext(cwd=tmp_path),
        ) as agent,
    ):
        await agent.send("question")
        request = provider.requests[0]
        assert (
            agent.runtime.token_accounting.estimate_request(request, model=agent.model)
            == 654
        )
        await agent.session.clear()
    async with (
        JsonlJournal(tmp_path / "session.jsonl") as journal,
        Agent(
            model=provider["scripted"],
            journal=journal,
            agents_md=config,
            system_prompt="S",
            environment=False,
            tool_context=ToolContext(cwd=tmp_path),
        ) as resumed,
    ):
        assert (
            resumed.runtime.token_accounting.estimate_request(
                request,
                model=resumed.model,
            )
            == 654
        )


@pytest.mark.parametrize(
    ("record", "expected"),
    [
        (
            ToolMessage(
                call_id="a",
                state="done",
                stdout=("x" * 40,),
                result=UncategorizedToolResult(),
            ),
            10,
        ),
        (SessionContext(model="abc"), 2),
        (ToolCall(name="tool", call_id="a", arguments={"x": 1}), 2),
        (Thinking(content="x" * 40), 10),
        (Thinking(summary="x" * 40), 10),
        (Thinking(encrypted="x" * 40), 10),
        (ContextCompaction(summary="x" * 40), 10),
        (TokenUsage(), 0),
        (
            UserMessage(
                content="",
                attachments=(Attachment(mime_descriptor="image/test", data=b"x" * 40),),
            ),
            10,
        ),
    ],
)
def test_unmeasured_content_uses_characters_and_attachment_estimates(
    record: SessionRecord,
    expected: int,
) -> None:
    model = ScriptedProvider()["scripted"]
    accounting = TokenAccounting()
    assert not accounting.has_measurements
    assert accounting.estimate_block((record,), model=model) == expected
    assert accounting.estimate_block((reply("x" * 40),), model=model) == 10
    request = Request(system=("s" * 40,), records=(record,), tools=(Read(),))
    assert accounting.estimate_request(request, model=model) > 10 + expected


def test_zero_usage_never_replaces_known_measurements_or_bridges_a_delta() -> None:
    model = ScriptedProvider()["scripted"]
    accounting = TokenAccounting()
    request = Request(records=(UserMessage(content="first"),))
    snapshot = accounting.capture(request, model=model)
    accounting.observe(snapshot, tokens=TokenCount())
    assert not accounting.has_measurements
    measured = accounting.observe(snapshot, tokens=TokenCount(request=70))
    assert measured.tokenizer == "scripted/scripted"
    assert accounting.has_measurements
    accounting.observe(snapshot, tokens=TokenCount())
    assert accounting.estimate_request(request, model=model) == 70
    grown = replace(
        request,
        records=(*request.records, AssistantMessage(content="more")),
    )
    result = accounting.observe(
        accounting.capture(grown, model=model),
        tokens=TokenCount(request=90),
    )
    assert result.block_tokens is None


def test_caps_change_without_changing_prompt_framing_and_negative_deltas_are_unknown() -> (
    None
):
    model = ScriptedProvider()["scripted"]
    accounting = TokenAccounting()
    first = Request(records=(UserMessage(content="first"),), max_response_tokens=100)
    accounting.observe(
        accounting.capture(first, model=model),
        tokens=TokenCount(request=100),
    )
    second = replace(
        first,
        records=(*first.records, AssistantMessage(content="answer")),
        max_response_tokens=20,
    )
    result = accounting.observe(
        accounting.capture(second, model=model),
        tokens=TokenCount(request=120),
    )
    assert result.block_tokens == 20
    third = replace(second, records=(*second.records, UserMessage(content="next")))
    result = accounting.observe(
        accounting.capture(third, model=model),
        tokens=TokenCount(request=80),
    )
    assert result.block_tokens is None


def test_measured_groups_prefer_matching_tokenizer_then_other_actual_counts() -> None:
    accounting = TokenAccounting()
    first = Request(records=(UserMessage(content="prefix"),))
    block = (AssistantMessage(content="answer"), UserMessage(content="next"))
    second = replace(first, records=(*first.records, *block))
    models = [ScriptedProvider(name=name)["scripted"] for name in ("a", "b", "c")]
    for model, delta in zip(models[:2], (57, 67), strict=True):
        accounting.observe(
            accounting.capture(first, model=model),
            tokens=TokenCount(request=100),
        )
        measured = accounting.observe(
            accounting.capture(second, model=model),
            tokens=TokenCount(request=100 + delta),
        )
        assert measured.tokenizer == f"{model.provider.name}/scripted"
    assert accounting.estimate_block(block, model=models[0]) == 57
    assert accounting.estimate_block(block, model=models[1]) == 67
    assert accounting.estimate_block(block, model=models[2]) == 67
    assert accounting.estimate_block((*block, *block), model=models[0]) == 114


@pytest.mark.asyncio
async def test_runtime_captures_request_before_stream_changes_context(
    tmp_path: Path,
) -> None:
    provider = ScriptedProvider()
    async with Agent(
        model=provider["scripted"],
        system_prompt="before",
        environment=False,
        agents_md=AgentsMdConfig(
            system_dir=tmp_path / "system",
            user_dir=tmp_path / "user",
        ),
        tool_context=ToolContext(cwd=tmp_path),
    ) as agent:

        def during(request: Request) -> Response:
            agent.runtime.system = ("changed",)
            agent.runtime.tape.append_history(SystemMessage(content="unsent"))
            return reply(str(len(request.records)), tokens=TokenCount(request=777))

        provider.replies.append(during)
        await agent.send("question")
        actual = provider.requests[0]
        accounting = agent.runtime.token_accounting
        assert accounting.estimate_request(actual, model=agent.model) == 777
        assert (
            accounting.estimate_request(agent.runtime.request(), model=agent.model)
            != 777
        )
        usage = next(r for r in agent.session.history() if isinstance(r, TokenUsage))
        assert usage.measurement is not None
        assert usage.measurement.records == len(actual.records)


@pytest.mark.asyncio
async def test_old_journal_usage_restores_response_meters(tmp_path: Path) -> None:
    journal = RecordingJournal()
    journal.append(
        UserMessage(content="question"),
        AssistantMessage(content="answer"),
        TokenUsage(info={"request": 11, "cache_read": 22, "response": 33}),
    )
    async with Agent(
        model=ScriptedProvider()["scripted"],
        journal=journal,
        environment=False,
        agents_md=AgentsMdConfig(
            system_dir=tmp_path / "system",
            user_dir=tmp_path / "user",
        ),
        tool_context=ToolContext(cwd=tmp_path),
    ) as agent:
        response = next(
            r for r in agent.runtime.tape.context().messages if isinstance(r, Response)
        )
        assert response.tokens == TokenCount(request=11, cache_read=22, response=33)
        assert not agent.runtime.token_accounting.has_measurements


def test_a_capture_hashes_as_a_fresh_one_does_and_a_changed_record_anew() -> None:
    model = ScriptedProvider()["scripted"]
    accounting = TokenAccounting()
    prefix, said, later = (
        UserMessage(content="prefix"),
        AssistantMessage(content="a"),
        UserMessage(content="next"),
    )
    first = Request(records=(prefix, said))
    grown = replace(first, records=(prefix, said, later))
    changed = replace(grown, records=(prefix, replace(said, content="b"), later))

    snapshots = [
        accounting.capture(each, model=model) for each in (first, grown, changed)
    ]

    fresh = [
        TokenAccounting().capture(each, model=model) for each in (first, grown, changed)
    ]
    assert snapshots == fresh
    assert snapshots[2].hashes[1] != snapshots[1].hashes[1]
    assert snapshots[2].hashes[::2] == snapshots[1].hashes[::2]


def test_a_capture_reuses_the_hashes_of_records_equal_to_the_last_captures(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A request is rebuilt for every call, its later messages told as new text."""
    model = ScriptedProvider()["scripted"]
    accounting = TokenAccounting()
    records = (UserMessage(content="a"), AssistantMessage(content="b"))
    _ = accounting.capture(Request(records=records), model=model)
    hashed = _hashed(monkeypatch)
    later = UserMessage(content="c")
    rebuilt = Request(records=(*(replace(r) for r in records), later))

    snapshot = accounting.capture(rebuilt, model=model)

    assert hashed == [later]
    assert snapshot == TokenAccounting().capture(rebuilt, model=model)


def test_a_record_the_last_sizing_hashed_is_not_hashed_again_wherever_it_stands(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A summary's sizings move records about: the window, then requests of it."""
    model = ScriptedProvider()["scripted"]
    accounting = TokenAccounting()
    first, second, third = (UserMessage(content=t) for t in ("a", "b", "c"))
    _ = accounting.capture(Request(records=(first, second)), model=model)
    hashed = _hashed(monkeypatch)

    _ = accounting.estimate_block((third, first, second), model=model)
    _ = accounting.capture(Request(records=(first, second, third)), model=model)

    assert hashed == [third]


def test_a_measured_groups_slices_are_hashed_once_between_measured_calls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A summary sizes many prefixes of one window, each probing the same groups."""
    model = ScriptedProvider()["scripted"]
    accounting = TokenAccounting()
    block = (AssistantMessage(content="answer"), UserMessage(content="next"))
    first = Request(records=(UserMessage(content="first"),))
    for request, tokens in (
        (first, 100),
        (replace(first, records=(*first.records, *block)), 157),
    ):
        accounting.observe(
            accounting.capture(request, model=model),
            tokens=TokenCount(request=tokens),
        )
    other = Request(records=(UserMessage(content="other"), *block, *block))
    sliced: list[tuple[str, ...]] = []

    def counted(hashes: tuple[str, ...]) -> str:
        sliced.append(hashes)
        return _prefix(hashes)

    assert accounting.estimate_request(other, model=model) > 114
    monkeypatch.setattr("sagent.model.token_accounting._prefix", counted)

    again = accounting.estimate_request(other, model=model)
    unseen = sliced.copy()
    unlike = (AssistantMessage(content="x" * 400), UserMessage(content="y" * 400))
    changed = replace(other, records=(*other.records[:3], *unlike))
    assert accounting.estimate_request(changed, model=model) > again
    accounting.observe(
        accounting.capture(other, model=model),
        tokens=TokenCount(request=again),
    )
    sliced.clear()
    _ = accounting.estimate_request(
        replace(other, records=other.records[1:]),
        model=model,
    )

    assert unseen == []
    assert sliced


def test_a_request_estimate_hashes_each_record_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = ScriptedProvider()["scripted"]
    records = (UserMessage(content="a" * 40), AssistantMessage(content="b" * 40))
    request = Request(system=("s" * 40,), records=records)
    hashed = _hashed(monkeypatch)

    tokens = TokenAccounting().estimate_request(request, model=model)

    assert tokens == 30
    assert hashed == list(records)


def test_a_measured_group_after_a_measured_prompt_counts_as_measured() -> None:
    model = ScriptedProvider()["scripted"]
    accounting = TokenAccounting()
    block = (AssistantMessage(content="answer"), UserMessage(content="next"))
    first = Request(records=(UserMessage(content="first"),))
    other = Request(records=(UserMessage(content="other"),))
    for request, tokens in (
        (first, 100),
        (replace(first, records=(*first.records, *block)), 157),
        (other, 300),
    ):
        accounting.observe(
            accounting.capture(request, model=model),
            tokens=TokenCount(request=tokens),
        )

    grown = replace(other, records=(*other.records, *block))

    assert accounting.estimate_request(grown, model=model) == 357


def test_accounting_lets_go_of_records_no_later_capture_holds() -> None:
    model = ScriptedProvider()["scripted"]
    accounting = TokenAccounting()
    old = UserMessage(content="old")
    held = sys.getrefcount(old)

    _ = accounting.capture(Request(records=(old,)), model=model)
    kept = sys.getrefcount(old)
    for number in range(3):
        later = Request(records=(UserMessage(content=f"new {number}"),))
        _ = accounting.capture(later, model=model)

    assert kept > held
    assert sys.getrefcount(old) == held


def _hashed(monkeypatch: pytest.MonkeyPatch) -> list[object]:
    """Return the records accounting hashes from now on, in order."""
    hashed: list[object] = []

    def counted(record: object) -> dict[str, MutablePlainTree]:
        hashed.append(record)
        return stored_plain(record)

    monkeypatch.setattr("sagent.model.token_accounting.stored_plain", counted)
    return hashed


@dataclass(frozen=True, slots=True, kw_only=True)
class _Echo:
    """A tool these tests only offer."""

    name: str = "Echo"
    description: str = "Say the text back."
    schema: Mapping[str, PlainTree] = field(
        default_factory=lambda: MappingProxyType({"type": "object"}),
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
        del context, arguments
        return whole_output(self._run())

    async def _run(self) -> ToolOutput[UncategorizedToolResult, object, object]:
        return ToolOutput(result=UncategorizedToolResult())


def _request(
    records: Sequence[SessionRecord],
    *,
    system: tuple[str, ...] = ("Be terse.",),
    tool: _Echo | None = None,
) -> Request:
    return Request(system=system, records=records, tools=(tool or _Echo(),))


def _turn() -> tuple[Request, list[SessionRecord]]:
    """Return the first request, and the context once its reply and result came."""
    asked = _request([UserMessage(content="Read a.txt.")])
    reply = stamped(
        asked,
        records=[
            Thinking(content="I should read it.", encrypted="sig"),
            ToolCall(call_id="1", name="Echo", arguments={"text": "a"}),
        ],
    )
    result = ToolMessage(call_id="1", state="done", stdout=("a",))
    context = [*asked.records, *reply, result]
    return asked, context


def _thinking(request: Request) -> list[Thinking]:
    return [r for r in request.records if isinstance(r, Thinking)]


def test_thinking_made_after_the_same_prefix_is_sent_back() -> None:
    _, context = _turn()

    sent = bound(_request([*context, UserMessage(content="Now b.txt.")]))

    assert _thinking(sent) == [r for r in context if isinstance(r, Thinking)]


def test_a_rewritten_message_before_it_strips_only_the_sealed_thinking() -> None:
    _, context = _turn()
    summary = UserMessage(content="Summary: the user asked about a file.")
    readable = Thinking(content="No seal: any model may read it.")

    sent = bound(_request([summary, readable, *context[1:]]))

    assert _thinking(sent) == [readable]
    assert [type(r) for r in sent.records] == [
        UserMessage,
        Thinking,
        ToolCall,
        ToolMessage,
    ]


def test_a_changed_system_prompt_or_tool_strips_it() -> None:
    _, context = _turn()

    for request in (
        _request(context, system=("Be verbose.",)),
        _request(context, tool=_Echo(name="Say")),
        _request(context, tool=_Echo(description="Echo the text.")),
        _request(context, tool=_Echo(schema={"type": "string"})),
    ):
        assert _thinking(bound(request)) == []


def test_a_request_is_sized_as_sent_without_the_thinking_it_strips() -> None:
    """A prune before signed thinking strips it at send; counted, it compacted early."""
    _, context = _turn()
    pruned = _request([UserMessage(content="Summary."), *context[1:]])
    model = ScriptedProvider()["scripted"]
    accounting = TokenAccounting()
    accounting.observe(
        accounting.capture(bound(pruned), model=model),
        tokens=TokenCount(request=500),
    )

    assert _thinking(pruned)
    assert accounting.estimate_request(pruned, model=model) == 500


def test_binding_a_bound_request_changes_nothing() -> None:
    """A request is bound to be sent and again to be sized; the second keeps it whole."""
    _, context = _turn()
    rewritten = [UserMessage(content="Summary."), *context[1:]]
    asked = bound(_request(rewritten))
    later = stamped(asked, records=[Thinking(content="Now b.", encrypted="sig2")])
    request = _request([*rewritten, *later, UserMessage(content="Go on.")])
    model = ScriptedProvider()["scripted"]

    once = bound(request)

    assert [t.encrypted for t in _thinking(once)] == ["sig2"]
    assert bound(once) == once
    assert TokenAccounting().estimate_request(
        once,
        model=model,
    ) == TokenAccounting().estimate_request(request, model=model)


def test_the_characters_sent_leave_out_the_thinking_bound_strips() -> None:
    _, context = _turn()
    image = Attachment(mime_descriptor="image/png", data=b"x" * 4)
    after = UserMessage(content="Now.", attachments=(image,))
    kept = [*context, after]
    pruned = [UserMessage(content="Summary."), *context[1:], after]
    result = context[-1]
    assert isinstance(result, ToolMessage)

    assert request_chars(_request(kept)) == (
        len("Be terse.")
        + len(_encoded(_tools(_request([]))[0]))
        + len("Read a.txt.")
        + len("I should read it.")
        + len("Echo")
        + len('{"text":"a"}')
        + len(result.text())
        + len("Now.")
        + len("eHh4eA==")
    )
    assert request_chars(_request(pruned)) == request_chars(_request(kept)) - (
        len("Read a.txt.") - len("Summary.") + len("I should read it.")
    )


def test_openai_reasoning_is_left_to_its_vendor() -> None:
    """OpenAI is not known to bind reasoning to what came before; it is sent as before."""
    reasoning = Thinking(encrypted="gAAA", reasoning_id="rs_1")

    sent = bound(_request([UserMessage(content="Summary."), reasoning]))

    assert _thinking(sent) == [reasoning]
    assert stamped(_request([]), records=[reasoning]) == (reasoning,)


def test_thinking_with_no_stamp_is_stripped() -> None:
    """A journal written before stamps cannot say what its thinking followed."""
    sent = bound(
        _request(
            [
                UserMessage(content="q"),
                Thinking(content="I should read it.", encrypted="sig"),
            ],
        ),
    )

    assert _thinking(sent) == []


def test_a_stripped_turn_stays_stripped_and_what_follows_it_stays_valid() -> None:
    _, context = _turn()
    rewritten = [UserMessage(content="Summary."), *context[1:]]
    asked = bound(_request(rewritten))
    later = stamped(
        asked,
        records=[Thinking(content="I should read it.", encrypted="sig2")],
    )

    sent = bound(_request([*rewritten, *later]))

    assert [t.encrypted for t in _thinking(sent)] == ["sig2"]


def test_each_stamp_follows_the_records_of_its_own_reply_before_it() -> None:
    asked = _request([UserMessage(content="q")])
    first, said, second = stamped(
        asked,
        records=[
            Thinking(content="I should read it.", encrypted="sig"),
            AssistantMessage(content="Looking."),
            Thinking(content="I should read it.", encrypted="b"),
        ],
    )
    assert said == AssistantMessage(content="Looking.")
    sent = bound(_request([*asked.records, first, said, second]))
    assert _thinking(sent) == [first, second]


def test_a_provider_summary_keeps_the_thinking_after_it() -> None:
    """The vendor accepts the swap it wrote, so the kept turns stay valid."""
    asked, context = _turn()
    first_reply = context[1]
    assert isinstance(first_reply, Thinking)
    head = bound(_request(context[:1]))
    summary = ContextCompaction(
        provider="anthropic",
        block={"type": "compaction", "content": "The user asked.", "signature": "s"},
        replaces=digest(head.records),
    )

    sent = bound(_request([summary, *context[1:]]))

    assert _thinking(sent) == [first_reply]
    assert asked.records[0] not in sent.records


def test_a_provider_summary_under_a_changed_system_prompt_strips_it() -> None:
    _, context = _turn()
    head = bound(_request(context[:1]))
    summary = ContextCompaction(
        provider="anthropic",
        block={"type": "compaction", "content": "The user asked.", "signature": "s"},
        replaces=digest(head.records),
    )

    sent = bound(_request([summary, *context[1:]], system=("Be verbose.",)))

    assert _thinking(sent) == []


if __name__ == "__main__":
    from sagent.lib.testing.runner import test_main

    test_main(__file__)
