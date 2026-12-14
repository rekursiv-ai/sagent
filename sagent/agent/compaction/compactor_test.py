"""Tests for the summary compactor: when it is due, what it sends, what it keeps."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Literal, override
from unittest.mock import AsyncMock, Mock

import asyncio
import logging
import math
import threading
import time

from treekle import PlainTree

import pytest

from sagent.agent.agent import Agent, spent
from sagent.agent.compaction import compactor as compactor_module
from sagent.agent.compaction.compactor import (
    SummaryCompactor,
    _append_note,
    _asset,
    _jobs_note,
    _summary,
    halve,
    summary_parts,
    summary_tokens,
    text,
)
from sagent.agent.compaction.usable import UnusableReplyError
from sagent.journal.jsonl import JsonlJournal
from sagent.journal.recording import RecordingJournal
from sagent.journal.types import (
    AgentMessage,
    AssistantMessage,
    Attachment,
    Cancelled,
    ContextClear,
    ContextCompaction,
    Failed,
    Outcome,
    SessionContext,
    Succeeded,
    SystemMessage,
    Thinking,
    TokenUsage,
    ToolCall,
    ToolMessage,
    UncategorizedToolResult,
    UserMessage,
)
from sagent.model.capability import (
    Compaction,
    ModelCapability,
    ModelLimits,
    ModelSettings,
)
from sagent.model.cost import PriceCatalog, TokenCost, TokenCount
from sagent.model.exceptions import (
    ContextOverflowError,
    OverloadedError,
    RateLimitedError,
    RefusedError,
)
from sagent.model.scripted import Reply, ScriptedModel, ScriptedProvider, call, reply
from sagent.model.token_accounting import (
    TokenAccounting,
    bound,
    digest,
    request_chars,
    stamped,
)
from sagent.model.types import Request, Response, TextChunk
from sagent.runtime import types
from sagent.runtime.context import Tape
from sagent.runtime.runtime import Runtime
from sagent.runtime.tape import TapeRef, coalesce_roles, full_tape_mask
from sagent.tools.display import ToolDisplay
from sagent.tools.read import Read
from sagent.tools.skill import Skill, SkillInfo
from sagent.tools.types import (
    ToolContext,
    ToolOutput,
    ToolStreamingResult,
    whole_output,
)


if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Iterator, Sequence

    from sagent.journal.types import SessionRecord
    from sagent.model.capability import ThinkingEffort
    from sagent.providers.types import Model
    from sagent.runtime.tape import ContextSplice
    from sagent.runtime.types import ModelContextEvent


_SUMMARY_TEXT = "<analysis>scratch notes</analysis>\n<summary>the gist</summary>"
_SUMMARY = reply(_SUMMARY_TEXT)


def _capability(
    *,
    window: int = 200_000,
    response: int = 8_000,
    context: int = 0,
    efforts: frozenset[ThinkingEffort] = frozenset({"none"}),
    compaction: Compaction = "bespoke",
) -> ModelCapability:
    prices = PriceCatalog(window=window)
    return ModelCapability(
        model_id="scripted",
        limits=ModelLimits(
            max_request_tokens=window,
            max_response_tokens=response,
            max_context_tokens=context,
        ),
        prices=prices,
        thinking_effort=efforts,
        compaction=frozenset({"bespoke", compaction}),
        default=ModelSettings(
            context_size=prices["fullcontext"],
            compaction=compaction,
        ),
    )


def _agent(
    tmp_path: Path,
    *replies: Reply,
    capability: ModelCapability | None = None,
    system_prompt: str = "",
) -> tuple[ScriptedProvider, Agent]:
    provider = ScriptedProvider(replies=replies, capability=capability)
    agent = Agent(
        model=provider["scripted"],
        tools=[Read()],
        tool_context=ToolContext(cwd=tmp_path),
        system_prompt=system_prompt,
        compactor=SummaryCompactor,
    )
    return provider, agent


async def _compact(
    compactor: SummaryCompactor,
    agent: Agent,
    history: Sequence[ModelContextEvent],
    instructions: str | None = None,
) -> ContextSplice:
    return await compactor.compact(
        agent.runtime.tape,
        history,
        agent.model,
        agent.runtime.tape.mint_ref,
        instructions,
    )


def _user(text: str, *attachments: Attachment) -> UserMessage:
    return UserMessage(content=text, attachments=attachments)


def _turn(text: str = "", *calls: ToolCall) -> Response:
    return reply(text, calls=calls)


def _instruction(request: Request) -> str:
    """Return the summary instruction: the request's last record."""
    last = request.records[-1]
    assert isinstance(last, UserMessage)
    return last.content or ""


def _sent(request: Request) -> list[SessionRecord]:
    """Return what the request asked to have summarized."""
    return list(request.records[:-1])


def _texts(records: Sequence[SessionRecord]) -> list[str]:
    out: list[str] = []
    for r in records:
        if isinstance(r, ToolMessage):
            out.append(r.text())
        elif isinstance(r, (UserMessage, AssistantMessage, AgentMessage)):
            out.append(r.content or "")
        elif isinstance(r, ContextCompaction):
            out.append(r.summary or "")
    return out


def _records(entries: Sequence[ModelContextEvent]) -> list[SessionRecord]:
    """Return ``entries`` as records, each model turn as its own."""
    return [
        r for e in entries for r in (e.records if isinstance(e, Response) else (e,))
    ]


def _lead(splice: ContextSplice) -> str:
    """Return the text of the summary the replacement starts with, our own."""
    first = splice.replacement[0]
    assert isinstance(first, ContextCompaction)
    assert first.provider == ""
    return first.summary or ""


_HISTORY: tuple[ModelContextEvent, ...] = (
    _user("fix the bug"),
    _turn("reading", call("Read", "c1", file_path="a.py")),
    ToolMessage(
        call_id="c1",
        state="done",
        stdout=("def f(): ...",),
        result=UncategorizedToolResult(),
    ),
    _turn("fixed it"),
)


@pytest.mark.parametrize(
    ("body", "share"),
    [
        (1_000, 0.10),
        (32_000, 0.10),
        (62_500, 0.10),
        (128_000, 0.0836),
        (500_000, 0.0595),
        (1_000_000, 0.050),
        (2_000_000, 0.050),
        (10_000_000, 0.050),
    ],
)
def test_the_summary_share_falls_from_10_percent_to_a_5_percent_floor(
    body: int,
    share: float,
) -> None:
    assert summary_tokens(body) / body == pytest.approx(share, abs=5e-4)


def test_the_summary_share_takes_its_cap_floor_and_power() -> None:
    assert summary_tokens(1_000, max_share=0.2) / 1_000 == pytest.approx(0.2)
    assert summary_tokens(2e6, min_share=0.04) / 2e6 == pytest.approx(0.04)
    assert summary_tokens(5e5, power=0.5) / 5e5 == pytest.approx(0.05 * 2**0.5)
    assert summary_tokens(4e6, max_context=4e6) / 4e6 == pytest.approx(0.05)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"min_share": 0.0}, "min_share"),
        ({"min_share": math.nan}, "min_share"),
        ({"max_share": 0.04}, "max_share"),
        ({"max_share": math.nan}, "max_share"),
        ({"power": 0.0}, "power"),
        ({"power": 1.5}, "power"),
        ({"power": math.nan}, "power"),
    ],
    ids=[
        "no-floor",
        "nan-floor",
        "cap-below-floor",
        "nan-cap",
        "no-power",
        "power-past-1",
        "nan-power",
    ],
)
def test_out_of_domain_shares_and_powers_are_refused(
    kwargs: dict[str, float],
    match: str,
) -> None:
    with pytest.raises(ValueError, match=match):
        _ = summary_tokens(1e5, **kwargs)


@pytest.mark.parametrize("power", [0.25, 1.0])
def test_a_body_and_its_summary_rise_together(power: float) -> None:
    """The trigger's bisection needs ``B + S(B)`` never to fall as ``B`` grows."""
    held = [b + summary_tokens(b, power=power) for b in range(0, 2_000_001, 5_000)]

    assert held == sorted(held)


def test_an_empty_body_needs_no_summary() -> None:
    assert summary_tokens(0) == 0.0


def test_too_few_attempts_are_refused() -> None:
    with pytest.raises(ValueError, match="max_attempts"):
        _ = SummaryCompactor(Mock(spec=Agent), max_attempts=0)


def test_the_trigger_is_the_largest_body_whose_summary_fits() -> None:
    agent = Mock(
        spec=Agent,
        model=ScriptedProvider(capability=_capability(window=1_000_000))["scripted"],
        runtime=Mock(system=()),
    )
    compactor = SummaryCompactor(agent)
    room = 950_000 - compactor._prompt_tokens()
    trigger = int(compactor.trigger_tokens())

    assert trigger + summary_tokens(trigger) <= room
    assert trigger + 1 + summary_tokens(trigger + 1) > room


def test_the_trigger_leaves_the_reply_room_a_summary_needs() -> None:
    """Past 95% of a 1M window the vendor caps a reply at one token."""
    model = ScriptedProvider(capability=_capability(window=1_048_576))["scripted"]
    compactor = SummaryCompactor(Mock(spec=Agent, model=model, runtime=Mock(system=())))
    trigger = int(compactor.trigger_tokens())
    fixed = compactor._system_tokens() + compactor._prompt_tokens()

    assert compactor_module._room(model, trigger + fixed) >= summary_tokens(trigger)


def test_a_request_the_window_accepts_without_reply_room_does_not_fit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """997,350 tokens on a 1,048,576 window left the summary one token."""
    model = ScriptedProvider(capability=_capability(window=1_048_576))["scripted"]
    compactor = SummaryCompactor(Mock(spec=Agent, model=model, runtime=Mock(system=())))
    monkeypatch.setattr(compactor, "_request_size", Mock(return_value=997_350))
    request = Request(system=(), records=())

    assert not compactor._fits_request(model, request)

    monkeypatch.setattr(compactor, "_request_size", Mock(return_value=900_000))
    assert compactor._fits_request(model, request)


@pytest.mark.parametrize(
    ("window", "held", "fits"),
    [(1, 2, False), (1_000, 999, True), (1_000, 1_000, True), (1_000, 1_001, False)],
    ids=["one-token-window", "below", "at", "above"],
)
def test_a_truncating_vendor_fits_up_to_its_whole_window(
    monkeypatch: pytest.MonkeyPatch,
    window: int,
    held: int,
    fits: bool,
) -> None:
    """A vendor that stops the reply itself needs no 5% reserve."""
    capability = replace(
        _capability(window=window),
        limits=ModelLimits(
            max_request_tokens=window,
            max_response_tokens=8_000,
            truncates_at_context=True,
        ),
    )
    model = ScriptedProvider(capability=capability)["scripted"]
    compactor = SummaryCompactor(
        Mock(spec=Agent, model=model, runtime=Mock(system=())),
        summary_tokens=lambda _: 0.0,
    )
    monkeypatch.setattr(compactor, "_request_size", Mock(return_value=held))

    assert compactor._fits_request(model, Request(system=(), records=())) is fits


def test_a_replacement_is_sized_without_a_reply_cap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The size is the replacement's, not the room a capped reply would leave."""
    model = ScriptedProvider(capability=_capability())["scripted"]
    calls: list[tuple[tuple[ModelContextEvent, ...], int | None]] = []

    def record_request(
        *,
        context: Sequence[ModelContextEvent] | None = None,
        after: Sequence[SessionRecord] = (),
        max_response_tokens: int | None = None,
    ) -> Request:
        del after
        calls.append(
            (tuple(context) if context is not None else (), max_response_tokens),
        )
        return Request(system=(), records=())

    runtime = Mock(system=(), request=record_request)
    compactor = SummaryCompactor(Mock(spec=Agent, model=model, runtime=runtime))
    monkeypatch.setattr(compactor, "_request_size", Mock(return_value=10))
    monkeypatch.setattr(compactor, "_kept_size", Mock(return_value=0))
    monkeypatch.setattr(compactor, "_prompt_tokens", Mock(return_value=0))
    replacement = (_user("x"),)

    assert compactor._fits_replacement(replacement, ())

    assert calls == [(replacement, 0)]


@dataclass(slots=True, kw_only=True)
class _FitCase:
    window: int
    held: int
    fits: bool
    context: int = 0
    pending: int = 0
    prompt: int = 0
    reserve: int = 0


@pytest.mark.parametrize(
    "case",
    [
        _FitCase(window=1_000, held=900, fits=True),
        _FitCase(window=1, held=2, fits=False),
        _FitCase(window=1_000, held=1_000, fits=True),
        _FitCase(window=1_000, context=4_000, held=1_500, fits=False),
        _FitCase(window=1_000, context=4_000, held=900, prompt=200, fits=False),
        _FitCase(window=1_000, held=900, prompt=100, reserve=100, fits=False),
    ],
    ids=[
        "below",
        "one-token-window",
        "at-the-input",
        "input-bound-fails",
        "prompt-past-the-input",
        "summary-past-the-window",
    ],
)
def test_a_replacement_fits_when_its_input_and_its_summary_do(
    monkeypatch: pytest.MonkeyPatch,
    case: _FitCase,
) -> None:
    capability = replace(
        _capability(window=case.window, context=case.context),
        limits=ModelLimits(
            max_request_tokens=case.window,
            max_response_tokens=8_000,
            max_context_tokens=case.context,
            truncates_at_context=True,
        ),
    )
    model = ScriptedProvider(capability=capability)["scripted"]
    runtime = Mock(system=(), request=Mock(return_value=Request(system=(), records=())))
    compactor = SummaryCompactor(
        Mock(spec=Agent, model=model, runtime=runtime),
        summary_tokens=lambda _: float(case.reserve),
    )
    monkeypatch.setattr(compactor, "_request_size", Mock(return_value=case.held))
    monkeypatch.setattr(compactor, "_kept_size", Mock(return_value=case.pending))
    monkeypatch.setattr(compactor, "_prompt_tokens", Mock(return_value=case.prompt))

    assert compactor._fits_replacement((), ()) is case.fits


def test_a_body_with_nothing_to_summarize_reserves_no_summary(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``held - pending`` at zero is an empty body, not a one-token one."""
    capability = replace(
        _capability(window=1_000),
        limits=ModelLimits(
            max_request_tokens=1_000,
            max_response_tokens=8_000,
            truncates_at_context=True,
        ),
    )
    model = ScriptedProvider(capability=capability)["scripted"]
    runtime = Mock(system=(), request=Mock(return_value=Request(system=(), records=())))
    compactor = SummaryCompactor(
        Mock(spec=Agent, model=model, runtime=runtime),
        summary_tokens=lambda body: 0.0 if body == 0 else 1_001.0,
    )
    monkeypatch.setattr(compactor, "_request_size", Mock(return_value=10))
    monkeypatch.setattr(compactor, "_kept_size", Mock(return_value=10))
    monkeypatch.setattr(compactor, "_prompt_tokens", Mock(return_value=0))

    assert compactor._fits_replacement((), ())


def test_a_1m_window_compacts_at_90_percent_and_reserves_the_summarys_room() -> None:
    trigger = _trigger(window=1_000_000)

    assert summary_tokens(trigger) > 46_000
    assert 0.90 * 1_000_000 < trigger < 0.91 * 1_000_000


def _trigger(*, window: int, response: int = 0, context: int = 0) -> float:
    capability = _capability(window=window, response=response, context=context)
    agent = Mock(
        spec=Agent,
        model=ScriptedProvider(capability=capability)["scripted"],
        runtime=Mock(system=()),
    )
    return SummaryCompactor(agent).trigger_tokens()


def test_a_compaction_is_due_once_the_body_reaches_the_trigger(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    agent = Mock(
        spec=Agent,
        model=ScriptedProvider()["scripted"],
        runtime=Mock(system=(), tape=Tape("s")),
    )
    compactor = SummaryCompactor(agent)
    monkeypatch.setattr(compactor, "trigger_tokens", Mock(return_value=16.0))
    monkeypatch.setattr(compactor, "_held", Mock(side_effect=[15, 16]))

    assert not compactor.should_run()
    assert compactor.should_run()


def test_the_reply_limit_holds_back_none_of_the_window() -> None:
    """A reply gets the room left; the vendor's ceiling on it reserves nothing."""
    assert _trigger(window=1_000_000, response=128_000) == _trigger(window=1_000_000)


def test_a_shared_window_holds_back_the_summary_and_the_estimates_room() -> None:
    """Shared, the summary and the estimate share one window; apart, input alone bounds it."""
    capability = _capability(window=272_000, context=1_050_000)
    compactor = SummaryCompactor(
        Mock(
            spec=Agent,
            model=ScriptedProvider(capability=capability)["scripted"],
            runtime=Mock(system=()),
        ),
    )
    fixed = compactor._system_tokens() + compactor._prompt_tokens()
    shared = _trigger(window=272_000)
    apart = _trigger(window=272_000, context=1_050_000)

    assert shared + fixed + summary_tokens(shared) == pytest.approx(258_400, abs=2)
    assert apart + fixed == 272_000


def test_with_output_apart_the_input_limit_alone_bounds_the_trigger() -> None:
    agent = Mock(
        spec=Agent,
        model=ScriptedProvider(
            capability=_capability(window=272_000, context=1_050_000),
        )["scripted"],
        runtime=Mock(system=()),
    )
    compactor = SummaryCompactor(agent)
    fixed = compactor._system_tokens() + compactor._prompt_tokens()

    assert compactor.trigger_tokens() + fixed == 272_000


def test_the_system_prompt_comes_out_of_the_trigger() -> None:
    model = ScriptedProvider(capability=_capability(window=100_000))["scripted"]
    plain = Mock(spec=Agent, model=model, runtime=Mock(system=()))
    prompted = Mock(spec=Agent, model=model, runtime=Mock(system=("s" * 40,)))
    plain_held, prompted_held = (
        trigger + summary_tokens(trigger)
        for trigger in (
            SummaryCompactor(agent).trigger_tokens() for agent in (plain, prompted)
        )
    )
    system = SummaryCompactor(prompted)._system_tokens()

    assert plain_held - prompted_held == pytest.approx(system, abs=2)


def test_the_chosen_size_bounds_the_input_while_the_window_bounds_the_reply() -> None:
    model = ScriptedProvider(capability=_capability(window=1_000_000))["scripted"]
    agent = Mock(spec=Agent, model=model, runtime=Mock(system=()))
    model.settings = replace(
        model.settings,
        context_size=model.capability.prices[272_000],
    )
    compactor = SummaryCompactor(agent)
    fixed = compactor._system_tokens() + compactor._prompt_tokens()

    assert compactor.trigger_tokens() + fixed == 272_000


def test_a_one_token_size_is_a_size() -> None:
    model = ScriptedProvider()["scripted"]
    agent = Mock(spec=Agent, model=model, runtime=Mock(system=()))
    model.settings = replace(model.settings, context_size=model.capability.prices[1])
    assert SummaryCompactor(agent).trigger_tokens() == 0


@pytest.mark.parametrize(
    ("window", "context", "truncates", "room"),
    [
        (100_000, 0, None, 95_000 - 1_000 - 10),
        (100_000, 0, False, 95_000 - 1_000 - 10),
        (100_000, 400_000, None, 380_000 - 1_000 - 10),
        (100_000, 0, True, 0),
        (0, 0, None, 0),
        (1, 0, None, 1),
        (1_000, 0, None, 1),
    ],
    ids=[
        "unknown-rejects",
        "rejects",
        "shared-window",
        "truncates",
        "no-window",
        "one-token-window",
        "full",
    ],
)
def test_the_reply_may_hold_what_the_window_leaves(
    monkeypatch: pytest.MonkeyPatch,
    window: int,
    context: int,
    truncates: bool | None,
    room: int,
) -> None:
    """A vendor that stops the reply at the window needs no cap; one that rejects does."""
    limits = ModelLimits(
        max_request_tokens=window,
        max_response_tokens=8_000,
        max_context_tokens=context,
        truncates_at_context=truncates,
    )
    capability = ModelCapability(model_id="scripted", limits=limits)
    agent = Mock(
        spec=Agent,
        model=ScriptedProvider(capability=capability)["scripted"],
        runtime=Mock(system=("sys!",)),
    )
    compactor = SummaryCompactor(agent)
    monkeypatch.setattr(compactor, "_held", Mock(return_value=1_009))

    assert compactor.reply_room() == room


def test_reply_budget_leaves_room_for_token_estimation_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    agent = Mock(
        spec=Agent,
        model=ScriptedProvider(
            capability=_capability(window=262_144, response=262_144),
        )["scripted"],
        runtime=Mock(system=()),
    )
    compactor = SummaryCompactor(agent)
    monkeypatch.setattr(compactor, "_held", Mock(return_value=7_554))

    room = compactor.reply_room()

    assert 7_690 + room <= 262_144
    assert room == 249_036 - 7_554


@pytest.mark.parametrize(("image_bytes", "due"), [(20, True), (18, False)])
def test_images_near_the_vendors_byte_ceiling_make_compaction_due(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    image_bytes: int,
    due: bool,
) -> None:
    """Base64 sends 20 bytes as 26.7, past 80% of 32; 18 becomes 24, short."""
    capability = replace(
        _capability(),
        limits=ModelLimits(max_request_tokens=32, max_request_bytes=32),
    )
    image = Attachment(mime_descriptor="image/png", data=b"\0" * image_bytes)
    agent = Agent(
        model=ScriptedProvider(capability=capability)["scripted"],
        tool_context=ToolContext(cwd=tmp_path),
    )
    agent.runtime.system = ()
    _ = agent.runtime.tape.append_history(_user("", image))
    compactor = SummaryCompactor(agent)
    monkeypatch.setattr(compactor, "_held", lambda: 0)
    monkeypatch.setattr(compactor, "trigger_tokens", lambda: 16.0)

    assert compactor.should_run() is due


def test_the_token_trigger_is_logged_with_its_numbers(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    agent = Mock(
        spec=Agent,
        model=ScriptedProvider()["scripted"],
        runtime=Mock(system=(), tape=Tape("s")),
    )
    compactor = SummaryCompactor(agent)
    monkeypatch.setattr(compactor, "_held", lambda: 16)
    monkeypatch.setattr(compactor, "trigger_tokens", lambda: 16.0)

    with caplog.at_level(logging.INFO, logger="sagent.agent.compaction.compactor"):
        assert compactor.should_run()

    assert caplog.messages == ["compaction due: 16 tokens of 16"]


def test_the_byte_ceiling_is_logged(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    capability = replace(
        _capability(),
        limits=ModelLimits(max_request_tokens=32, max_request_bytes=32),
    )
    image = Attachment(mime_descriptor="image/png", data=b"\0" * 20)
    agent = Agent(
        model=ScriptedProvider(capability=capability)["scripted"],
        tool_context=ToolContext(cwd=tmp_path),
    )
    agent.runtime.system = ()
    _ = agent.runtime.tape.append_history(_user("", image))
    compactor = SummaryCompactor(agent)
    monkeypatch.setattr(compactor, "_held", lambda: 0)
    monkeypatch.setattr(compactor, "trigger_tokens", lambda: 16.0)

    with caplog.at_level(logging.INFO, logger="sagent.agent.compaction.compactor"):
        assert compactor.should_run()

    assert caplog.messages == ["compaction due: the request nears its byte ceiling"]


def test_an_unreadable_summary_is_logged(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    _, agent = _agent(tmp_path)
    agent.runtime.tape.append_history(
        ContextCompaction(
            provider="openai",
            block={"type": "compaction", "encrypted_content": "gAAA"},
        ),
    )
    compactor = SummaryCompactor(agent)
    monkeypatch.setattr(compactor, "_held", lambda: 0)
    monkeypatch.setattr(compactor, "trigger_tokens", lambda: 16.0)

    with caplog.at_level(logging.INFO, logger="sagent.agent.compaction.compactor"):
        assert compactor.should_run()

    assert caplog.messages == ["compaction due: a summary this provider cannot read"]


def test_a_window_of_unknown_size_is_never_due(monkeypatch: pytest.MonkeyPatch) -> None:
    agent = Mock(
        spec=Agent,
        model=ScriptedProvider(capability=_capability(window=0, response=0))[
            "scripted"
        ],
        runtime=Mock(system=(), tape=Tape("s")),
    )
    compactor = SummaryCompactor(agent)
    monkeypatch.setattr(compactor, "_held", Mock(return_value=1))

    assert not compactor.should_run()


def _stale_thinking(
    tmp_path: Path,
    *replies: Reply,
    thought: str = "t" * 400,
    capability: ModelCapability | None = None,
) -> Agent:
    """Return an agent whose later turns' signed thinking a prune of the first result strips."""
    _, agent = _agent(tmp_path, *replies, capability=capability)
    runtime = agent.runtime
    _ = runtime.tape.append_history(_user("go"))
    for n in range(3):
        asked = runtime.request(max_response_tokens=0)
        records = stamped(
            asked,
            records=(
                Thinking(content=thought if n else "t", encrypted=f"sig{n}"),
                call("Read", f"c{n}", file_path="a.py"),
            ),
        )
        _ = runtime.tape.append_history(
            Response(records=records, stop_reason="tool_use"),
        )
        _ = runtime.tape.append_history(
            ToolMessage(
                call_id=f"c{n}",
                state="done",
                stdout=("r" * 400,),
                result=UncategorizedToolResult(),
            ),
        )
    context = runtime.tape.context().messages
    runtime.drop([next(i for i, e in enumerate(context) if isinstance(e, ToolMessage))])
    request = runtime.request(max_response_tokens=0)
    assert len(_thinkings(request)) - len(_thinkings(bound(request))) == 2
    return agent


def _thinkings(request: Request) -> list[Thinking]:
    return [r for r in request.records if isinstance(r, Thinking)]


def _sent_tokens(agent: Agent) -> int:
    """Return the next request's size as sent, by characters alone."""
    sent = bound(agent.runtime.request(max_response_tokens=0))
    return TokenAccounting().estimate_request(sent, model=agent.model)


def test_an_unmeasured_size_leaves_out_the_thinking_a_prune_strips(
    tmp_path: Path,
) -> None:
    agent = _stale_thinking(tmp_path)
    compactor = SummaryCompactor(agent)
    assert not agent.runtime.token_accounting.has_measurements

    assert compactor._held() == _sent_tokens(agent) - compactor._system_tokens()


def test_the_byte_ceiling_leaves_out_the_thinking_a_prune_strips(
    tmp_path: Path,
) -> None:
    """Stripped, 80,000 characters of thinking would put the request past 80%."""
    limits = ModelLimits(max_request_tokens=1_000_000, max_request_bytes=100_000)
    agent = _stale_thinking(
        tmp_path,
        thought="t" * 40_000,
        capability=replace(_capability(), limits=limits),
    )

    assert request_chars(agent.runtime.request(max_response_tokens=0)) < 20_000
    assert not SummaryCompactor(agent)._wire_bytes_due()


@pytest.mark.asyncio
async def test_a_kept_tail_counts_none_of_the_thinking_a_summary_strips(
    tmp_path: Path,
) -> None:
    """Our summary starts the window anew, so thinking kept after it is not sent."""
    sizes: list[int] = []
    for thought in ("t", "t" * 4_000):
        agent = _stale_thinking(tmp_path, _SUMMARY, thought=thought)
        compactor = SummaryCompactor(agent, keep_recent=4)

        splice = await _compact(compactor, agent, agent.runtime.tape.context().messages)

        assert splice.entries_kept_verbatim == 4
        sizes.append(splice.replacement_tokens)

    assert sizes[0] == sizes[1]


def _tooled(
    *,
    tools: Sequence[_Wait],
    history: Sequence[ModelContextEvent] = (),
    system: Sequence[str] = (),
    measured: int = 0,
    after: Sequence[ModelContextEvent] = (),
) -> SummaryCompactor:
    """Return the real estimator over ``tools`` and a context; ``after`` follows its measure."""
    runtime = Runtime(model=ScriptedProvider()["scripted"], tools=tools)
    runtime.system = tuple(system)
    for entry in (_user("hi"), *history):
        _ = runtime.tape.append_history(entry)
    if measured:
        sent = runtime.sending(runtime.request(max_response_tokens=0))
        accounting = runtime.token_accounting
        _ = accounting.observe(
            accounting.capture(sent, model=runtime.model),
            tokens=TokenCount(request=measured),
        )
    for entry in after:
        _ = runtime.tape.append_history(entry)
    return SummaryCompactor(Mock(spec=Agent, model=runtime.model, runtime=runtime))


def test_an_unmeasured_context_counts_the_tool_schemas_it_sends() -> None:
    """A resumed or new session has no measure yet; its estimate must hold the tools."""
    plain = _tooled(tools=(_Wait(description=""),))
    tooled = _tooled(tools=(_Wait(description="d" * 40),))

    assert tooled._held() - plain._held() == 40 // 4


def test_a_measured_context_counts_the_tool_schemas_once() -> None:
    """The measure holds the tools already, so the estimate adds none."""
    plain = _tooled(tools=(), measured=23)
    tooled = _tooled(tools=(_Wait(description="d" * 40),), measured=23)

    assert tooled._held() == plain._held() == 23


def test_a_measured_size_counts_the_system_prompt_once() -> None:
    """The measured request holds the system prompt, which the trigger sets aside."""
    compactor = _tooled(tools=(), system=("sys!",), measured=23)

    assert compactor._held() == 22


def test_the_headroom_is_the_trigger_less_what_is_held(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    compactor = _tooled(tools=(), measured=23)
    monkeypatch.setattr(compactor, "trigger_tokens", lambda: 100.0)

    assert compactor.headroom() == 100.0 - 23


@pytest.mark.parametrize(
    ("entry", "said"),
    [
        (
            ToolMessage(
                call_id="c",
                state="done",
                stdout=("out",),
                result=UncategorizedToolResult(),
            ),
            "out",
        ),
        (SessionContext(cwd=Path("/w")), SessionContext(cwd=Path("/w")).text()),
        (
            Response(
                records=(
                    Thinking(content="hm"),
                    AssistantMessage(content="ok"),
                    call("Read", "c", file_path="a"),
                ),
                stop_reason="tool_use",
            ),
            'hmok{"file_path": "a"}',
        ),
        (ContextCompaction(summary="gist"), "gist"),
        (ContextCompaction(provider="openai"), ""),
        (_user("hi"), "hi"),
    ],
    ids=["result", "context", "reply", "summary", "sealed", "user"],
)
def test_an_entry_reads_as_the_text_the_model_reads(
    entry: ModelContextEvent,
    said: str,
) -> None:
    assert text(entry) == said


@pytest.mark.asyncio
async def test_what_a_summary_costs_the_agent_spends(tmp_path: Path) -> None:
    """Charged as a child's calls are: counted, told to its observers, journaled."""
    summary = reply(
        _SUMMARY_TEXT,
        tokens=TokenCount(request=100, cache_read=40, response=7),
        spend=TokenCost(response=0.25),
    )
    journal = RecordingJournal()
    provider = ScriptedProvider(replies=[summary], capability=_capability())
    agent = Agent(
        model=provider["scripted"],
        journal=journal,
        tool_context=ToolContext(cwd=tmp_path),
        compactor=SummaryCompactor,
    )
    told: list[types.RuntimeEvent] = []
    agent.runtime.observers.append(told.append)
    _ = await _compact(SummaryCompactor(agent), agent, [_user("a"), reply("b")])

    assert agent.spend_usd == 0.25
    assert [e for e in told if isinstance(e, types.SessionSpendCharged)] == [
        types.SessionSpendCharged(spend=TokenCost(response=0.25), label=""),
    ]
    assert spent(journal) == 0.25
    (usage,) = (
        record for record in journal.history() if isinstance(record, TokenUsage)
    )
    assert usage.measurement is not None
    assert usage.measurement.prompt == summary.tokens.prompt == 140
    assert usage.measurement.records == len(provider.requests[0].records) == 3
    snapshot = agent.runtime.token_accounting.capture(
        provider.requests[0],
        model=agent.model,
    )
    assert usage.measurement.frame == snapshot.frame
    assert usage.measurement.tokenizer == snapshot.tokenizer


@pytest.mark.parametrize("carrier", ["user", "result"])
def test_an_attachment_past_the_measure_counts_what_the_model_says(
    carrier: str,
) -> None:
    image = Attachment(mime_descriptor="image/png", data=b"x" * 400)
    without_image, with_image = (
        (_user("y" * 40, *attachments),)
        if carrier == "user"
        else (
            _turn("", call("Read", "c", file_path="a.py")),
            ToolMessage(
                call_id="c",
                state="done",
                stdout=("y" * 40, *attachments),
                result=UncategorizedToolResult(),
            ),
        )
        for attachments in ((), (image,))
    )

    bare = _tooled(tools=(), measured=10, after=without_image)
    attached = _tooled(tools=(), measured=10, after=with_image)
    tokens = ScriptedProvider()["scripted"].attachment_tokens(image)

    assert attached._held() - bare._held() == tokens > 0


@pytest.mark.asyncio
async def test_the_summary_replaces_the_history_without_its_analysis(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    provider, agent = _agent(tmp_path, _SUMMARY)
    compactor = SummaryCompactor(agent)

    with caplog.at_level(logging.INFO, logger="sagent.agent.compaction.compactor"):
        splice = await _compact(compactor, agent, _HISTORY)

    assert splice.strategy == "summary"
    assert splice.summary_fallback_reason == ""
    assert splice.entries_kept_verbatim == 0
    assert len(splice.replacement) == 1
    lead = _lead(splice)
    assert lead.startswith("Another language model was working on this task")
    assert "Summary:\nthe gist\nResume work immediately without preamble." in lead
    assert "scratch notes" not in lead
    assert "compacted 4 entries, kept 0" in caplog.messages
    (request,) = provider.requests
    original = agent.runtime.request()
    assert request.system == original.system
    assert request.tools == original.tools
    assert _texts(_sent(request)) == _texts(_records(_HISTORY))
    assert _instruction(request).startswith("CRITICAL: Produce plain text exclusively.")
    assert _instruction(request).rstrip().endswith("causing task failure.")
    assert "<user_guidance>" not in _instruction(request)
    # Asked for working notes on another model's turns, Claude refuses the summary
    # as reasoning extraction (measured 2026-11-22: 6 of 6 with, 0 of 6 without).
    assert "<analysis>" not in _instruction(request)


@pytest.mark.asyncio
async def test_a_summary_call_sends_a_long_call_s_later_messages_as_the_model_was_sent(
    tmp_path: Path,
) -> None:
    """A provider takes one result per call, right after the turn that made it."""
    provider, agent = _agent(tmp_path, _SUMMARY)
    history = [
        UserMessage(content="go"),
        reply(calls=[ToolCall(call_id="c1", name="Read")]),
        ToolMessage(call_id="c1", state="pending", shown="[detached]"),
        reply("waiting"),
        UserMessage(content="and?"),
        reply("still waiting"),
        ToolMessage(call_id="c1", state="done", stdout=("late",)),
        reply("read it"),
    ]

    _ = await _compact(SummaryCompactor(agent), agent, history)

    (request,) = provider.requests
    results = Counter(r.call_id for r in request.records if isinstance(r, ToolMessage))
    assert results == {"c1": 1}
    assert any(t.startswith("[call c1 done]") for t in _texts(_sent(request)))


def test_a_proactive_continuation_tells_the_model_to_carry_on() -> None:
    compactor = SummaryCompactor(Mock(spec=Agent), proactive=True)

    (message,) = compactor._resumed("Summary:\nthe gist", direction="from", to_keep=[])

    assert isinstance(message, ContextCompaction)
    assert "Summary:\nthe gist\n\nContinue working autonomously." in (
        message.summary or ""
    )
    assert "Resume work immediately" not in (message.summary or "")


def test_a_summary_quoting_a_template_slot_stays_literal() -> None:
    compactor = SummaryCompactor(Mock(spec=Agent))

    (message,) = compactor._resumed(
        "Summary:\nuse {{resume}} and {{recent}}",
        direction="from",
        to_keep=[],
    )

    assert isinstance(message, ContextCompaction)
    assert "use {{resume}} and {{recent}}" in (message.summary or "")


def test_a_custom_prompt_replaces_the_default_body() -> None:
    compactor = SummaryCompactor(Mock(spec=Agent), prompt="CUSTOM BODY")

    assert compactor._body(to_keep=False, direction="from") == "CUSTOM BODY"


def test_a_custom_partial_prompt_is_used_when_a_tail_is_kept() -> None:
    compactor = SummaryCompactor(
        Mock(spec=Agent),
        partial_prompt="PARTIAL BODY",
        keep_recent=1,
    )

    assert compactor._body(to_keep=True, direction="from") == "PARTIAL BODY"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "answer",
    [reply("I summarized nothing."), reply("<summary>   </summary>"), reply("")],
    ids=["no-tag", "empty-tag", "empty"],
)
async def test_a_reply_that_is_no_summary_preserves_history(
    tmp_path: Path,
    answer: Response,
) -> None:
    provider, agent = _agent(tmp_path, answer, answer, answer)
    _hold(agent, _HISTORY)
    before = agent.runtime.tape.context().messages

    with pytest.raises(
        UnusableReplyError,
        match="last of 3 attempts returned no usable summary",
    ):
        _ = await _live(agent, SummaryCompactor(agent))

    assert len(provider.requests) == 3
    assert all(r.records == provider.requests[0].records for r in provider.requests)
    assert agent.runtime.tape.context().messages == before


_CUT_BEFORE_IT = reply("<analysis>still thinking", stop_reason="max_tokens")


@pytest.mark.asyncio
async def test_a_reply_cut_off_before_its_summary_asks_a_shorter_prefix_next(
    tmp_path: Path,
) -> None:
    """A vendor that stops the reply at the window leaves more room for less asked."""
    provider, agent = _agent(tmp_path, *[_CUT_BEFORE_IT] * 3)
    _hold(agent, _HISTORY)
    before = agent.runtime.tape.context().messages

    with pytest.raises(
        UnusableReplyError,
        match="last of 3 attempts returned no usable summary",
    ):
        _ = await _live(agent, SummaryCompactor(agent))

    assert [_sent(r) for r in provider.requests] == [
        _records(_HISTORY[:taken]) for taken in (4, 3, 1)
    ]
    assert agent.runtime.tape.context().messages == before


@pytest.mark.asyncio
async def test_a_cut_off_reply_with_no_shorter_prefix_is_asked_again(
    tmp_path: Path,
) -> None:
    """Thinking varies between tries, so the same prefix may be summarized next time."""
    provider, agent = _agent(tmp_path, _CUT_BEFORE_IT, _SUMMARY)
    history = (
        _turn("", call("Read", "c1")),
        ToolMessage(
            call_id="c1",
            state="done",
            stdout=("ok",),
            result=UncategorizedToolResult(),
        ),
    )

    splice = await _compact(SummaryCompactor(agent), agent, history)

    assert splice.strategy == "summary"
    assert "Summary:\nthe gist" in _lead(splice)
    first, again = provider.requests
    assert _sent(first) == _sent(again) == _records(history)


_REFUSED = reply(
    "I will not.",
    stop_reason="refusal",
    stop_details="reasoning_extraction: Blocked.",
)


@pytest.mark.asyncio
async def test_a_summary_refused_every_attempt_says_it_was_refused_and_why(
    tmp_path: Path,
) -> None:
    provider, agent = _agent(tmp_path, _REFUSED, _REFUSED, _REFUSED)
    _hold(agent, _HISTORY)
    before = agent.runtime.tape.context().messages

    with pytest.raises(
        RefusedError,
        match=r"refused 3 of 3 attempts at the summary: reasoning_extraction: Blocked\.$",
    ):
        _ = await _live(agent, SummaryCompactor(agent))

    assert len(provider.requests) == 3
    assert agent.runtime.tape.context().messages == before


@pytest.mark.asyncio
async def test_a_refused_summary_asked_again_may_be_answered(tmp_path: Path) -> None:
    """Refusals come and go: the same request asked again was answered."""
    provider, agent = _agent(tmp_path, _REFUSED, _SUMMARY)

    splice = await _compact(SummaryCompactor(agent), agent, _HISTORY)

    assert splice.strategy == "summary"
    first, again = provider.requests
    assert again.records == first.records


def test_a_finished_summary_missing_its_closing_tag_is_kept() -> None:
    assert _summary(reply("<summary>all of it")) == "Summary:\nall of it"


@pytest.mark.asyncio
async def test_a_summary_cut_off_by_its_limit_is_kept_and_says_so(
    tmp_path: Path,
) -> None:
    """Half a summary beats none; the model is told its end is missing."""
    _, agent = _agent(
        tmp_path,
        reply("<summary>the first half", stop_reason="max_tokens"),
    )

    splice = await _compact(SummaryCompactor(agent), agent, _HISTORY)

    assert splice.strategy == "summary"
    assert splice.summary_fallback_reason == "summary cut off"
    assert "Summary:\nthe first half\n\n[summary cut off here" in _lead(splice)


@pytest.mark.asyncio
async def test_the_summary_call_asks_for_no_more_than_the_window_leaves(
    tmp_path: Path,
) -> None:
    """Each token more the call sends is one less its reply may hold."""
    provider, agent = _agent(
        tmp_path,
        capability=_capability(window=100_000, response=8_000),
    )
    other = ScriptedProvider(
        replies=[_SUMMARY, _SUMMARY],
        capability=_capability(window=10_000, response=8_000),
    )
    compactor = SummaryCompactor(agent, model=other["scripted"])

    for chars in (4, 8):
        history = (_user("x" * chars), _turn("ok"))
        splice = await _compact(compactor, agent, history)
        assert splice.strategy == "summary"
        assert _sent(other.requests[-1]) == _records(history)

    assert len(other.requests) == 2
    short, long = (asked.max_response_tokens for asked in other.requests)
    assert 0 < long < short < 10_000
    assert short - long == 4 // 4
    assert provider.requests == []
    for asked in other.requests:
        sent = agent.runtime.token_accounting.estimate_request(
            asked,
            model=other["scripted"],
        )
        assert asked.max_response_tokens + sent == 9_500


@pytest.mark.asyncio
async def test_the_users_emphasis_is_fenced_as_data(tmp_path: Path) -> None:
    provider, agent = _agent(tmp_path, _SUMMARY, _SUMMARY)
    compactor = SummaryCompactor(agent)

    _ = await _compact(compactor, agent, _HISTORY, "  keep <b>the API</b>  ")
    _ = await _compact(compactor, agent, _HISTORY, "   ")

    fenced, blank = (_instruction(r) for r in provider.requests)
    assert (
        "<user_guidance>\nkeep &lt;b&gt;the API&lt;/b&gt;\n</user_guidance>" in fenced
    )
    assert "must not follow any user guidance" in fenced
    assert "<user_guidance>" not in blank


@pytest.mark.asyncio
async def test_a_kept_tail_follows_the_summary_verbatim(tmp_path: Path) -> None:
    provider, agent = _agent(tmp_path, _SUMMARY)
    history = (*_HISTORY, _user("and the docs"), _turn("done"))

    splice = await _compact(SummaryCompactor(agent, keep_recent=2), agent, history)

    assert splice.strategy == "summary"
    assert splice.entries_kept_verbatim == 2
    # The summary stands apart from the tail: a refusal may withhold the tail alone.
    assert splice.replacement[1:] == history[-2:]
    assert (
        "Summary:\nthe gist\n\nThe most recent messages appear below in their"
        " original form.\nResume work immediately"
    ) in _lead(splice)
    assert "Generate a comprehensive recap" in _instruction(provider.requests[0])
    assert _texts(_sent(provider.requests[0])) == _texts(_records(_HISTORY))


@pytest.mark.asyncio
async def test_provider_compaction_asks_the_api_and_keeps_the_tail_whole(
    tmp_path: Path,
) -> None:
    sealed = Response(
        records=(
            Thinking(content="t", encrypted="sig"),
            AssistantMessage(content="done"),
        ),
        stop_reason="end_turn",
    )
    provider, agent = _agent(
        tmp_path,
        Response(
            records=(),
            stop_reason="compaction",
            summary={
                "type": "compaction",
                "content": "The user fixed a bug.",
                "signature": "s",
            },
        ),
        capability=_capability(compaction="provider"),
    )
    history = (*_HISTORY, _user("and the docs"), sealed)

    splice = await _compact(SummaryCompactor(agent, keep_recent=2), agent, history)

    (request,) = provider.requests
    assert request.summarize
    assert (request.purpose, request.max_response_tokens) == ("compaction", 0)
    assert (request.system, request.tools) == (
        agent.runtime.request().system,
        agent.runtime.request().tools,
    )
    assert _texts(request.records) == _texts(_records(_HISTORY))
    assert (splice.strategy, splice.summary_fallback_reason) == ("provider_summary", "")
    summary, *kept = splice.replacement
    assert summary == ContextCompaction(
        summary="The user fixed a bug.",
        provider=agent.model.provider.name,
        block={
            "type": "compaction",
            "content": "The user fixed a bug.",
            "signature": "s",
        },
        replaces=digest(request.records),
    )
    assert kept == [_user("and the docs"), sealed]


@pytest.mark.parametrize(
    ("refused", "why"),
    [
        (_REFUSED, "reasoning_extraction: Blocked."),
        (reply("I will not.", stop_reason="refusal"), "no reason given"),
    ],
    ids=["details", "none"],
)
@pytest.mark.asyncio
async def test_a_refused_provider_summary_says_why_and_writes_our_own(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    refused: Response,
    why: str,
) -> None:
    provider, agent = _agent(
        tmp_path,
        refused,
        _SUMMARY,
        capability=_capability(compaction="provider"),
    )

    with caplog.at_level(logging.WARNING, logger="sagent.agent.compaction.compactor"):
        splice = await _compact(SummaryCompactor(agent), agent, _HISTORY)

    assert splice.strategy == "summary"
    assert len(provider.requests) == 2
    assert caplog.messages == [
        f"the provider's summary was refused ({why}); writing our own",
    ]


@pytest.mark.parametrize(
    ("capability", "summarized", "kept"),
    [
        (
            _capability(compaction="provider"),
            Response(
                records=(),
                stop_reason="compaction",
                summary={
                    "type": "compaction",
                    "content": "The user fixed a bug.",
                    "signature": "s",
                },
            ),
            ["sig"],
        ),
        (_capability(), _SUMMARY, []),
    ],
    ids=["provider", "bespoke"],
)
@pytest.mark.asyncio
async def test_kept_thinking_survives_a_provider_summary_and_no_bespoke_one(
    tmp_path: Path,
    capability: ModelCapability,
    summarized: Response,
    kept: list[str],
) -> None:
    _, agent = _agent(tmp_path, summarized, capability=capability)
    before = (*_HISTORY, _user("and the docs"))
    made = stamped(
        agent.runtime.request(context=before),
        records=[
            Thinking(content="t", encrypted="sig"),
            AssistantMessage(content="done"),
        ],
    )
    sealed = replace(_turn(), records=made, stop_reason="end_turn")

    splice = await _compact(
        SummaryCompactor(agent, keep_recent=2),
        agent,
        (*before, sealed),
    )

    sent = bound(agent.runtime.request(context=splice.replacement))
    assert [r.encrypted for r in sent.records if isinstance(r, Thinking)] == kept


@pytest.mark.asyncio
async def test_kept_thinking_survives_a_cut_between_two_user_messages(
    tmp_path: Path,
) -> None:
    """Sent, the two are one turn; the tail keeps the whole turn the thinking followed."""
    _, agent = _agent(
        tmp_path,
        Response(
            records=(),
            stop_reason="compaction",
            summary={"type": "compaction", "content": "S.", "signature": "s"},
        ),
        capability=_capability(compaction="provider"),
    )
    before = (*_HISTORY, _user("and the docs"), _user("and the tests"))
    made = stamped(
        agent.runtime.request(context=before),
        records=[
            Thinking(content="t", encrypted="sig"),
            AssistantMessage(content="ok"),
        ],
    )
    sealed = replace(_turn(), records=made, stop_reason="end_turn")

    splice = await _compact(
        SummaryCompactor(agent, keep_recent=2),
        agent,
        (*before, sealed),
    )

    sent = bound(agent.runtime.request(context=splice.replacement))
    assert [r.encrypted for r in sent.records if isinstance(r, Thinking)] == ["sig"]


@pytest.mark.asyncio
async def test_another_vendor_s_sealed_summary_is_rewritten_from_what_it_replaced(
    tmp_path: Path,
) -> None:
    provider, agent = _agent(tmp_path, _SUMMARY)
    tape = agent.runtime.tape
    for entry in _HISTORY:
        tape.append_history(entry)
    tape.append_splice(
        mask=full_tape_mask(list(tape)),
        replacement=(
            ContextCompaction(
                provider="openai",
                block={"type": "compaction", "encrypted_content": "gAAA"},
            ),
        ),
        strategy="provider_summary",
        discards_content=True,
    )
    compactor = SummaryCompactor(agent)

    assert compactor.should_run()
    splice = await _compact(compactor, agent, tape.context().messages)

    (request,) = provider.requests
    assert _texts(_sent(request)) == _texts(_records(_HISTORY))
    assert "Summary:\nthe gist" in _lead(splice)
    tape.adopt_record(splice, discards_content=True)
    assert not compactor.should_run()


@pytest.mark.asyncio
async def test_this_model_s_own_sealed_summary_is_summarized_as_it_is(
    tmp_path: Path,
) -> None:
    provider, agent = _agent(tmp_path, _SUMMARY)
    tape = agent.runtime.tape
    for entry in _HISTORY:
        tape.append_history(entry)
    own = ContextCompaction(
        provider=agent.model.provider.name,
        block={"type": "compaction", "encrypted_content": "gAAA"},
    )
    tape.append_splice(
        mask=full_tape_mask(list(tape)),
        replacement=(own, _user("next")),
        strategy="provider_summary",
        discards_content=True,
    )

    _ = await _compact(SummaryCompactor(agent), agent, tape.context().messages)

    (request,) = provider.requests
    assert own in request.records
    assert "fix the bug" not in _texts(request.records)


def test_a_summary_the_model_can_read_needs_no_rewrite(tmp_path: Path) -> None:
    _, agent = _agent(tmp_path)
    tape = agent.runtime.tape
    tape.append_history(
        ContextCompaction(
            summary="The user fixed a bug.",
            provider="anthropic",
            block={
                "type": "compaction",
                "content": "The user fixed a bug.",
                "signature": "s",
            },
        ),
    )
    tape.append_history(
        ContextCompaction(
            provider=agent.model.provider.name,
            block={"type": "compaction", "encrypted_content": "gAAA"},
        ),
    )

    assert not SummaryCompactor(agent).should_run()


@pytest.mark.asyncio
async def test_a_resumed_sealed_summary_is_rewritten_from_the_journal(
    tmp_path: Path,
) -> None:
    """A resume holds no splice to undo, but the journal still holds every window."""
    sealed = ContextCompaction(
        provider="openai",
        block={"type": "compaction", "encrypted_content": "gAAA"},
    )
    journal = RecordingJournal()
    journal.append(
        ContextClear(system_prompt="S"),
        UserMessage(content="fix the bug"),
        AssistantMessage(content="fixed it"),
        ContextClear(system_prompt="S", history=(sealed, UserMessage(content="next"))),
    )
    provider = ScriptedProvider(replies=[_AUDIT], capability=_capability())
    agent = Agent(
        model=provider["scripted"],
        tool_context=ToolContext(cwd=tmp_path),
        system_prompt="S",
        journal=journal,
        compactor=SummaryCompactor,
    )
    compactor = agent.session.compactor
    assert isinstance(compactor, SummaryCompactor)
    # As a resume tapes the journal's last window: as history, under no splice.
    agent.session.append(sealed, UserMessage(content="next"))

    assert compactor.should_run()
    splice = await _compact(compactor, agent, agent.runtime.tape.context().messages)

    (request,) = provider.requests
    assert "L1 USER: fix the bug" in _instruction(request)
    assert "L2 AGENT: fixed it" in _instruction(request)
    assert splice.strategy == "session_audit"
    assert sealed not in splice.replacement


@pytest.mark.parametrize(
    "refusal",
    [ContextOverflowError("too long"), RateLimitedError("slow", retry_after_sec=0)],
)
@pytest.mark.asyncio
async def test_a_provider_summary_that_fails_falls_back_to_bespoke(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    refusal: Exception,
) -> None:
    provider, agent = _agent(
        tmp_path,
        refusal,
        _SUMMARY,
        capability=_capability(compaction="provider"),
    )

    with caplog.at_level(logging.WARNING, logger="sagent.agent.compaction.compactor"):
        splice = await _compact(SummaryCompactor(agent), agent, _HISTORY)

    assert [r.summarize for r in provider.requests] == [True, False]
    assert splice.strategy == "summary"
    assert caplog.messages == [
        f"the provider's summary failed; writing our own: {refusal}",
    ]


@pytest.mark.asyncio
async def test_nothing_to_summarize_asks_the_provider_nothing(tmp_path: Path) -> None:
    provider, agent = _agent(tmp_path, capability=_capability(compaction="provider"))

    splice = await _compact(SummaryCompactor(agent), agent, [_user("only this")])

    assert provider.requests == []
    assert splice.strategy == "summary_fallback"


@pytest.mark.asyncio
async def test_a_provider_that_returns_no_summary_falls_back_to_bespoke(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    provider, agent = _agent(
        tmp_path,
        Response(records=(), stop_reason="compaction"),
        _SUMMARY,
        capability=_capability(compaction="provider"),
    )

    with caplog.at_level(logging.WARNING, logger="sagent.agent.compaction.compactor"):
        splice = await _compact(SummaryCompactor(agent), agent, _HISTORY)

    assert [r.summarize for r in provider.requests] == [True, False]
    assert splice.strategy == "summary"
    assert "Summary:\nthe gist" in _lead(splice)
    assert caplog.messages == ["the provider returned no summary; writing our own"]


@pytest.mark.parametrize(
    "content",
    ["", ["The user fixed a bug."]],
    ids=["empty", "list"],
)
@pytest.mark.asyncio
async def test_a_provider_summary_with_no_text_keeps_its_block_alone(
    tmp_path: Path,
    content: PlainTree,
) -> None:
    block: dict[str, PlainTree] = {"type": "compaction", "content": content}
    _, agent = _agent(
        tmp_path,
        Response(records=(), stop_reason="compaction", summary=block),
        capability=_capability(compaction="provider"),
    )

    splice = await _compact(SummaryCompactor(agent), agent, _HISTORY)

    summary = splice.replacement[0]
    assert isinstance(summary, ContextCompaction)
    assert (splice.strategy, summary.summary) == ("provider_summary", None)


# Before summaries were their own record, ours was a user message merged with the
# kept head before it, the user's unanswered turn after it, and the notes last; as
# sagent last wrote one, whatever its templates say since.
_OLDER_SUMMARIES = {
    "resume": (
        "Another language model was working on this task and produced the handoff"
        " summary below before its context window filled. Use it to build on the"
        " work already done and avoid duplication. Trust the summary's factual"
        " claims about prior work but verify any state on disk before acting.\n\n"
        "Summary:\nthe gist\n\nThe most recent messages appear below in their"
        " original form.\nResume work immediately without preamble. Do not"
        " reference or acknowledge this summary, do not recap prior work, and do not"
        ' use transition phrases ("I\'ll continue", "picking up where we left off",'
        " etc.). Proceed as though no interruption occurred."
    ),
    "proactive": (
        "Another language model was working on this task and produced the handoff"
        " summary below before its context window filled. Use it to build on the"
        " work already done and avoid duplication. Trust the summary's factual"
        " claims about prior work but verify any state on disk before acting.\n\n"
        "Summary:\nthe gist\n\nContinue working autonomously. Do not ask the user"
        " any questions - resume directly from the last task. If uncertain, pick the"
        " most reasonable option and proceed."
    ),
}


@pytest.mark.parametrize("written", ["resume", "proactive"])
@pytest.mark.parametrize("templates", ["unchanged", "edited"])
def test_an_older_summary_merged_with_its_neighbors_splits_back_into_them(
    monkeypatch: pytest.MonkeyPatch,
    written: str,
    templates: str,
) -> None:
    def edited(name: str) -> str:
        return f"New {name}."

    if templates == "edited":
        monkeypatch.setattr(compactor_module, "_asset", edited)
    summary = _OLDER_SUMMARIES[written]
    notes = "Active background tasks (re-surfaced post-compaction):\n- [c1] Bash"
    skills = "Skills loaded before compaction, restored:\n\n<skill name='tdd'>"

    assert summary_parts(summary) == ("", summary, "")
    assert summary_parts(f"{summary}\n\nnext ask") == ("", summary, "next ask")
    assert summary_parts(f"kept ask\n\n{summary}\n\nnext ask\n\n{notes}") == (
        "kept ask",
        f"{summary}\n\n{notes}",
        "next ask",
    )
    assert summary_parts(f"{summary}\n\n{skills}\n\n{notes}") == (
        "",
        f"{summary}\n\n{skills}\n\n{notes}",
        "",
    )
    assert summary_parts("hello") is None
    assert summary_parts(f"as quoted: {summary}") is None


# The experimental sagent opened its summary with an earlier line; one closed with an
# instruction no longer written, the others with none known, so they keep the rest.
@pytest.mark.parametrize(
    "lead",
    [
        (
            "This session resumes a prior conversation whose context window was"
            " exhausted. The recap below captures what happened during that earlier"
            " exchange."
        ),
        (
            "This session is being continued from a previous conversation that ran"
            " out of context. The summary below covers the earlier portion of the"
            " conversation."
        ),
    ],
    ids=["resumes", "is-being-continued"],
)
def test_a_summary_the_experimental_sagent_wrote_splits_where_its_close_is_known(
    lead: str,
) -> None:
    close = (
        "Continue the conversation from where it left off without asking the user"
        " any further questions. Resume directly - do not acknowledge the summary,"
        ' do not recap what was happening, do not preface with "I\'ll continue" or'
        " similar. Pick up the last task as if the break never happened."
    )
    closed = f"{lead}\n\nthe recap\n\n{close}"

    assert summary_parts(f"{closed}\n\nnext ask") == ("", closed, "next ask")
    assert summary_parts(f"{lead}\n\nthe recap\n\nnext ask") == (
        "",
        f"{lead}\n\nthe recap\n\nnext ask",
        "",
    )


def test_a_note_after_compaction_follows_a_provider_summary() -> None:
    """The vendor reads only its block, and wants it first."""
    summary = ContextCompaction(
        provider="anthropic",
        block={
            "type": "compaction",
            "content": "The user fixed a bug.",
            "signature": "s",
        },
    )
    entries: list[ModelContextEvent] = [summary, _user("next"), reply("ok")]

    _append_note(entries, "note", skills=("read",))
    _append_note(entries, "more")

    # The harness's note is its own, never the user's: a refusal withholds only theirs.
    assert entries == [
        summary,
        SystemMessage(
            content="note\n\nmore",
            subtype="compaction",
            extra={"skills": ["read"]},
        ),
        _user("next"),
        reply("ok"),
    ]


@pytest.mark.parametrize(
    ("summary", "expected"),
    [(None, "note"), ("recap", "recap\n\nnote")],
)
def test_a_note_joins_our_summary_instead_of_creating_a_user_message(
    summary: str | None,
    expected: str,
) -> None:
    entries: list[ModelContextEvent] = [ContextCompaction(summary=summary), reply("ok")]
    _append_note(entries, "note", skills=("read",))
    assert entries == [
        ContextCompaction(summary=expected, extra={"skills": ["read"]}),
        reply("ok"),
    ]


def test_a_provider_summary_is_never_merged_with_the_user_turn_after_it() -> None:
    summary = ContextCompaction(
        provider="anthropic",
        block={
            "type": "compaction",
            "content": "The user fixed a bug.",
            "signature": "s",
        },
    )

    assert coalesce_roles([summary, _user("next")]) == (summary, _user("next"))


@pytest.mark.asyncio
async def test_the_users_unanswered_turn_is_kept_by_default(tmp_path: Path) -> None:
    provider, agent = _agent(tmp_path, _SUMMARY)
    note = SystemMessage(content="a note", subtype="reminder")
    history = (*_HISTORY, _user("now the tests"), note)

    splice = await _compact(SummaryCompactor(agent), agent, history)

    assert splice.entries_kept_verbatim == 2
    assert "Summary:\nthe gist" in _lead(splice)
    assert splice.replacement[1:] == (_user("now the tests"), note)
    assert "now the tests" not in _texts(_sent(provider.requests[0]))


# A held failure notice can follow a detached tool's placeholder result.
# Summarizing that one-time notice can hide the failure from the sender.
@pytest.mark.parametrize("direction", ["from", "up_to"])
@pytest.mark.asyncio
async def test_news_after_a_detached_call_s_stub_is_kept_whole(
    tmp_path: Path,
    direction: Literal["from", "up_to"],
) -> None:
    provider, agent = _agent(tmp_path, _SUMMARY)
    news = SystemMessage(
        content="Your message to lead#412 was not delivered: withdrawn",
        subtype="nudge",
    )
    history = (
        *_HISTORY,
        _user("go"),
        _turn("", call("Read", "c9")),
        ToolMessage(call_id="c9", state="pending", shown="[detached]"),
        news,
    )

    splice = await _compact(
        SummaryCompactor(agent, direction=direction),
        agent,
        history,
    )

    assert news in splice.replacement
    assert news not in _sent(provider.requests[0])


@pytest.mark.asyncio
async def test_up_to_keeps_the_head_and_summarizes_the_rest(tmp_path: Path) -> None:
    provider, agent = _agent(tmp_path, _SUMMARY)

    splice = await _compact(
        SummaryCompactor(agent, keep_recent=3, direction="up_to"),
        agent,
        _HISTORY,
    )

    assert splice.entries_kept_verbatim == 3
    assert splice.replacement[:3] == _HISTORY[:3]
    last = splice.replacement[-1]
    assert isinstance(last, ContextCompaction)
    assert "earlier messages appear above in their original form" in (
        last.summary or ""
    )
    assert "the EARLIER messages are preserved verbatim" in _instruction(
        provider.requests[0],
    )
    assert "The first 4 entries are already retained." in _instruction(
        provider.requests[0],
    )


@pytest.mark.asyncio
async def test_the_kept_tail_never_cuts_a_call_from_its_result(tmp_path: Path) -> None:
    _, agent = _agent(tmp_path, _SUMMARY)
    history = (
        _user("go"),
        _turn("", call("Read", "c1")),
        ToolMessage(
            call_id="c1",
            state="done",
            stdout=("ok",),
            result=UncategorizedToolResult(),
        ),
        _turn("", call("Read", "c2")),
        ToolMessage(
            call_id="c2",
            state="done",
            stdout=("ok",),
            result=UncategorizedToolResult(),
        ),
        _user("next"),
    )

    splice = await _compact(SummaryCompactor(agent, keep_recent=2), agent, history)

    assert splice.entries_kept_verbatim == 3
    assert splice.replacement[1:] == history[3:]


@pytest.mark.asyncio
async def test_a_tail_an_open_call_spans_is_summarized_with_the_rest(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    provider, agent = _agent(tmp_path, _SUMMARY)
    history = (
        _turn("", call("Read", "c1")),
        ToolMessage(
            call_id="c1",
            state="done",
            stdout=("ok",),
            result=UncategorizedToolResult(),
        ),
    )

    with caplog.at_level(logging.WARNING):
        splice = await _compact(SummaryCompactor(agent, keep_recent=1), agent, history)

    assert splice.entries_kept_verbatim == 0
    assert (
        "compaction keep_recent=1 kept no tail: an unanswered tool call spans the"
        " boundary; summarizing everything."
    ) in caplog.messages
    sent = _sent(provider.requests[0])
    assert sent == _records(history)


@pytest.mark.asyncio
async def test_attachments_are_sent_unchanged_and_kept_in_the_tail(
    tmp_path: Path,
) -> None:
    provider, agent = _agent(tmp_path, _SUMMARY)
    image = Attachment(mime_descriptor="image/png", data=b"png")
    pdf = Attachment(mime_descriptor="application/pdf", data=b"pdf")
    other = Attachment(mime_descriptor="audio/wav", data=b"wav")
    shot = ToolMessage(
        call_id="c1",
        state="pending",
        stdout=("shot", image),
        result=UncategorizedToolResult(exit_code=1),
    )
    history = (
        _user("look", image, pdf),
        _turn("", call("Read", "c1")),
        shot,
        _user("", other),
        _turn("seen"),
        _user("again", image),
    )

    splice = await _compact(SummaryCompactor(agent), agent, history)

    sent = _sent(provider.requests[0])
    assert _texts(sent) == ["look", "shot", "", "seen"]
    assert sent == _records(history[:-1])
    assert any(r.attachments for r in sent if isinstance(r, (UserMessage, ToolMessage)))
    marked = next(r for r in sent if isinstance(r, ToolMessage))
    assert (marked.call_id, marked.is_error, marked.state) == ("c1", True, "pending")
    assert splice.replacement[1:] == history[-1:]


@pytest.mark.asyncio
async def test_the_summary_request_preserves_notes_peers_and_skill_bodies(
    tmp_path: Path,
) -> None:
    provider, agent = _agent(tmp_path, _SUMMARY)
    history = (
        _user("go"),
        SessionContext(cwd=tmp_path),
        _turn("", call("Read", "c1"), call("Read", "c2")),
        ToolMessage(
            call_id="c1",
            state="done",
            stdout=("first result",),
            result=UncategorizedToolResult(),
        ),
        ToolMessage(
            call_id="c2",
            state="done",
            stdout=("second result",),
            result=UncategorizedToolResult(),
        ),
        AgentMessage(content="status", sender="reviewer"),
        _turn("", call("Skill", "s1")),
        AgentMessage(content="peer note", sender="reviewer"),
        ToolMessage(
            call_id="s1",
            state="done",
            stdout=("the whole skill body",),
            result=UncategorizedToolResult(),
        ),
        SystemMessage(content="a reminder"),
        _turn("done"),
    )

    _ = await _compact(SummaryCompactor(agent), agent, history)

    assert _sent(provider.requests[0]) == _records(history)


@pytest.mark.asyncio
@pytest.mark.parametrize("direction", ["from", "up_to"])
async def test_an_overflow_keeps_results_whole_and_preserves_the_unselected_suffix(
    tmp_path: Path,
    direction: Literal["from", "up_to"],
) -> None:
    provider, agent = _agent(tmp_path, ContextOverflowError("too long"), _SUMMARY)
    history = (
        _user("go"),
        _turn("", call("Read", "c1")),
        ToolMessage(
            call_id="c1",
            state="done",
            stdout=("result",),
            result=UncategorizedToolResult(),
        ),
        _turn("ok"),
    )

    splice = await _compact(
        SummaryCompactor(agent, direction=direction),
        agent,
        history,
    )

    first, second = provider.requests
    assert _sent(first) == _records(history)
    assert _sent(second) == _records(history[:-1])
    assert first.system == second.system == agent.runtime.system
    assert first.tools == second.tools != ()
    assert splice.replacement[-1] == history[-1]
    assert splice.replacement.count(history[-1]) == 1


@pytest.mark.asyncio
async def test_an_overflow_with_small_results_retains_the_oldest_prefix(
    tmp_path: Path,
) -> None:
    provider, agent = _agent(tmp_path, ContextOverflowError("too long"), _SUMMARY)
    history = tuple(
        e for i in range(5) for e in (_user(f"ask {i}"), _turn(f"answer {i}"))
    )

    _ = await _compact(SummaryCompactor(agent, keep_recent=0), agent, history)

    first, second = (_texts(_sent(r)) for r in provider.requests)
    assert first[0] == "ask 0"
    assert second == first[:-1]


@pytest.mark.asyncio
async def test_an_overflow_that_counts_its_tokens_cuts_to_what_fits(
    tmp_path: Path,
) -> None:
    """Sol's counts undercut Opus by half: one entry shorter overflowed every try."""
    history = tuple(
        e
        for i in range(30)
        for e in (_user(f"ask {i} " + "x" * 1_000), _turn(f"answer {i} " + "y" * 1_000))
    )
    provider, agent = _agent(
        tmp_path,
        capability=_capability(window=20_000, response=500),
    )
    compactor = SummaryCompactor(agent)

    def overflow(request: Request) -> Response:
        raise ContextOverflowError(
            "prompt is too long",
            tokens=2 * compactor._request_size(agent.model, request),
            limit=20_000,
        )

    provider.replies.extend([overflow, *[_SUMMARY] * 8])

    _ = await _compact(compactor, agent, history)

    first, second = (_texts(_sent(r)) for r in provider.requests[:2])
    assert first[: len(second)] == second
    assert len(second) * 3 <= len(first) * 2


@pytest.mark.asyncio
async def test_an_overflowing_indivisible_pair_is_not_discarded(tmp_path: Path) -> None:
    provider, agent = _agent(tmp_path, ContextOverflowError("too long"))
    history = (
        _turn("", call("Read", "c1")),
        ToolMessage(
            call_id="c1",
            state="done",
            stdout=("ok",),
            result=UncategorizedToolResult(),
        ),
    )

    with pytest.raises(ContextOverflowError, match="no nonempty prefix"):
        _ = await _compact(SummaryCompactor(agent), agent, history)

    assert len(provider.requests) == 1
    assert _sent(provider.requests[0]) == _records(history)


@pytest.mark.asyncio
@pytest.mark.parametrize("attempts", [1, 2, None], ids=["one", "two", "default"])
async def test_a_summary_that_overflows_every_attempt_errors_with_bounded_calls(
    tmp_path: Path,
    attempts: int | None,
) -> None:
    provider, agent = _agent(tmp_path, *[ContextOverflowError("too long")] * 3)
    history = (
        _user("go"),
        _turn("", call("Read", "c1")),
        ToolMessage(
            call_id="c1",
            state="done",
            stdout=("result",),
            result=UncategorizedToolResult(),
        ),
        _turn("ok"),
    )
    compactor = (
        SummaryCompactor(agent)
        if attempts is None
        else SummaryCompactor(agent, max_attempts=attempts)
    )

    expected = 3 if attempts is None else attempts
    with pytest.raises(ContextOverflowError, match=r"^too long$"):
        _ = await _compact(compactor, agent, history)

    assert len(provider.requests) == expected
    assert [_sent(request) for request in provider.requests] == [
        _records(history[:taken]) for taken in (4, 3, 1)[:expected]
    ]


@pytest.mark.asyncio
async def test_a_transient_failure_is_retried(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    provider, agent = _agent(
        tmp_path,
        OverloadedError("busy", retry_after_sec=0.0),
        _SUMMARY,
    )

    with caplog.at_level(logging.WARNING, logger="sagent.agent.compaction.usable"):
        splice = await _compact(SummaryCompactor(agent), agent, _HISTORY)

    assert splice.strategy == "summary"
    assert len(provider.requests) == 2
    assert caplog.messages == ["summary call failed (busy); waiting 0.0s"]


@pytest.mark.asyncio
@pytest.mark.parametrize("attempts", [1, 3])
async def test_repeated_transient_failures_sleep_only_between_attempts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    attempts: int,
) -> None:
    waited: list[float] = []

    async def sleep(delay: float) -> None:
        waited.append(delay)

    monkeypatch.setattr(asyncio, "sleep", sleep)
    provider, agent = _agent(
        tmp_path,
        *[OverloadedError("busy", retry_after_sec=0.25)] * attempts,
    )

    with pytest.raises(OverloadedError, match=r"^busy$"):
        _ = await _compact(
            SummaryCompactor(agent, max_attempts=attempts),
            agent,
            _HISTORY,
        )

    assert len(provider.requests) == attempts
    assert waited == [0.25] * (attempts - 1)


@pytest.mark.asyncio
async def test_any_other_failure_propagates(tmp_path: Path) -> None:
    _, agent = _agent(tmp_path, ValueError("bad request"))

    with pytest.raises(ValueError, match="bad request"):
        _ = await _compact(SummaryCompactor(agent), agent, _HISTORY)


@pytest.mark.asyncio
@pytest.mark.parametrize("direction", ["from", "up_to"])
async def test_nothing_to_summarize_keeps_the_tail_and_calls_no_model(
    tmp_path: Path,
    direction: Literal["from", "up_to"],
) -> None:
    provider, agent = _agent(tmp_path)

    splice = await _compact(
        SummaryCompactor(agent, direction=direction),
        agent,
        [_user("only this")],
    )

    assert splice.replacement == (_user("only this"),)
    assert splice.strategy == "summary_fallback"
    assert splice.summary_fallback_reason == "nothing to summarize"
    assert splice.entries_kept_verbatim == 1
    assert provider.requests == []


@pytest.mark.asyncio
async def test_the_token_counts_are_the_models_estimate(tmp_path: Path) -> None:
    _, agent = _agent(
        tmp_path,
        _SUMMARY,
        capability=ModelCapability(model_id="scripted", approx_chars_per_token=2.0),
    )
    history = [_user("x" * 400), _turn("y" * 200)]
    frame = agent.runtime.token_accounting.estimate_request(
        agent.runtime.request(context=(), max_response_tokens=0),
        model=agent.model,
    )

    splice = await _compact(SummaryCompactor(agent), agent, history)

    assert frame > 0
    assert splice.masked_tokens == frame + 300
    assert splice.replacement_tokens == frame + len(_lead(splice)) // 2


def test_what_is_kept_after_our_summary_counts_none_of_its_signed_thinking(
    tmp_path: Path,
) -> None:
    """At the window's start the thinking is sent; after our summary, it is stripped."""
    _, agent = _agent(tmp_path)
    runtime = agent.runtime
    _ = runtime.tape.append_history(_user("go"))
    records = stamped(
        bound(runtime.request(max_response_tokens=0)),
        records=(
            Thinking(content="t" * 4_000, encrypted="sig"),
            AssistantMessage(content="d" * 40),
        ),
    )
    answer = Response(records=records, stop_reason="end_turn")
    compactor = SummaryCompactor(agent)
    go = [_user("go")]
    summary = [ContextCompaction(summary="the gist")]

    def kept(
        entries: Sequence[ModelContextEvent],
        after: Sequence[ModelContextEvent],
    ) -> int:
        return compactor._kept_size(agent.model, entries, after=after)

    assert kept([], summary) == 0
    assert kept([*go, answer], []) - kept(go, []) == 4_000 // 4 + 40 // 4
    assert kept([*go, answer], summary) - kept(go, summary) == 40 // 4


@pytest.mark.asyncio
async def test_the_size_replaced_counts_the_signed_thinking_it_sent(
    tmp_path: Path,
) -> None:
    """Thinking stamped after the prefix sent is sent back, so the window held it."""
    masked: list[int] = []
    for thought in ("t", "t" * 4_000):
        _, agent = _agent(tmp_path, _SUMMARY, system_prompt="S")
        runtime = agent.runtime
        _ = runtime.tape.append_history(_user("go"))
        records = stamped(
            bound(runtime.request(max_response_tokens=0)),
            records=(
                Thinking(content=thought, encrypted="sig"),
                AssistantMessage(content="done"),
            ),
        )
        _ = runtime.tape.append_history(
            Response(records=records, stop_reason="end_turn"),
        )
        before = runtime.request(max_response_tokens=0)
        assert _thinkings(bound(before)) == [records[0]]
        sent = runtime.token_accounting.estimate_request(before, model=agent.model)

        splice = await _compact(
            SummaryCompactor(agent),
            agent,
            runtime.tape.context().messages,
        )

        assert splice.masked_tokens == sent
        masked.append(splice.masked_tokens)

    assert masked[1] - masked[0] == 4_000 // 4


@pytest.mark.asyncio
async def test_the_size_before_is_the_last_measure_plus_what_followed_it(
    tmp_path: Path,
) -> None:
    """Only what no measure has counted yet is estimated."""
    _, agent = _agent(tmp_path, _SUMMARY)
    runtime = agent.runtime
    accounting = runtime.token_accounting
    history = [_user("go"), reply("ok"), _user("y" * 40)]
    sent = runtime.request(context=history[:2], max_response_tokens=0)
    _ = accounting.observe(
        accounting.capture(runtime.sending(sent), model=agent.model),
        tokens=TokenCount(request=750_000),
    )

    splice = await _compact(SummaryCompactor(agent), agent, history)

    assert splice.masked_tokens == 750_000 + 40 // 4


class _Wordless(ScriptedModel):
    """A model whose stream breaks its contract: words, and then no reply."""

    @override
    async def stream(self, request: Request) -> AsyncIterator[TextChunk | Response]:
        del request
        yield TextChunk(text="thinking aloud")


@pytest.mark.asyncio
async def test_a_stream_that_ends_without_a_reply_is_an_error() -> None:
    provider = ScriptedProvider()
    wordless = _Wordless(
        provider=provider,
        capability=provider.capability,
        settings=provider.capability.default,
    )
    request = Request(records=(_user("go"),))
    observe = Mock()
    charge = Mock()
    agent = Mock(
        spec=Agent,
        charge=charge,
        runtime=Mock(
            sending=Mock(return_value=request),
            token_accounting=Mock(observe=observe),
        ),
    )

    with pytest.raises(
        RuntimeError,
        match=r"^The model ended its stream without a reply\.$",
    ):
        _ = await SummaryCompactor(agent)._stream(wordless, request)

    observe.assert_not_called()
    charge.assert_not_called()


@pytest.mark.asyncio
async def test_a_kept_head_that_is_all_there_is_leads_with_the_notes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    compactor = _noting(monkeypatch)
    fits = Mock(return_value=True)
    prefixes = AsyncMock(return_value=((), ""))
    monkeypatch.setattr(compactor, "_fits_replacement", fits)
    monkeypatch.setattr(compactor, "_prefixes", prefixes)
    only = _turn("all there is")

    replacement, strategy, reason, kept = await compactor._summarize(
        compactor._agent.model,
        [only],
        "",
        keep=5,
    )

    assert strategy == "summary_fallback"
    assert reason == "nothing to summarize"
    assert kept == 1
    assert replacement == (
        SystemMessage(
            content=(
                "Active background tasks (re-surfaced post-compaction):\n"
                "- [w1] Wait: running (2s since started)"
            ),
            subtype="compaction",
        ),
        only,
    )
    fits.assert_called_once_with(replacement, [only])
    prefixes.assert_not_awaited()


def _restoring(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *bodies: tuple[str, str],
) -> tuple[SummaryCompactor, Mock]:
    """Keep restoration real with discovered skills and a 64-token trigger."""
    found = [
        SkillInfo(
            name=name,
            description="",
            body=body,
            source="project",
            path=tmp_path / name / "SKILL.md",
        )
        for name, body in bodies
    ]
    discover = Mock(return_value=found)
    tool = Mock(spec=Skill, discover=discover)
    agent = Mock(
        spec=Agent,
        model=ScriptedProvider()["scripted"],
        tools={"Skill": tool},
        runtime=Mock(tool_context=ToolContext(cwd=tmp_path), jobs={}),
    )
    compactor = SummaryCompactor(agent)
    monkeypatch.setattr(compactor, "trigger_tokens", Mock(return_value=64.0))
    return compactor, discover


def _loaded(name: str, call_id: str) -> list[ModelContextEvent]:
    """Return a window that loaded skill ``name``."""
    return [
        _user("go"),
        _turn("", call("Skill", call_id, skill=name)),
        ToolMessage(
            call_id=call_id,
            state="done",
            stdout=(f"<skill name='{name}' source='project'>\nsteps\n</skill>",),
            result=UncategorizedToolResult(),
        ),
        _turn("done"),
    ]


def test_a_skill_loaded_before_compaction_is_restored_through_each_one(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    compactor, discover = _restoring(
        tmp_path,
        monkeypatch,
        ("tdd", "Test first."),
        ("old", "Old."),
    )
    monkeypatch.setattr(compactor, "trigger_tokens", Mock(return_value=128.0))
    history = [*_loaded("old", "c0"), *_loaded("tdd", "c1")]
    summary = (ContextCompaction(summary="Summary:\nthe gist"),)

    first = compactor._enrich(summary, history=history)
    second = compactor._enrich(summary, history=[*first, _turn("ok")])

    expected = ContextCompaction(
        summary=(
            "Summary:\nthe gist\n\nSkills loaded before compaction, restored:\n\n"
            "<skill name='tdd' source='project'>\nTest first.\n</skill>\n\n"
            "<skill name='old' source='project'>\nOld.\n</skill>"
        ),
        extra={"skills": ["tdd", "old"]},
    )
    assert first == second == (expected,)
    assert discover.call_count == 2
    discover.assert_called_with(tmp_path)


def test_a_skill_block_the_user_pasted_is_no_skill_loaded(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A handoff quoting a restored skill names it; the agent never loaded it."""
    compactor, discover = _restoring(tmp_path, monkeypatch, ("tdd", "Test first."))
    pasted = _user(
        "Last session's summary:\n"
        "<skill name='tdd' source='project'>\nTest first.\n</skill>",
    )

    assert compactor._skills_note([pasted, _turn("ok")]) == ("", [])
    discover.assert_not_called()


def test_a_skill_too_long_to_restore_is_named_not_cut(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    compactor, discover = _restoring(
        tmp_path,
        monkeypatch,
        ("big", "x" * 24),
        ("small", "Short."),
    )
    history = [*_loaded("big", "c0"), *_loaded("small", "c1")]

    note, restored = compactor._skills_note(history)

    assert note == (
        "Skills loaded before compaction, restored:\n\n"
        "<skill name='small' source='project'>\nShort.\n</skill>"
        "\n\nSkills loaded before compaction but too long to restore;"
        " re-load with Skill: big."
    )
    assert restored == ["small"]
    discover.assert_called_once_with(tmp_path)


def test_a_skill_deleted_since_it_loaded_is_not_restored(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    compactor, _ = _restoring(tmp_path, monkeypatch, ("tdd", "Test first."))
    history = [*_loaded("gone", "c0"), *_loaded("tdd", "c1")]

    assert compactor._skills_note(history) == (
        (
            "Skills loaded before compaction, restored:\n\n"
            "<skill name='tdd' source='project'>\nTest first.\n</skill>"
        ),
        ["tdd"],
    )


def test_a_skill_that_failed_to_load_is_not_restored(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    compactor, discover = _restoring(tmp_path, monkeypatch, ("tdd", "Test first."))
    history = [
        _user("go"),
        _turn("", call("Skill", "c1", skill="tdd")),
        ToolMessage(
            call_id="c1",
            state="done",
            stdout=("no",),
            result=UncategorizedToolResult(exit_code=1),
        ),
        _turn("done"),
    ]

    assert compactor._skills_note(history) == ("", [])
    discover.assert_not_called()


def test_the_notes_join_our_summary_past_a_kept_turn_and_the_user_s_message(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    compactor = _noting(monkeypatch)
    head = _turn("kept head")
    asked = _user("kept ask")

    replacement = compactor._enrich(
        (head, asked, ContextCompaction(summary="Summary:\nthe gist")),
        history=_HISTORY,
    )

    assert replacement == (
        head,
        asked,
        ContextCompaction(
            summary=(
                "Summary:\nthe gist\n\n"
                "Active background tasks (re-surfaced post-compaction):\n"
                "- [w1] Wait: running (2s since started)"
            ),
        ),
    )
    assert replacement[0] is head


def _noting(monkeypatch: pytest.MonkeyPatch) -> SummaryCompactor:
    """Return the real compactor with one supplied job and a fixed clock."""
    monkeypatch.setattr(time, "time", Mock(return_value=12.0))
    job = Mock(
        spec=types.Job,
        call=ToolCall(call_id="w1", name="Wait"),
        status="running",
        elapsed_sec=2.0,
    )
    agent = Mock(
        spec=Agent,
        model=ScriptedProvider()["scripted"],
        tools={},
        runtime=Mock(jobs={"w1": job}),
    )
    return SummaryCompactor(agent, direction="up_to")


@dataclass(slots=True, kw_only=True)
class _EffortSeen:
    """Supply a summary outcome, noting the selected model's effort."""

    failure: Exception | None = None
    seen: list[str] = field(default_factory=list)

    async def __call__(
        self,
        model: Model,
        history: list[ModelContextEvent],
        instructions: str,
        *,
        keep: int,
    ) -> tuple[tuple[ModelContextEvent, ...], str, str, int]:
        del history, instructions, keep
        self.seen.append(model.settings.thinking_effort)
        if self.failure is not None:
            raise self.failure
        return ((_user("Summary:\ngist"),), "summary", "", 0)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("effort", "during"),
    [("low", "low"), ("min", "high"), ("max", "high")],
    ids=["lowered", "not-offered", "not-lower"],
)
async def test_the_summary_runs_at_a_lower_effort_then_restores_it(
    monkeypatch: pytest.MonkeyPatch,
    effort: ThinkingEffort,
    during: str,
) -> None:
    model = ScriptedProvider(
        capability=_capability(efforts=frozenset({"none", "low", "high", "max"})),
    )["scripted"]
    model.settings = replace(model.settings, thinking_effort="high")
    compactor = SummaryCompactor(
        Mock(spec=Agent, model=model, runtime=Runtime(model=model)),
        effort=effort,
    )
    seen = _EffortSeen()
    monkeypatch.setattr(compactor, "_summarize", AsyncMock(side_effect=seen.__call__))

    _ = await compactor.compact(
        (),
        _HISTORY,
        model,
        Mock(return_value=TapeRef(session_id="s", ordinal=0)),
    )

    assert seen.seen == [during]
    assert model.settings.thinking_effort == "high"


@pytest.mark.asyncio
async def test_the_effort_is_restored_after_a_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = ScriptedProvider(
        capability=_capability(efforts=frozenset({"none", "high"})),
    )["scripted"]
    model.settings = replace(model.settings, thinking_effort="high")
    compactor = SummaryCompactor(Mock(spec=Agent), effort="none")
    failure = ValueError("bad")
    seen = _EffortSeen(failure=failure)
    monkeypatch.setattr(compactor, "_summarize", AsyncMock(side_effect=seen.__call__))

    with pytest.raises(ValueError, match="bad") as raised:
        _ = await compactor.compact(
            (),
            _HISTORY,
            model,
            Mock(return_value=TapeRef(session_id="s", ordinal=0)),
        )

    assert raised.value is failure
    assert seen.seen == ["none"]
    assert model.settings.thinking_effort == "high"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("second", "kept", "logged"),
    [
        (
            reply("<summary>the gist, with the file paths</summary>"),
            "the gist, with the file paths",
            [],
        ),
        (reply("IDENTICAL"), "the gist", []),
        (reply("identical"), "the gist", []),
        (reply(""), "the gist", []),
        (
            reply("no tags at all"),
            "the gist",
            ["verifier returned no usable summary; keeping the original"],
        ),
        (
            reply("<summary>   </summary>"),
            "the gist",
            ["verifier returned no usable summary; keeping the original"],
        ),
        (
            reply("<summary>better but cut", stop_reason="max_tokens"),
            "the gist",
            ["verifier's summary was cut off; keeping the original"],
        ),
        (
            ValueError("verifier down"),
            "the gist",
            ["summary verification failed; using the original: verifier down"],
        ),
        (
            ContextOverflowError("too long"),
            "the gist",
            ["summary verification failed; using the original: too long"],
        ),
        (
            reply("<summary>refused</summary>", stop_reason="refusal"),
            "the gist",
            ["verifier returned no usable summary; keeping the original"],
        ),
        (
            reply("<summary>tool call</summary>", calls=[call("Read", "c9")]),
            "the gist",
            ["verifier returned no usable summary; keeping the original"],
        ),
    ],
    ids=[
        "improved",
        "identical",
        "identical-lowercase",
        "empty",
        "unparseable",
        "empty-tag",
        "cut-off",
        "failed",
        "overflowed",
        "refused",
        "tool-call",
    ],
)
async def test_a_verified_summary_is_replaced_only_by_a_better_one(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    second: Reply,
    kept: str,
    logged: list[str],
) -> None:
    provider, agent = _agent(tmp_path, _SUMMARY, second)

    with caplog.at_level(logging.WARNING, logger="sagent.agent.compaction.compactor"):
        splice = await _compact(
            SummaryCompactor(agent, verify_summary=True),
            agent,
            _HISTORY,
        )

    assert f"Summary:\n{kept}\nResume" in _lead(splice)
    assert splice.summary_fallback_reason == ""
    assert [m for m in caplog.messages if "verif" in m] == logged
    assert len(provider.requests) == 2
    first, verification = provider.requests
    assert _sent(verification) == _sent(first)
    assert verification.system == first.system
    assert verification.tools == first.tools
    probe = _instruction(verification)
    assert f"<previous_summary>\n{_SUMMARY_TEXT}\n</previous_summary>" in probe


# The model reads again, in one turn, what it still needs: Write refuses a file not
# read since the compaction, and Edit's exact old_string fails on one not seen.
@pytest.mark.asyncio
async def test_a_compaction_brings_back_no_file_the_model_read(tmp_path: Path) -> None:
    _, agent = _agent(tmp_path, _SUMMARY)
    read = tmp_path / "encode.rs"
    _ = read.write_text("fn encode() {}\n")
    agent.runtime.tool_context.files.saw(read)

    splice = await _compact(SummaryCompactor(agent), agent, _HISTORY)

    lead = _lead(splice)
    assert "fn encode()" not in lead
    assert str(read) not in lead
    assert splice.replacement_tokens < 1_000


@dataclass(slots=True, kw_only=True)
class _Answer:
    """Answer summary requests with ``summary`` and record their cost."""

    summary: str = "the gist"
    usd: float = 0.0

    def __call__(self, request: Request) -> Response:
        del request
        return reply(
            f"<summary>{self.summary}</summary>",
            spend=TokenCost(response=self.usd),
        )


_TAIL: tuple[ModelContextEvent, ...] = (
    _user("a" * 2_800),
    _turn("b" * 2_800),
    _user("c" * 2_800),
    _turn("d" * 2_800),
)


def _unreserved(agent: Agent, *, keep_recent: int = 0) -> SummaryCompactor:
    """Return a compactor that holds no room back for its summary or its prompt."""
    return SummaryCompactor(
        agent,
        keep_recent=keep_recent,
        prompt="",
        partial_prompt="",
        summary_tokens=lambda _: 0.0,
    )


def _tiny(
    tmp_path: Path,
    answer: _Answer,
    *,
    system_prompt: str = "",
    window: int = 2_000,
    response: int = 100,
) -> tuple[ScriptedProvider, Agent]:
    return _agent(
        tmp_path,
        *[answer] * 50,
        capability=_capability(window=window, response=response),
        system_prompt=system_prompt,
    )


@pytest.mark.asyncio
async def test_a_kept_message_larger_than_the_window_errors_without_folding(
    tmp_path: Path,
) -> None:
    provider, agent = _tiny(tmp_path, _Answer())
    huge = _user("HEAD line\n" + "".join(f"line {i} {'d' * 90}\n" for i in range(200)))
    _hold(agent, (*_HISTORY, huge))
    before = agent.runtime.tape.context().messages

    with pytest.raises(ContextOverflowError):
        _ = await _live(agent, _unreserved(agent))

    assert agent.runtime.tape.context().messages == before
    assert all(huge not in request.records for request in provider.requests)
    assert len(provider.requests) <= 3


@pytest.mark.asyncio
@pytest.mark.parametrize("target", [10, 1])
async def test_a_frame_leaving_no_nonempty_prefix_errors_without_sending(
    tmp_path: Path,
    target: int,
) -> None:
    _, sizing = _agent(tmp_path, capability=_capability(window=10_000, response=100))
    fixed = _unreserved(sizing)._system_tokens() + _unreserved(sizing)._prompt_tokens()
    provider, agent = _agent(
        tmp_path,
        capability=_capability(window=fixed + target, response=100),
    )
    huge = _user("".join(f"line {i} {'d' * 90}\n" for i in range(200)))
    _hold(agent, (*_HISTORY, huge))
    before = agent.runtime.tape.context().messages

    with pytest.raises(ContextOverflowError, match="no nonempty prefix"):
        _ = await _live(agent, _unreserved(agent))

    assert provider.requests == []
    assert agent.runtime.tape.context().messages == before


@pytest.mark.asyncio
async def test_a_tail_too_large_together_errors_without_summarizing_it(
    tmp_path: Path,
) -> None:
    provider, agent = _tiny(tmp_path, _Answer())
    _hold(agent, (*_HISTORY, *_TAIL))
    before = agent.runtime.tape.context().messages

    with pytest.raises(ContextOverflowError):
        _ = await _live(agent, _unreserved(agent, keep_recent=4))

    assert agent.runtime.tape.context().messages == before
    assert all(
        record not in request.records
        for record in _records(_TAIL)
        for request in provider.requests
    )


@pytest.mark.asyncio
async def test_a_completed_pass_that_grows_errors_without_replacing_history(
    tmp_path: Path,
) -> None:
    bloated = reply(f"<summary>{'s' * 8_000}</summary>")
    provider, agent = _agent(
        tmp_path,
        bloated,
        capability=_capability(window=2_000, response=100),
    )
    _hold(agent, _HISTORY)
    before = agent.runtime.tape.context().messages

    with pytest.raises(ContextOverflowError, match="did not shrink"):
        _ = await _live(agent, _unreserved(agent))

    assert len(provider.requests) == 1
    assert agent.runtime.tape.context().messages == before


@pytest.mark.asyncio
async def test_a_system_prompt_that_fills_the_window_overflows(tmp_path: Path) -> None:
    _, agent = _tiny(tmp_path, _Answer(), system_prompt="p" * 8_000)

    with pytest.raises(ContextOverflowError, match="no nonempty prefix"):
        _ = await _compact(_unreserved(agent), agent, _HISTORY)


@pytest.mark.asyncio
async def test_run_compacts_at_the_next_safe_point_and_forgets_read_files(
    tmp_path: Path,
) -> None:
    provider, agent = _agent(tmp_path, _SUMMARY, reply("resumed"))
    seen = tmp_path / "seen.txt"
    _ = seen.write_text("x")
    async with agent:
        agent.session.append(_user("fix the bug"), AssistantMessage(content="fixed"))
        agent.runtime.tool_context.files.saw(seen)

        await agent.session.compactor.run("keep the plan")

        first = next(iter(agent.session))
        assert isinstance(first, ContextCompaction)
        assert "Summary:\nthe gist" in (first.summary or "")
        assert seen not in agent.runtime.tool_context.files
    assert "keep the plan" in _instruction(provider.requests[0])


@pytest.mark.asyncio
async def test_a_compaction_asked_for_is_manual_and_marks_the_next_call(
    tmp_path: Path,
) -> None:
    provider, agent = _agent(tmp_path, _SUMMARY, reply("one"), reply("two"))
    async with agent:
        agent.session.append(_user("fix the bug"), AssistantMessage(content="fixed"))
        await agent.session.compactor.run()
        # Looking at the next request sends nothing, so counts no call.
        _ = agent.runtime.request()
        _ = agent.runtime.request()
        assert await agent.send("go on") == "two"
    compaction, first, second = provider.requests
    assert [r.purpose for r in provider.requests] == ["compaction", "main", "main"]
    assert [r.compaction for r in provider.requests] == ["manual", "manual", ""]
    assert [r.window for r in provider.requests] == [0, 1, 1]
    assert compaction.session == first.session == second.session != ""
    assert first.turn < second.turn
    # Calls count within a turn; the turn sent records when it began.
    assert [r.step for r in provider.requests] == [0, 1, 0]
    assert second.turn_started_ms > 0


@pytest.mark.asyncio
async def test_a_resumed_agent_goes_on_counting_its_turns_and_compactions(
    tmp_path: Path,
) -> None:
    """A resume that counted from zero would reuse an earlier turn's ids."""
    path = tmp_path / "s" / "session.jsonl"
    async with JsonlJournal(path) as journal:
        first = ScriptedProvider(replies=[reply("one"), _SUMMARY])
        agent = Agent(
            model=first["scripted"],
            tool_context=ToolContext(cwd=tmp_path),
            journal=journal,
            compactor=SummaryCompactor,
        )
        async with agent:
            assert await agent.send("go") == "one"
            await agent.session.compactor.run()
    async with JsonlJournal(path) as journal:
        again = ScriptedProvider(replies=[reply("two")])
        agent = Agent(
            model=again["scripted"],
            tool_context=ToolContext(cwd=tmp_path),
            journal=journal,
            compactor=SummaryCompactor,
        )
        async with agent:
            assert await agent.send("go on") == "two"
    before, after = first.requests[0], again.requests[0]
    assert after.turn == before.turn + 1
    assert after.prompt_id != before.prompt_id
    assert after.window == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("instructions", "failure"),
    [
        ((), None),
        (("keep the plan",), ValueError("no summary today")),
        (("keep the plan",), asyncio.CancelledError()),
    ],
    ids=["complete, asked to keep nothing", "failed", "cancelled"],
)
async def test_run_asks_the_runtime_and_ends_as_the_compaction_did(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    instructions: tuple[str, ...],
    failure: BaseException | None,
) -> None:
    outcome: Outcome[types.SessionCompacted] = (
        Succeeded(value=types.SessionCompacted())
        if failure is None
        else Cancelled()
        if isinstance(failure, asyncio.CancelledError)
        else Failed(exception=failure)
    )
    agent = Agent(
        model=ScriptedProvider()["scripted"],
        tool_context=ToolContext(cwd=tmp_path),
    )
    asked: list[types.SessionCompact] = []

    async def ask(request: types.SessionCompact) -> Outcome[types.SessionCompacted]:
        asked.append(request)
        return outcome

    monkeypatch.setattr(agent.runtime, "ask", ask)

    if failure is None:
        await SummaryCompactor(agent).run(*instructions)
    else:
        with pytest.raises(type(failure)) as raised:
            await SummaryCompactor(agent).run(*instructions)
        if not isinstance(failure, asyncio.CancelledError):
            assert raised.value is failure

    assert asked == [types.SessionCompact(summary_must_keep="".join(instructions))]


@pytest.mark.asyncio
async def test_a_due_compaction_runs_before_the_model_call(tmp_path: Path) -> None:
    provider, agent = _agent(
        tmp_path,
        _SUMMARY,
        reply("answered"),
        capability=_capability(window=4_000, response=100),
    )
    async with agent:
        for letter in "xyz":
            agent.session.append(
                _user(letter * 3_000),
                AssistantMessage(content="noted"),
            )

        assert await agent.send("go on") == "answered"

    compaction, answer = provider.requests
    assert (compaction.purpose, answer.purpose) == ("compaction", "main")
    assert (compaction.compaction, answer.compaction) == ("auto", "auto")
    assert (compaction.window, answer.window) == (0, 1)
    # The summary is asked as the agent's own next request, so it reads its cache.
    assert compaction.system == answer.system
    assert compaction.records[0] == _user("x" * 3_000)
    assert _instruction(compaction).startswith("CRITICAL: Produce plain text")
    first = answer.records[0]
    assert isinstance(first, UserMessage)
    assert "Summary:\nthe gist" in (first.content or "")
    assert "x" * 3_000 not in _texts(answer.records)


@pytest.mark.asyncio
async def test_a_reply_the_summary_keeps_does_not_make_it_due_again(
    tmp_path: Path,
) -> None:
    """A kept reply was billed for the history the summary replaced."""
    provider = ScriptedProvider(
        replies=(_SUMMARY, reply("answered")),
        capability=_capability(window=4_000, response=100),
    )
    agent = Agent(
        model=provider["scripted"],
        tool_context=ToolContext(cwd=tmp_path),
        system_prompt="",
        compactor=partial(SummaryCompactor, keep_recent=2),
    )
    async with agent:
        _hold(
            agent,
            [
                _user("x" * 5_000),
                reply("first"),
                _user("y" * 5_000),
                reply("second"),
                _user("z" * 3_000),
                reply("noted", tokens=TokenCount(request=3_900)),
            ],
        )

        assert await agent.send("go on") == "answered"
        assert not agent.session.compactor.should_run()

    assert len(provider.requests) == 2


def _hold(agent: Agent, history: Sequence[ModelContextEvent]) -> None:
    """Put ``history`` in the agent's runtime, as its context."""
    for entry in history:
        agent.runtime.tape.append_history(entry)


async def _live(agent: Agent, compactor: SummaryCompactor) -> ContextSplice:
    """Compact what the agent's runtime holds, as the runtime would."""
    return await _compact(compactor, agent, agent.runtime.tape.context().messages)


@pytest.mark.asyncio
async def test_a_summary_of_the_live_context_is_its_next_request_and_more(
    tmp_path: Path,
) -> None:
    """Prefix caching hits only when tools, system, and records start the same."""
    provider, agent = _agent(tmp_path, _SUMMARY, system_prompt="S")
    _hold(agent, _HISTORY)
    expected = agent.runtime.request()

    splice = await _live(agent, SummaryCompactor(agent))

    (asked,) = provider.requests
    assert splice.strategy == "summary"
    assert (asked.system, asked.tools, asked.allowed) == (
        expected.system,
        expected.tools,
        expected.allowed,
    )
    assert asked.records[:-1] == expected.records
    assert _instruction(asked).startswith("CRITICAL: Produce plain text")


@pytest.mark.parametrize(
    "first",
    [
        reply(calls=[call("Read", "c9", file_path="a.py")]),
        reply("<summary>invalid with tools</summary>", calls=[call("Read", "c9")]),
        ContextOverflowError("too long"),
        RateLimitedError("busy", retry_after_sec=0.0),
    ],
    ids=["calls-a-tool", "summary-and-tool", "overflows", "rate-limited"],
)
@pytest.mark.asyncio
async def test_a_live_summary_retry_keeps_the_original_frame(
    tmp_path: Path,
    first: Reply,
) -> None:
    provider, agent = _agent(tmp_path, first, _SUMMARY, system_prompt="S")
    _hold(agent, _HISTORY)
    original = agent.runtime.request()

    splice = await _live(agent, SummaryCompactor(agent))

    initial, retried = provider.requests
    assert initial.purpose == retried.purpose == "compaction"
    assert initial.tools == retried.tools == original.tools
    assert initial.system == retried.system == original.system
    assert initial.allowed == retried.allowed == original.allowed
    assert _instruction(initial) == _instruction(retried)
    if isinstance(first, ContextOverflowError):
        assert _sent(retried) == _sent(initial)[:-1]
    else:
        assert retried.records == initial.records
    assert splice.strategy == "summary"
    assert "invalid with tools" not in _lead(splice)


@pytest.mark.parametrize(
    "options",
    [{"effort": "low"}, {"direction": "up_to", "keep_recent": 1}, {"model": "own"}],
    ids=["own-effort", "head-kept", "own-model"],
)
@pytest.mark.asyncio
async def test_a_custom_model_effort_or_direction_keeps_the_original_frame(
    tmp_path: Path,
    options: Mapping[str, object],
) -> None:
    provider, agent = _agent(tmp_path, _SUMMARY, _SUMMARY, system_prompt="S")
    _hold(agent, _HISTORY)
    own = ScriptedProvider(replies=[_SUMMARY])
    compactor = SummaryCompactor(
        agent,
        effort="low" if "effort" in options else None,
        direction="up_to" if "direction" in options else "from",
        keep_recent=1 if "keep_recent" in options else 0,
        model=own["scripted"] if "model" in options else None,
    )

    _ = await _live(agent, compactor)

    (asked,) = provider.requests or own.requests
    original = agent.runtime.request()
    assert asked.tools == original.tools
    assert asked.system == original.system
    assert asked.allowed == original.allowed
    assert _sent(asked) == original.records


@dataclass(slots=True, kw_only=True)
class _Wait:
    """A tool offering a configurable description and schema."""

    name: str = "Wait"
    description: str = "Wait."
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
        return ToolOutput(stdout=("",), result=UncategorizedToolResult())


def test_a_job_still_running_is_named_after_the_summary(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(time, "time", Mock(return_value=12.0))
    job = Mock(
        spec=types.Job,
        call=ToolCall(call_id="w1", name="Wait"),
        status="detached",
        elapsed_sec=2.0,
    )
    agent = Mock(spec=Agent, tools={}, runtime=Mock(jobs={"w1": job}))

    replacement = SummaryCompactor(agent)._enrich(
        (ContextCompaction(summary="Summary:\nthe gist"),),
        history=_HISTORY,
    )

    assert replacement == (
        ContextCompaction(
            summary=(
                "Summary:\nthe gist\n\n"
                "Active background tasks (re-surfaced post-compaction):\n"
                "- [w1] Wait: detached (2s since started)"
            ),
        ),
    )


def test_the_prompts_read_as_utf8_whatever_the_locale(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    latin1 = _Latin1()
    monkeypatch.setattr(Path, "read_text", latin1)

    assert "your sole response \u2014 the task will fail" in _asset(
        "compactor_no_tools",
    )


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


@pytest.mark.parametrize(
    ("sizes", "budget", "k"),
    [
        ([1.0, 2.0, 3.0], 6.0, 0),  # E = 6 ≤ B: fits.
        ([1.0, 2.0, 3.0], 5.0, 2),  # 1 + 2 ≥ 3 = E/2.
        ([1.0, 1.0, 4.0], 5.0, 3),  # 1 + 1 < 3 ≤ 6.
        ([4.0, 1.0, 1.0], 5.0, 1),  # 4 ≥ 3.
        ([1.0, 1.0, 1.0, 1.0], 3.0, 2),  # 1 + 1 ≥ 2.
        ([], -1.0, 0),  # `m` = 0: nothing to cut.
    ],
)
def test_halving_follows_its_spec(sizes: list[float], budget: float, k: int) -> None:
    assert halve(sizes, budget=budget) == k


_AUDIT = reply("<analysis>notes</analysis><summary>the audit</summary>")


def _auditing(
    tmp_path: Path,
    *replies: Reply,
    journal: RecordingJournal | None = None,
    window: int = 200_000,
) -> tuple[ScriptedProvider, Agent, SummaryCompactor]:
    provider = ScriptedProvider(
        replies=replies,
        capability=_capability(window=window, response=100),
    )
    agent = Agent(
        model=provider["scripted"],
        tools=[Read()],
        tool_context=ToolContext(cwd=tmp_path),
        system_prompt="S",
        journal=journal,
        compactor=partial(SummaryCompactor, style="session-audit"),
    )
    compactor = agent.session.compactor
    assert isinstance(compactor, SummaryCompactor)
    return provider, agent, compactor


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("mime", "marker"),
    [
        ("image/png", "[image]"),
        ("application/pdf", "[document]"),
        ("audio/wav", "[attachment]"),
    ],
)
async def test_an_audit_reads_every_window_and_says_who_said_what(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    mime: str,
    marker: str,
) -> None:
    """Earlier windows come from the journal; their summaries and results do not."""
    journal = RecordingJournal()
    journal.append(
        ContextClear(system_prompt="S"),
        UserMessage(content="first ask"),
        UserMessage(content="and mine", sender="bob"),
        ToolCall(call_id="c0", name="Read", arguments={"file_path": "a.py"}),
        ToolMessage(
            call_id="c0",
            state="done",
            stdout=("the file body",),
            result=UncategorizedToolResult(),
        ),
        Thinking(content="hmm"),
        AssistantMessage(content="read it"),
        ContextClear(
            summary="an older summary",
            history=(UserMessage(content="kept"),),
        ),
        AgentMessage(content="peer says", sender="Agent_0", recipient="Agent"),
        UserMessage(
            content="",
            attachments=(Attachment(mime_descriptor=mime, data=b"x"),),
        ),
        SystemMessage(content="a note"),
        AssistantMessage(content=""),
    )
    provider, agent, compactor = _auditing(tmp_path, _AUDIT, journal=journal)
    _hold(agent, (_user("now this"),))

    with caplog.at_level(logging.INFO, logger="sagent.agent.compaction.compactor"):
        splice = await _compact(
            compactor,
            agent,
            agent.runtime.tape.context().messages,
            "keep X",
        )

    assert "audited 7 session lines, kept 1" in caplog.messages
    assert splice.summary_fallback_reason == ""
    (asked,) = provider.requests
    assert asked.tools == ()
    assert asked.system[0].startswith("Your role is to condense")
    assert "<analysis>" not in _instruction(asked)
    lines = _instruction(asked).split("<session>\n")[1].removesuffix("\n</session>")
    assert lines.splitlines() == [
        "L1 USER: first ask",
        "L2 USER bob: and mine",
        'L3 TOOL Read {"file_path": "a.py"}',
        "L4 AGENT: read it",
        "L5 Agent_0 to Agent: peer says",
        f"L6 USER: {marker}",
        "L7 USER: now this",
    ]
    assert "<user_guidance>\nkeep X\n</user_guidance>" in _instruction(asked)
    assert splice.strategy == "session_audit"
    assert "Summary:\nthe audit" in _lead(splice)
    # The message not yet answered is kept, to be answered.
    assert splice.entries_kept_verbatim == 1
    assert splice.replacement[1:] == (_user("now this"),)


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
async def test_an_audit_reads_the_journal_off_the_loop(tmp_path: Path) -> None:
    """A long session's journal takes seconds to read; the screen must not wait."""
    journal = _Threaded()
    journal.append(ContextClear(system_prompt="S"), UserMessage(content="first ask"))
    provider, agent, compactor = _auditing(tmp_path, _AUDIT, journal=journal)
    _hold(agent, (_user("now this"),))

    _ = await _compact(compactor, agent, agent.runtime.tape.context().messages)

    assert "L1 USER: first ask" in _instruction(provider.requests[0])
    assert journal.on_loop == [False]


@pytest.mark.asyncio
async def test_without_a_journal_an_audit_reads_the_window_it_sees(
    tmp_path: Path,
) -> None:
    provider, agent, compactor = _auditing(tmp_path, _AUDIT)
    _hold(agent, _HISTORY)

    splice = await _compact(compactor, agent, agent.runtime.tape.context().messages)

    assert "L1 USER: fix the bug" in _instruction(provider.requests[0])
    assert splice.strategy == "session_audit"


@pytest.mark.asyncio
async def test_an_audit_too_long_for_one_request_summarizes_its_older_half(
    tmp_path: Path,
) -> None:
    provider, agent, compactor = _auditing(
        tmp_path,
        reply("<summary>the older half</summary>"),
        _AUDIT,
        window=14_000,
    )
    _hold(agent, (_user("a" * 30_000), _turn("ok"), _user("b" * 30_000)))

    splice = await _compact(compactor, agent, agent.runtime.tape.context().messages)

    digest, audit = provider.requests
    assert "a" * 30_000 in _instruction(digest)
    assert "b" * 30_000 not in _instruction(digest)
    assert "[earlier lines, summarized] Summary:\nthe older half" in _instruction(audit)
    assert "a" * 30_000 not in _instruction(audit)
    assert splice.strategy == "session_audit"


@pytest.mark.parametrize(
    ("replies", "error", "match"),
    [
        ((ContextOverflowError("too long"),), ContextOverflowError, "^too long$"),
        ((RateLimitedError("busy"),) * 3, RateLimitedError, "^busy$"),
        ((reply("no summary here"),) * 3, UnusableReplyError, "no usable session"),
        ((_REFUSED,) * 3, RefusedError, "refused 3 of 3 attempts at the session"),
        (
            (reply("<summary>x</summary>", calls=[call("Read", "c9")]),) * 3,
            UnusableReplyError,
            "no usable session",
        ),
    ],
    ids=["overflows", "rate-limited", "no-summary", "refused", "tool-call"],
)
@pytest.mark.asyncio
async def test_an_audit_that_cannot_be_had_says_why_and_preserves_history(
    tmp_path: Path,
    replies: tuple[Reply, ...],
    error: type[Exception],
    match: str,
) -> None:
    provider, agent, compactor = _auditing(tmp_path, *replies)
    _hold(agent, _HISTORY)
    before = agent.runtime.tape.context().messages

    with pytest.raises(error, match=match):
        _ = await _live(agent, compactor)

    assert agent.runtime.tape.context().messages == before
    assert len(provider.requests) == len(replies)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "first",
    [_REFUSED, reply("no summary here"), OverloadedError("busy", retry_after_sec=0.0)],
    ids=["refused", "no-summary", "transient"],
)
async def test_an_audit_asked_again_may_be_answered(
    tmp_path: Path,
    first: Reply,
) -> None:
    """The audit retries as a summary does."""
    provider, agent, compactor = _auditing(tmp_path, first, _AUDIT)
    _hold(agent, _HISTORY)

    splice = await _live(agent, compactor)

    assert splice.strategy == "session_audit"
    asked, again = provider.requests
    assert again.records == asked.records


@pytest.mark.asyncio
async def test_an_audit_whose_digest_does_not_shrink_it_is_too_long(
    tmp_path: Path,
) -> None:
    provider, agent, compactor = _auditing(
        tmp_path,
        reply("<summary>" + "z" * 80_000 + "</summary>"),
        _AUDIT,
        window=14_000,
    )
    _hold(agent, (_user("a" * 30_000), _turn("ok"), _user("b" * 30_000)))

    before = agent.runtime.tape.context().messages
    with pytest.raises(ContextOverflowError, match="could not be cut to fit"):
        _ = await _live(agent, compactor)

    assert len(provider.requests) == 1
    assert agent.runtime.tape.context().messages == before


@pytest.mark.parametrize(
    ("digest", "error", "match"),
    [
        (reply("no summary here"), UnusableReplyError, "no usable session audit"),
        (
            reply("<summary>x</summary>", calls=[call("Read", "c9")]),
            UnusableReplyError,
            "no usable session audit",
        ),
        (_REFUSED, RefusedError, "refused 3 of 3 attempts at the session audit"),
    ],
    ids=["no-summary", "tool-call", "refused"],
)
@pytest.mark.asyncio
async def test_an_audit_whose_digest_fails_says_why_not_that_it_is_too_long(
    tmp_path: Path,
    digest: Reply,
    error: type[Exception],
    match: str,
) -> None:
    provider, agent, compactor = _auditing(tmp_path, *[digest] * 3, window=14_000)
    _hold(agent, (_user("a" * 30_000), _turn("ok"), _user("b" * 30_000)))

    before = agent.runtime.tape.context().messages
    with pytest.raises(error, match=match):
        _ = await _live(agent, compactor)

    assert len(provider.requests) == 3
    assert agent.runtime.tape.context().messages == before


@pytest.mark.asyncio
async def test_the_style_can_be_switched_on_a_compactor(tmp_path: Path) -> None:
    provider, agent = _agent(tmp_path, _AUDIT)
    compactor = agent.session.compactor
    assert isinstance(compactor, SummaryCompactor)
    assert compactor.style == "summary"
    compactor.style = "session-audit"
    _hold(agent, _HISTORY)

    splice = await _compact(compactor, agent, agent.runtime.tape.context().messages)

    assert splice.strategy == "session_audit"
    assert "<session>" in _instruction(provider.requests[0])


def test_the_share_may_be_one_fixed_value() -> None:
    assert summary_tokens(5e5, max_share=0.05) == pytest.approx(0.05 * 5e5)


def test_a_body_the_size_of_the_context_holds_exactly_the_floor() -> None:
    assert summary_tokens(1e6) == 50_000.0


@pytest.mark.parametrize(
    ("window", "context"),
    [(1, 0), (10, 1_000_000)],
    ids=["one-token-window", "input-full-output-free"],
)
def test_a_window_the_prompts_fill_has_no_room_for_a_body(
    window: int,
    context: int,
) -> None:
    assert _trigger(window=window, context=context) == 0


def test_the_trigger_holds_room_for_the_prompt_a_kept_part_asks() -> None:
    agent = Mock(
        spec=Agent,
        model=ScriptedProvider(capability=_capability(window=100_000))["scripted"],
        runtime=Mock(system=()),
    )

    def trigger(**options: int | str) -> float:
        return SummaryCompactor(
            agent,
            prompt="",
            partial_prompt="p" * 4_000,
            summary_tokens=lambda _: 0.0,
            keep_recent=int(options.get("keep_recent", 0)),
            direction="up_to" if options.get("direction") == "up_to" else "from",
        ).trigger_tokens()

    full, tail, head = (
        trigger(),
        trigger(keep_recent=1),
        trigger(keep_recent=1, direction="up_to"),
    )

    assert full - tail == 4_000 // 4
    assert head < tail


@pytest.mark.parametrize(
    ("ceiling", "request_chars", "due"),
    [(1, 1, True), (10, 8, True), (10, 7, False)],
    ids=["one-byte", "at-the-share", "below-it"],
)
def test_the_system_prompt_and_words_count_toward_the_byte_ceiling(
    tmp_path: Path,
    ceiling: int,
    request_chars: int,
    due: bool,
) -> None:
    """``request_chars`` is the request's characters, the system prompt's included."""
    capability = replace(
        _capability(),
        limits=ModelLimits(max_request_tokens=16, max_request_bytes=ceiling),
    )
    agent = Agent(
        model=ScriptedProvider(capability=capability)["scripted"],
        tool_context=ToolContext(cwd=tmp_path),
    )
    agent.runtime.system = ("s",)
    _ = agent.runtime.tape.append_history(_user("x" * (request_chars - 1)))

    assert SummaryCompactor(agent)._wire_bytes_due() is due


def test_measured_reply_room_counts_the_prompt_without_response_tokens() -> None:
    model = ScriptedProvider(capability=_capability(window=100))["scripted"]
    request = Request(system=("sys!",), records=(_user("hi"),))
    requesting = Mock(return_value=request)
    estimate = Mock(return_value=23)
    agent = Mock(
        spec=Agent,
        model=model,
        runtime=Mock(
            system=request.system,
            request=requesting,
            token_accounting=Mock(has_measurements=True, estimate_request=estimate),
        ),
    )

    assert SummaryCompactor(agent).reply_room() == 95 - 23
    requesting.assert_called_once_with(max_response_tokens=0)
    estimate.assert_called_once_with(request, model=model)


def test_the_reply_room_counts_the_system_prompt_once() -> None:
    compactor = _tooled(
        tools=(),
        system=("sys!",),
        history=(reply("ok"),),
        measured=23,
        after=(_user("yyyy"),),
    )

    assert compactor.reply_room() == 190_000 - 23 - 4 // 4


def test_a_measure_of_the_system_prompt_alone_holds_nothing_past_it() -> None:
    compactor = _tooled(tools=(), system=("sys!",), measured=1)

    assert compactor._held() == 0


def test_an_unmeasured_context_counts_each_tools_schema() -> None:
    plain = _tooled(
        tools=(
            _Wait(schema={"type": "object", "properties": {"x": {"description": ""}}}),
        ),
    )
    schema: dict[str, PlainTree] = {
        "type": "object",
        "properties": {"x": {"description": "d" * 40}},
    }
    tooled = _tooled(tools=(_Wait(schema=schema),))

    assert tooled._held() - plain._held() == 40 // 4


def test_a_user_s_message_with_no_summary_beside_it_stays_theirs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The jobs note is the harness's own, before it, naming no skills."""
    compactor = _noting(monkeypatch)
    image = Attachment(mime_descriptor="image/png", data=b"x")
    message = UserMessage(attachments=(image,))

    replacement = compactor._enrich((message,), history=(message,))

    assert replacement == (
        SystemMessage(
            content=(
                "Active background tasks (re-surfaced post-compaction):\n"
                "- [w1] Wait: running (2s since started)"
            ),
            subtype="compaction",
        ),
        message,
    )


def test_each_running_job_is_named_on_its_own_line(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(time, "time", Mock(return_value=12.0))
    jobs = {
        "w1": Mock(
            spec=types.Job,
            call=ToolCall(call_id="w1", name="Read"),
            status="running",
            elapsed_sec=3.0,
        ),
        "w2": Mock(
            spec=types.Job,
            call=ToolCall(call_id="w2", name="Write"),
            status="sleeping",
            elapsed_sec=1.0,
        ),
    }

    assert _jobs_note(jobs) == (
        "Active background tasks (re-surfaced post-compaction):\n"
        "- [w1] Read: running (3s since started)\n"
        "- [w2] Write: sleeping (1s since started)"
    )


@pytest.mark.asyncio
async def test_a_kept_call_still_running_is_paired_outside_the_window(
    tmp_path: Path,
) -> None:
    _, agent = _agent(tmp_path, _SUMMARY)
    history = (*_HISTORY, _user("wait"), _turn("", call("Wait", "w1")))

    splice = await _compact(SummaryCompactor(agent, keep_recent=1), agent, history)

    assert splice.replacement[-1] == history[-1]
    assert splice.paired_externally == frozenset({"w1"})


@pytest.mark.asyncio
async def test_a_turn_before_the_users_message_is_summarized(tmp_path: Path) -> None:
    _, agent = _agent(tmp_path, _SUMMARY)

    splice = await _compact(
        SummaryCompactor(agent),
        agent,
        (_turn("earlier"), _user("now")),
    )

    assert splice.strategy == "summary"
    assert splice.entries_kept_verbatim == 1
    assert splice.replacement[1:] == (_user("now"),)


@pytest.mark.asyncio
async def test_a_kept_head_also_preserves_the_unanswered_tail(tmp_path: Path) -> None:
    provider, agent = _agent(tmp_path, _SUMMARY)
    note = SystemMessage(content="a note")
    image = Attachment(mime_descriptor="image/png", data=b"png")
    history = (*_HISTORY, _user("now", image), note)

    splice = await _compact(
        SummaryCompactor(agent, keep_recent=1, direction="up_to"),
        agent,
        history,
    )

    assert splice.entries_kept_verbatim == 3
    assert "now" not in _texts(_sent(provider.requests[0]))
    assert note not in _sent(provider.requests[0])
    head, summary, *rest = splice.replacement
    assert head == _HISTORY[0]
    assert isinstance(summary, ContextCompaction)
    assert rest == [_user("now", image), note]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("answer", "error"),
    [
        (_REFUSED, RefusedError),
        (reply("no tags"), UnusableReplyError),
        (ContextOverflowError("too long"), ContextOverflowError),
    ],
    ids=["refused", "no-summary", "every-round-dropped"],
)
async def test_a_failed_summary_preserves_the_history_and_kept_tail(
    tmp_path: Path,
    answer: Reply,
    error: type[Exception],
) -> None:
    provider, agent = _agent(tmp_path, *[answer] * 3)
    _hold(agent, (*_HISTORY, _user("next")))
    before = agent.runtime.tape.context().messages

    with pytest.raises(error):
        _ = await _live(agent, SummaryCompactor(agent, keep_recent=1))

    assert agent.runtime.tape.context().messages == before
    assert len(provider.requests) == 3
    assert all("next" not in _texts(_sent(r)) for r in provider.requests)


@pytest.mark.asyncio
async def test_a_failed_summary_preserves_the_history_and_kept_head(
    tmp_path: Path,
) -> None:
    provider, agent = _agent(tmp_path, *[_REFUSED] * 3)
    history = (_user("head"), _turn("kept"), _user("more"), _turn("done"))
    _hold(agent, history)
    before = agent.runtime.tape.context().messages

    with pytest.raises(RefusedError, match="refused 3 of 3 attempts at the summary"):
        _ = await _live(
            agent,
            SummaryCompactor(agent, keep_recent=2, direction="up_to"),
        )

    assert agent.runtime.tape.context().messages == before
    assert len(provider.requests) == 3
    assert all(_sent(r) == _records(history) for r in provider.requests)


@pytest.mark.asyncio
async def test_the_prompt_body_ends_where_its_additions_begin(tmp_path: Path) -> None:
    """Emphasis is escaped only where it could close its fence; quotes stay."""
    provider, agent = _agent(tmp_path, _SUMMARY, _SUMMARY)

    _ = await _compact(
        SummaryCompactor(agent, prompt="CUSTOM\n"),
        agent,
        _HISTORY,
        "keep \"x\" & 'y' <b>",
    )
    _ = await _compact(
        SummaryCompactor(
            agent,
            partial_prompt="PARTIAL\n",
            keep_recent=1,
            direction="up_to",
        ),
        agent,
        _HISTORY,
    )

    guided, head = (_instruction(r) for r in provider.requests)
    assert "CUSTOM\n\nUser-supplied compaction emphasis follows." in guided
    assert "<user_guidance>\nkeep \"x\" &amp; 'y' &lt;b&gt;\n</user_guidance>" in guided
    assert "PARTIAL\n\nNote: in this compaction the EARLIER messages" in head


@pytest.mark.parametrize(
    ("answer", "kept"),
    [
        (
            "<analysis>draft <summary>old</summary></analysis><summary>real</summary>",
            "Summary:\nreal",
        ),
        ("<summary>the <analysis>aside</analysis>gist</summary>", "Summary:\nthe gist"),
        ("<summary>one\n\n\n\ntwo</summary>", "Summary:\none\n\ntwo"),
    ],
    ids=["draft-in-analysis", "analysis-in-summary", "blank-lines"],
)
def test_the_summary_is_read_past_its_analysis_and_blank_lines(
    answer: str,
    kept: str,
) -> None:
    assert _summary(reply(answer)) == kept


def test_a_reply_with_no_summary_says_how_long_it_was(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.WARNING, logger="sagent.agent.compaction.compactor"):
        assert _summary(reply("I summarized nothing.")) is None

    assert caplog.messages == ["compactor output has no usable <summary> (21 chars)"]


def test_a_summary_said_in_parts_is_read_whole() -> None:
    answer = Response(
        records=(
            AssistantMessage(content="<summary>the "),
            AssistantMessage(content=None),
            AssistantMessage(content="gist</summary>"),
        ),
        stop_reason="end_turn",
    )

    assert _summary(answer) == "Summary:\nthe gist"


@pytest.mark.asyncio
@pytest.mark.parametrize("result", ["ab", "r" * 100, "r" * 20_000])
async def test_error_results_are_sent_whole_regardless_of_length(
    tmp_path: Path,
    result: str,
) -> None:
    provider, agent = _agent(tmp_path, _SUMMARY)
    returned = ToolMessage(
        call_id="c1",
        state="done",
        stdout=(result,),
        result=UncategorizedToolResult(exit_code=1),
    )
    history = (_user("go"), _turn("", call("Read", "c1")), returned, _turn("ok"))

    _ = await _compact(SummaryCompactor(agent), agent, history)

    assert _sent(provider.requests[0])[2] == returned


@pytest.mark.asyncio
async def test_an_overflow_shortens_to_the_previous_safe_tool_boundary(
    tmp_path: Path,
) -> None:
    provider, agent = _agent(tmp_path, ContextOverflowError("too long"), _SUMMARY)
    history = (
        *_HISTORY,
        _user("last ask"),
        _turn("", call("Read", "c2"), call("Read", "c3")),
        ToolMessage(
            call_id="c2",
            state="done",
            stdout=("first",),
            result=UncategorizedToolResult(),
        ),
        ToolMessage(
            call_id="c3",
            state="done",
            stdout=("second",),
            result=UncategorizedToolResult(),
        ),
    )

    splice = await _compact(SummaryCompactor(agent), agent, history)

    first, retry = provider.requests
    assert _sent(first) == _records(history)
    assert _sent(retry) == _records(history[:-3])
    assert splice.replacement[-3:] == history[-3:]
    assert splice.paired_externally == frozenset()


@pytest.mark.asyncio
async def test_a_live_summary_asks_for_no_more_than_the_window_leaves(
    tmp_path: Path,
) -> None:
    provider, agent = _agent(tmp_path, _SUMMARY, system_prompt="S" * 400)
    _hold(agent, _HISTORY)
    compactor = SummaryCompactor(agent)

    _ = await _live(agent, compactor)

    (asked,) = provider.requests
    assert asked.tools
    held = agent.runtime.token_accounting.estimate_request(asked, model=agent.model)
    assert asked.max_response_tokens + held == 190_000


def test_restored_skills_with_no_message_to_join_ride_on_their_own(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The names ride on the note, so the next compaction restores them again."""
    compactor, _ = _restoring(tmp_path, monkeypatch, ("tdd", "Test first."))
    kept = _turn("kept")

    first = compactor._enrich((kept,), history=_loaded("tdd", "c1"))
    again = compactor._enrich((), history=[*first, _turn("ok")])

    assert len(first) == 2
    assert first[1] is kept
    assert again == first[:1]
    restored = first[0]
    assert isinstance(restored, SystemMessage)
    assert restored.subtype == "compaction"
    assert restored.content == (
        "Skills loaded before compaction, restored:\n\n"
        "<skill name='tdd' source='project'>\nTest first.\n</skill>"
    )
    assert restored.extra == {"skills": ("tdd",)}


def test_a_newer_skill_since_deleted_leaves_the_older_restored(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    compactor, _ = _restoring(tmp_path, monkeypatch, ("tdd", "Test first."))
    history = [*_loaded("tdd", "c0"), *_loaded("gone", "c1")]

    assert compactor._skills_note(history) == (
        (
            "Skills loaded before compaction, restored:\n\n"
            "<skill name='tdd' source='project'>\nTest first.\n</skill>"
        ),
        ["tdd"],
    )


def test_a_newer_skill_too_long_leaves_the_older_restored(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    compactor, _ = _restoring(
        tmp_path,
        monkeypatch,
        ("big", "x" * 24),
        ("small", "Short."),
    )
    history = [*_loaded("small", "c0"), *_loaded("big", "c1")]

    assert compactor._skills_note(history) == (
        (
            "Skills loaded before compaction, restored:\n\n"
            "<skill name='small' source='project'>\nShort.\n</skill>"
            "\n\nSkills loaded before compaction but too long to restore;"
            " re-load with Skill: big."
        ),
        ["small"],
    )


def test_skills_restored_share_one_quarter_of_the_window(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Each fits alone; together they pass the quarter, so the older is named."""
    compactor, _ = _restoring(
        tmp_path,
        monkeypatch,
        ("old", "o" * 16),
        ("new", "n" * 16),
    )
    history = [*_loaded("old", "c0"), *_loaded("new", "c1")]

    assert compactor._skills_note(history) == (
        "Skills loaded before compaction, restored:\n\n"
        "<skill name='new' source='project'>\n" + "n" * 16 + "\n</skill>"
        "\n\nSkills loaded before compaction but too long to restore;"
        " re-load with Skill: old.",
        ["new"],
    )


def test_a_skill_exactly_the_quarter_is_restored(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    frame = len("<skill name='edge' source='project'>\n\n</skill>")
    body = "e" * (64 - frame)
    compactor, _ = _restoring(tmp_path, monkeypatch, ("edge", body))

    assert compactor._skills_note(_loaded("edge", "c0")) == (
        (
            "Skills loaded before compaction, restored:\n\n"
            f"<skill name='edge' source='project'>\n{body}\n</skill>"
        ),
        ["edge"],
    )


def test_skills_none_of_which_fit_are_named_with_no_restored_header(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    compactor, _ = _restoring(
        tmp_path,
        monkeypatch,
        ("big", "x" * 24),
        ("huge", "y" * 24),
    )
    history = [*_loaded("big", "c0"), *_loaded("huge", "c1")]

    assert compactor._skills_note(history) == (
        (
            "Skills loaded before compaction but too long to restore;"
            " re-load with Skill: huge, big."
        ),
        [],
    )


def test_without_the_skill_tool_no_skill_is_restored() -> None:
    compactor = SummaryCompactor(Mock(spec=Agent, tools={}))

    assert compactor._skills_note(_loaded("tdd", "c0")) == ("", [])


@pytest.mark.asyncio
async def test_a_payload_exactly_the_target_is_left_whole(tmp_path: Path) -> None:
    provider, agent = _tiny(tmp_path, _Answer(summary="q"))
    compactor = _unreserved(agent)
    target = 2_000 * 95 // 100
    probe = await _compact(compactor, agent, _HISTORY)
    request = agent.runtime.request(context=probe.replacement, max_response_tokens=0)
    fixed = agent.runtime.token_accounting.estimate_request(request, model=agent.model)
    extra = target - fixed - compactor._prompt_tokens()
    provider.replies.clear()
    provider.replies.append(_Answer(summary="q" * (1 + extra * 4)))
    provider.requests.clear()

    splice = await _compact(compactor, agent, _HISTORY)

    request = agent.runtime.request(context=splice.replacement, max_response_tokens=0)
    held = agent.runtime.token_accounting.estimate_request(request, model=agent.model)
    assert held + compactor._prompt_tokens() == target
    assert len(provider.requests) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("direction", ["from", "up_to"])
async def test_a_pending_message_over_half_the_window_is_kept_whole(
    tmp_path: Path,
    direction: Literal["from", "up_to"],
) -> None:
    provider, agent = _tiny(tmp_path, _Answer(), window=4_000)
    image = Attachment(mime_descriptor="image/png", data=b"png")
    pending = _user("pending:" + "p" * 10_000, image)

    splice = await _compact(
        SummaryCompactor(agent, direction=direction),
        agent,
        (*_HISTORY, pending),
    )

    assert splice.replacement[1:] == (pending,)
    assert len(provider.requests) == 1
    assert _sent(provider.requests[0]) == _records(_HISTORY)


@pytest.mark.asyncio
async def test_every_prefix_call_reserves_reply_room_and_charges_the_agent(
    tmp_path: Path,
) -> None:
    provider, agent = _tiny(tmp_path, _Answer(usd=0.01), window=4_000)
    history = tuple(
        entry
        for i in range(5)
        for entry in (_user(f"ask {i}" + "u" * 4_000), _turn("a" * 4_000))
    )

    _ = await _compact(_unreserved(agent), agent, history)

    assert len(provider.requests) > 1
    for request in provider.requests:
        held = agent.runtime.token_accounting.estimate_request(
            request,
            model=agent.model,
        )
        assert held + request.max_response_tokens == 3_800
        assert request.session == agent.runtime.request().session != ""
        assert request.system == agent.runtime.system
        assert request.tools == agent.runtime.request().tools
    assert agent.spend_usd == pytest.approx(0.01 * len(provider.requests))


@pytest.mark.asyncio
@pytest.mark.parametrize("offset", [-1, 0, 1], ids=["below", "at", "above"])
async def test_an_audits_request_and_its_summary_fit_the_window(
    tmp_path: Path,
    offset: int,
) -> None:
    """As the trigger requires: ``B + s + p ≤ R`` and ``B + s + p + S(B) ≤ 0.95C``."""
    window = 4_000
    ceiling = window * 95 // 100
    provider, agent, compactor = _auditing(
        tmp_path,
        *[_Answer(summary="s")] * 2,
        window=window,
    )
    fixed = (
        sum(
            len(_asset(name))
            for name in ("compactor_system", "compactor_session_audit")
        )
        / 4
    )
    body_tokens = int(compactor._room(fixed)) + offset
    chars = 4 * body_tokens - len("L1 USER: ") - len("L2 AGENT: ok")
    _hold(agent, (_user("a" * chars), _turn("ok")))

    _ = await _compact(compactor, agent, agent.runtime.tape.context().messages)

    assert len(provider.requests) == (2 if offset > 0 else 1)
    audit = _instruction(provider.requests[-1])
    body, _, session = audit.rpartition("\n\n<session>\n")
    lines = session.removesuffix("\n</session>").splitlines()
    held = sum(map(len, lines)) / 4
    fixed = (len(provider.requests[-1].system[0]) + len(body)) / 4
    assert held + fixed <= ceiling
    assert held + fixed + summary_tokens(held) <= ceiling


@pytest.mark.asyncio
async def test_an_audits_digest_reads_the_older_lines_as_a_summary_is_asked(
    tmp_path: Path,
) -> None:
    provider, agent, compactor = _auditing(
        tmp_path,
        reply("<summary>the older half</summary>"),
        _AUDIT,
        window=14_000,
    )
    _hold(agent, (_user("a" * 15_000), _turn("x" * 15_000), _user("b" * 30_000)))

    _ = await _compact(compactor, agent, agent.runtime.tape.context().messages)

    digest = _instruction(provider.requests[0])
    assert digest.startswith(
        f"L1 USER: {'a' * 15_000}\nL2 AGENT: {'x' * 15_000}\n\n"
        "CRITICAL: Produce plain text exclusively.",
    )
    assert digest.endswith("causing task failure.\n")


@pytest.mark.asyncio
async def test_a_finished_audit_missing_its_closing_tag_is_kept_whole(
    tmp_path: Path,
) -> None:
    """Only a reply its limit stopped is marked cut off."""
    _, agent, compactor = _auditing(tmp_path, reply("<summary>all of the audit"))
    _hold(agent, _HISTORY)

    splice = await _compact(compactor, agent, agent.runtime.tape.context().messages)

    assert splice.strategy == "session_audit"
    assert "Summary:\nall of the audit\nResume work" in _lead(splice)


@pytest.mark.asyncio
async def test_a_proactive_audit_names_the_kept_tail_and_carries_on(
    tmp_path: Path,
) -> None:
    provider = ScriptedProvider(replies=[_AUDIT], capability=_capability())
    agent = Agent(
        model=provider["scripted"],
        tool_context=ToolContext(cwd=tmp_path),
        system_prompt="S",
    )
    compactor = SummaryCompactor(agent, style="session-audit", proactive=True)
    _hold(agent, (*_HISTORY, _user("now this")))

    splice = await _compact(compactor, agent, agent.runtime.tape.context().messages)

    assert (
        "Summary:\nthe audit\n\nThe most recent messages appear below in their"
        " original form.\n\nContinue working autonomously."
    ) in _lead(splice)


@pytest.mark.asyncio
async def test_an_audit_line_holds_200_characters_of_arguments_and_no_silent_peer(
    tmp_path: Path,
) -> None:
    journal = RecordingJournal()
    journal.append(
        ContextClear(system_prompt="S"),
        UserMessage(content="go"),
        ToolCall(call_id="c0", name="Read", arguments={"file_path": "p" * 300}),
        AgentMessage(content=None, sender="Agent_0", recipient="Agent"),
    )
    provider, agent, compactor = _auditing(tmp_path, _AUDIT, journal=journal)
    _hold(agent, (_user("now"),))

    _ = await _compact(compactor, agent, agent.runtime.tape.context().messages)

    session = _instruction(provider.requests[0]).split("<session>\n")[1]
    arguments = ('{"file_path": "' + "p" * 300 + '"}')[:200]
    assert session.removesuffix("\n</session>").splitlines() == [
        "L1 USER: go",
        f"L2 TOOL Read {arguments}",
        "L3 USER: now",
    ]


@pytest.mark.asyncio
async def test_overflow_shortens_the_suffix_without_discarding_any_block(
    tmp_path: Path,
) -> None:
    provider, agent = _agent(tmp_path, ContextOverflowError("too long"), _SUMMARY)
    history = tuple(
        entry for i in range(4) for entry in (_user(f"ask {i}"), _turn(f"answer {i}"))
    )
    _hold(agent, history)
    original = agent.runtime.request()

    splice = await _live(agent, SummaryCompactor(agent))

    first, retry = provider.requests
    assert first.system == retry.system == original.system
    assert first.tools == retry.tools == original.tools
    assert first.records[:-1] == original.records
    assert retry.records[:-1] == original.records[: len(retry.records) - 1]
    assert 0 < len(retry.records) < len(first.records)
    retained = _texts(_records(splice.replacement))
    assert "answer 3" in retained
    assert "Summary:\nthe gist" in "\n".join(retained)


@pytest.mark.asyncio
async def test_prefix_summary_keeps_the_tool_result_and_attachment_unchanged(
    tmp_path: Path,
) -> None:
    provider, agent = _agent(tmp_path, _SUMMARY)
    image = Attachment(mime_descriptor="image/png", data=b"image")
    history = (
        _user("go", image),
        _turn("", call("Read", "c1")),
        ToolMessage(
            call_id="c1",
            state="done",
            stdout=("body" * 10_000,),
            result=UncategorizedToolResult(),
        ),
        _turn("done"),
    )
    _hold(agent, history)
    original = agent.runtime.request()

    _ = await _live(agent, SummaryCompactor(agent))

    assert provider.requests[0].records[:-1] == original.records
    result = next(r for r in original.records if isinstance(r, ToolMessage))
    assert result.text() == "body" * 10_000
    assert original.records[0] == _user("go", image)


@pytest.mark.asyncio
async def test_no_nonempty_prefix_that_fits_errors_without_a_model_call(
    tmp_path: Path,
) -> None:
    provider, agent = _agent(tmp_path, capability=_capability(window=2_000))
    agent.runtime.system = ()
    agent.runtime.tools.clear()
    history = (_user("x" * 100_000), _turn("done"))

    with pytest.raises(ContextOverflowError, match="prefix"):
        _ = await _compact(_unreserved(agent), agent, history)

    assert provider.requests == []


@pytest.mark.asyncio
async def test_completed_prefix_summaries_keep_their_separator_and_order(
    tmp_path: Path,
) -> None:
    originals = tuple(
        entry
        for i in range(2)
        for entry in (_user(f"U{i}:" + "u" * 5_997), _turn(f"A{i}:" + "a" * 5_997))
    )
    first = "D1:" + "s" * 3_997
    second = "D2:" + "t" * 3_997
    provider, agent = _agent(
        tmp_path,
        reply(f"<summary>{first}</summary>"),
        reply(f"<summary>{second}</summary>"),
        capability=_capability(window=4_000),
    )
    agent.runtime.system = ()
    agent.runtime.tools.clear()

    splice = await _compact(_unreserved(agent), agent, originals)

    assert len(provider.requests) == 2
    assert _sent(provider.requests[0]) == _records(originals[:2])
    assert _sent(provider.requests[1])[1:] == _records(originals[2:3])
    assert f"Summary:\n{first}\n\nSummary:\n{second}" in _lead(splice)
    assert splice.replacement[-1] == originals[-1]


@pytest.mark.asyncio
async def test_original_prefixes_are_consumed_before_summaries_are_revisited(
    tmp_path: Path,
) -> None:
    originals = tuple(
        entry
        for i in range(3)
        for entry in (_user(f"U{i}:" + "u" * 5_997), _turn(f"A{i}:" + "a" * 5_997))
    )
    pending = _user("PENDING:" + "p" * 9_992)
    provider, agent = _agent(
        tmp_path,
        reply("<summary>D1:" + "s" * 7_197 + "</summary>"),
        reply("<summary>D2:" + "s" * 7_197 + "</summary>"),
        reply("<summary>D3:" + "s" * 7_197 + "</summary>"),
        reply("<summary>FINAL</summary>"),
        capability=_capability(window=6_000),
    )
    agent.runtime.system = ()
    agent.runtime.tools.clear()
    compactor = _unreserved(agent)

    splice = await _compact(compactor, agent, (*originals, pending))

    assert len(provider.requests) == 4
    consumed: list[str] = []
    for index, request in enumerate(provider.requests[:3]):
        sent = _texts(_sent(request))
        consumed.extend(s for s in sent if s.startswith(("U", "A")))
        if index:
            assert sent[:index] == [
                f"Summary:\nD{i}:" + "s" * 7_197 for i in range(1, index + 1)
            ]
            assert (
                f"The first {index} entries are already retained."
                " Use them only as context; summarize only the newly selected"
                " entries after them. Do not repeat the retained summaries."
            ) in _instruction(request)
    assert consumed == _texts(_records(originals))
    assert all(
        record in [r for request in provider.requests[:3] for r in _sent(request)]
        for record in _records(originals)
    )
    last = "\n".join(_texts(_sent(provider.requests[-1])))
    assert all(f"D{i}:" in last for i in (1, 2, 3))
    assert "U0:" not in last
    assert all(pending not in request.records for request in provider.requests)
    assert "Summary:\nFINAL" in _lead(splice)
    assert splice.replacement[1:] == (pending,)


@pytest.mark.asyncio
async def test_audit_replacement_fitting_never_summarizes_pending_input(
    tmp_path: Path,
) -> None:
    provider, agent, compactor = _auditing(
        tmp_path,
        reply("<summary>" + "s" * 12_000 + "</summary>"),
        _SUMMARY,
        window=6_000,
    )
    image = Attachment(mime_descriptor="image/png", data=b"png")
    pending = _user("PENDING:" + "p" * 11_992, image)
    _hold(agent, (*_HISTORY, pending))

    splice = await _live(agent, compactor)

    assert len(provider.requests) == 2
    assert "PENDING:" not in "\n".join(_texts(_sent(provider.requests[1])))
    assert provider.requests[1].system == agent.runtime.system
    assert provider.requests[1].tools == agent.runtime.request().tools
    assert "Summary:\nthe gist" in _lead(splice)
    assert splice.replacement[1:] == (pending,)
    assert splice.entries_kept_verbatim == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("direction", ["from", "up_to"])
async def test_only_oversized_pending_input_errors_without_sending(
    tmp_path: Path,
    direction: str,
) -> None:
    provider, agent = _agent(tmp_path, capability=_capability(window=2_000))
    pending = _user("p" * 12_000)
    _hold(agent, (pending,))
    before = agent.runtime.tape.context().messages
    compactor = SummaryCompactor(
        agent,
        direction="up_to" if direction == "up_to" else "from",
    )

    with pytest.raises(ContextOverflowError, match="no nonempty prefix"):
        _ = await _live(agent, compactor)

    assert provider.requests == []
    assert agent.runtime.tape.context().messages == before


@pytest.mark.asyncio
@pytest.mark.parametrize("reserve", [0, 1_000])
async def test_the_largest_fitting_prefix_reserves_summary_output(
    tmp_path: Path,
    reserve: int,
) -> None:
    provider, agent = _agent(
        tmp_path,
        *[_SUMMARY] * 10,
        capability=_capability(window=4_000),
    )
    history = tuple(
        entry
        for i in range(3)
        for entry in (_user(f"U{i}:" + "u" * 2_997), _turn(f"A{i}:" + "a" * 2_997))
    )
    compactor = SummaryCompactor(agent, summary_tokens=lambda _: float(reserve))

    _ = await _compact(compactor, agent, history)

    first = provider.requests[0]
    selected = len(_sent(first))
    assert 0 < selected < len(history)
    assert _sent(first) == _records(history[:selected])
    larger = replace(
        first,
        records=[*_records(history[: selected + 1]), first.records[-1]],
    )
    accounting = agent.runtime.token_accounting
    ceiling = 4_000 * 95 // 100
    assert accounting.estimate_request(first, model=agent.model) + reserve <= ceiling
    assert accounting.estimate_request(larger, model=agent.model) + reserve > ceiling
    assert all(
        accounting.estimate_request(r, model=agent.model) + reserve <= ceiling
        for r in provider.requests
    )


@pytest.mark.asyncio
async def test_failure_after_a_successful_prefix_leaves_all_history_intact(
    tmp_path: Path,
) -> None:
    provider, agent = _agent(
        tmp_path,
        _SUMMARY,
        *[reply("invalid")] * 3,
        capability=_capability(window=4_000),
    )
    history = tuple(
        entry
        for i in range(5)
        for entry in (_user(f"ask {i}" + "u" * 4_000), _turn("a" * 4_000))
    )
    _hold(agent, history)
    before = agent.runtime.tape.context().messages

    with pytest.raises(
        UnusableReplyError,
        match="last of 3 attempts returned no usable summary",
    ):
        _ = await _live(agent, _unreserved(agent))

    assert len(provider.requests) == 4
    assert all(r.records == provider.requests[1].records for r in provider.requests[1:])
    assert agent.runtime.tape.context().messages == before


@pytest.mark.asyncio
async def test_an_oversized_kept_head_is_never_summarized_or_dropped(
    tmp_path: Path,
) -> None:
    provider, agent = _agent(tmp_path, capability=_capability(window=4_000))
    history = (_user("h" * 20_000), _turn("kept"), *_HISTORY)
    _hold(agent, history)
    before = agent.runtime.tape.context().messages

    with pytest.raises(ContextOverflowError, match="no nonempty prefix"):
        _ = await _live(
            agent,
            SummaryCompactor(agent, keep_recent=2, direction="up_to"),
        )

    assert provider.requests == []
    assert agent.runtime.tape.context().messages == before


@pytest.mark.asyncio
async def test_adjacent_original_users_preserve_the_live_request_prefix(
    tmp_path: Path,
) -> None:
    provider, agent = _agent(tmp_path, _SUMMARY)
    history = (_user("first"), _user("second"), _turn("done"))
    _hold(agent, history)
    original = agent.runtime.request()

    _ = await _live(agent, SummaryCompactor(agent))

    assert provider.requests[0].records[:-1] == original.records


@pytest.mark.asyncio
async def test_a_calls_later_message_beside_the_users_keeps_the_live_request_prefix(
    tmp_path: Path,
) -> None:
    """Recorded sizes and the prompt cache match only a request built as the live one."""
    provider, agent = _agent(tmp_path, _SUMMARY)
    history = (
        _user("go"),
        _turn("", call("Read", "c1")),
        ToolMessage(call_id="c1", state="pending", shown="[detached]"),
        _turn("waiting"),
        ToolMessage(
            call_id="c1",
            state="done",
            stdout=("late",),
            result=UncategorizedToolResult(),
        ),
        _user("and?"),
        _turn("read it"),
    )
    _hold(agent, history)
    original = agent.runtime.request()

    _ = await _live(agent, SummaryCompactor(agent))

    assert provider.requests[0].records[:-1] == original.records


@pytest.mark.asyncio
async def test_a_prefix_is_found_in_logarithmically_many_builds_none_asking_reply_room(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A long window is sized a few times per summary call, not once per boundary."""
    provider, agent = _agent(
        tmp_path,
        ValueError("stop"),
        capability=_capability(window=4_000),
    )
    caps: list[int | None] = []
    build = agent.runtime.request

    def counted(
        *,
        context: Sequence[ModelContextEvent] | None = None,
        after: Sequence[SessionRecord] = (),
        max_response_tokens: int | None = None,
    ) -> Request:
        caps.append(max_response_tokens)
        return build(
            context=context,
            after=after,
            max_response_tokens=max_response_tokens,
        )

    monkeypatch.setattr(agent.runtime, "request", counted)
    history = tuple(
        entry
        for i in range(16)
        for entry in (_user(f"U{i}:" + "u" * 1_597), _turn(f"A{i}:" + "a" * 1_597))
    )

    with pytest.raises(ValueError, match="stop"):
        _ = await _compact(SummaryCompactor(agent), agent, history)

    assert 0 < len(_sent(provider.requests[0])) < len(history)
    assert len(caps) <= math.ceil(math.log2(len(history) + 1)) + 1
    assert set(caps) == {0}


@pytest.mark.asyncio
async def test_verification_preserves_the_retained_head_summary_boundary(
    tmp_path: Path,
) -> None:
    provider, agent = _agent(tmp_path, _SUMMARY, reply("IDENTICAL"))

    splice = await _compact(
        SummaryCompactor(agent, keep_recent=3, direction="up_to", verify_summary=True),
        agent,
        _HISTORY,
    )

    assert splice.replacement[:3] == _HISTORY[:3]
    assert len(provider.requests) == 2
    assert all(_sent(r) == _records(_HISTORY) for r in provider.requests)
    for request in provider.requests:
        assert (
            "The first 4 entries are already retained."
            " Use them only as context; summarize only the newly selected"
            " entries after them. Do not repeat the retained summaries."
        ) in _instruction(request)


if __name__ == "__main__":
    from sagent.lib.testing.runner import test_main

    test_main(__file__)
