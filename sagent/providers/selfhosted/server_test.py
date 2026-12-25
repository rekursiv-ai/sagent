"""Tests for the self-hosted provider, with a stand-in model and tokenizer.

No weights load: ``_load`` is replaced by one that returns a tokenizer that
renders a fixed prompt and a model that "generates" scripted tokens, so each
test runs in milliseconds and touches neither transformers nor a GPU.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import UTC, date, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Final, cast, override
from unittest.mock import Mock

import asyncio
import math
import re
import threading
import time

from priml.inference.paged_transformer_sampler import PagedTransformerSampler
from priml.model.generate import generate
from priml.model.transformer.qwen3 import Qwen3
from torch import Tensor, nn
from treekle import json_dumps

import pytest
import torch

from sagent.journal.types import (
    AssistantMessage,
    Attachment,
    SystemMessage,
    Thinking,
    TokenUsage,
    ToolCall,
    ToolMessage,
    UncategorizedToolResult,
    UserMessage,
)
from sagent.model.capability import ModelSettings
from sagent.model.cost import PriceCatalog, PriceCondition, TokenCount, TokenPrice
from sagent.model.exceptions import ContextOverflowError, UnknownModelError
from sagent.model.types import Request, Response, TextChunk
from sagent.providers.catalog import successor
from sagent.providers.resources import SharedResources
from sagent.providers.selfhosted import server
from sagent.providers.selfhosted.server import SelfHosted, SelfHostedModel
from sagent.tools.read import Read


if TYPE_CHECKING:
    from sagent.model.context import ContextSizeName


_REQUEST = Request(system=("Be terse.",), records=(UserMessage(content="hi"),))
PAGE_TOKENS: Final = PagedTransformerSampler.Config().page_size


@dataclass(slots=True, kw_only=True)
class _Tokenizer:
    """Renders every conversation to the same prompt, and decodes to ``text``."""

    text: str = "Hello."
    prompt: tuple[int, ...] = (5, 6, 7)
    batch: int = 0
    """How many rows the prompt renders as; ``0`` renders one, unbatched."""

    rejected: type[Exception] = TypeError
    """What a template rejecting an option raises."""

    rejects: frozenset[str] = frozenset()
    """Template options that raise, as a template that lacks them does."""

    eos_token_id: int = 2
    pieces: dict[int, str] = field(default_factory=dict[int, str])
    """Each token's text; empty decodes every reply to ``text``."""

    rendered: list[tuple[list[dict[str, object]], dict[str, object]]] = field(
        default_factory=list[tuple[list[dict[str, object]], dict[str, object]]],
    )

    def apply_chat_template(
        self,
        conversation: list[dict[str, object]],
        **kwargs: object,
    ) -> object:
        self.rendered.append((conversation, kwargs))
        if self.rejects & kwargs.keys():
            raise self.rejected(
                f"unexpected keyword {sorted(self.rejects & kwargs.keys())}",
            )
        ids = torch.tensor(self.prompt)
        if self.batch:
            ids = ids.repeat(self.batch, 1)
        return {"input_ids": ids, "attention_mask": None}

    def decode(self, token_ids: Tensor, *, skip_special_tokens: bool) -> str:
        assert skip_special_tokens
        assert token_ids.ndim == 1
        if self.pieces:
            return "".join(self.pieces[int(token)] for token in token_ids)
        return self.text


@dataclass(slots=True, kw_only=True)
class _Generator:
    """Appends ``new`` tokens to the prompt, after ``delay_sec`` or until stopped."""

    new: int = 2
    delay_sec: float = 0.0
    calls: list[dict[str, object]] = field(default_factory=list[dict[str, object]])
    active: int = 0
    most_active: int = 0
    started: threading.Event = field(default_factory=threading.Event)
    guard: threading.Lock = field(default_factory=threading.Lock)

    def generate(self, inputs: Tensor, **kwargs: object) -> Tensor:
        with self.guard:
            self.active += 1
            self.most_active = max(self.most_active, self.active)
        try:
            self.calls.append(kwargs)
            self.started.set()
            stops = cast(
                "list[Callable[..., Tensor]]",
                kwargs.get("stopping_criteria", []),
            )
            deadline = time.monotonic() + self.delay_sec
            while time.monotonic() < deadline:
                if any(bool(stop(inputs, None).all()) for stop in stops):
                    break
                time.sleep(0.001)  # house-ignore[sleep] -- Models decode time.
            added = torch.arange(self.new).unsqueeze(0) + 100
            # As transformers' generate tells a streamer: the prompt, each token, end.
            streamer = cast("server._Streamed | None", kwargs.get("streamer"))
            if streamer is not None:
                streamer.put(inputs)
                for token in added[0]:
                    streamer.put(token[None])
                streamer.end()
            return torch.cat([inputs, added], dim=-1)
        finally:
            with self.guard:
                self.active -= 1

    def parameters(self) -> Iterator[nn.Parameter]:
        yield nn.Parameter(torch.zeros(1))


@pytest.fixture
def configs(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Replace reading a config with one stating a 40-token window; record each read."""
    read: list[str] = []

    def window(path: str, *, trust_remote_code: bool) -> int:
        del trust_remote_code
        read.append(path)
        return 40

    monkeypatch.setattr(server, "_window", window)
    return read


@pytest.fixture
def loads(monkeypatch: pytest.MonkeyPatch, configs: list[str]) -> list[server._Spec]:
    """Replace loading with a stand-in, and record each spec loaded."""
    del configs
    loaded: list[server._Spec] = []

    def load(spec: server._Spec, *, trust_remote_code: bool) -> server._Loaded:
        del trust_remote_code
        loaded.append(spec)
        return server._Loaded(model=_Generator(), tokenizer=_Tokenizer())

    monkeypatch.setattr(server, "_load", load)
    return loaded


def _served(
    monkeypatch: pytest.MonkeyPatch,
    *,
    tokenizer: _Tokenizer | None = None,
    model: _Generator | None = None,
    window: int = 40,
    name: str = "default",
) -> SelfHostedModel:
    """Return a model whose weights are ``model`` and ``tokenizer``."""
    loaded = server._Loaded(
        model=model or _Generator(),
        tokenizer=tokenizer or _Tokenizer(),
    )

    def load(spec: server._Spec, *, trust_remote_code: bool) -> server._Loaded:
        del spec, trust_remote_code
        return loaded

    def stated(path: str, *, trust_remote_code: bool) -> int:
        del path, trust_remote_code
        return window

    monkeypatch.setattr(server, "_load", load)
    monkeypatch.setattr(server, "_window", stated)
    return SelfHosted()[name]


async def _reply(
    model: SelfHostedModel,
    request: Request = _REQUEST,
) -> list[TextChunk | Response]:
    return [event async for event in model.stream(request)]


@pytest.mark.asyncio
async def test_a_reply_streams_its_words_and_never_a_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pieces = {
        100: "Good",
        101: " day ",
        102: "<tool",
        103: '_call>{"name": "Read", "arguments": {}}</tool_call>',
    }
    model = _served(
        monkeypatch,
        tokenizer=_Tokenizer(pieces=pieces),
        model=_Generator(new=4),
    )
    events = await _reply(model, Request(records=_REQUEST.records, tools=(Read(),)))
    chunks = [event.text for event in events if isinstance(event, TextChunk)]
    assert chunks == ["Good", " day"]
    response = events[-1]
    assert isinstance(response, Response)
    assert response.stop_reason == "tool_use"
    assert [type(record).__name__ for record in response.records] == [
        "AssistantMessage",
        "ToolCall",
    ]


@pytest.mark.asyncio
async def test_what_was_held_back_and_never_became_a_call_ends_the_reply(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = _served(
        monkeypatch,
        tokenizer=_Tokenizer(pieces={100: "Good", 101: " <to"}),
        model=_Generator(new=2),
    )
    events = await _reply(model)
    chunks = [event.text for event in events if isinstance(event, TextChunk)]
    assert chunks == ["Good", " <to"]


def test_a_role_names_the_providers_model_and_lookup_loads_nothing(
    configs: list[str],
    loads: list[server._Spec],
) -> None:
    local = SelfHosted(model="Org/Model+cpu")
    assert local.name == "selfhosted"
    assert SelfHosted(name="gpu").name == "gpu"
    assert list(local) == ["Org/Model+cpu"]
    assert local.usage == ()
    looked_up = [local[role] for role in ("default", "best", "everyday", "utility")]
    assert configs == []
    assert {model.capability.model_id for model in looked_up} == {"Org/Model"}
    assert local["Other/Model"].capability.model_id == "Other/Model"
    # One config read per repo, when its settings are first asked for.
    assert configs == ["Org/Model", "Other/Model"]
    assert loads == []


@pytest.mark.parametrize(
    ("name", "context"),
    [
        ("default", 40),
        ("Org/M+smallcontext", 40),
        ("Org/M+cpu+30", 30),
        ("Org/M+2k", 40),
    ],
)
def test_the_window_is_the_configs_and_a_name_may_size_it(
    monkeypatch: pytest.MonkeyPatch,
    name: str,
    context: int,
) -> None:
    model = _served(monkeypatch, name=name)
    assert model.capability.limits.max_request_tokens == 40
    assert model.settings.context_size.tokens == context


@pytest.mark.parametrize("name", ["opus", "typo+cuda", ""])
def test_a_name_that_is_no_repo_id_or_path_is_unknown(name: str) -> None:
    """Else a catalog looking for who serves ``opus`` would load it from the Hub."""
    with pytest.raises(UnknownModelError, match="no Hugging Face repo id or path"):
        SelfHosted()[name]


@pytest.mark.parametrize(
    ("name", "spec"),
    [
        ("Org/M", server._Spec(path="Org/M")),
        (
            "Org/M+bfloat16+cuda",
            server._Spec(path="Org/M", device="cuda", dtype="bfloat16"),
        ),
        (
            "Org/M+torch.float16+compile+shard",
            server._Spec(path="Org/M", device="auto", dtype="float16", compile=True),
        ),
        ("Org/M+no-compile+mps", server._Spec(path="Org/M", device="mps")),
        ("~/w+cpu+float32", server._Spec(path="~/w", device="cpu", dtype="float32")),
    ],
)
def test_a_name_carries_its_load_options_in_any_order(
    name: str,
    spec: server._Spec,
) -> None:
    # Expanded here, not at collection: each test has a home of its own.
    expanded = replace(spec, path=str(Path(spec.path).expanduser()))
    assert server._spec(name) == (expanded, "fullcontext")


@pytest.mark.parametrize(
    ("name", "size"),
    [
        ("Org/M+fullcontext", "fullcontext"),
        ("Org/M+200k+cuda", 200_000),
        ("Org/M+SmallContext", "smallcontext"),
        ("Org/M+midcontext", "midcontext"),
    ],
)
def test_a_name_may_carry_a_size_beside_its_load_options(
    name: str,
    size: str | int,
) -> None:
    spec, named = server._spec(name)
    assert (spec.path, named) == ("Org/M", size)


@pytest.mark.asyncio
async def test_a_switch_keeps_every_load_option_the_name_gives(
    loads: list[server._Spec],
) -> None:
    """A model line lifts its tags first: an option spelled as one would vanish."""
    local = SelfHosted()
    model = await successor(
        local.__getitem__,
        "Org/M+shard+bfloat16+compile+nothink",
        current=local["Org/N"],
    )
    assert isinstance(model, SelfHostedModel)
    await _reply(model)
    assert loads == [
        server._Spec(path="Org/M", device="auto", dtype="bfloat16", compile=True),
    ]
    assert model.settings.thinking_effort == "none"


def test_a_template_told_nothing_thinks(monkeypatch: pytest.MonkeyPatch) -> None:
    """Thinking is on or off, and on unless turned off, as the chat template has it."""
    model = _served(monkeypatch, name="Org/M")
    assert model.capability.thinking_effort == {"none", "high"}
    assert model.settings.thinking_effort == "high"
    assert server.template_options(_REQUEST, settings=model.settings)["enable_thinking"]


def test_a_path_may_hold_a_space() -> None:
    spec, named = server._spec("/m/My Model+200k+cuda")
    assert (spec.path, spec.device, named) == ("/m/My Model", "cuda", 200_000)


@pytest.mark.parametrize(
    ("name", "message"),
    [
        ("", "must start with a repo id"),
        ("+cuda", "must start with a repo id"),
        ("Org/M+cuda+cpu", "device is given twice"),
        ("Org/M+bfloat16+float16", "dtype is given twice"),
        ("Org/M+compile+no-compile", "compile is given twice"),
        ("Org/M+fullcontext+200k", "size is given twice"),
        ("Org/M+fast", "Unknown option 'fast'"),
        ("Org/M+auto", "Unknown option 'auto'"),
        ("Org/M+", "Unknown option ''"),
    ],
)
def test_a_bad_name_is_refused(name: str, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        server._spec(name)


@pytest.mark.asyncio
async def test_shared_resources_outlive_the_provider() -> None:
    async with SharedResources() as shared:
        local = SelfHosted(resources=shared)
        assert local.resources is shared
        http = shared.http
        await local.aclose()
        assert not http.is_closed
    owned = SelfHosted()
    http = owned.resources.http
    await owned.aclose()
    assert http.is_closed


@pytest.mark.asyncio
async def test_weights_load_once_per_name_and_are_shared(
    loads: list[server._Spec],
) -> None:
    local = SelfHosted()
    first, second = local["default"], local["default"]
    other = local["Other/Model"]
    await asyncio.gather(
        first.count(_REQUEST),
        second.count(_REQUEST),
        other.count(_REQUEST),
    )
    assert loads == [
        server._Spec(path="Qwen/Qwen3.8-27B"),
        server._Spec(path="Other/Model"),
    ]
    # Closing drops the weights; the next request loads them again.
    await local.aclose()
    await first.count(_REQUEST)
    assert len(loads) == 3


@pytest.mark.asyncio
async def test_stream_yields_the_reply_whole_then_the_response(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = _served(monkeypatch)
    events = await _reply(model)
    assert events[0] == TextChunk(text="Hello.")
    response = events[1]
    assert isinstance(response, Response)
    assert response.records == (AssistantMessage(content="Hello."),)
    assert (response.tokens.request, response.tokens.response) == (3, 2)
    assert response.spend.total == 0.0
    assert response.stop_reason == "end_turn"


@pytest.mark.asyncio
async def test_a_reply_that_calls_a_tool_names_it_as_offered(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    text = 'Reading. <tool_call>{"name": "read", "arguments": {"file_path": "a"}}</tool_call>'
    model = _served(monkeypatch, tokenizer=_Tokenizer(text=text))
    response = (
        await _reply(model, Request(records=_REQUEST.records, tools=(Read(),)))
    )[-1]
    assert isinstance(response, Response)
    (said, call) = response.records
    assert said == AssistantMessage(content="Reading.")
    # The runtime looks the tool up by its exact name.
    assert isinstance(call, ToolCall)
    assert (call.name, dict(call.arguments)) == ("Read", {"file_path": "a"})
    assert response.stop_reason == "tool_use"


@pytest.mark.asyncio
async def test_a_reply_of_only_a_call_shows_no_text(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    text = '<tool_call>{"name": "Read", "arguments": {}}</tool_call>'
    model = _served(monkeypatch, tokenizer=_Tokenizer(text=text))
    events = await _reply(model, Request(tools=(Read(),)))
    assert len(events) == 1
    response = events[0]
    assert isinstance(response, Response)
    assert [type(record) for record in response.records] == [ToolCall]


@pytest.mark.asyncio
async def test_a_reply_that_spends_its_budget_ran_out(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    text = '<tool_call>{"name": "Read", "arguments": {}}</tool_call>'
    # A window of 5 leaves 2 tokens after the 3-token prompt; the model writes 2.
    model = _served(monkeypatch, tokenizer=_Tokenizer(text=text), window=5)
    response = (await _reply(model, Request(tools=(Read(),))))[-1]
    assert isinstance(response, Response)
    assert response.stop_reason == "max_tokens"


@pytest.mark.asyncio
async def test_the_reply_is_capped_within_what_the_window_leaves(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    generator = _Generator()
    model = _served(monkeypatch, model=generator, window=1_000)
    await _reply(model)
    assert generator.calls[0]["max_new_tokens"] == min(4_096, 1_000 - 3)


@pytest.mark.asyncio
async def test_a_request_may_ask_for_less_than_the_window_leaves(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    generator = _Generator()
    model = _served(monkeypatch, model=generator, window=1_000)
    await _reply(model, Request(max_response_tokens=50))
    assert generator.calls[0]["max_new_tokens"] == 50


@pytest.mark.asyncio
async def test_generation_is_sampled_and_stops_at_the_end_of_turn(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    generator = _Generator()
    model = _served(monkeypatch, model=generator)
    await _reply(model)
    (options,) = generator.calls
    assert options["eos_token_id"] == 2
    assert options["pad_token_id"] == 2
    assert options["do_sample"] is True
    assert options["temperature"] == 1.0
    assert "use_cache" not in options
    mask = options["attention_mask"]
    assert isinstance(mask, Tensor)
    assert torch.equal(mask, torch.ones(1, 3, dtype=torch.long))


@pytest.mark.asyncio
async def test_a_temperature_of_zero_decodes_greedily(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    generator = _Generator()
    model = _served(monkeypatch, model=generator)
    monkeypatch.setattr(SelfHostedModel, "temperature", 0.0)
    await _reply(model)
    assert "do_sample" not in generator.calls[0]
    assert "temperature" not in generator.calls[0]


def test_generation_on_mps_runs_without_the_kv_cache() -> None:
    ids = torch.tensor([[1, 2]])
    options = server._options(
        ids,
        device=torch.device("mps"),
        eos=0,
        max_new_tokens=3,
        temperature=0.0,
        stop=threading.Event(),
    )
    assert options["use_cache"] is False
    assert "use_cache" not in server._options(
        ids,
        device=torch.device("cpu"),
        eos=0,
        max_new_tokens=3,
        temperature=0.0,
        stop=threading.Event(),
    )


@pytest.mark.asyncio
async def test_count_is_the_rendered_prompts_length(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = _served(monkeypatch, tokenizer=_Tokenizer(prompt=(1, 2, 3, 4, 5)))
    assert await model.count(_REQUEST) == 5


@pytest.mark.asyncio
async def test_one_model_generates_one_reply_at_a_time(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    generator = _Generator(delay_sec=0.02)
    model = _served(monkeypatch, model=generator)
    await asyncio.gather(_reply(model), _reply(model), _reply(model))
    assert len(generator.calls) == 3
    assert generator.most_active == 1


@pytest.mark.asyncio
async def test_a_cancelled_reply_stops_generating(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    generator = _Generator(delay_sec=30.0)
    model = _served(monkeypatch, model=generator)
    replying = asyncio.create_task(_reply(model))
    await asyncio.to_thread(generator.started.wait, 5.0)
    started = time.monotonic()
    replying.cancel()
    with pytest.raises(asyncio.CancelledError):
        await replying
    # Cancelled, it waits for the model to stop, and the model stopped at once.
    assert generator.active == 0
    assert time.monotonic() - started < 5.0


def test_the_conversation_renders_as_chat_template_messages() -> None:
    request = Request(
        system=("Be terse.", "", "Mind the tests."),
        records=(
            UserMessage(content="look"),
            TokenUsage(),
            Thinking(content="hidden"),
            AssistantMessage(content="Reading"),
            # A message with no text adds none.
            AssistantMessage(content=None),
            AssistantMessage(content=" both."),
            ToolCall(call_id="toolu_a", name="Read", arguments={"file_path": "a"}),
            ToolCall(call_id="toolu_b", name="Read", arguments={"file_path": "b"}),
            ToolMessage(
                call_id="toolu_a",
                state="done",
                stdout=("x = 1",),
                result=UncategorizedToolResult(),
            ),
            ToolMessage(
                call_id="toolu_b",
                state="done",
                stdout=("gone",),
                result=UncategorizedToolResult(exit_code=1),
            ),
            ToolMessage(
                call_id="toolu_c",
                state="done",
                result=UncategorizedToolResult(exit_code=1),
            ),
            AssistantMessage(content="Done."),
        ),
    )
    assert server._messages(request) == [
        {"role": "system", "content": "Be terse.\n\nMind the tests."},
        {"role": "user", "content": "look"},
        {
            "role": "assistant",
            "content": "Reading both.",
            "tool_calls": [
                {
                    "id": "call_0",
                    "type": "function",
                    "function": {"name": "Read", "arguments": {"file_path": "a"}},
                },
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "Read", "arguments": {"file_path": "b"}},
                },
            ],
        },
        {"role": "tool", "tool_call_id": "call_0", "content": "x = 1"},
        {"role": "tool", "tool_call_id": "call_1", "content": "[Error] gone"},
        {"role": "tool", "tool_call_id": "call_2", "content": ""},
        {"role": "assistant", "content": "Done."},
    ]
    assert server._messages(Request()) == []
    # A turn the user's words or a result cut off starts another, though the
    # model speaks again at once.
    split = Request(
        records=(
            AssistantMessage(content="a"),
            UserMessage(content="b"),
            AssistantMessage(content="c"),
            ToolCall(call_id="x", name="Read"),
            ToolMessage(
                call_id="x",
                state="done",
                stdout=("r",),
                result=UncategorizedToolResult(),
            ),
            AssistantMessage(content="d"),
        ),
    )
    assert [(m["role"], m.get("content")) for m in server._messages(split)] == [
        ("assistant", "a"),
        ("user", "b"),
        ("assistant", "c"),
        ("tool", "r"),
        ("assistant", "d"),
    ]


def test_what_is_said_among_a_turn_s_results_follows_them() -> None:
    """A chat template takes a call's tool message right after the turn that made it."""
    request = Request(
        records=(
            UserMessage(content="go"),
            ToolCall(call_id="a", name="Read"),
            ToolCall(call_id="b", name="Read"),
            ToolMessage(call_id="a", state="done", stdout=("1",)),
            SystemMessage(content="later", subtype="nudge"),
            ToolMessage(call_id="b", state="done", stdout=("2",)),
            UserMessage(content="and?"),
        ),
    )
    assert [m["role"] for m in server._messages(request)] == [
        "user",
        "assistant",
        "tool",
        "tool",
        "user",
        "user",
    ]


@pytest.mark.asyncio
async def test_the_template_is_asked_for_thinking_and_the_tools(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tokenizer = _Tokenizer()
    model = _served(monkeypatch, tokenizer=tokenizer)
    model.settings = replace(model.settings, thinking_effort="high")
    await model.count(Request(records=_REQUEST.records, tools=(Read(),)))
    ((_, options),) = tokenizer.rendered
    read = Read()
    assert options == {
        "tokenize": True,
        "add_generation_prompt": True,
        "return_tensors": "pt",
        "enable_thinking": True,
        "tools": [server._schema(read)],
    }
    assert server._schema(read) == {
        "type": "function",
        "function": {
            "name": "Read",
            "description": read.description,
            "parameters": dict(read.schema),
        },
    }


@pytest.mark.parametrize(
    ("rejects", "tried"),
    [
        (frozenset({"enable_thinking"}), [{"enable_thinking", "tools"}, {"tools"}]),
        (
            frozenset({"tools"}),
            [{"enable_thinking", "tools"}, {"tools"}, {"enable_thinking"}],
        ),
        (
            frozenset({"enable_thinking", "tools"}),
            [{"enable_thinking", "tools"}, {"tools"}, {"enable_thinking"}, set[str]()],
        ),
    ],
)
@pytest.mark.asyncio
async def test_a_template_that_lacks_a_feature_is_asked_without_it(
    monkeypatch: pytest.MonkeyPatch,
    rejects: frozenset[str],
    tried: list[set[str]],
) -> None:
    tokenizer = _Tokenizer(rejects=rejects)
    model = _served(monkeypatch, tokenizer=tokenizer)
    assert await model.count(Request(system=("Sys.",), tools=(Read(),))) == 3
    assert [
        set(options) & {"enable_thinking", "tools"} for _, options in tokenizer.rendered
    ] == tried
    conversation, options = tokenizer.rendered[-1]
    if "tools" not in options:
        # Without native tools, their schemas ride the system prompt.
        system = conversation[0]["content"]
        assert isinstance(system, str)
        assert system.startswith("Sys.\n\nYou have access to the following tools.")
        assert '"name": "Read"' in system


@pytest.mark.asyncio
async def test_a_template_that_fails_every_way_raises_its_last_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tokenizer = _Tokenizer(rejects=frozenset({"tokenize"}))
    model = _served(monkeypatch, tokenizer=tokenizer)
    with pytest.raises(TypeError, match="tokenize"):
        await model.count(Request(tools=(Read(),)))
    with pytest.raises(TypeError, match="tokenize"):
        await model.count(Request())
    assert len(tokenizer.rendered) == 4 + 2


def test_a_tool_preamble_opens_a_system_prompt_when_there_is_none() -> None:
    messages = server._with_preamble(
        [{"role": "user", "content": "hi"}],
        tools=(Read(),),
    )
    assert messages[0]["role"] == "system"
    assert str(messages[0]["content"]).startswith(
        "You have access to the following tools.",
    )
    assert messages[1] == {"role": "user", "content": "hi"}


@pytest.mark.parametrize(
    "rendered",
    [
        {"input_ids": torch.tensor([[1, 2]])},
        SimpleNamespace(input_ids=torch.tensor([1, 2])),
        torch.tensor([1, 2]),
    ],
)
def test_the_prompt_ids_are_read_from_whatever_the_template_returns(
    rendered: object,
) -> None:
    ids = server._field(rendered, "input_ids")
    assert isinstance(ids, Tensor)
    assert torch.equal(ids.reshape(1, -1), torch.tensor([[1, 2]]))


@dataclass(slots=True, kw_only=True)
class _Hub:
    """Stands in for transformers and torch, recording what loading asked."""

    config: Mapping[str, object] = field(default_factory=dict[str, object])
    mps: bool = False
    cuda: bool = False
    gpus: int = 2
    """How many GPUs there are, when ``cuda``."""

    gpu_bytes: int = 32 << 30
    """Each GPU's memory."""

    snapshot: str = "/no/snapshot"
    """Where a repo's files download to; none there by default."""

    sampled: object = None
    """What priml loads; ``None`` for an architecture it does not port."""

    asked: list[tuple[str, object]] = field(default_factory=list[tuple[str, object]])

    def transformers(self) -> SimpleNamespace:
        return SimpleNamespace(
            AutoConfig=SimpleNamespace(from_pretrained=self._config),
            AutoModelForCausalLM=SimpleNamespace(from_pretrained=self._model),
            AutoTokenizer=SimpleNamespace(from_pretrained=self._tokenizer),
        )

    def torch(self) -> SimpleNamespace:
        return SimpleNamespace(
            backends=SimpleNamespace(
                mps=SimpleNamespace(is_available=lambda: self.mps),
            ),
            cuda=SimpleNamespace(
                is_available=lambda: self.cuda,
                device_count=lambda: self.gpus if self.cuda else 0,
                get_device_properties=self._properties,
            ),
            device=self._device,
            compile=self._compile,
            bfloat16=torch.bfloat16,
            float16=torch.float16,
            float32=torch.float32,
        )

    def hub(self) -> SimpleNamespace:
        return SimpleNamespace(hf_checkpoint_dir=self._checkpoint_dir)

    def pretrained(self) -> SimpleNamespace:
        return SimpleNamespace(load_sampled_transformer=self._sampled)

    def _properties(self, index: int) -> SimpleNamespace:
        self.asked.append(("properties", index))
        return SimpleNamespace(total_memory=self.gpu_bytes)

    def _device(self, *spelled: str | int) -> object:
        self.asked.append(("device", spelled))
        return torch.device(*spelled)

    def _sampled(
        self,
        path: str,
        *,
        devices: Sequence[object],
        dtype: object,
    ) -> object:
        self.asked.append(("sampled", (path, list(devices), dtype)))
        return self.sampled

    def _checkpoint_dir(self, path: str) -> Path:
        self.asked.append(("checkpoint", path))
        return Path(self.snapshot)

    def _config(self, path: str, **options: object) -> SimpleNamespace:
        self.asked.append(("config", (path, options)))
        return SimpleNamespace(to_dict=lambda: dict(self.config))

    def _model(self, path: str, **options: object) -> _Weights:
        self.asked.append(("model", (path, options)))
        return _Weights(asked=self.asked)

    def _tokenizer(self, path: str, **options: object) -> str:
        self.asked.append(("tokenizer", (path, options)))
        return "tokenizer"

    def _compile(self, model: object) -> str:
        self.asked.append(("compile", model))
        return "compiled"


@dataclass(slots=True, kw_only=True)
class _Weights:
    """A loaded model, recording where it is moved and that it is put in eval."""

    asked: list[tuple[str, object]]

    def to(self, device: str) -> _Weights:
        self.asked.append(("to", device))
        return self

    def eval(self) -> None:
        self.asked.append(("eval", None))


def _load(
    monkeypatch: pytest.MonkeyPatch,
    hub: _Hub,
    name: str,
    *,
    trust: bool = False,
) -> server._Loaded:
    monkeypatch.setattr(server, "transformers", hub.transformers())
    monkeypatch.setattr(server, "torch", hub.torch())
    monkeypatch.setattr(server, "hub", hub.hub())
    monkeypatch.setattr(server, "pretrained", hub.pretrained())
    spec, _ = server._spec(name)
    return server._load(spec, trust_remote_code=trust)


@pytest.mark.parametrize(
    ("config", "window"),
    [
        ({"max_position_embeddings": 262_144}, 262_144),
        ({"text_config": {"max_position_embeddings": 65_536}}, 65_536),
    ],
)
def test_the_window_is_read_from_the_models_config(
    monkeypatch: pytest.MonkeyPatch,
    config: Mapping[str, object],
    window: int,
) -> None:
    hub = _Hub(config=config)
    monkeypatch.setattr(server, "transformers", hub.transformers())
    assert server._window("Org/M", trust_remote_code=True) == window
    assert hub.asked == [("config", ("Org/M", {"trust_remote_code": True}))]


def test_a_config_that_states_no_window_is_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(server, "transformers", _Hub().transformers())
    with pytest.raises(ValueError, match="states no max_position_embeddings"):
        server._window("Org/M", trust_remote_code=False)


@pytest.mark.parametrize(
    "case",
    [
        ("Org/M", True, True, "mps", {}),
        ("Org/M", False, True, "cuda", {}),
        ("Org/M", False, False, None, {}),
        ("Org/M+cpu", True, True, "cpu", {}),
        ("Org/M+shard", False, True, None, {"device_map": "auto"}),
        ("Org/M+bfloat16", False, False, None, {"dtype": torch.bfloat16}),
        ("Org/M+float16", False, False, None, {"dtype": torch.float16}),
        ("Org/M+float32", False, False, None, {"dtype": torch.float32}),
    ],
)
def test_weights_load_onto_the_fastest_device_there_is(
    monkeypatch: pytest.MonkeyPatch,
    case: tuple[str, bool, bool, str | None, dict[str, object]],
) -> None:
    name, mps, cuda, moved, options = case
    hub = _Hub(mps=mps, cuda=cuda)
    loaded = _load(monkeypatch, hub, name, trust=True)
    assert ("model", ("Org/M", {"trust_remote_code": True, **options})) in hub.asked
    assert [device for kind, device in hub.asked if kind == "to"] == (
        [moved] if moved is not None else []
    )
    assert ("eval", None) in hub.asked
    # Only CUDA, on one GPU or shared, asks priml, which lacks this architecture.
    assert [kind for kind, _ in hub.asked].count("sampled") == (
        moved == "cuda" or "shard" in name
    )
    assert "config" not in [kind for kind, _ in hub.asked]
    assert ("tokenizer", ("Org/M", {"trust_remote_code": True})) in hub.asked
    assert loaded.tokenizer == "tokenizer"


def test_a_compiled_model_is_the_one_served(monkeypatch: pytest.MonkeyPatch) -> None:
    hub = _Hub()
    assert _load(monkeypatch, hub, "Org/M+compile").model == "compiled"
    (compiled,) = [model for kind, model in hub.asked if kind == "compile"]
    assert isinstance(compiled, _Weights)


def test_a_name_s_options_are_listed_when_one_is_unknown() -> None:
    message = (
        "Unknown option 'x' in 'Org/M+x'; use shard, cpu, cuda, mps, bfloat16,"
        " float16, float32, compile, no-compile, smallcontext, midcontext,"
        " fullcontext, 200k."
    )
    with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
        server._spec("Org/M+x")
    with pytest.raises(
        ValueError,
        match=r"^A local model's name must start with a repo id or path\.$",
    ):
        server._spec("+cpu")


def test_a_name_whose_options_hold_a_slash_is_no_repo_id() -> None:
    """Only the part before the options says where the weights are."""
    with pytest.raises(UnknownModelError):
        SelfHosted()["opus+a/b"]


@pytest.mark.parametrize("trust", [True, False])
@pytest.mark.asyncio
async def test_a_repos_own_code_runs_only_when_trusted(
    monkeypatch: pytest.MonkeyPatch,
    trust: bool,
) -> None:
    told: list[tuple[str, bool]] = []

    def window(path: str, *, trust_remote_code: bool) -> int:
        del path
        told.append(("config", trust_remote_code))
        return 40

    def load(spec: server._Spec, *, trust_remote_code: bool) -> server._Loaded:
        del spec
        told.append(("weights", trust_remote_code))
        return server._Loaded(model=_Generator(), tokenizer=_Tokenizer())

    monkeypatch.setattr(server, "_window", window)
    monkeypatch.setattr(server, "_load", load)
    local = SelfHosted(trust_remote_code=trust) if trust else SelfHosted()
    model = local["default"]
    await model.count(_REQUEST)
    _ = model.capability

    assert told == [("weights", trust), ("config", trust)]


def test_a_tool_preamble_joins_a_system_prompt_and_spells_each_schema() -> None:
    messages = server._with_preamble(
        [
            {"role": "system", "content": "Sys."},
            {"role": "user", "content": "hi"},
            {"role": "user", "content": "there"},
        ],
        tools=(Read(),),
    )

    schemas = json_dumps([server._schema(Read())], indent=2)
    assert messages == [
        {
            "role": "system",
            "content": "Sys.\n\nYou have access to the following tools. To call a"
            ' tool, emit <tool_call>{"name": "...", "arguments": {...}}</tool_call>.\n'
            f"{schemas}",
        },
        {"role": "user", "content": "hi"},
        {"role": "user", "content": "there"},
    ]


def test_thinking_off_tells_the_template_so() -> None:
    settings = ModelSettings(thinking_effort="none")

    assert (
        server.template_options(_REQUEST, settings=settings)["enable_thinking"] is False
    )


@pytest.mark.asyncio
async def test_a_template_that_rejects_a_value_is_asked_without_the_feature(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tokenizer = _Tokenizer(rejects=frozenset({"enable_thinking"}), rejected=ValueError)
    model = _served(monkeypatch, tokenizer=tokenizer)

    assert await model.count(_REQUEST) == 3
    assert len(tokenizer.rendered) == 2


def test_the_default_size_is_the_whole_window(monkeypatch: pytest.MonkeyPatch) -> None:
    model = _served(monkeypatch, window=40)
    bare = SelfHostedModel(provider=model.provider, spec=server._Spec(path="Org/M"))
    # A banded card, so ``smallcontext`` names a size short of the window.
    bare._capability = replace(
        bare.capability,
        prices=PriceCatalog(
            prices={
                PriceCondition(token_size_range=(0, 11)): TokenPrice(),
                PriceCondition(token_size_range=(11, math.inf)): TokenPrice(),
            },
            window=40,
        ),
    )

    assert bare.settings.context_size.tokens == 40


@pytest.mark.parametrize(
    ("size", "tokens"),
    [("fullcontext", 40), ("smallcontext", 10)],
)
def test_the_size_asked_names_its_band_of_the_window(
    monkeypatch: pytest.MonkeyPatch,
    size: ContextSizeName,
    tokens: int,
) -> None:
    model = _served(monkeypatch, window=40)
    sized = SelfHostedModel(
        provider=model.provider,
        spec=server._Spec(path="Org/M"),
        size=size,
    )
    # A banded card, so ``smallcontext`` names a size short of the window.
    sized._capability = replace(
        sized.capability,
        prices=PriceCatalog(
            prices={
                PriceCondition(token_size_range=(0, 11)): TokenPrice(),
                PriceCondition(token_size_range=(11, math.inf)): TokenPrice(),
            },
            window=40,
        ),
    )

    assert sized.settings.context_size.tokens == tokens


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=[
                pytest.mark.gpu_torch_cuda,
                pytest.mark.skipif(
                    not torch.cuda.is_available(),
                    reason="requires CUDA",
                ),
            ],
        ),
    ],
)
def test_the_stop_says_done_for_every_row_once_set(device: str) -> None:
    event = threading.Event()
    stopped = server._Stopped(event)
    ids = torch.zeros(3, 5, dtype=torch.long, device=device)

    before = stopped(ids, None)
    event.set()
    after = stopped(ids, None)

    assert before.dtype == torch.bool
    assert (before.tolist(), after.tolist()) == ([False] * 3, [True] * 3)
    assert after.device == ids.device


def test_the_stop_answers_on_the_prompt_s_device() -> None:
    """A meta tensor has no storage, so no kernel runs: only its device is read."""
    ids = torch.zeros(3, 5, dtype=torch.long, device="meta")

    assert server._Stopped(threading.Event())(ids, None).device == ids.device


@pytest.mark.asyncio
async def test_the_reply_is_the_tokens_after_the_prompt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = _served(
        monkeypatch,
        model=_Generator(new=4),
        tokenizer=_Tokenizer(prompt=(5, 6, 7, 8, 9)),
    )
    response = (await _reply(model))[-1]

    assert isinstance(response, Response)
    assert response.tokens == TokenCount(request=5, response=4)


@pytest.mark.asyncio
async def test_the_prompt_is_moved_to_the_models_device(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Only the device asked for is read: a real move would need that device, and a
    # meta tensor loads torch's meta kernels, 0.2 s.
    device = torch.device("cuda", 7)
    sent: list[object] = []

    def to(self: Tensor, where: object) -> Tensor:
        sent.append(where)
        return self

    @dataclass(slots=True, kw_only=True)
    class _On(_Generator):
        @override
        def parameters(self) -> Iterator[nn.Parameter]:
            yield cast("nn.Parameter", SimpleNamespace(device=device))

    monkeypatch.setattr(Tensor, "to", to)
    model = _served(monkeypatch, model=_On())
    _ = await _reply(model)

    assert sent == [device]


@pytest.mark.asyncio
async def test_a_window_the_prompt_fills_leaves_one_token_of_reply(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    generator = _Generator()
    model = _served(monkeypatch, model=generator, window=3)
    await _reply(model)

    assert generator.calls[0]["max_new_tokens"] == 1


@pytest.mark.parametrize(("batch", "shape"), [(0, (1, 3)), (2, (2, 3))])
def test_a_prompt_rendered_as_one_row_or_a_batch_is_a_batch(
    batch: int,
    shape: tuple[int, int],
) -> None:
    ids = server._render(_Tokenizer(batch=batch), _REQUEST, settings=ModelSettings())

    assert tuple(ids.shape) == shape


def test_a_model_compiles_only_when_asked(monkeypatch: pytest.MonkeyPatch) -> None:
    hub = _Hub()
    loaded = _load(monkeypatch, hub, "Org/M")

    assert "compile" not in [kind for kind, _ in hub.asked]
    assert isinstance(loaded.model, _Weights)


@pytest.mark.asyncio
async def test_a_reply_is_priced_at_the_card_of_its_utc_date(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _Evening:
        @classmethod
        def now(cls, tz: object = None) -> datetime:
            if tz is UTC:
                return datetime(2026, 10, 7, 1, tzinfo=UTC)
            return datetime(2026, 10, 6, 18)  # noqa: DTZ001 -- the local wall clock.

    model = _served(monkeypatch)
    model._capability = replace(
        model.capability,
        prices=PriceCatalog(
            prices={
                PriceCondition(): TokenPrice(),
                PriceCondition(effective_date=date(2026, 10, 7)): TokenPrice(
                    response=1e6,
                ),
            },
            window=40,
        ),
    )
    monkeypatch.setattr(server, "datetime", _Evening)
    response = (await _reply(model))[-1]

    assert isinstance(response, Response)
    assert response.spend.response == 2.0


def test_an_attachment_costs_nothing_for_it_is_never_sent() -> None:
    attached = Attachment(mime_descriptor="image/png", data=b"x" * 40)
    assert SelfHosted()["default"].attachment_tokens(attached) == 0


@pytest.mark.parametrize(
    ("name", "cuda", "served"),
    [
        ("Org/M", True, 1),
        ("Org/M+bfloat16", True, 1),
        ("Org/M+shard", True, 2),
        ("Org/M+compile", True, 0),
        ("Org/M+cpu", True, 0),
        ("Org/M", False, 0),
    ],
)
def test_an_architecture_priml_ports_runs_in_priml_on_cuda(
    monkeypatch: pytest.MonkeyPatch,
    *,
    name: str,
    cuda: bool,
    served: int,
) -> None:
    """``served`` is how many GPUs priml splits the layers across; 0 is transformers."""
    ported = object()
    hub = _Hub(config={"max_position_embeddings": 12}, cuda=cuda, sampled=ported)
    loaded = _load(monkeypatch, hub, name)
    assert isinstance(loaded.model, server._Sampled) == bool(served)
    assert ("model" in [kind for kind, _ in hub.asked]) != bool(served)
    assert loaded.tokenizer == "tokenizer"
    asked = [options for kind, options in hub.asked if kind == "sampled"]
    if served:
        assert isinstance(loaded.model, server._Sampled)
        assert loaded.model._model is ported
        # The window the config states, read as transformers reads it.
        assert loaded.model._max_model_len == 12
        dtype = torch.bfloat16 if "bfloat16" in name else None
        devices = [torch.device("cuda", index) for index in range(served)]
        assert asked == [("Org/M", devices, dtype)]
    else:
        assert asked == []


@pytest.mark.parametrize(
    ("name", "weights_gib", "gpus"),
    [
        ("Org/M", 8, 1),
        # More than three quarters of a 32 GiB GPU.
        ("Org/M", 54, 2),
        ("Org/M+cuda", 54, 1),
        ("Org/M+shard", 8, 2),
    ],
)
def test_an_unnamed_device_spreads_a_model_one_gpu_cannot_hold(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    name: str,
    weights_gib: int,
    gpus: int,
) -> None:
    """Weights past three quarters of one GPU spread across every GPU."""
    with (tmp_path / "model.safetensors").open("wb") as weights:
        weights.truncate(weights_gib << 30)
    hub = _Hub(
        config={"max_position_embeddings": 12},
        cuda=True,
        sampled=object(),
        snapshot=str(tmp_path),
    )
    _load(monkeypatch, hub, str(tmp_path) + name.removeprefix("Org/M"))
    assert [options for kind, options in hub.asked if kind == "sampled"] == [
        (str(tmp_path), [torch.device("cuda", index) for index in range(gpus)], None),
    ]
    assert [s for kind, s in hub.asked if kind == "device"] == [
        ("cuda", index) for index in range(gpus)
    ]
    assert ("config", (str(tmp_path), {"trust_remote_code": False})) in hub.asked


@pytest.mark.parametrize(
    ("weights", "gpus", "outgrows"),
    [
        # Three quarters of 4 MiB is 3 MiB.
        (3 << 20, 2, False),
        ((3 << 20) + 1, 2, True),
        ((3 << 20) + 1, 1, False),
    ],
)
def test_a_model_outgrows_one_gpu_past_three_quarters_of_it(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    weights: int,
    gpus: int,
    outgrows: bool,
) -> None:
    """The rest holds the page pool and a prefill step's activations."""
    with (tmp_path / "model-00001.safetensors").open("wb") as shard:
        shard.truncate(weights - 1)
    (tmp_path / "model-00002.safetensors").write_bytes(b"x")
    (tmp_path / "README.md").write_bytes(b"x" * (1 << 21))
    hub = _Hub(cuda=True, gpus=gpus, gpu_bytes=4 << 20, snapshot=str(tmp_path))
    monkeypatch.setattr(server, "torch", hub.torch())
    monkeypatch.setattr(server, "hub", hub.hub())
    assert server._outgrows_one_gpu("Org/M") == outgrows
    assert hub.asked == (
        [("checkpoint", "Org/M"), ("properties", 0)] if gpus > 1 else []
    )


def test_graphs_replay_only_a_model_on_one_gpu() -> None:
    def on(*devices: str) -> list[nn.Parameter]:
        return [
            cast(nn.Parameter, SimpleNamespace(device=torch.device(d))) for d in devices
        ]

    assert server._on_one_gpu(on("cuda:0", "cuda:0"))
    assert not server._on_one_gpu(on("cuda:0", "cuda:1"))
    assert not server._on_one_gpu(on("cpu"))


@pytest.mark.parametrize("sample", [False, True])
def test_a_priml_model_generates_as_transformers_does(
    monkeypatch: pytest.MonkeyPatch,
    *,
    sample: bool,
) -> None:
    """Greedy tokens equal priml's own ``generate``; the prompt leads the result."""
    # The pool fills a device's free memory; this host stands in with 64 MiB.
    _fill_cuda_memory(monkeypatch, free=1 << 26)
    configured = Mock(wraps=server._sampler_config)
    monkeypatch.setattr(server, "_sampler_config", configured)
    model = _tiny_qwen3()
    sampled = server._Sampled(model=model, max_model_len=16)
    prompt = torch.tensor([[3, 1, 4]])
    puts = _Puts()
    options: dict[str, object] = {
        "eos_token_id": 36,
        "max_new_tokens": 5,
        "streamer": puts,
    }
    if sample:
        options |= {"do_sample": True, "temperature": 0.5}
    torch.manual_seed(0)
    out = sampled.generate(prompt, **options)
    # Told as transformers' generate tells a streamer: the prompt, then each token.
    assert [put.tolist() for put in puts.put_values] == [
        prompt.tolist(),
        *([token] for token in out[0, 3:].tolist()),
    ]
    assert torch.equal(out[0, :3], prompt[0])
    # A reply ends at its budget, or at the stop token, which it keeps.
    assert out.shape[1] == 3 + 5 or int(out[0, -1]) == 36
    if not sample:
        want = generate(
            model,
            prompt,
            max_new_tokens=5,
            temperature=0.0,
            max_seq_len=16,
        )
        assert torch.equal(out, want)
    # The weights are on the host, which replays no CUDA graph.
    assert configured.call_args.kwargs["graphs"] is False
    # The sampler is reused by the next reply of the same temperature and stop token.
    [sampler] = sampled._samplers.values()
    sampled.generate(prompt, **options)
    assert list(sampled._samplers.values()) == [sampler]
    # Another lets the first go: each sampler's page pool fills the device.
    sampled.generate(prompt, **{**options, "eos_token_id": 35})
    assert sampler not in sampled._samplers.values()
    assert len(sampled._samplers) == 1
    assert sampler.config.temperature == (0.5 if sample else 0.0)
    assert sampler.config.eos_tokens == [36]
    assert list(sampled.parameters())


def test_a_priml_reply_stops_when_its_caller_cancels(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The stopping criterion ``generate`` is handed stops the sampler too."""
    _fill_cuda_memory(monkeypatch, free=1 << 26)
    sampled = server._Sampled(model=_tiny_qwen3(), max_model_len=64)
    event = threading.Event()
    event.set()
    out = sampled.generate(
        torch.tensor([[3, 1, 4]]),
        eos_token_id=36,
        max_new_tokens=40,
        stopping_criteria=[server._Stopped(event)],
        streamer=_Puts(),
    )
    assert out.shape[1] < 3 + 40


@pytest.mark.parametrize(("graphs", "sizes"), [(True, [1]), (False, [])])
def test_the_sampler_serves_one_reply_at_a_time_the_whole_window_long(
    *,
    graphs: bool,
    sizes: list[int],
) -> None:
    """The window is the model's, prefilled 2,048 tokens a step."""
    window = 262_144
    config = server._sampler_config(
        temperature=0.5,
        eos=36,
        max_model_len=window,
        graphs=graphs,
    )
    assert (config.temperature, config.eos_tokens) == (0.5, [36])
    assert config.max_num_seqs == 1
    assert config.graph_batch_sizes == sizes
    assert config.max_model_len == window
    assert config.max_num_batched_tokens == 2_048


def test_a_priml_model_holds_what_its_pool_fits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Two pages hold twice a page's tokens, fewer than the config's 4,096."""
    sampled = _pooled(monkeypatch, pages=2)
    assert sampled.capacity(temperature=0.0, eos=36) == 2 * PAGE_TOKENS
    # The reply then reuses the pool it sized.
    [sampler] = sampled._samplers.values()
    sampled.generate(
        torch.tensor([[3, 1, 4]]),
        eos_token_id=36,
        max_new_tokens=2,
        streamer=_Puts(),
    )
    assert list(sampled._samplers.values()) == [sampler]


@pytest.mark.asyncio
async def test_a_reply_is_capped_to_what_the_pool_holds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sampled = _pooled(monkeypatch, pages=2)
    generate = Mock(wraps=sampled.generate)
    monkeypatch.setattr(sampled, "generate", generate)
    model = _served(
        monkeypatch,
        model=cast("_Generator", sampled),
        tokenizer=_Tokenizer(prompt=(3, 1, 4)),
        window=4_096,
    )
    await _reply(model)
    assert generate.call_args.kwargs["max_new_tokens"] == 2 * PAGE_TOKENS - 3


@pytest.mark.asyncio
async def test_a_prompt_the_pool_cannot_hold_overflows_the_context(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """So the agent compacts and asks again, as for a vendor's window."""
    sampled = _pooled(monkeypatch, pages=2)
    model = _served(
        monkeypatch,
        model=cast("_Generator", sampled),
        tokenizer=_Tokenizer(prompt=tuple(range(2)) * PAGE_TOKENS),
        window=4_096,
    )
    with pytest.raises(ContextOverflowError) as overflow:
        await _reply(model)
    assert (overflow.value.tokens, overflow.value.limit) == (
        2 * PAGE_TOKENS,
        2 * PAGE_TOKENS,
    )


def _pooled(monkeypatch: pytest.MonkeyPatch, *, pages: int) -> server._Sampled:
    """Return a tiny priml model whose pool holds ``pages`` pages beside page 0."""
    # Each page: 2 layers x keys and values x its tokens x 2 heads x 4 channels x 4 B.
    page = 2 * 2 * PAGE_TOKENS * 2 * 4 * 4
    free = -(-(pages + 1) * page * 10 // 9)
    _fill_cuda_memory(monkeypatch, free=free)
    return server._Sampled(model=_tiny_qwen3(), max_model_len=4_096)


# Priml's own stand-in is test support its wheel leaves out, so the export lacks it.
def _fill_cuda_memory(monkeypatch: pytest.MonkeyPatch, *, free: int) -> None:
    """Answer ``torch.cuda``'s memory calls as a device with ``free`` unused bytes."""
    stats = {"allocated_bytes.all.peak": 0, "reserved_bytes.all.current": 0}
    for name, answer in (
        ("mem_get_info", (free, free)),
        ("reset_peak_memory_stats", None),
        ("memory_stats", stats),
    ):
        monkeypatch.setattr(torch.cuda, name, Mock(return_value=answer))


def _tiny_qwen3() -> Qwen3:
    """Return a two-layer Qwen3 of 37 tokens, on its default kernel, the paged Sdpa."""
    config = Qwen3.Config.from_hf(
        {
            "model_type": "qwen3",
            "hidden_size": 16,
            "num_attention_heads": 6,
            "num_key_value_heads": 2,
            "head_dim": 4,
            "intermediate_size": 24,
            "vocab_size": 37,
            "num_hidden_layers": 2,
        },
    )
    torch.manual_seed(0)
    return config.make().eval()


@dataclass(frozen=True, slots=True, kw_only=True)
class _Puts:
    """A streamer that keeps what it is told."""

    put_values: list[Tensor] = field(default_factory=list[Tensor])

    def put(self, value: Tensor) -> None:
        self.put_values.append(value)

    def end(self) -> None:
        pass


if __name__ == "__main__":
    from sagent.lib.testing.runner import test_main

    test_main(__file__)
