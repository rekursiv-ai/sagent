"""Exercise DeepSeek's endpoint, credentials, and native reasoning controls."""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

import base64
import hashlib
import io

from PIL import Image
from treekle import json_dumps

import pytest

from sagent.agent.agent import Agent
from sagent.agent.compaction.compactor import SummaryCompactor
from sagent.journal.types import (
    AssistantMessage,
    Attachment,
    Thinking,
    ToolCall,
    ToolMessage,
    UserMessage,
)
from sagent.model.capability import ModelCapability, ModelSettings
from sagent.model.exceptions import AuthError
from sagent.model.types import Request
from sagent.providers.deepseek.api import DeepSeek
from sagent.providers.openai.compat import OpenAIModel
from sagent.tools.types import ToolContext


if TYPE_CHECKING:
    from pathlib import Path


@pytest.mark.asyncio
async def test_endpoint_and_credentials(monkeypatch: pytest.MonkeyPatch) -> None:
    provider = DeepSeek(name="deepseek")
    assert await provider.endpoint() == "https://api.deepseek.com"
    monkeypatch.setenv("DEEPSEEK_API_KEY", "secret")
    assert await provider.credentials() == {"authorization": "Bearer secret"}
    monkeypatch.delenv("DEEPSEEK_API_KEY")
    with pytest.raises(AuthError, match="DEEPSEEK_API_KEY"):
        await provider.credentials()
    explicit = DeepSeek(api_key="explicit", base_url="http://box/v1")
    assert await explicit.endpoint() == "http://box/v1"
    assert await explicit.credentials() == {"authorization": "Bearer explicit"}


@pytest.mark.parametrize("effort", ["none", "low", "high", "max"])
def test_native_effort_and_token_limit(effort: str) -> None:
    provider = DeepSeek(name="deepseek")
    settings = ModelSettings().with_value("thinking_effort", effort)
    capability = ModelCapability(
        model_id="deepseek-flash-4.1",
        wire_model_id="deepseek-flash",
        thinking_effort=frozenset({"none", "low", "high", "max"}),
    )
    model = OpenAIModel(provider=provider, capability=capability, settings=settings)
    body = provider.encode(Request(max_response_tokens=17), model=model)
    assert body["max_tokens"] == 17
    assert "max_completion_tokens" not in body
    assert body["reasoning_effort"] == effort
    assert "temperature" not in body


def test_tool_call_turn_without_reasoning_still_sends_the_field() -> None:
    # DeepSeek's thinking mode answers 400 "reasoning_content must be passed
    # back" to a tool-call turn that omits the field, even an empty one.
    provider = DeepSeek()
    records = (
        UserMessage(content="go"),
        ToolCall(call_id="a", name="List"),
        ToolMessage(call_id="a", state="done", stdout=("x",)),
        Thinking(content="why"),
        ToolCall(call_id="b", name="List"),
        ToolMessage(call_id="b", state="done", stdout=("y",)),
        AssistantMessage(content="done"),
    )
    body = provider.encode(Request(records=records), model=provider["default"])
    assert body["messages"] == [
        {"role": "user", "content": "go"},
        {
            "role": "assistant",
            "content": None,
            "reasoning_content": "",
            "tool_calls": [_call(0)],
        },
        {"role": "tool", "tool_call_id": "call_0", "content": "x"},
        {
            "role": "assistant",
            "content": None,
            "reasoning_content": "why",
            "tool_calls": [_call(1)],
        },
        {"role": "tool", "tool_call_id": "call_1", "content": "y"},
        {"role": "assistant", "content": "done"},
    ]


def test_catalog_defaults_and_limits() -> None:
    provider = DeepSeek()
    assert provider.name == "deepseek"
    assert provider["default"].capability.model_id == "deepseek-flash-4.1"
    assert provider["best"].capability.wire_model_id == "deepseek-v4-pro"
    for name in provider:
        model = provider[name]
        assert model.capability.limits.max_request_tokens == 1_048_576
        assert model.capability.limits.max_response_tokens == 393_216
        assert model.capability.limits.max_request_bytes == 47 << 20
        assert model.capability.limits.max_image_edge_px == 1_302
        assert model.capability.limits.max_image_bytes == (32 << 20) * 3 // 4
        assert model.capability.limits.truncates_at_context is None
        assert model.settings.thinking_effort == "high"
        assert model.capability.thinking_output == frozenset({"text"})
        assert model.capability.service_tier == frozenset({"auto"})
        assert model.capability.manage_context_server_side == frozenset({False})
        assert provider.encode(Request(), model=model)["reasoning_effort"] == "high"


def test_a_picture_is_sent_no_larger_than_deepseek_keeps_it() -> None:
    """Sent whole, 43 screenshots passed the 48 MiB body limit and drew a 413."""
    out = io.BytesIO()
    Image.new("RGB", (2_000, 20), "red").save(out, format="PNG")
    picture = Attachment(mime_descriptor="image/png", data=out.getvalue())
    provider = DeepSeek()
    request = Request(records=(UserMessage(content="look", attachments=(picture,)),))

    body = provider.encode(request, model=provider["default"])

    message = cast(list[dict[str, object]], body["messages"])[0]
    blocks = cast(list[dict[str, object]], message["content"])
    image_url = next(b["image_url"] for b in blocks if b["type"] == "image_url")
    url = cast(dict[str, str], image_url)["url"]
    sent = Image.open(io.BytesIO(base64.b64decode(url.partition(",")[2])))
    assert sent.size == (1_302, 13)


def test_pictures_make_compaction_due_before_the_body_passes_deepseeks_edge(
    tmp_path: Path,
) -> None:
    """A body of 50,331,649 bytes draws a 413; one of 50,331,648 is taken."""
    pixels = hashlib.shake_256(b"noise").digest(600 * 600 * 3)
    out = io.BytesIO()
    Image.frombytes("RGB", (600, 600), pixels).save(out, format="PNG")
    picture = Attachment(mime_descriptor="image/png", data=out.getvalue())
    provider = DeepSeek()
    model = provider["default"]
    agent = Agent(model=model, tool_context=ToolContext(cwd=tmp_path))
    compactor = SummaryCompactor(agent)
    request = agent.runtime.request(max_response_tokens=0)
    turns = 0
    while not compactor.should_run():
        assert turns < 64, "compaction never came due"
        request = agent.runtime.request(max_response_tokens=0)
        look = UserMessage(content="look", attachments=(picture,))
        _ = agent.runtime.tape.append_history(look)
        turns += 1

    body = json_dumps(provider.encode(request, model=model)).encode()

    assert 32 << 20 < len(body) <= 50_331_648


def _call(index: int) -> dict[str, object]:
    function = {"name": "List", "arguments": "{}"}
    return {"id": f"call_{index}", "type": "function", "function": function}


if __name__ == "__main__":
    from sagent.lib.testing.runner import test_main

    test_main(__file__)
