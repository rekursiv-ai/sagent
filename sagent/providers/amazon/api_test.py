"""Tests for Amazon's direct API-key route, over a fake Responses transport."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, override

import math
import time

from treekle import from_plain, json_dumps, json_loads

import httpx2
import pytest

from sagent.journal.types import ToolCall, UserMessage
from sagent.model.cost import TokenCount
from sagent.model.exceptions import AuthError, OverloadedError, RateLimitedError
from sagent.model.types import CallChunk, Request, Response, TextChunk
from sagent.providers.amazon.api import Amazon
from sagent.providers.catalog import ModelCatalog
from sagent.providers.resources import SharedResources
from sagent.tools.read import Read


if TYPE_CHECKING:
    from collections.abc import Callable

    import ssl


@pytest.fixture(autouse=True)
def api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("KIRO_API_KEY", "test-key")
    monkeypatch.delenv("AMAZON_BASE_URL", raising=False)


@pytest.mark.asyncio
async def test_the_api_provider_serves_ergo_from_its_catalog(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    provider = Amazon()
    model = provider["default"]
    assert provider.name == "amazon"
    assert list(provider) == ["ergo-1.0"]
    assert model.capability.wire_model_id == "amazon-ergo"
    assert model.settings.thinking_effort == "none"
    assert model.capability.limits.max_request_tokens == 1_000_000
    assert model.capability.limits.max_response_tokens == 64_000
    assert not model.capability.account_auth
    assert math.isinf(model.capability.max_held_call_sec)
    assert ModelCatalog().name("amazon") == "amazon"
    assert ModelCatalog().name("amazon-api") == "amazon"
    assert await provider.endpoint() == "https://runtime.us-east-1.kiro.dev/v1"
    assert await provider.credentials() == {"authorization": "Bearer test-key"}
    monkeypatch.setenv("AMAZON_BASE_URL", "http://loopback/v1")
    assert await Amazon().endpoint() == "http://loopback/v1"
    monkeypatch.setenv("AMAZON_BASE_URL", "")
    provider._region = "eu-central-1"
    assert await provider.endpoint() == "https://runtime.eu-central-1.kiro.dev/v1"


def test_encode_sends_only_the_measured_kiro_request_fields() -> None:
    provider = Amazon()
    model = provider["default"]
    request = Request(
        system=("Be terse.",),
        records=(UserMessage(content="hi"),),
        tools=(Read(),),
        allowed=frozenset({"Read"}),
    )

    body = provider.encode(request, model=model)

    assert list(body) == [
        "input",
        "metadata",
        "model",
        "origin",
        "profileArn",
        "stream",
        "tools",
    ]
    assert body["profileArn"] == ""
    assert body["model"] == "amazon-ergo"
    assert body["origin"] == "KIRO_CLI"
    assert body["input"] == [
        {"role": "user", "content": "Be terse."},
        {"role": "user", "content": "hi"},
    ]
    assert body["stream"] is True
    tools = from_plain(body["tools"], list[dict[str, object]])
    assert tools[0]["name"] == "Read"
    assert set(tools[0]) == {"type", "name", "description", "parameters"}


@pytest.mark.asyncio
async def test_stream_reads_tools_usage_and_the_model_served() -> None:
    reply = _sse(
        {"type": "response.output_text.delta", "delta": "Working"},
        {
            "type": "response.output_item.done",
            "output_index": 1,
            "item": {
                "type": "function_call",
                "call_id": "call-1",
                "name": "Read",
                "arguments": '{"file_path":"a.py"}',
            },
        },
        _completed(),
    )
    server = _Server(
        replies=[
            httpx2.Response(400, content=b"Invalid profileArn"),
            _profile(),
            httpx2.Response(200, content=reply),
        ],
    )
    async with _Served(server) as shared:
        provider = Amazon(resources=shared)
        model = provider["default"]
        events = [event async for event in model.stream(Request())]

    response = events[-1]
    assert isinstance(response, Response)
    assert response.records == (
        ToolCall(call_id="call-1", name="Read", arguments={"file_path": "a.py"}),
    )
    assert response.tokens == TokenCount(
        request=5,
        response=2,
        cache_write=1,
        cache_read=4,
    )
    assert response.model == "amazon-ergo"
    assert response.unreported == ("cache_write_1h",)
    assert TextChunk(text="Working") in events
    assert (
        CallChunk(
            call=ToolCall(
                call_id="call-1",
                name="Read",
                arguments={"file_path": "a.py"},
            ),
        )
        in events
    )
    refused, profile, sent = server.requests
    assert (
        str(refused.url)
        == "https://management.us-east-1.kiro.dev/List-Available-Profiles"
    )
    assert (
        str(profile.url)
        == "https://management.eu-central-1.kiro.dev/List-Available-Profiles"
    )
    assert (b"content-type", b"application/x-amz-json-1.0") in profile.headers.raw
    assert (
        b"x-amz-target",
        b"KiroControlPlaneBearerService.ListAvailableProfiles",
    ) in profile.headers.raw
    assert json_loads(profile.content, dict[str, object]) == {}
    assert str(sent.url) == "https://runtime.eu-central-1.kiro.dev/v1/responses"
    assert sent.headers["authorization"] == "Bearer test-key"
    assert sent.headers["x-amzn-codewhisperer-optout"] == "false"
    assert json_loads(sent.content, dict[str, object]) == provider.encode(
        Request(),
        model=model,
    ) | {"profileArn": "profile-test"}


@pytest.mark.asyncio
async def test_stream_marks_all_usage_unknown_when_none_is_reported() -> None:
    server = _Server(
        replies=[
            _profile(),
            httpx2.Response(200, content=_sse(_completed(usage=False))),
        ],
    )
    async with _Served(server) as shared:
        model = Amazon(resources=shared)["default"]
        events = [event async for event in model.stream(Request())]
    response = events[-1]
    assert isinstance(response, Response)
    assert response.unreported == (
        "request",
        "response",
        "cache_write",
        "cache_write_1h",
        "cache_read",
    )


@pytest.mark.asyncio
async def test_the_profile_is_discovered_once_per_provider() -> None:
    server = _Server(
        replies=[
            _profile(),
            httpx2.Response(200, content=_sse(_completed())),
            httpx2.Response(200, content=_sse(_completed())),
        ],
    )
    async with _Served(server) as shared:
        model = Amazon(resources=shared)["default"]
        for _ in range(2):
            _ = [event async for event in model.stream(Request())]
    assert [request.url.path for request in server.requests] == [
        "/List-Available-Profiles",
        "/v1/responses",
        "/v1/responses",
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "payload",
    [
        b'{"profiles": []}',
        b"{}",
        b'{"profiles": [{}]}',
        b'{"profiles": [{"profileArn": ""}]}',
    ],
)
async def test_a_profile_response_without_an_arn_is_an_auth_error(
    payload: bytes,
) -> None:
    server = _Server(replies=[httpx2.Response(200, content=payload)])
    async with _Served(server) as shared:
        model = Amazon(resources=shared)["default"]
        with pytest.raises(AuthError) as raised:
            _ = [event async for event in model.stream(Request())]
    assert str(raised.value) == "Kiro's ListAvailableProfiles returned no profileArn."


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("status", "body", "expected", "match"),
    [
        (500, b"not json", OverloadedError, "not json"),
        (500, b"\xff", OverloadedError, None),
        (400, b"not json", RuntimeError, "not json"),
        (403, b'{"message": "Denied"}', AuthError, "supported region"),
    ],
)
async def test_a_profile_discovery_failure_is_classified(
    status: int,
    body: bytes,
    expected: type[Exception],
    match: str | None,
) -> None:
    server = _Server(
        replies=[
            httpx2.Response(status, content=body)
            for _ in range(4 if status == 403 else 1)
        ],
    )
    async with _Served(server) as shared:
        model = Amazon(resources=shared)["default"]
        with pytest.raises(expected, match=match) as raised:
            _ = [event async for event in model.stream(Request())]
    if status == 403:
        assert str(raised.value) == "Kiro found no profileArn in a supported region."
        assert [request.url.host for request in server.requests] == [
            "management.us-east-1.kiro.dev",
            "management.eu-central-1.kiro.dev",
            "management.us-gov-east-1.kiro.dev",
            "management.us-gov-west-1.kiro.dev",
        ]


@pytest.mark.asyncio
@pytest.mark.parametrize(("advised", "waited"), [(7, 7.0), (3599, 60.0)])
async def test_profile_discovery_reads_the_retry_after_and_caps_it(
    advised: int,
    waited: float,
) -> None:
    server = _Server(
        replies=[
            httpx2.Response(
                429,
                content=b"not json",
                headers={"retry-after": str(advised)},
            ),
        ],
    )
    async with _Served(server) as shared:
        model = Amazon(resources=shared)["default"]
        with pytest.raises(RateLimitedError, match="not json") as raised:
            _ = [event async for event in model.stream(replace(Request(), retry=False))]
    assert raised.value.retry_after_sec == waited


@pytest.mark.asyncio
async def test_an_aws_throttling_type_is_a_rate_limit() -> None:
    body = json_dumps({"__type": "ThrottlingException", "message": "Slow down"})
    server = _Server(replies=[_profile(), httpx2.Response(400, content=body.encode())])
    async with _Served(server) as shared:
        model = Amazon(resources=shared)["default"]
        with pytest.raises(RateLimitedError, match="Slow down"):
            _ = [event async for event in model.stream(replace(Request(), retry=False))]


@pytest.mark.asyncio
async def test_a_throttle_s_advised_hour_holds_only_a_probe() -> None:
    """Measured: a 429 advised 59m59s and the account served again in minutes."""
    server = _Server(
        replies=[
            _profile(),
            httpx2.Response(429, content=b"slow", headers={"retry-after": "3599"}),
        ],
    )
    async with _Served(server) as shared:
        model = Amazon(resources=shared)["default"]
        with pytest.raises(RateLimitedError, match="slow") as raised:
            _ = [event async for event in model.stream(replace(Request(), retry=False))]
        held = [state.held_until for state in shared.gate.states().values()]
    assert raised.value.retry_after_sec == 60.0
    assert len(held) == 1
    assert held[0] - time.time() <= 61.0


def _profile() -> httpx2.Response:
    return httpx2.Response(
        200,
        content=json_dumps({"profiles": [{"profileArn": "profile-test"}]}).encode(),
    )


def _completed(*, usage: bool = True) -> dict[str, object]:
    response: dict[str, object] = {"status": "completed", "model": "amazon-ergo"}
    if usage:
        response["usage"] = {
            "input_tokens": 10,
            "output_tokens": 2,
            "input_token_details": {"cache_read": 4, "cache_creation": 1},
        }
    return {"type": "response.completed", "response": response}


def _sse(*events: dict[str, object]) -> bytes:
    return "".join(f"data: {json_dumps(event)}\n\n" for event in events).encode()


@dataclass(slots=True, kw_only=True)
class _Server:
    replies: list[httpx2.Response]
    requests: list[httpx2.Request] = field(default_factory=list[httpx2.Request])

    def __call__(self, request: httpx2.Request) -> httpx2.Response:
        self.requests.append(request)
        return self.replies.pop(0)


class _Served(SharedResources):
    def __init__(self, handler: Callable[[httpx2.Request], httpx2.Response]) -> None:
        super().__init__()
        self._client = httpx2.AsyncClient(transport=httpx2.MockTransport(handler))

    @property
    @override
    def http(self) -> httpx2.AsyncClient:
        return self._client

    @override
    def http_with_context(self, context: ssl.SSLContext | None) -> httpx2.AsyncClient:
        del context
        return self._client

    @override
    async def aclose(self) -> None:
        await super().aclose()
        await self._client.aclose()


if __name__ == "__main__":
    from sagent.lib.testing.runner import test_main

    test_main(__file__)
