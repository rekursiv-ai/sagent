"""Tests for Kimi over a Kimi Code membership key, against a fake HTTP transport."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from functools import partial
from typing import TYPE_CHECKING, override
from unittest.mock import AsyncMock

import stat

from treekle import json_dumps, json_loads

import httpx2
import pytest

from sagent.journal.types import AssistantMessage, UserMessage
from sagent.lib.userdirs import config_dir
from sagent.model.cost import TokenPrice
from sagent.model.exceptions import AuthError, UnknownModelError
from sagent.model.types import Request, Response
from sagent.providers.catalog import ModelCatalog
from sagent.providers.moonshot import sub
from sagent.providers.moonshot.api import Moonshot
from sagent.providers.moonshot.sub import KimiCode
from sagent.providers.resources import SharedResources
from sagent.providers.types import HasLogin, HasLogins


if TYPE_CHECKING:
    from collections.abc import Callable


_REQUEST = Request(system=("Be terse.",), records=(UserMessage(content="hi"),))


@pytest.fixture(autouse=True)
def keys(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("KIMI_CODE_BASE_URL", raising=False)
    monkeypatch.setenv("KIMI_CODE_API_KEY", "sk-default")
    monkeypatch.setenv("KIMI_CODE_API_KEY_WORK_2", "sk-work")


@pytest.mark.asyncio
async def test_the_provider_is_kimi_codes_coding_endpoint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    kimi = KimiCode()
    assert kimi.name == "kimi-code"
    assert await kimi.endpoint() == "https://api.kimi.ai/coding/v1"
    monkeypatch.setenv("KIMI_CODE_BASE_URL", "http://gateway/v1")
    assert await kimi.endpoint() == "http://gateway/v1"
    assert (await kimi.credentials())["authorization"] == "Bearer sk-default"
    monkeypatch.delenv("KIMI_CODE_API_KEY")
    with pytest.raises(AuthError, match=r"KIMI_CODE_API_KEY\b"):
        await kimi.credentials()


@pytest.mark.asyncio
async def test_a_named_account_has_its_own_key_and_its_own_pace() -> None:
    work = KimiCode(name="kimi-work", account="work-2")
    assert work.name == "kimi-work"
    assert (await work.credentials())["authorization"] == "Bearer sk-work"
    keys = {
        kimi.gate_key("kimi-pro-3.1", credentials={})
        for kimi in (KimiCode(), KimiCode(account="work-2"), KimiCode(account="x"))
    }
    assert keys == {
        "kimi-code@default/kimi-pro-3.1",
        "kimi-code@work-2/kimi-pro-3.1",
        "kimi-code@x/kimi-pro-3.1",
    }
    with pytest.raises(AuthError, match=r"^KIMI_CODE_API_KEY_X is not set\.$"):
        await KimiCode(account="x").credentials()


@pytest.mark.asyncio
async def test_the_catalog_account_selects_its_membership_key() -> None:
    async with ModelCatalog(account="work-2") as catalog:
        provider = catalog["kimi-code"]
        assert isinstance(provider, KimiCode)
        assert (await provider.credentials())["authorization"] == "Bearer sk-work"


def test_the_default_key_file_is_beside_its_accounts() -> None:
    logins = KimiCode().logins
    secrets = config_dir() / "rekursiv-ai" / "secrets"
    assert logins.path(None) == secrets / "kimi-code.json"
    assert logins.path("a") == secrets / "kimi-code-a.json"


@pytest.mark.asyncio
async def test_login_saves_the_key_the_account_signs_in_with(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("KIMI_CODE_API_KEY")
    monkeypatch.setattr(sub, "read_login_input", partial(_reply, "  sk-a\n"))
    await KimiCode(account="a").login()
    saved = config_dir() / "rekursiv-ai" / "secrets" / "kimi-code-a.json"
    assert json_loads(saved.read_text(), dict[str, str]) == {"api_key": "sk-a"}
    assert stat.S_IMODE(saved.stat().st_mode) == 0o600
    assert (await KimiCode(account="a").credentials())["authorization"] == (
        "Bearer sk-a"
    )


@pytest.mark.asyncio
async def test_the_key_is_asked_for_as_a_secret(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A key shown as typed lands in the scrollback and any recording of it."""
    asked = AsyncMock(return_value="sk-a")
    monkeypatch.setattr(sub, "read_login_input", asked)
    await KimiCode(account="a").login()
    asked.assert_awaited_once_with("Kimi Code API key: ", secret=True)


@pytest.mark.asyncio
async def test_the_environment_key_wins_over_a_saved_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(sub, "read_login_input", partial(_reply, "sk-saved"))
    await KimiCode().login()
    assert (await KimiCode().credentials())["authorization"] == "Bearer sk-default"


@pytest.mark.asyncio
async def test_an_empty_paste_saves_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("KIMI_CODE_API_KEY")
    monkeypatch.setattr(sub, "read_login_input", partial(_reply, "  \n"))
    with pytest.raises(AuthError, match=r"^No Kimi Code API key was pasted\.$"):
        await KimiCode().login()
    assert not (config_dir() / "rekursiv-ai" / "secrets" / "kimi-code.json").exists()
    with pytest.raises(AuthError, match=r"^KIMI_CODE_API_KEY is not set\.$"):
        await KimiCode().credentials()


@pytest.mark.asyncio
async def test_each_saved_account_is_offered_beside_the_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(sub, "read_login_input", partial(_reply, "sk-b"))
    await KimiCode(account="b").login()
    monkeypatch.setattr(sub, "read_login_input", partial(_reply, "sk-a"))
    await KimiCode(account="a").login()
    assert isinstance(KimiCode(), HasLogins)
    assert isinstance(KimiCode(), HasLogin)
    # In the order added, not sorted.
    assert KimiCode().logins.accounts() == ("b", "a")


@pytest.mark.asyncio
async def test_the_catalog_account_signs_in_with_its_saved_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("KIMI_CODE_API_KEY")
    monkeypatch.setattr(sub, "read_login_input", partial(_reply, "sk-a"))
    await KimiCode(account="a").login()
    async with ModelCatalog(account="a") as catalog:
        provider = catalog["kimi-code"]
        assert isinstance(provider, KimiCode)
        assert (await provider.credentials())["authorization"] == "Bearer sk-a"


def test_k3_1_pro_uses_cli_name_and_reports_api_equivalent_cost() -> None:
    """Membership usage draws on quota; reported cost is an API-equivalent estimate."""
    model = KimiCode()["k3.1-pro"]
    capability = model.capability
    assert (capability.model_id, capability.wire_model_id) == (
        "kimi-pro-3.1",
        "k3.1-pro",
    )
    assert capability.prices["auto", 1, date(2026, 12, 5)] == TokenPrice(
        request=2.0,
        response=10.0,
        cache_read=0.2,
    )
    # Its thinking cannot be turned off: ``none`` answers 400.
    assert capability.thinking_effort == {"low", "high", "max"}
    assert capability.account_auth is True
    assert model.settings.thinking_effort == "high"
    assert KimiCode()["default"].capability is capability


def test_each_endpoint_offers_only_its_own_model_ids() -> None:
    assert list(KimiCode()) == ["kimi-pro-3.1"]
    with pytest.raises(UnknownModelError):
        KimiCode()["kimi-3.0"]
    with pytest.raises(UnknownModelError):
        Moonshot()["k3.1-pro"]


def test_the_catalog_routes_the_qualified_model_to_kimi_code() -> None:
    catalog = ModelCatalog()
    model = catalog.model("kimi-code/k3.1-pro", current="moonshot")
    assert isinstance(model.provider, KimiCode)
    assert model.capability.wire_model_id == "k3.1-pro"


@pytest.mark.asyncio
@pytest.mark.parametrize("effort", ["low", "high", "max"])
async def test_a_turn_reaches_the_coding_endpoint_with_its_effort_as_named(
    effort: str,
) -> None:
    chunks: tuple[dict[str, object], ...] = (
        {"model": "k3.1-pro-2026-11", "choices": [{"delta": {"content": "Hi"}}]},
        {"choices": [{"delta": {}, "finish_reason": "stop"}]},
    )
    content = "".join(f"data: {json_dumps(chunk)}\n\n" for chunk in chunks)
    server = _Server(replies=[httpx2.Response(200, content=content.encode())])
    async with _Served(server) as shared:
        model = KimiCode(resources=shared, account="work-2")["k3.1-pro"]
        model.settings = model.settings.with_value("thinking_effort", effort)
        events = [event async for event in model.stream(_REQUEST)]
    (sent,) = server.requests
    assert str(sent.url) == "https://api.kimi.ai/coding/v1/chat/completions"
    assert sent.headers["authorization"] == "Bearer sk-work"
    # As Kimi Code CLI 2.9.0 sent it, captured on 2026-12-05.
    assert KimiCode.kimi_code_version == "2.9.0"
    assert sent.headers["user-agent"] == "kimi-code-cli/2.9.0"
    body = json_loads(sent.content, dict[str, object])
    assert (body["model"], body["reasoning_effort"]) == ("k3.1-pro", effort)
    assert "temperature" not in body
    assert "thinking" not in body
    response = events[-1]
    assert isinstance(response, Response)
    assert response.records == (AssistantMessage(content="Hi"),)
    assert response.model == "k3.1-pro-2026-11"


def test_the_catalog_offers_it_by_its_section() -> None:
    assert ModelCatalog().name("kimi-code") == "kimi-code"


@dataclass(slots=True, kw_only=True)
class _Server:
    """Answers each request with the next scripted reply, and keeps the requests."""

    replies: list[httpx2.Response]
    requests: list[httpx2.Request] = field(default_factory=list[httpx2.Request])

    def __call__(self, request: httpx2.Request) -> httpx2.Response:
        self.requests.append(request)
        return self.replies.pop(0)


class _Served(SharedResources):
    """Shared resources whose HTTP client answers from ``handler``, never the network."""

    def __init__(self, handler: Callable[[httpx2.Request], httpx2.Response]) -> None:
        super().__init__()
        self._client = httpx2.AsyncClient(transport=httpx2.MockTransport(handler))

    @property
    @override
    def http(self) -> httpx2.AsyncClient:
        return self._client

    @override
    async def aclose(self) -> None:
        await super().aclose()
        await self._client.aclose()


async def _reply(typed: str, prompt: str, *, secret: bool) -> str:
    del prompt, secret
    return typed


if __name__ == "__main__":
    from sagent.lib.testing.runner import test_main

    test_main(__file__)
