"""Tests for resolving provider credentials through the system keyring."""

from __future__ import annotations

from types import SimpleNamespace

import os

import pytest

from sagent.model.exceptions import AuthError
from sagent.providers import keyring
from sagent.providers.anthropic.api import Anthropic
from sagent.providers.google.api import Google
from sagent.providers.moonshot.api import Moonshot
from sagent.providers.openai.api import OpenAI


@pytest.fixture
def passwords(monkeypatch: pytest.MonkeyPatch) -> dict[str, str]:
    values: dict[str, str] = {}

    def get_password(service: str, variable: str) -> str | None:
        assert service == "sagent"
        return values.get(variable)

    def set_password(service: str, variable: str, value: str) -> None:
        assert service == "sagent"
        values[variable] = value

    def load_keyring(backend: str) -> SimpleNamespace:
        assert backend == "keyring.backends.SecretService.Keyring"
        return SimpleNamespace(get_password=get_password, set_password=set_password)

    monkeypatch.setattr(keyring, "sys", SimpleNamespace(platform="linux"))
    monkeypatch.setattr(keyring, "load_keyring", load_keyring)
    for variable in (
        "OPENAI_API_KEY",
        "OPENAI_IDENTITY_TOKEN_COMMAND",
        "ANTHROPIC_API_KEY",
        "ANTHROPIC_IDENTITY_TOKEN_COMMAND",
        "GOOGLE_API_KEY",
        "GEMINI_API_KEY",
        "MOONSHOT_API_KEY",
    ):
        monkeypatch.delenv(variable, raising=False)
    return values


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("provider_type", "variable", "header", "template"),
    [
        (OpenAI, "OPENAI_API_KEY", "authorization", "Bearer {}"),
        (Anthropic, "ANTHROPIC_API_KEY", "x-api-key", "{}"),
        (Google, "GOOGLE_API_KEY", "x-goog-api-key", "{}"),
        (Moonshot, "MOONSHOT_API_KEY", "authorization", "Bearer {}"),
    ],
)
async def test_provider_reads_the_keyring_without_exporting_the_key(
    monkeypatch: pytest.MonkeyPatch,
    passwords: dict[str, str],
    *,
    provider_type: type[OpenAI | Anthropic | Google | Moonshot],
    variable: str,
    header: str,
    template: str,
) -> None:
    async with provider_type() as provider:
        with pytest.raises(AuthError, match=variable):
            await provider.credentials()
        keyring.save_key(variable, "stored")
        assert await provider.credentials() == {header: template.format("stored")}
        passwords[variable] = "rotated"
        assert await provider.credentials() == {header: template.format("rotated")}
        assert variable not in os.environ
        monkeypatch.setenv(variable, "environment")
        assert await provider.credentials() == {header: template.format("environment")}


@pytest.mark.asyncio
async def test_google_checks_the_environment_before_either_keyring_entry(
    monkeypatch: pytest.MonkeyPatch,
    passwords: dict[str, str],
) -> None:
    passwords["GEMINI_API_KEY"] = "gemini-stored"
    async with Google() as provider, Google(api_key="explicit") as explicit:
        assert await provider.credentials() == {"x-goog-api-key": "gemini-stored"}
        passwords["GOOGLE_API_KEY"] = "google-stored"
        assert await provider.credentials() == {"x-goog-api-key": "google-stored"}
        monkeypatch.setenv("GEMINI_API_KEY", "environment")
        assert await provider.credentials() == {"x-goog-api-key": "environment"}
        assert await explicit.credentials() == {"x-goog-api-key": "explicit"}


@pytest.mark.asyncio
async def test_unavailable_keyring_is_a_miss_on_read_and_an_error_on_save(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def unavailable(_backend: str) -> SimpleNamespace:
        raise RuntimeError("backend details")

    monkeypatch.setattr(keyring, "sys", SimpleNamespace(platform="linux"))
    monkeypatch.setattr(keyring, "load_keyring", unavailable)
    assert await keyring.stored_key("OPENAI_API_KEY") == ""
    with pytest.raises(AuthError, match="available and unlocked") as failure:
        keyring.save_key("OPENAI_API_KEY", "secret")
    assert "backend details" not in str(failure.value)
