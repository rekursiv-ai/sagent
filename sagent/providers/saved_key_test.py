"""Tests for an API key saved for the user, and the sign-in that saves it."""

from __future__ import annotations

from typing import ClassVar, override
from unittest.mock import AsyncMock

import stat

from treekle import json_loads

import pytest

from sagent.lib.userdirs import config_dir
from sagent.model.exceptions import AuthError
from sagent.providers import saved_key
from sagent.providers.saved_key import HasSavedKey


class _Keyed(HasSavedKey):
    """A provider billed to a key, as a vendor's class names its variable."""

    section: ClassVar[str] = "vendor"
    key_variable: ClassVar[str] = "VENDOR_API_KEY"


class _Keyless(HasSavedKey):
    """A local server, which names no key variable."""

    section: ClassVar[str] = "local"


class _Plan(_Keyed):
    """A plan on a keyed base: it signs in by a login of its own."""

    signed_in = 0

    @override
    async def login(self, *, headless: bool = False) -> None:
        del headless
        self.signed_in += 1


@pytest.mark.asyncio
async def test_a_saved_key_is_a_private_file_and_nothing_is_printed(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert _Keyed().saved_key() == ""
    await _Keyed().save_key("  sk-a\n")
    saved = config_dir() / "rekursiv-ai" / "secrets" / "vendor.json"
    assert json_loads(saved.read_text(), dict[str, str]) == {"api_key": "sk-a"}
    assert stat.S_IMODE(saved.stat().st_mode) == 0o600
    assert _Keyed().saved_key() == "sk-a"
    # A second key replaces the first: one provider keeps one key.
    await _Keyed().save_key("sk-b")
    assert _Keyed().saved_key() == "sk-b"
    assert [p.name for p in saved.parent.iterdir()] == ["vendor.json"]
    assert capsys.readouterr() == ("", "")


@pytest.mark.asyncio
@pytest.mark.parametrize("key", ["", "  \n"])
async def test_an_empty_key_is_refused_and_saves_nothing(key: str) -> None:
    with pytest.raises(AuthError, match=r"^No API key was given for vendor\.$"):
        await _Keyed().save_key(key)
    assert not (config_dir() / "rekursiv-ai" / "secrets").exists()


@pytest.mark.asyncio
async def test_login_asks_for_the_key_as_a_secret_and_saves_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A key shown as typed lands in the scrollback and any recording of it."""
    asked = AsyncMock(return_value=" sk-a\n")
    monkeypatch.setattr(saved_key, "read_login_input", asked)
    await _Keyed().login(headless=True)
    asked.assert_awaited_once_with("vendor API key: ", secret=True)
    assert _Keyed().saved_key() == "sk-a"


@pytest.mark.asyncio
async def test_login_with_nothing_typed_saves_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(saved_key, "read_login_input", AsyncMock(return_value="  \n"))
    with pytest.raises(AuthError, match=r"^No API key was given for vendor\.$"):
        await _Keyed().login()
    assert _Keyed().saved_key() == ""


@pytest.mark.parametrize(
    "text",
    ["", "not json", "[1]", '{"api_key": 3}', '{"other": "sk-a"}'],
)
def test_a_key_file_that_does_not_read_is_no_key(text: str) -> None:
    saved = config_dir() / "rekursiv-ai" / "secrets" / "vendor.json"
    saved.parent.mkdir(parents=True)
    saved.write_text(text)
    assert _Keyed().saved_key() == ""


def test_a_key_file_that_cannot_be_opened_is_no_key() -> None:
    (config_dir() / "rekursiv-ai" / "secrets" / "vendor.json").mkdir(parents=True)
    assert _Keyed().saved_key() == ""


@pytest.mark.asyncio
async def test_a_provider_that_names_no_key_variable_takes_no_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    asked = AsyncMock(return_value="sk-a")
    monkeypatch.setattr(saved_key, "read_login_input", asked)
    left = config_dir() / "rekursiv-ai" / "secrets" / "local.json"
    left.parent.mkdir(parents=True)
    left.write_text('{"api_key": "sk-left"}')
    assert _Keyless().saved_key() == ""
    with pytest.raises(AuthError, match=r"^local takes no API key\.$"):
        await _Keyless().save_key("sk-a")
    with pytest.raises(AuthError, match=r"^local takes no API key\.$"):
        await _Keyless().login()
    asked.assert_not_awaited()
    assert left.read_text() == '{"api_key": "sk-left"}'


@pytest.mark.asyncio
async def test_a_provider_with_a_sign_in_of_its_own_saves_and_reads_no_key() -> None:
    """A key it inherited the saving of would replace its login, or sign nothing."""
    await _Keyed().save_key("sk-a")
    plan = _Plan()
    assert (_Keyed.signs_in_by_key(), _Plan.signs_in_by_key()) == (True, False)
    assert plan.saved_key() == ""
    with pytest.raises(
        AuthError,
        match=r"^vendor signs in by a login of its own, and saves no API key\.$",
    ):
        await plan.save_key("sk-plan")
    await plan.login()
    assert plan.signed_in == 1
    assert _Keyed().saved_key() == "sk-a"


def test_a_missing_key_says_what_is_unset_and_how_to_save_one() -> None:
    missing = _Keyed()._missing_key_error("VENDOR_API_KEY is not set")
    assert str(missing) == (
        "VENDOR_API_KEY is not set; set it, or run"
        " `sagent login --provider vendor` to save one."
    )
    either = _Keyed()._missing_key_error("Neither A nor B is set", fix="set one")
    assert str(either) == (
        "Neither A nor B is set; set one, or run"
        " `sagent login --provider vendor` to save one."
    )
    # One with a sign-in of its own says only what is unset, as it always did.
    plain = _Plan()._missing_key_error("VENDOR_API_KEY is not set")
    assert str(plain) == "VENDOR_API_KEY is not set."


if __name__ == "__main__":
    from sagent.lib.testing.runner import test_main

    test_main(__file__)
