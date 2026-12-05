"""Test the terminal-only command for storing provider keys."""

from __future__ import annotations

from getpass import GetPassWarning

import warnings

import pytest

from sagent.tui import keyring


@pytest.mark.parametrize(
    ("provider", "variable"),
    [
        ("openai", "OPENAI_API_KEY"),
        ("aapi", "ANTHROPIC_API_KEY"),
        ("gapi", "GOOGLE_API_KEY"),
        ("moonshot", "MOONSHOT_API_KEY"),
    ],
)
def test_keyring_set_saves_the_key_for_the_provider(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    provider: str,
    variable: str,
) -> None:
    saved: dict[str, str] = {}

    def hidden_input(prompt: str) -> str:
        del prompt
        return "synthetic-secret"

    monkeypatch.setattr(keyring, "getpass", hidden_input)
    monkeypatch.setattr(keyring, "save_key", saved.__setitem__)

    assert keyring.main(["set", provider]) == 0
    assert saved == {variable: "synthetic-secret"}
    output = capsys.readouterr()
    assert "Saved the API key" in output.out
    assert "synthetic-secret" not in output.out + output.err


@pytest.mark.parametrize(
    ("provider", "message"),
    [
        ("openai-sub", "system keyring"),
        ("vertex", "system keyring"),
        ("llamacpp", "system keyring"),
        ("missing", "missing"),
    ],
)
def test_keyring_set_rejects_a_provider_before_prompting(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    provider: str,
    message: str,
) -> None:
    def unexpected(prompt: str) -> str:
        del prompt
        pytest.fail("unsupported provider prompted for a key")

    monkeypatch.setattr(keyring, "getpass", unexpected)
    assert keyring.main(["set", provider]) == 1
    assert message in capsys.readouterr().err


def test_keyring_set_aborts_if_the_terminal_cannot_hide_input(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def unmasked(prompt: str) -> str:
        del prompt
        warnings.warn("cannot hide input", GetPassWarning, stacklevel=1)
        pytest.fail("continued after the hidden input warning")

    monkeypatch.setattr(keyring, "getpass", unmasked)
    assert keyring.main(["set", "openai"]) == 1
    assert "enter the key privately" in capsys.readouterr().err


def test_keyring_set_rejects_a_blank_key(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def hidden_input(prompt: str) -> str:
        del prompt
        return "   "

    monkeypatch.setattr(keyring, "getpass", hidden_input)
    assert keyring.main(["set", "openai"]) == 1
    assert "non-empty API key" in capsys.readouterr().err


def test_keyring_set_does_not_echo_an_extra_argument(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit) as error:
        keyring.main(["set", "openai", "synthetic-secret"])
    assert error.value.code == 2
    assert "synthetic-secret" not in capsys.readouterr().err


if __name__ == "__main__":
    from sagent.lib.testing.runner import test_main

    test_main(__file__)
