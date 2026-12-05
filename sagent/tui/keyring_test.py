"""Test the terminal-only command for storing provider keys."""

from __future__ import annotations

import sys
import warnings

import pytest

from sagent.tui import keyring, main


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
    monkeypatch.setattr(keyring, "getpass", lambda _prompt: "synthetic-secret")
    monkeypatch.setattr(keyring, "save_key", saved.__setitem__)
    monkeypatch.setattr(sys, "argv", ["sagent", "keyring", "set", provider])

    assert main.main() == 0
    assert saved == {variable: "synthetic-secret"}
    output = capsys.readouterr()
    assert "Saved the API key" in output.out
    assert "synthetic-secret" not in output.out + output.err


@pytest.mark.parametrize("provider", ["openai-sub", "vertex", "llamacpp", "missing"])
def test_keyring_set_rejects_a_provider_before_prompting(
    monkeypatch: pytest.MonkeyPatch,
    provider: str,
) -> None:
    def unexpected(_prompt: str) -> str:
        pytest.fail("unsupported provider prompted for a key")

    monkeypatch.setattr(keyring, "getpass", unexpected)
    assert keyring.main(["set", provider]) == 1


def test_keyring_set_aborts_if_the_terminal_cannot_hide_input(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def unmasked(_prompt: str) -> str:
        warnings.warn("cannot hide input", keyring.GetPassWarning, stacklevel=1)
        pytest.fail("continued after the hidden input warning")

    monkeypatch.setattr(keyring, "getpass", unmasked)
    assert keyring.main(["set", "openai"]) == 1
    assert "enter the key privately" in capsys.readouterr().err


def test_keyring_set_does_not_echo_an_extra_argument(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit) as error:
        keyring.main(["set", "openai", "synthetic-secret"])
    assert error.value.code == 2
    assert "synthetic-secret" not in capsys.readouterr().err
