"""Tests for the system keyring a user chooses to hold saved API keys."""

from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING, override

import sys
import threading

import pytest

from sagent.model.exceptions import AuthError
from sagent.providers import keyring


if TYPE_CHECKING:
    from collections.abc import Callable


class _Keyring:
    """A native keyring's two calls, over a dict."""

    def __init__(self) -> None:
        self.entries: dict[tuple[str, str], str] = {}

    def get_password(self, service: str, name: str) -> str | None:
        return self.entries.get((service, name))

    def set_password(self, service: str, name: str, key: str) -> None:
        self.entries[service, name] = key


@pytest.fixture
def native(monkeypatch: pytest.MonkeyPatch) -> _Keyring:
    """Stand a dict in for the native keyring."""
    stand_in = _Keyring()
    monkeypatch.setattr(keyring, "_native", lambda: stand_in)
    return stand_in


@pytest.mark.parametrize(
    ("value", "expected"),
    [("", False), ("file", False), ("keyring", True)],
)
def test_the_keyring_holds_keys_only_when_chosen(
    monkeypatch: pytest.MonkeyPatch,
    value: str,
    *,
    expected: bool,
) -> None:
    monkeypatch.setenv("SAGENT_KEY_STORE", value)
    assert keyring.chosen() is expected


def test_an_unknown_store_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SAGENT_KEY_STORE", "keychain")
    with pytest.raises(
        AuthError,
        match=r"^SAGENT_KEY_STORE is 'keychain'; set it to file or keyring\.$",
    ):
        keyring.chosen()


def test_a_key_written_reads_back_under_the_sagent_service(native: _Keyring) -> None:
    assert keyring.read("openai") == ""
    keyring.write("openai", "sk-a")
    assert native.entries == {("sagent", "openai"): "sk-a"}
    assert keyring.read("openai") == "sk-a"


def test_an_unavailable_keyring_reads_as_no_key_and_refuses_a_write(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def unavailable() -> _Keyring:
        raise RuntimeError("backend details")

    monkeypatch.setattr(keyring, "_native", unavailable)
    assert keyring.read("openai") == ""
    with pytest.raises(AuthError, match=r"^Cannot save the openai key") as refused:
        keyring.write("openai", "sk-a")
    # A backend's error can carry what the keyring holds; none of it is shown.
    assert "backend details" not in str(refused.value)
    assert refused.value.__context__ is None


def test_a_keyring_that_does_not_answer_is_no_key_and_no_write(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A locked macOS keychain waits on a dialog no headless run can answer."""
    answered = threading.Event()

    class Locked(_Keyring):
        @override
        def get_password(self, service: str, name: str) -> str | None:
            answered.wait()
            return super().get_password(service, name)

        @override
        def set_password(self, service: str, name: str, key: str) -> None:
            answered.wait()
            super().set_password(service, name, key)

    monkeypatch.setattr(keyring, "_native", Locked)
    before = set(threading.enumerate())
    try:
        assert keyring.read("openai", timeout=0.01) == ""
        with pytest.raises(AuthError, match=r"^Cannot save the openai key"):
            keyring.write("openai", "sk-a", timeout=0.01)
        # Still waiting, each call's thread must not hold the process open.
        waiting = set(threading.enumerate()) - before
        assert len(waiting) == 2
        assert all(thread.daemon for thread in waiting)
    finally:
        answered.set()


def test_the_keyring_waits_ten_seconds_as_the_docs_say(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``docs/providers.md`` promises a headless run waits at most 10 s."""
    waits: list[float] = []

    def bounded(call: Callable[[], object], *, timeout: float) -> list[object]:
        del call
        waits.append(timeout)
        return [None]

    monkeypatch.setattr(keyring, "_bounded", bounded)
    keyring.read("openai")
    keyring.write("openai", "sk-a")
    assert waits == [10.0, 10.0]


@pytest.mark.parametrize(
    ("platform", "backend"),
    [
        ("linux", "keyring.backends.SecretService.Keyring"),
        ("darwin", "keyring.backends.macOS.Keyring"),
        ("win32", "keyring.backends.Windows.WinVaultKeyring"),
    ],
)
def test_only_the_platform_native_keyring_is_used(
    monkeypatch: pytest.MonkeyPatch,
    platform: str,
    backend: str,
) -> None:
    """Python's keyring would otherwise pick any backend, plaintext ones included."""
    loaded: list[str] = []
    monkeypatch.setattr(keyring, "sys", SimpleNamespace(platform=platform))
    # Stands in for the optional extra, installed or not.
    monkeypatch.setitem(sys.modules, "keyring", SimpleNamespace())
    monkeypatch.setitem(
        sys.modules,
        "keyring.core",
        SimpleNamespace(load_keyring=loaded.append),
    )
    keyring._native()
    assert loaded == [backend]


def test_a_platform_with_no_native_keyring_has_none(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(keyring, "sys", SimpleNamespace(platform="freebsd14"))
    with pytest.raises(LookupError, match="freebsd14"):
        keyring._native()


if __name__ == "__main__":
    from sagent.lib.testing.runner import test_main

    test_main(__file__)
