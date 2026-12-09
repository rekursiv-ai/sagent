"""The system keyring, which ``SAGENT_KEY_STORE=keyring`` chooses to hold saved API keys.

Saved keys live in a file by default; a user who sets ``SAGENT_KEY_STORE`` to
``keyring`` and installs ``sagent[keyring]`` keeps them in the platform's own
store instead: Secret Service on Linux, the Keychain on macOS, the Credential
Manager on Windows. Each key is the entry ``sagent`` / ``<section>``.

A keyring can wait on its user: a locked macOS Keychain shows a dialog, which
no headless run answers. Every call is bounded, so an unanswered keyring reads
as no key and refuses a write, and never stalls the run.

Typical usage example:

  if keyring.chosen():
      keyring.write("openai", key)
      keyring.read("openai")        # The key; "" for none.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import os
import sys
import threading

from sagent.model.exceptions import AuthError


if TYPE_CHECKING:
    from collections.abc import Callable

    from keyring.backend import KeyringBackend


__all__ = ["chosen", "read", "write"]


_TIMEOUT_SECONDS = 10.0
"""How long a keyring may take to answer, a dialog to unlock it included."""


def chosen() -> bool:
    """Return whether ``SAGENT_KEY_STORE`` chooses the keyring over the key file.

    Raises:
      AuthError: ``SAGENT_KEY_STORE`` names neither store.

    """
    store = os.environ.get("SAGENT_KEY_STORE", "")
    if store not in {"", "file", "keyring"}:
        raise AuthError(f"SAGENT_KEY_STORE is {store!r}; set it to file or keyring.")
    return store == "keyring"


def read(section: str) -> str:
    """Return the key saved for ``section``.

    Args:
      section: The provider's catalog section, which names its entry.

    Returns:
      key: The key; ``""`` for none, and for a keyring that is not installed,
        not available, or does not answer.

    """
    try:
        return _bounded(lambda: _native().get_password("sagent", section) or "")
    except Exception:  # noqa: BLE001 -- Every backend fails its own way; none is a key.
        return ""


def write(section: str, key: str) -> None:
    """Save ``key`` as ``section``'s, replacing any it had.

    Args:
      section: The provider's catalog section, which names its entry.
      key: The key.

    Raises:
      AuthError: The keyring is not installed, not available, or does not answer.

    """
    try:
        _bounded(lambda: _native().set_password("sagent", section, key))
    except Exception:  # noqa: BLE001 -- Every backend fails its own way.
        # Its message can quote what the keyring holds.
        raise AuthError(
            f"Cannot save the {section} key in the system keyring: install"
            " sagent[keyring] and unlock the keyring, or unset SAGENT_KEY_STORE"
            " to save it to a file.",
        ) from None


def _native() -> KeyringBackend:
    """Return the platform's own keyring, never one Python's keyring would guess."""
    # Left to choose, keyring can pick a third-party backend, plaintext ones included.
    backend = {
        "linux": "keyring.backends.SecretService.Keyring",
        "darwin": "keyring.backends.macOS.Keyring",
        "win32": "keyring.backends.Windows.WinVaultKeyring",
    }.get(sys.platform)
    if backend is None:
        raise LookupError(f"No native keyring on {sys.platform}.")
    from keyring.core import load_keyring  # noqa: PLC0415 -- An optional extra.

    return load_keyring(backend)


def _bounded[T](call: Callable[[], T]) -> T:
    """Return ``call()``, or raise ``TimeoutError`` if it takes too long."""
    answers: list[T] = []
    failures: list[Exception] = []

    def run() -> None:
        try:
            answers.append(call())
        except Exception as failure:  # noqa: BLE001 -- Raised in the caller's thread.
            failures.append(failure)

    # A daemon thread: one stuck on a dialog must not hold the process open.
    thread = threading.Thread(target=run, name="sagent-keyring", daemon=True)
    thread.start()
    thread.join(_TIMEOUT_SECONDS)
    if failures:
        raise failures[0]
    if not answers:
        raise TimeoutError
    return answers[0]
