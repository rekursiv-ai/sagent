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

import contextlib
import os
import sys
import threading

from sagent.model.exceptions import AuthError


if TYPE_CHECKING:
    from collections.abc import Callable

    from keyring.backend import KeyringBackend


__all__ = ["chosen", "read", "write"]


def chosen() -> bool:
    """Return whether ``SAGENT_KEY_STORE`` chooses the keyring over the key file.

    Returns:
      chosen: Whether it is ``keyring``; unset and ``file`` choose the file.

    Raises:
      AuthError: ``SAGENT_KEY_STORE`` names neither store.

    """
    store = os.environ.get("SAGENT_KEY_STORE", "")
    if store not in {"", "file", "keyring"}:
        raise AuthError(f"SAGENT_KEY_STORE is {store!r}; set it to file or keyring.")
    return store == "keyring"


def read(section: str, *, timeout: float = 10.0) -> str:
    """Return the key saved for ``section``.

    Args:
      section: The provider's catalog section, which names its entry.
      timeout: Seconds the keyring may take, a dialog to unlock it included.

    Returns:
      key: The key; ``""`` for none, and for a keyring that is not installed,
        not available, or does not answer.

    """
    answered = _bounded(
        lambda: _native().get_password("sagent", section) or "",
        timeout=timeout,
    )
    return answered[0] if answered else ""


def write(section: str, key: str, *, timeout: float = 10.0) -> None:
    """Save ``key`` as ``section``'s, replacing any it had.

    Args:
      section: The provider's catalog section, which names its entry.
      key: The key.
      timeout: Seconds the keyring may take, a dialog to unlock it included.

    Raises:
      AuthError: The keyring is not installed, not available, or does not answer.

    """
    if not _bounded(
        lambda: _native().set_password("sagent", section, key),
        timeout=timeout,
    ):
        raise AuthError(
            f"Cannot save the {section} key in the system keyring: install"
            " sagent[keyring] and unlock the keyring, or unset SAGENT_KEY_STORE"  # pragma: no mutate[diagnostic-text] -- Only a person reads it.
            " to save it to a file.",  # pragma: no mutate[diagnostic-text] -- Only a person reads it.
        )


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


def _bounded[T](call: Callable[[], T], *, timeout: float) -> list[T]:
    """Return ``[call()]``; ``[]`` if it raised or took over ``timeout`` seconds."""
    answers: list[T] = []

    def run() -> None:
        # Every backend fails its own way, and its message can quote what the
        # keyring holds: a failure is only no answer.
        with contextlib.suppress(Exception):
            answers.append(call())

    # A daemon thread: one stuck on a dialog must not hold the process open.
    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    thread.join(timeout)
    return answers
