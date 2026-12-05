"""Read and store provider API keys in the platform's credential store."""

from __future__ import annotations

from typing import Protocol

import asyncio
import sys

from keyring.core import load_keyring

from sagent.model.exceptions import AuthError


__all__ = ["save_key", "stored_key"]


class _Store(Protocol):
    def get_password(self, service: str, username: str) -> str | None: ...

    def set_password(self, service: str, username: str, password: str) -> None: ...


def _backend() -> _Store:
    # Pick a native backend explicitly. Python keyring can otherwise select
    # third-party backends, including ones that store passwords in plaintext.
    backend = {
        "linux": "keyring.backends.SecretService.Keyring",
        "darwin": "keyring.backends.macOS.Keyring",
        "win32": "keyring.backends.Windows.WinVaultKeyring",
    }.get(sys.platform)
    if backend is None:
        raise AuthError("Sagent's system keyring is unavailable on this platform.")
    try:
        return load_keyring(backend)
    except Exception:  # noqa: BLE001 -- Native backends raise platform-specific errors.
        raise AuthError(
            "Cannot open the system keyring. Check that it is available and unlocked."
        ) from None


def _read(variables: tuple[str, ...]) -> str:
    try:
        store = _backend()
    except AuthError:
        # Headless installs can use other credentials without a native store.
        return ""
    try:
        for variable in variables:
            if value := store.get_password("sagent", variable) or "":
                return value
    except Exception:  # noqa: BLE001 -- Native backends raise platform-specific errors.
        # Backend exceptions may include details from the credential store.
        raise AuthError(
            "Cannot read the system keyring. Check that it is available and unlocked."
        ) from None
    return ""


def save_key(variable: str, key: str) -> None:
    """Save or replace a provider key in the native store."""
    store = _backend()
    try:
        store.set_password("sagent", variable, key)
    except Exception:  # noqa: BLE001 -- Backend errors may contain credential details.
        raise AuthError(
            "Cannot write to the system keyring. Check that it is available and unlocked."
        ) from None


async def stored_key(*variables: str) -> str:
    """Read the first stored key, or return empty for a miss or unavailable store."""
    variables = tuple(variable for variable in variables if variable)
    if not variables:
        return ""
    return await asyncio.to_thread(_read, variables)
