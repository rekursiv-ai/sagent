"""Read opt-in provider API keys from the platform's credential store."""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol
from urllib.parse import quote

import asyncio
import importlib
import os
import sys

from sagent.lib.userdirs import config_dir
from sagent.model.exceptions import AuthError


if TYPE_CHECKING:
    from pathlib import Path


__all__ = ["save_key", "stored_key"]


class _Store(Protocol):
    def get_password(self, service: str, username: str) -> str | None: ...

    def set_password(self, service: str, username: str, password: str) -> None: ...


def _opt_in(variable: str) -> Path:
    return (
        config_dir()
        / "rekursiv-ai"
        / "sagent"
        / "keyring"
        / f"{quote(variable, safe='')}.enabled"
    )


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
        core = importlib.import_module("keyring.core")
    except ModuleNotFoundError as error:
        if error.name == "keyring":
            raise AuthError(
                "Install sagent[keyring] to enable the system keyring."
            ) from None
        raise AuthError("Cannot load the system keyring dependencies.") from None
    try:
        return core.load_keyring(backend)
    except Exception:  # noqa: BLE001 -- Native backends raise platform-specific errors.
        raise AuthError(
            "Cannot open the system keyring. Check that it is available and unlocked."
        ) from None


def _read(variables: tuple[str, ...]) -> str:
    store = _backend()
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
    """Save a provider key and opt that provider into future lookups."""
    store = _backend()
    try:
        store.set_password("sagent", variable, key)
    except Exception:  # noqa: BLE001 -- Backend errors may contain credential details.
        raise AuthError(
            "Cannot write to the system keyring. Check that it is available and unlocked."
        ) from None
    marker = _opt_in(variable)
    try:
        marker.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        marker.touch(mode=0o600)
    except OSError:
        raise AuthError(
            "Key saved in the system keyring, but Sagent could not record the opt-in. "
            "Check that your Sagent config directory is writable and retry."
        ) from None


async def stored_key(*variables: str) -> str:
    """Read the first stored key, or return empty for a miss or disabled keyring."""
    if not any(variables):
        return ""
    if os.environ.get("SAGENT_KEYRING") != "1" and not any(
        _opt_in(variable).is_file() for variable in variables if variable
    ):
        return ""
    return await asyncio.to_thread(_read, variables)
