"""Kiro's account stores, sign-in, and OIDC token loading.

Sign-in reads ``KIRO_LOGIN_METHOD`` as an explicit identity and capability choice:

- ``builder-id``: pass no identity flags. Builder ID does not serve Ergo.
- ``google`` or ``github``: pass ``--social`` with that value.
- ``identity-center``: pass ``--license pro --identity-provider`` with
  ``KIRO_IDENTITY_PROVIDER`` and ``--region`` with ``KIRO_REGION``.

Without ``KIRO_LOGIN_METHOD``, sagent prompts for a method. It also prompts for
missing Identity Center settings. Empty or unknown answers remain errors.
"""

from __future__ import annotations

from contextlib import closing
from datetime import datetime
from pathlib import Path
from typing import TypedDict, cast

import os
import sqlite3

from treekle import json_loads

from sagent.lib.userdirs import data_dir, relocated_base_dir_variables
from sagent.model.exceptions import AuthError
from sagent.providers.cli_login import cli_sign_in
from sagent.providers.login import Logins, read_login_input


__all__ = ["expiry_sec", "home", "read_oidc_token", "sign_in", "signed_in"]


def home(account: str | None) -> Path:
    """Return Kiro's home for the default or a named account.

    Args:
      account: The named account; ``None`` for Kiro's default home.

    Returns:
      home: The directory Kiro uses for that account.

    """
    return (
        Logins(Path.home() / ".kiro" / "settings", own_directory=True)
        .path(account)
        .parent
    )


def signed_in(account: str | None) -> Path:
    """Return the OIDC database for the default or a named account."""
    base = home(account)
    data = data_dir() if account is None else base / ".local/share"
    return data / "kiro-cli" / "data.sqlite3"


async def sign_in(account: str | None, *, headless: bool) -> None:
    """Sign in through Kiro's own login in the named account's store.

    Args:
      account: The account to sign in; ``None`` for the default.
      headless: Print the sign-in address instead of opening a browser.

    Raises:
      AuthError: The identity choice is missing, unknown, or incomplete.

    """
    env = {key: value for key, value in os.environ.items() if key != "KIRO_API_KEY"}
    logins = Logins(Path.home() / ".kiro" / "settings", own_directory=True)
    base = logins.path(account).parent
    env["KIRO_HOME"] = str(base)
    if account is not None:
        env |= relocated_base_dir_variables(base)
    arguments = await _identity_arguments()
    # Piped stdin makes kiro-cli 3.8.2 skip its menu and silently choose Builder ID.
    await cli_sign_in(
        "kiro-cli",
        "login",
        *arguments,
        env=env,
        browser=not headless,
        grace_sec=1.0,
    )
    await logins.added(account)


def read_oidc_token(path: Path) -> _Token:
    """Read a login's token object without opening the database for writing.

    Args:
      path: The account's OIDC database.

    Returns:
      token: The access token, expiry, and profile ARN stored there.

    """
    with closing(sqlite3.connect(f"file:{path}?mode=ro", uri=True)) as db:
        row = cast(
            tuple[object, ...] | None,
            db.execute(
                "select value from auth_kv where key = ?",
                ("kirocli:social:token",),
            ).fetchone(),
        )
    if row is None:
        raise AuthError("Kiro has no login; run kiro-cli login.")
    value = row[0]
    if not isinstance(value, str):
        raise AuthError("Kiro's stored login is not JSON text.")
    return json_loads(value, _Token)


def expiry_sec(raw: str) -> float:
    """Return an expiry encoded as epoch seconds or an ISO timestamp."""
    try:
        return float(raw)
    except ValueError:
        return datetime.fromisoformat(raw).timestamp()


class _Token(TypedDict):
    access_token: str
    expires_at: str
    profile_arn: str


async def _identity_arguments() -> tuple[str, ...]:
    method = os.environ.get("KIRO_LOGIN_METHOD", "")
    if not method:
        method = (
            await read_login_input(
                "Kiro login method (google, github, identity-center, builder-id): ",
            )
        ).strip()
    if method == "builder-id":
        return ()
    if method in {"google", "github"}:
        return "--social", method
    if method == "identity-center":
        return await _identity_center_arguments()
    raise AuthError(
        "Choose a Kiro login method: set KIRO_LOGIN_METHOD to 'builder-id', "
        "'google', 'github', or 'identity-center'.",
    )


async def _identity_center_arguments() -> tuple[str, ...]:
    identity_provider = os.environ.get("KIRO_IDENTITY_PROVIDER") or ""
    if not identity_provider:
        identity_provider = (await read_login_input("Identity Center URL: ")).strip()
    region = os.environ.get("KIRO_REGION") or ""
    if not region:
        region = (await read_login_input("Identity Center region: ")).strip()
    if identity_provider and region:
        return (
            "--license",
            "pro",
            "--identity-provider",
            identity_provider,
            "--region",
            region,
        )
    # pragma: no mutate[diagnostic-text, case-insensitive] start -- Only a person reads it.
    raise AuthError(
        "Set KIRO_IDENTITY_PROVIDER and KIRO_REGION when "
        "KIRO_LOGIN_METHOD is 'identity-center'.",
    )
    # pragma: no mutate end
