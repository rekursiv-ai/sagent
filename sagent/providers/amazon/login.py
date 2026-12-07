"""Kiro's account stores, sign-in, and OIDC token loading."""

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
from sagent.providers.login import Logins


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

    """
    env = {key: value for key, value in os.environ.items() if key != "KIRO_API_KEY"}
    env["KIRO_HOME"] = str(home(account))
    env |= relocated_base_dir_variables(home(account))
    await cli_sign_in("kiro-cli", "login", env=env, browser=not headless, grace_sec=1.0)
    await Logins(Path.home() / ".kiro" / "settings", own_directory=True).added(account)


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
