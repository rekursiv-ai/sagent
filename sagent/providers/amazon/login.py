"""Kiro's account stores, sign-in, and OIDC token loading.

Sign-in hands the terminal to ``kiro-cli login``: its own menu chooses the
identity -- Google, GitHub, Builder ID, or Identity Center -- and its own flow
stores the token. Flags cannot stand in for that menu: measured on 3.8.2, a
piped ``login --social google`` still opens the AWS device portal, which is
Builder ID's. A store holding an expired token must be cleared first: the CLI
refuses a new sign-in until ``kiro-cli logout``, and sagent has no logout.
"""

from __future__ import annotations

from contextlib import closing
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, TypedDict, cast

import asyncio
import os
import sqlite3

from treekle import ReadError, json_loads

from sagent.lib.posix.child import Child
from sagent.lib.userdirs import data_dir, relocated_base_dir_variables
from sagent.model.exceptions import AuthError
from sagent.providers.cli_login import cli_sign_in
from sagent.providers.login import Logins


if TYPE_CHECKING:
    from collections.abc import Mapping


__all__ = ["expiry_sec", "home", "read_oidc_token", "renew", "sign_in", "signed_in"]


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
    """Sign in through Kiro's own login menu, in the named account's store.

    Args:
      account: The account to sign in; ``None`` for the default.
      headless: Unused: the CLI itself prints its address where no browser
        opens, and opens one where it can.

    """
    env = _environment(account)
    logins = Logins(Path.home() / ".kiro" / "settings")
    await _logout(env)
    await cli_sign_in(
        "kiro-cli",
        "login",
        env=env,
        browser=not headless,
        grace_sec=1.0,
        tty=True,
    )
    await logins.added(account)


async def renew(account: str | None) -> None:
    """Renew the account's access token, by letting its own CLI refresh it.

    Kiro's refresh token rotates, so only ``kiro-cli`` may use it; a ``whoami``
    refreshes the stored token as it reads the login.

    Args:
      account: The account to renew; ``None`` for the default.

    Raises:
      AuthError: ``kiro-cli`` is missing, or could not renew the login.

    """
    try:
        async with await Child.start(
            "kiro-cli",
            "whoami",
            env=_environment(account),
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        ) as child:
            await child.process.communicate()
            status = await child.exited()
    except OSError:
        raise AuthError("Kiro's login could not be renewed.") from None
    if status:
        raise AuthError("Kiro's login could not be renewed.")


# pragma: no mutate[diagnostic-text] start -- Only a person reads these messages; callers branch on AuthError.
def read_oidc_token(path: Path) -> _Token:
    """Read the login's token object without opening the database for writing.

    Args:
      path: The account's OIDC database.

    Returns:
      token: The access token, expiry, and profile ARN stored there.

    Raises:
      AuthError: The store holds no login, cannot be opened at all (a misspelt
        account names a store ``kiro-cli`` never made), or holds no token.

    """
    try:
        connection = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    except sqlite3.OperationalError as failure:
        raise AuthError(f"Kiro has no login in {path}.") from failure
    with closing(connection) as db:
        row = cast(
            tuple[object, ...] | None,
            db.execute(
                "select value from auth_kv where key = ?",
                ("kirocli:social:token",),
            ).fetchone(),
        )
    if row is None:
        raise AuthError("Kiro has no login.")
    value = row[0]
    if not isinstance(value, str):
        raise AuthError("Kiro's stored login is not JSON text.")
    try:
        return json_loads(value, _Token)
    except ReadError as failure:
        raise AuthError("Kiro's stored login is not a token.") from failure


# pragma: no mutate end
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


async def _logout(env: Mapping[str, str]) -> None:
    """Clear the account's store, so an expired token cannot refuse a new sign-in."""
    async with await Child.start(
        "kiro-cli",
        "logout",
        env=env,
        stdin=asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    ) as child:
        await child.process.communicate()


def _environment(account: str | None) -> dict[str, str]:
    """Return the environment that points ``kiro-cli`` at the account's store."""
    env = {key: value for key, value in os.environ.items() if key != "KIRO_API_KEY"}
    base = (
        Logins(Path.home() / ".kiro" / "settings", own_directory=True)
        .path(account)
        .parent
    )
    env["KIRO_HOME"] = str(base)
    if account is not None:
        env |= relocated_base_dir_variables(base)
    return env
