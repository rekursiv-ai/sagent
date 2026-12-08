"""Tests for Kiro's account stores, sign-in, and OIDC token loading."""

from __future__ import annotations

from contextlib import closing
from typing import TYPE_CHECKING, cast
from unittest.mock import AsyncMock

import os
import sqlite3

from treekle import json_dumps

import pytest

from sagent.model.exceptions import AuthError
from sagent.providers.amazon import login
from sagent.providers.amazon.cli import KiroCLI


if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path


@pytest.mark.asyncio
async def test_login_clears_the_store_before_handing_over_the_cli(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stored = _oidc_db(tmp_path / "stored.sqlite3")
    _fake_kiro(tmp_path, stored)
    monkeypatch.setenv("PATH", f"{tmp_path / 'bin'}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("KIRO_API_KEY", "leak")
    provider = KiroCLI(account="alt")

    await provider.login(headless=True)

    assert (tmp_path / "argv").read_text().splitlines() == ["logout", "login"]
    assert (tmp_path / "home").read_text().strip() == str(tmp_path / ".kiro-alt")
    assert (tmp_path / "data").read_text().strip() == str(
        tmp_path / ".kiro-alt/.local/share",
    )
    assert (tmp_path / "key").read_text().strip() == ""
    assert provider.signed_in.is_file()
    assert provider.logins.accounts() == ("alt",)
    assert provider.logins.order() == ("default", "alt")


def test_the_default_account_uses_the_default_kiro_store(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))

    assert login.home(None) == tmp_path / ".kiro"
    assert login.signed_in(None) == tmp_path / "data" / "kiro-cli" / "data.sqlite3"


@pytest.mark.asyncio
async def test_login_ignores_the_identity_environment(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The CLI's own menu chooses the identity; no flag stands in for it."""
    stored = _oidc_db(tmp_path / "stored.sqlite3")
    _fake_kiro(tmp_path, stored)
    monkeypatch.setenv("PATH", f"{tmp_path / 'bin'}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("KIRO_LOGIN_METHOD", "gitlab")
    monkeypatch.setenv("KIRO_IDENTITY_PROVIDER", "https://login.example.com/start")

    await KiroCLI(account="alt").login(headless=True)

    assert (tmp_path / "argv").read_text().splitlines() == ["logout", "login"]


@pytest.mark.asyncio
@pytest.mark.parametrize("headless", [True, False])
async def test_login_hands_the_terminal_to_the_cli(
    monkeypatch: pytest.MonkeyPatch,
    headless: bool,
) -> None:
    cleared = AsyncMock()
    signed = AsyncMock()
    monkeypatch.setattr(login, "_logout", cleared)
    monkeypatch.setattr(login, "cli_sign_in", signed)
    monkeypatch.setenv("KIRO_API_KEY", "leak")

    await login.sign_in("alt", headless=headless)

    cleared.assert_awaited_once()
    assert signed.await_args is not None
    assert signed.await_args.args == ("kiro-cli", "login")
    assert signed.await_args.kwargs["tty"] is True
    assert signed.await_args.kwargs["browser"] == (not headless)
    assert signed.await_args.kwargs["grace_sec"] == 1.0
    call = cleared.await_args
    assert call is not None
    logged_out = cast("Mapping[str, str]", call.args[0])
    assert logged_out["KIRO_HOME"] == str(login.home("alt"))
    assert "KIRO_API_KEY" not in logged_out
    assert signed.await_args.kwargs["env"] == logged_out


@pytest.mark.asyncio
async def test_a_renewal_runs_whoami_in_the_account_store(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stored = _oidc_db(tmp_path / "stored.sqlite3")
    _fake_kiro(tmp_path, stored, renew_exit=0)
    monkeypatch.setenv("PATH", f"{tmp_path / 'bin'}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("HOME", str(tmp_path))

    await login.renew("alt")

    assert (tmp_path / "argv").read_text().splitlines() == ["whoami"]
    assert (tmp_path / "home").read_text().strip() == str(tmp_path / ".kiro-alt")
    assert (tmp_path / "data").read_text().strip() == str(
        tmp_path / ".kiro-alt/.local/share",
    )


@pytest.mark.asyncio
async def test_a_renewal_the_cli_refuses_asks_for_a_sign_in(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stored = _oidc_db(tmp_path / "stored.sqlite3")
    _fake_kiro(tmp_path, stored, renew_exit=3)
    monkeypatch.setenv("PATH", f"{tmp_path / 'bin'}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("HOME", str(tmp_path))

    with pytest.raises(AuthError, match="could not be renewed"):
        await login.renew("alt")


@pytest.mark.asyncio
async def test_a_renewal_without_the_cli_asks_for_a_sign_in(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("PATH", str(tmp_path / "no-bin"))

    with pytest.raises(AuthError, match="could not be renewed"):
        await login.renew("alt")


def test_expiry_reads_epoch_seconds_and_an_iso_timestamp() -> None:
    assert login.expiry_sec("4102444800") == 4_102_444_800.0
    assert login.expiry_sec("2100-01-01T00:00:00Z") == 4_102_444_800.0


def test_read_oidc_token_reads_the_stored_token(tmp_path: Path) -> None:
    stored = _oidc_db(tmp_path / "stored.sqlite3")

    assert login.read_oidc_token(stored) == {
        "access_token": "alt-token",
        "expires_at": "4102444800",
        "profile_arn": "alt-profile",
    }


def test_read_oidc_token_rejects_missing_and_non_text_rows(tmp_path: Path) -> None:
    stored = _oidc_db(tmp_path / "stored.sqlite3")
    with closing(sqlite3.connect(stored)) as db, db:
        db.execute("delete from auth_kv")
    with pytest.raises(AuthError, match="no login"):
        login.read_oidc_token(stored)

    with closing(sqlite3.connect(stored)) as db, db:
        db.execute(
            "insert into auth_kv values (?, ?)",
            ("kirocli:social:token", b"not JSON text"),
        )
    with pytest.raises(AuthError, match="not JSON text"):
        login.read_oidc_token(stored)


def test_read_oidc_token_reports_a_store_that_cannot_be_opened(tmp_path: Path) -> None:
    """An account nobody signed in names a store that was never made."""
    absent = tmp_path / ".kiro-work" / "data.sqlite3"

    with pytest.raises(AuthError, match="no login"):
        login.read_oidc_token(absent)


def test_read_oidc_token_rejects_a_token_missing_a_field(tmp_path: Path) -> None:
    """The token is read as a ``_Token``, so the read, not the caller, refuses it."""
    stored = _oidc_db(tmp_path / "stored.sqlite3")
    with closing(sqlite3.connect(stored)) as db, db:
        db.execute(
            "insert or replace into auth_kv values (?, ?)",
            ("kirocli:social:token", json_dumps({"access_token": "alt-token"})),
        )

    with pytest.raises(AuthError, match="stored login"):
        login.read_oidc_token(stored)


def _fake_kiro(home: Path, stored: Path, *, renew_exit: int = 0) -> Path:
    """Return a ``kiro-cli`` that logs its argv and moves the login with the subcommand."""
    script = home / "bin" / "kiro-cli"
    script.parent.mkdir()
    script.write_text(
        "#!/bin/sh\n"
        f'printf "%s\\n" "$*" >> {home}/argv\n'
        f'printf "%s\\n" "$KIRO_HOME" > {home}/home\n'
        f'printf "%s\\n" "$XDG_DATA_HOME" > {home}/data\n'
        f'printf "%s\\n" "${{KIRO_API_KEY:-}}" > {home}/key\n'
        'case "$1" in\n'
        f'  login) mkdir -p "$XDG_DATA_HOME/kiro-cli";'
        f' cp {stored} "$XDG_DATA_HOME/kiro-cli/data.sqlite3" ;;\n'
        '  logout) rm -f "$XDG_DATA_HOME/kiro-cli/data.sqlite3" ;;\n'
        f"  whoami) exit {renew_exit} ;;\n"
        "esac\n",
    )
    script.chmod(0o700)
    return script


def _oidc_db(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("create table auth_kv (key text primary key, value text)")
        db.execute(
            "insert into auth_kv values (?, ?)",
            (
                "kirocli:social:token",
                json_dumps(
                    {
                        "access_token": "alt-token",
                        "expires_at": "4102444800",
                        "profile_arn": "alt-profile",
                    },
                ),
            ),
        )
    return path


if __name__ == "__main__":
    from sagent.lib.testing.runner import test_main

    test_main(__file__)
