"""Kimi through Kimi Code's coding endpoint, using a Kimi Code membership.

The key is one the Kimi Code Console issues. Usage consumes the membership's
quota, with no metered API charge. Sagent reports API-equivalent costs for
comparison, not actual billing.

Typical usage example:

  async with KimiCode() as kimi:                 # reads KIMI_CODE_API_KEY
      await kimi.login()                         # Once: paste the Console's key.
      pro = kimi["k3.1-pro"]

  work = KimiCode(account="work")  # KIMI_CODE_API_KEY_WORK, else its saved key
"""

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar, override

import asyncio

from treekle import json_dumps, json_loads

from sagent.lib.files.owner_only import write_private
from sagent.lib.userdirs import config_dir
from sagent.model.exceptions import AuthError
from sagent.providers.login import Logins, check_account, read_login_input
from sagent.providers.moonshot import kimi_code
from sagent.providers.moonshot.api import Moonshot
from sagent.providers.retry import account_key


if TYPE_CHECKING:
    from collections.abc import Mapping
    from types import ModuleType

    from sagent.providers.types import ProviderResources


__all__ = ["KimiCode"]


class KimiCode(Moonshot):
    """Kimi models, billed to a Kimi Code membership.

    Args:
      name: The name the catalog knows this provider by; the section by default.
      resources: What this shares with other providers; ``None`` makes and
        closes its own.
      account: A named account, its key saved at ``kimi-code-<account>.json``
        beside the default's, or in ``KIMI_CODE_API_KEY_<ACCOUNT>`` (upper
        case, ``-`` as ``_``); ``None`` uses the default account.

    """

    section: ClassVar[str] = "kimi-code"
    aliases: ClassVar[tuple[str, ...]] = ()
    package: ClassVar[ModuleType] = kimi_code
    url: ClassVar[str] = "https://api.kimi.ai/coding/v1"
    key_variable: ClassVar[str] = "KIMI_CODE_API_KEY"
    base_url_variable: ClassVar[str] = "KIMI_CODE_BASE_URL"

    kimi_code_version: ClassVar[str] = "2.9.0"
    """The Kimi Code CLI release claimed."""

    user_agent: ClassVar[str] = f"kimi-code-cli/{kimi_code_version}"
    """What ``kimi`` sends, as captured from that release on 2026-12-05."""

    def __init__(
        self,
        *,
        name: str = "",
        resources: ProviderResources | None = None,
        account: str | None = None,
    ) -> None:
        super().__init__(name=name, resources=resources)
        if account is not None:
            check_account(account)
        self._account = account
        self._logins = Logins(
            config_dir() / "rekursiv-ai" / "secrets" / "kimi-code.json",
        )

    @property
    def logins(self) -> Logins:
        """Return every account kept beside the default Kimi Code key."""
        return self._logins

    @override
    def key_variable_name(self) -> str:
        return (
            self.key_variable
            if self._account is None
            else f"{self.key_variable}_{self._account.upper().replace('-', '_')}"
        )

    @override
    def gate_key(self, model: str, *, credentials: Mapping[str, str]) -> str:
        del credentials
        return account_key(
            self.section,
            model=model,
            account=self._account or "default",
        )

    @override
    def api_key(self) -> str:
        return super().api_key() or self._saved_key()

    # ``HasLogin`` declares ``headless``'s default, so callers may omit it; a key
    # needs no browser, so no value is observable.
    @override
    async def login(
        self,
        *,
        headless: bool = False,  # pragma: no mutate -- unread.
    ) -> None:
        """Save the key pasted for this account, as the Kimi Code Console issued it.

        Args:
          headless: Whether the sign-in authorizes elsewhere; a key needs no browser.

        """
        del headless
        typed = (await read_login_input("Kimi Code API key: ", secret=True)).strip()
        if not typed:
            raise AuthError("No Kimi Code API key was pasted.")
        await asyncio.to_thread(
            write_private,
            self._logins.path(self._account),
            json_dumps({"api_key": typed}),
        )
        await self._logins.added(self._account)

    @override
    async def credentials(self) -> dict[str, str]:
        return {**await super().credentials(), "user-agent": self.user_agent}

    def _saved_key(self) -> str:
        """Return the key saved for this account; ``""`` when none is."""
        try:
            saved = json_loads(
                self._logins.path(self._account).read_text(),
                dict[str, str],
            )
        except (OSError, ValueError):
            return ""
        return saved.get("api_key", "")
