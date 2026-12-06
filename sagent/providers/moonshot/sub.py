"""Kimi through Kimi Code's coding endpoint, using a Kimi Code membership.

The key is one the Kimi Code Console issues. Usage consumes the membership's
quota, with no metered API charge. Sagent reports API-equivalent costs for
comparison, not actual billing.

Typical usage example:

  async with KimiCode() as kimi:                 # reads KIMI_CODE_API_KEY
      pro = kimi["k3.1-pro"]

  work = KimiCode(account="work")               # reads KIMI_CODE_API_KEY_WORK
"""

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar, override

from sagent.providers.login import check_account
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
      account: A named account, its key in ``KIMI_CODE_API_KEY_<ACCOUNT>``
        (upper case, ``-`` as ``_``); ``None`` reads ``KIMI_CODE_API_KEY``.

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
    async def credentials(self) -> dict[str, str]:
        return {**await super().credentials(), "user-agent": self.user_agent}
