"""Amazon's models over Kiro's Responses-compatible API.

Typical usage example:

  async with Amazon() as amazon:
      ergo = amazon["ergo-1.0"]
      async for event in ergo.stream(request):
          ...
"""

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar, NotRequired, TypedDict, override

import os
import uuid

from treekle import from_plain, json_dumps, json_loads

from sagent.model.exceptions import AuthError, RateLimitedError
from sagent.providers import amazon
from sagent.providers.amazon import wire
from sagent.providers.openai import (
    responses,
    wire as openai_wire,
)
from sagent.providers.openai.compat import ResponsesCompatible


if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Mapping
    from types import ModuleType

    import ssl

    import httpx2

    from sagent.model.types import Request
    from sagent.providers.openai.compat import OpenAIModel
    from sagent.providers.table import ModelTable
    from sagent.providers.types import ProviderResources
else:
    from wrapt import lazy_import

    httpx2 = lazy_import("httpx2")


__all__ = ["Amazon"]


class Amazon(ResponsesCompatible):
    """Amazon's models through Kiro's API, with no CLI process.

    Args:
      name: The name the catalog knows this provider by; the section by default.
      resources: What this shares with other providers; ``None`` makes and closes its own.
      api_key: The key; empty reads ``KIRO_API_KEY``, then the key saved.
      base_url: The endpoint through ``/v1``; empty reads ``AMAZON_BASE_URL``.

    """

    section: ClassVar[str] = "amazon"
    aliases: ClassVar[tuple[str, ...]] = ("amazon-api",)
    package: ClassVar[ModuleType] = amazon
    url: ClassVar[str] = "https://runtime.us-east-1.kiro.dev/v1"
    key_variable: ClassVar[str] = "KIRO_API_KEY"
    base_url_variable: ClassVar[str] = "AMAZON_BASE_URL"
    temperature: ClassVar[float | None] = None
    advised_wait_cap_sec: ClassVar[float | None] = 60.0
    """A throttle's advice is not the window's end: measured, a 429 advised
    59m59s and the account served again within minutes, so the next call probes."""

    @override
    def __init__(
        self,
        *,
        name: str = "",
        resources: ProviderResources | None = None,
        api_key: str = "",
        base_url: str = "",
        models: ModelTable | None = None,
    ) -> None:
        super().__init__(
            name=name,
            resources=resources,
            api_key=api_key,
            base_url=base_url,
            models=models,
        )
        self._profile = ""
        self._region = "us-east-1"
        self._conversation_id = f"sess_{uuid.uuid4()}"
        self._tls: ssl.SSLContext | None = None

    @override
    def encode(self, request: Request, *, model: OpenAIModel) -> dict[str, object]:
        body = responses.encode(
            request,
            capability=model.capability,
            settings=model.settings,
            temperature=self.temperature,
        )
        instructions = from_plain(body.pop("instructions"), str)
        if instructions:
            items = from_plain(body["input"], list[dict[str, object]])
            # This direct route rejects instructions; keep the text in user input.
            body["input"] = [{"role": "user", "content": instructions}, *items]
        tools = from_plain(body.get("tools"), list[dict[str, object]], default=[])
        if tools:
            body["tools"] = [
                {key: value for key, value in tool.items() if key != "strict"}
                for tool in tools
            ]
        # Measured against Kiro 3.8.2's CreateResponse request builder.
        result: dict[str, object] = {
            "input": body["input"],
            "metadata": wire.metadata(request, self._conversation_id),
            "model": body["model"],
            "origin": "KIRO_CLI",
            "profileArn": "",
            "stream": True,
        }
        if "tools" in body:
            result["tools"] = body["tools"]
        return result

    @override
    def headers(self, request: Request) -> dict[str, str]:
        """Use Kiro CLI 3.8.2's content-collection setting."""
        del request
        return {"x-amzn-codewhisperer-optout": "false"}

    @override
    def ssl_context(self) -> ssl.SSLContext:
        """Return TLS options matching Kiro's Node 22 client."""
        if self._tls is None:
            self._tls = wire.tls_context()
        return self._tls

    @override
    def outgoing(
        self,
        url: str,
        *,
        body: Mapping[str, object],
        headers: Mapping[str, str],
        attempt: int = 1,
    ) -> httpx2.Request:
        """Return a POST with Kiro's HTTP/1.1 framing and client identity."""
        return wire.outgoing(
            url,
            body=body,
            headers=headers,
            http=self.http,
            attempt=attempt,
        )

    @override
    async def endpoint(self) -> str:
        """Return the explicit endpoint, or the runtime in the discovered region."""
        if self._base_url or os.environ.get(self.base_url_variable) not in (None, ""):
            return await super().endpoint()
        return f"https://runtime.{self._region}.kiro.dev/v1"

    @override
    async def events(
        self,
        body: Mapping[str, object],
        *,
        model: str,
        headers: Mapping[str, str],
        retry: bool = True,
        recheck_quota: bool = False,
    ) -> AsyncIterator[dict[str, object]]:
        """Add the discovered profile, then use the inherited Responses stream."""
        profile = self._profile or await self._find_profile_arn()
        async for event in super().events(
            {**body, "profileArn": profile},
            model=model,
            headers=headers,
            retry=retry,
            recheck_quota=recheck_quota,
        ):
            yield event

    async def _find_profile_arn(self) -> str:
        """Return the credential's profile ARN and region, discovered once."""
        for region in (
            "us-east-1",  # pragma: no mutate[case-insensitive] -- DNS hostnames ignore case.
            "eu-central-1",  # pragma: no mutate[case-insensitive] -- DNS hostnames ignore case.
            "us-gov-east-1",  # pragma: no mutate[case-insensitive] -- DNS hostnames ignore case.
            "us-gov-west-1",  # pragma: no mutate[case-insensitive] -- DNS hostnames ignore case.
        ):
            response = await self.http.post(
                f"https://management.{region}.kiro.dev/List-Available-Profiles",
                content=json_dumps({}),
                headers={
                    **await self.credentials(),
                    "content-type": "application/x-amz-json-1.0",
                    "x-amz-target": "KiroControlPlaneBearerService.ListAvailableProfiles",
                },
            )
            text = (await response.aread()).decode(errors="replace")
            try:
                payload = json_loads(text)
            except ValueError:
                payload = text
            if response.status_code == 403 or (
                response.status_code == 400 and "Invalid profileArn" in text
            ):
                continue
            if response.status_code >= 400:
                failure = openai_wire.to_exception(
                    response.status_code,
                    body=payload,
                    headers=response.headers,
                )
                if isinstance(failure, RateLimitedError):
                    failure = failure.capped(cap_sec=self.advised_wait_cap_sec)
                raise failure
            profiles = from_plain(payload, _ProfilesResponse).get("profiles")
            if profiles is None or not profiles:
                raise AuthError("Kiro's ListAvailableProfiles returned no profileArn.")
            self._profile = profiles[0].get("profileArn") or ""
            if not self._profile:
                raise AuthError("Kiro's ListAvailableProfiles returned no profileArn.")
            self._region = region
            return self._profile
        raise AuthError("Kiro found no profileArn in a supported region.")


class _ProfilesResponse(TypedDict):
    profiles: NotRequired[list[dict[str, str]]]
