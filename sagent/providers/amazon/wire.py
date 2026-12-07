"""Kiro's HTTP/1.1 request framing and Node 22 TLS contract."""

from __future__ import annotations

from typing import TYPE_CHECKING, override

import ssl

from treekle import json_dumps


if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping

    import httpx2

    from sagent.model.types import Request
else:
    from wrapt import lazy_import

    httpx2 = lazy_import("httpx2")


__all__ = ["metadata", "outgoing", "tls_context"]


def tls_context() -> ssl.SSLContext:
    """Return TLS options matching Kiro's Node 22 client.

    Returns:
      context: Kiro's cipher list, no ALPN, and default CA paths.

    """
    context = _KiroTLSContext(ssl.PROTOCOL_TLS_CLIENT)
    context.set_ciphers(
        "TLS_AES_256_GCM_SHA384:TLS_CHACHA20_POLY1305_SHA256:"
        "TLS_AES_128_GCM_SHA256:ECDHE-RSA-AES128-GCM-SHA256:"
        "ECDHE-ECDSA-AES128-GCM-SHA256:ECDHE-RSA-AES256-GCM-SHA384:"
        "ECDHE-ECDSA-AES256-GCM-SHA384:DHE-RSA-AES128-GCM-SHA256:"
        "ECDHE-RSA-AES128-SHA256:DHE-RSA-AES128-SHA256:"
        "ECDHE-RSA-AES256-SHA384:DHE-RSA-AES256-SHA384:"
        "ECDHE-RSA-AES256-SHA256:DHE-RSA-AES256-SHA256:HIGH:!aNULL:"
        "!eNULL:!EXPORT:!DES:!RC4:!MD5:!PSK:!SRP:!CAMELLIA",
    )
    context.set_alpn_protocols([])
    context.set_default_verify_paths()
    return context


def metadata(request: Request, conversation_id: str) -> dict[str, str]:
    """Return Kiro's conversation identifiers for one Sagent request.

    Args:
      request: The request whose session and call identifiers are sent.
      conversation_id: The provider's fallback conversation identifier.

    Returns:
      metadata: Kiro's agent mode and stable conversation identifiers.

    """
    conversation = request.session or conversation_id
    if not conversation.startswith("sess_"):
        conversation = f"sess_{conversation}"
    return {
        "kiro:agent_mode": "default-v2",
        "kiro:mode_identifier": "default-v2",
        "kiro:conversation_id": conversation,
        "kiro:root_conversation_id": conversation,
        "kiro:agent_continuation_id": request.call_id,
    }


def outgoing(
    url: str,
    *,
    body: Mapping[str, object],
    headers: Mapping[str, str],
    http: httpx2.AsyncClient,
    attempt: int = 1,
) -> httpx2.Request:
    """Return a POST with Kiro's HTTP/1.1 framing and client identity.

    Args:
      url: The Responses endpoint.
      body: The request body, including its profile ARN.
      headers: Credentials and content-collection preferences.
      http: The client whose URL handling builds the request.
      attempt: The one-based request attempt number.

    Returns:
      request: The exact request to send, without implicit HTTP headers.

    """
    content = json_dumps(body, ensure_ascii=False, separators=(",", ":")).encode()
    request = http.build_request("POST", url, content=content)
    request.headers = httpx2.Headers(
        [
            ("Content-Type", "application/json"),
            (
                "x-amzn-codewhisperer-optout",
                headers.get("x-amzn-codewhisperer-optout", "false"),
            ),
            ("x-amzn-kiro-origin", "KIRO_CLI"),
            ("x-amzn-kiro-profile", str(body["profileArn"])),
            (
                "User-Agent",
                (
                    "KiroCLI/3.8.2 KAS/0.66.145 os/linux md/appVersion-3.8.2"
                    " app/AmazonQ-For-CLI acp-client/kiro-cli-non-interactive"
                ),
            ),
            ("x-amzn-kiro-fallback", "0;max=0"),
            ("x-amzn-kiro-attempt", f"{attempt};max=3"),
            *(
                [("Authorization", headers["authorization"])]
                if "authorization" in headers
                else []
            ),
            ("Content-Length", str(len(content))),
            ("Host", request.url.netloc.decode()),
            ("Connection", "close"),
        ],
    )
    return request


class _KiroTLSContext(ssl.SSLContext):
    # httpcore2 reapplies ["http/1.1"] immediately before every TLS handshake.
    @override
    def set_alpn_protocols(self, alpn_protocols: Iterable[str]) -> None:
        del alpn_protocols
        super().set_alpn_protocols([])
