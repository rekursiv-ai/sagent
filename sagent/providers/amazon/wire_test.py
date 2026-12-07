"""Tests for Kiro's HTTP/1.1 framing and Node 22 TLS contract."""

from __future__ import annotations

from dataclasses import dataclass, field
from unittest.mock import Mock

import ssl

import httpx2
import pytest

from sagent.model.types import Request
from sagent.providers.amazon import wire


def test_tls_uses_kiro_s_node_cipher_policy_without_alpn(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    context = _Context()
    monkeypatch.setattr(wire, "_KiroTLSContext", Mock(return_value=context))

    actual = wire.tls_context()

    assert actual is context
    assert context.ciphers == [
        (
            "TLS_AES_256_GCM_SHA384:TLS_CHACHA20_POLY1305_SHA256:"
            "TLS_AES_128_GCM_SHA256:ECDHE-RSA-AES128-GCM-SHA256:"
            "ECDHE-ECDSA-AES128-GCM-SHA256:ECDHE-RSA-AES256-GCM-SHA384:"
            "ECDHE-ECDSA-AES256-GCM-SHA384:DHE-RSA-AES128-GCM-SHA256:"
            "ECDHE-RSA-AES128-SHA256:DHE-RSA-AES128-SHA256:"
            "ECDHE-RSA-AES256-SHA384:DHE-RSA-AES256-SHA384:"
            "ECDHE-RSA-AES256-SHA256:DHE-RSA-AES256-SHA256:HIGH:!aNULL:"
            "!eNULL:!EXPORT:!DES:!RC4:!MD5:!PSK:!SRP:!CAMELLIA"
        ),
    ]
    assert context.alpn == [[]]
    assert context.default_paths is True


def test_httpcore_cannot_reenable_alpn_on_the_tls_context() -> None:
    context = wire.tls_context()
    context.set_alpn_protocols(["http/1.1"])
    incoming, outgoing = ssl.MemoryBIO(), ssl.MemoryBIO()
    client = context.wrap_bio(
        incoming,
        outgoing,
        server_hostname="runtime.us-east-1.kiro.dev",
    )
    with pytest.raises(ssl.SSLWantReadError):
        client.do_handshake()

    assert 16 not in _client_hello_extensions(outgoing.read())


def test_outgoing_uses_kiro_http11_headers_and_metadata() -> None:
    asked = Request(session="s-1", agent="a-2", turn=2, step=1)
    metadata = wire.metadata(asked, "sess_fallback")
    body: dict[str, object] = {
        "input": [],
        "metadata": metadata,
        "model": "amazon-ergo",
        "origin": "KIRO_CLI",
        "profileArn": "profile-test",
        "stream": True,
    }

    assert list(body) == [
        "input",
        "metadata",
        "model",
        "origin",
        "profileArn",
        "stream",
    ]
    assert metadata == {
        "kiro:agent_mode": "default-v2",
        "kiro:mode_identifier": "default-v2",
        "kiro:conversation_id": "sess_s-1",
        "kiro:root_conversation_id": "sess_s-1",
        "kiro:agent_continuation_id": asked.call_id,
    }
    client = httpx2.AsyncClient()
    request = wire.outgoing(
        "https://runtime.us-east-1.kiro.dev/v1/responses",
        body=body,
        headers={
            "authorization": "Bearer test-key",
            "accept": "text/event-stream",
            "content-type": "application/json",
        },
        http=client,
    )
    assert request.headers.raw == [
        (b"Content-Type", b"application/json"),
        (b"x-amzn-codewhisperer-optout", b"false"),
        (b"x-amzn-kiro-origin", b"KIRO_CLI"),
        (b"x-amzn-kiro-profile", b"profile-test"),
        (
            b"User-Agent",
            b"KiroCLI/3.8.2 KAS/0.66.145 os/linux md/appVersion-3.8.2 app/AmazonQ-For-CLI acp-client/kiro-cli-non-interactive",
        ),
        (b"x-amzn-kiro-fallback", b"0;max=0"),
        (b"x-amzn-kiro-attempt", b"1;max=3"),
        (b"Authorization", b"Bearer test-key"),
        (b"Content-Length", str(len(request.content)).encode()),
        (b"Host", b"runtime.us-east-1.kiro.dev"),
        (b"Connection", b"close"),
    ]


def test_metadata_prefixes_only_an_id_without_the_exact_prefix() -> None:
    def conversation(request: Request, fallback: str) -> str:
        return wire.metadata(request, fallback)["kiro:conversation_id"]

    assert conversation(Request(), "fallback") == "sess_fallback"
    assert conversation(Request(session="sess_existing"), "fallback") == "sess_existing"
    assert conversation(Request(session="SESS_existing"), "fallback") == (
        "sess_SESS_existing"
    )


def _client_hello_extensions(record: bytes) -> list[int]:
    hello = memoryview(record)[9:]
    offset = 34
    offset += 1 + hello[offset]
    cipher_bytes = int.from_bytes(hello[offset : offset + 2])
    offset += 2 + cipher_bytes
    offset += 1 + hello[offset]
    extension_bytes = int.from_bytes(hello[offset : offset + 2])
    offset += 2
    end = offset + extension_bytes
    extensions: list[int] = []
    while offset < end:
        extensions.append(int.from_bytes(hello[offset : offset + 2]))
        length = int.from_bytes(hello[offset + 2 : offset + 4])
        offset += 4 + length
    return extensions


@dataclass(slots=True, kw_only=True)
class _Context:
    ciphers: list[str] = field(default_factory=list[str])
    alpn: list[list[str]] = field(default_factory=list[list[str]])
    default_paths: bool = False

    def set_ciphers(self, value: str) -> None:
        self.ciphers.append(value)

    def set_alpn_protocols(self, value: list[str]) -> None:
        self.alpn.append(value)

    def set_default_verify_paths(self) -> None:
        self.default_paths = True


if __name__ == "__main__":
    from sagent.lib.testing.runner import test_main

    test_main(__file__)
