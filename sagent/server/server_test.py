"""Focused tests for the native daemon transport boundary."""

from __future__ import annotations

import asyncio
from pathlib import Path

from sagent.server.server import SagentServer, _resolve_prompt_text


def test_prompt_resolution_accepts_text_and_relative_files(tmp_path: Path) -> None:
    prompt = tmp_path / "prompt.md"
    prompt.write_text("  use native APIs  \n", encoding="utf-8")

    assert _resolve_prompt_text("hello", tmp_path) == "hello"
    assert _resolve_prompt_text("prompt.md", tmp_path) == "use native APIs"


def test_initialize_reports_native_daemon_capabilities(tmp_path: Path) -> None:
    async def run() -> dict[str, object]:
        server = SagentServer(
            cwd=tmp_path,
            model_name="provider/model",
            output=asyncio.Queue(),
        )
        return await server._dispatch("system.initialize", {})

    result = asyncio.run(run())
    assert result["protocol"]
    capabilities = result["capabilities"]
    assert isinstance(capabilities, dict)
    assert capabilities["nativeEvents"] is True
    assert capabilities["nativeRecords"] is True
    assert capabilities["team"] is True
