"""What providers share: one HTTP client, process pools, one tool server.

Each opens on first use and closes with the ``SharedResources`` holding it.

Typical usage example:

  async with SharedResources() as shared:
      anthropic = Anthropic(resources=shared)
      cli = AnthropicCLI(resources=shared)    # The same pools and tool server.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Protocol, override

import asyncio
import contextlib
import shutil

from wesearch.fetch.gate import FileGate

from sagent.lib.posix.child import Child
from sagent.providers.tool_server import McpToolServer
from sagent.types import AsyncResource


if TYPE_CHECKING:
    from asyncio.subprocess import Process
    from collections.abc import Mapping, Sequence

    import ssl

    from wesearch.fetch.gate import Gate

    import httpx2
else:
    from wrapt import lazy_import

    httpx2 = lazy_import("httpx2")


__all__ = [
    "Closable",
    "SharedResources",
    "SubprocessPool",
    "cli_exit_message",
    "close_all",
]


class SubprocessPool(AsyncResource):
    """Processes by command line, each with a spare started ahead of the next.

    Args:
      grace_sec: How long a released process has, after TERM, before KILL.

    """

    def __init__(self, *, grace_sec: float = 5.0) -> None:
        self._grace_sec = grace_sec
        self._live: set[Process] = set()
        self._spares: dict[
            tuple[tuple[str, ...], tuple[tuple[str, str], ...]],
            tuple[str, asyncio.Task[Process]],
        ] = {}

    async def acquire(
        self,
        argv: Sequence[str],
        *,
        env: Mapping[str, str],
        prestart: bool = True,
    ) -> Process:
        """Return a process running ``argv`` in ``env``.

        Args:
          argv: The command line.
          env: The environment.
          prestart: Reuse and replenish a spare. Disable for unique launches.

        Returns:
          process: The spare started earlier for this command line, if it is
            still running the program the command names now, else one started
            now.

        """
        if not prestart:
            return await self._spawn(argv, env=env)
        key = (tuple(argv), tuple(sorted(env.items())))
        found = await asyncio.to_thread(
            lambda: shutil.which(argv[0], path=env.get("PATH")),
        )
        program = str(await asyncio.to_thread(Path(found or argv[0]).resolve))
        held = self._spares.pop(key, None)
        process = None
        if held is not None:
            with contextlib.suppress(OSError):
                process = await held[1]
        # An update repoints the name at a new binary; the spare runs the old.
        if (
            held is None
            or process is None
            or process.returncode is not None
            or held[0] != program
        ):
            if process is not None:
                await self.release(process)
            process = await self._spawn(argv, env=env)
        # Starting ``claude`` takes seconds; the next acquire of this command
        # line, a new conversation, takes this one instead of waiting.
        self._spares[key] = (program, asyncio.create_task(self._spawn(argv, env=env)))
        return process

    async def release(self, process: Process) -> None:
        """Stop ``process`` and the jobs it started: politely, then by force.

        Args:
          process: A process from ``acquire``.

        """
        self._live.discard(process)
        if process.stdin is not None:
            process.stdin.close()
        await Child(process=process, group=True, grace_sec=self._grace_sec).stop()

    @override
    async def aclose(self) -> None:
        # Awaited rather than cancelled: a spawn cancelled midway can leave a
        # process no one holds.
        spares = self._spares
        self._spares = {}
        for _, spare in spares.values():
            with contextlib.suppress(OSError):
                await spare
        for process in tuple(self._live):
            with contextlib.suppress(ProcessLookupError):
                await self.release(process)

    async def _spawn(self, argv: Sequence[str], *, env: Mapping[str, str]) -> Process:
        # ``release`` stops the process, with the pool's grace; this ``Child``
        # only starts it.
        child = await Child.start(
            *argv,
            group=True,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            # Vendor stderr may include the private MCP URL or credentials.
            stderr=asyncio.subprocess.DEVNULL,
            env=env,
            # Claude's stream-json lines carry whole tool inputs and outputs;
            # asyncio's 64 KiB default raises mid-turn on the first large one.
            limit=16 * 1024 * 1024,  # pragma: no mutate -- a floor; larger serves too.
        )
        self._live.add(child.process)
        return child.process


async def cli_exit_message(
    message: str,
    *,
    process: Process,
    wait_sec: float = 0.1,
) -> str:
    """Describe a CLI pipe failure before cleanup can signal the child.

    Args:
      message: The pipe failure, without any subprocess text.
      process: The CLI whose pipe failed.
      wait_sec: How long to wait for an exit status after a pipe fails.

    Returns:
      diagnostic: The pipe failure with the exit status when available.

    """
    try:
        async with asyncio.timeout(wait_sec):
            status = await Child(process=process, group=False, grace_sec=0).exited()
    except TimeoutError:
        return message
    return f"{message} (exit status {status})"


class SharedResources(AsyncResource):
    """An HTTP client, process pools, and a tool server, each opened on first use.

    Attributes:
      gate: Paces each account and holds one a rate limit stopped, for every
        caller on the host that shares its state: the host's files, unless a
        daemon serves it; set it before the first call.

    """

    def __init__(self) -> None:
        self.gate: Gate = FileGate()
        self._http: httpx2.AsyncClient | None = None
        self._http_contexts: dict[ssl.SSLContext, httpx2.AsyncClient] = {}
        self._pools: dict[str, SubprocessPool] = {}
        self._tool_server: McpToolServer | None = None

    @property
    def http(self) -> httpx2.AsyncClient:
        """Return the HTTP client."""
        if self._http is None:
            # One stalled Wi-Fi connect outlasts httpx's 5s default; the read
            # timeout is the stream's idle allowance, not the turn's length.
            self._http = httpx2.AsyncClient(timeout=httpx2.Timeout(600.0, connect=30.0))
        return self._http

    def http_with_context(self, context: ssl.SSLContext | None) -> httpx2.AsyncClient:
        """Return the shared client for one TLS context, opened on first use.

        Args:
          context: The TLS options to use; ``None`` selects the default client.

        Returns:
          client: The same client on every call with that context, closed here.

        """
        if context is None:
            return self.http
        client = self._http_contexts.get(context)
        if client is None:
            client = self._http_contexts[context] = httpx2.AsyncClient(
                timeout=httpx2.Timeout(600.0, connect=30.0),
                verify=context,
            )
        return client

    def process_pool(self, name: str) -> SubprocessPool:
        """Return the pool of processes named ``name``."""
        pool = self._pools.get(name)
        if pool is None:
            pool = self._pools[name] = SubprocessPool()
        return pool

    @property
    def tool_server(self) -> McpToolServer:
        """Return the MCP server that offers tools to CLIs."""
        if self._tool_server is None:
            self._tool_server = McpToolServer()
        return self._tool_server

    @override
    async def aclose(self) -> None:
        pools = self._pools
        self._pools = {}
        tool_server, self._tool_server = self._tool_server, None
        http, self._http = self._http, None
        contexts: dict[ssl.SSLContext, httpx2.AsyncClient] = self._http_contexts
        self._http_contexts = {}
        await close_all(
            [
                *pools.values(),
                *contexts.values(),
                *(c for c in (tool_server, http) if c is not None),
            ],
        )


class Closable(Protocol):
    """Something that releases what it holds when closed."""

    async def aclose(self) -> None:
        """Release what this holds."""
        ...


async def close_all(resources: Sequence[Closable]) -> None:
    """Close each of ``resources`` in order, even after one fails to.

    Args:
      resources: What to close.

    Raises:
      BaseException: What a close raised, once the rest are closed; a later
        failure carries the earlier ones as its context.

    """
    if not resources:
        return
    try:
        await resources[0].aclose()
    finally:
        await close_all(resources[1:])
