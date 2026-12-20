"""Gemini through ``agy`` in headless stream-json mode, billed to the login it holds.

Each process runs a custom main agent whose instructions are our system prompt, in
a home of its own that names our MCP server as its tool server; ``agy`` runs its
MCP tools. Each turn is a ``user`` line on stdin; its words arrive as
``step_update`` lines, and a ``result`` line ends it. A tool call opens a ``tool``
step, reaches our MCP server, which holds the call, and ``stream`` returns it as a
``ToolCall``: ``agy`` makes a reply's calls one at a time. The next ``stream`` hands
the caller's result to the held call and the same turn continues. Anything else -- a new system prompt, new tools, another model or
effort, a rewritten history -- starts a fresh ``agy``, which reads the
conversation as text.

``agy`` keeps its own login in the system keyring, or, with none, in a file under
``~/.gemini``; each home links the file, and on macOS the Keychain. ``login`` runs its own sign-in, at
sagent's prompt. It takes text alone, so an image is named, not sent.

Typical usage example:

  async with GoogleCLI() as google:
      flash = google["gemini-flash"]
      async for event in flash.stream(request):   # The same events as the API.
          ...
"""

from __future__ import annotations

from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar, Final, override

import asyncio
import os
import shutil
import tempfile

from treekle import ReadError, from_plain, json_dumps, json_loads, mutable

from sagent.model.cost import TokenCount
from sagent.model.exceptions import (
    AuthError,
    DisconnectedError,
    RateLimitedError,
    RefusedError,
)
from sagent.model.types import Response, TextChunk
from sagent.providers import google
from sagent.providers.cli_conversation import (
    Conversation,
    ConversationModel,
    Turn,
    attachment_line,
    tool_digest,
    transcript,
)
from sagent.providers.cli_login import cli_sign_in
from sagent.providers.google import wire
from sagent.providers.resources import SharedResources, cli_exit_message
from sagent.providers.retry import account_key, retried
from sagent.providers.table import HasModels
from sagent.types import AsyncResource


if TYPE_CHECKING:
    from asyncio.subprocess import Process
    from collections.abc import AsyncIterator, Iterator, Mapping, Sequence
    from types import ModuleType

    from sagent.journal.types import Attachment, ToolCall
    from sagent.model.types import Request
    from sagent.providers.types import ProviderResources, ToolMount, UsageWindow
    from sagent.tools.types import Tool


__all__ = ["GoogleCLI", "GoogleCLIModel"]


class GoogleCLI(HasModels, AsyncResource):
    """Gemini models through ``agy``, billed to its login.

    Args:
      name: The name the catalog knows this provider by; the section by default.
      resources: What this shares with other providers; ``None`` makes and
        closes its own.

    """

    section: ClassVar[str] = "google-cli"
    aliases: ClassVar[tuple[str, ...]] = ("gcli",)
    package: ClassVar[ModuleType] = google

    sign_in_grace_sec: ClassVar[float] = 1.0
    """How long a failed sign-in's last words are waited for after ``agy`` exits."""

    def __init__(
        self,
        *,
        name: str = "",
        resources: ProviderResources | None = None,
    ) -> None:
        self._name = name or self.section
        self._owns_resources = resources is None
        self._resources = SharedResources() if resources is None else resources
        # Stopped with the provider: a catalog closes providers before the pools
        # their processes run in.
        self._started: set[GoogleCLIModel] = set()

    @property
    def name(self) -> str:
        """Return the name the catalog knows this provider by."""
        return self._name

    @property
    def resources(self) -> ProviderResources:
        """Return what this provider shares with others."""
        return self._resources

    @property
    def usage(self) -> tuple[UsageWindow, ...]:
        """Return ``()``: ``agy`` does not report the account's rate limits."""
        return ()

    def __getitem__(self, model: str) -> GoogleCLIModel:
        capability, settings = self.models().resolve(model)
        return GoogleCLIModel(provider=self, capability=capability, settings=settings)

    def __iter__(self) -> Iterator[str]:
        return iter(self.models())

    async def available(self) -> frozenset[str]:
        """Return the id of every model ``agy`` offers the login now, as it names them.

        Asked of ``agy``'s ACP server, as a new session's models; no model is called.

        Returns:
          names: Each as ``--model`` takes it, the effort suffixed
            (``gemini-4-neon-high``); agy's own agents and other vendors' models too.

        Raises:
          ValueError: ``agy`` refused the session, as with no login, or ended first.

        """
        pool = self.resources.process_pool("agy")
        process = await pool.acquire(["agy", "acp"], env=os.environ, prestart=False)
        try:
            _ = await _acp(
                process,
                "initialize",
                {"protocolVersion": 1, "clientCapabilities": {}},
                asked=1,
            )
            session = await _acp(
                process,
                "session/new",
                {"cwd": str(Path.cwd()), "mcpServers": []},
                asked=2,
            )
        finally:
            await pool.release(process)
        offered = from_plain(
            _object(session.get("models")).get("availableModels"),
            list[dict[str, object]],
            default=[],
        )
        return frozenset(
            model_id
            for model in offered
            if isinstance(model_id := model.get("modelId"), str)
        )

    async def login(self, *, headless: bool = False) -> None:
        """Sign in through ``agy``'s own sign-in, pasting the code its page shows.

        Args:
          headless: Open no browser. ``agy`` opens none itself, so one opens here.

        """
        await cli_sign_in(
            "agy",
            "acp",
            "--login",
            browser=not headless,
            grace_sec=self.sign_in_grace_sec,
        )

    @override
    async def aclose(self) -> None:
        for model in tuple(self._started):
            await model.aclose()
        if self._owns_resources:
            await self._resources.aclose()

    def started(self, model: GoogleCLIModel) -> None:
        """Remember ``model``, which started an ``agy`` this provider stops on closing."""
        self._started.add(model)


class GoogleCLIModel(ConversationModel[GoogleCLI]):
    """One Gemini model, reached through one running ``agy`` at a time."""

    cli: ClassVar[str] = "agy"

    @override
    async def count(self, request: Request) -> int:
        """Return an estimate of the tokens ``request`` would send; ``agy`` cannot count.

        Args:
          request: What the model would be asked.

        Returns:
          tokens: The text ``agy`` is given -- the prompt, the tools, and the
            conversation as a transcript -- over the model's characters per token.

        """
        text = "\n\n".join(
            (
                *request.system,
                *_described(request.tools),
                *transcript(request.records, cli="agy"),
            ),
        )
        return int(len(text) / self.capability.approx_chars_per_token)

    def attachment_tokens(self, attachment: Attachment) -> int:
        """Return the tokens of the line naming ``attachment``: ``agy`` sends text alone."""
        line = attachment_line(attachment, cli="agy")
        return int(len(line) / self.capability.approx_chars_per_token)

    async def stream(self, request: Request) -> AsyncIterator[TextChunk | Response]:
        """Yield the reply as it is written, then the finished ``Response``.

        Paced by ``agy``'s own login. Never started again, for the process holds
        the turn.

        Args:
          request: What the model is asked.

        Yields:
          event: Each ``TextChunk`` as the model writes it, then one ``Response``.

        """
        key = account_key(
            self.provider.section,
            model=self.capability.model_id,
            account="default",
        )
        async for event in retried(
            partial(self._stream, request),
            gate=self.provider.resources.gate,
            key=key,
            retries=0,
            recheck_quota=request.recheck_quota,
        ):
            yield event

    @override
    def _started_with(self, request: Request) -> tuple[str, ...]:
        return (*request.system, tool_digest(request.tools), self._model_id())

    @override
    def _model_id(self) -> str:
        """Return the id ``agy`` takes: the model's, suffixed by its effort."""
        model = self.capability.wire_model_id or self.capability.model_id
        return f"{model}-{self.settings.thinking_effort}"

    @override
    async def _start(self, request: Request, *, started_with: tuple[str, ...]) -> _Agy:
        """Start a fresh ``agy`` in a home of its own, and tell it the conversation."""
        await self._stop()
        mount = await self._mounted()
        home = Path(tempfile.mkdtemp(prefix="sagent-agy-"))
        await asyncio.to_thread(
            _furnish,
            home,
            system=request.system,
            tools=request.tools,
            url=mount.url,
        )
        argv = self.command(home / "workdir")
        # An API key would send ``agy`` to the Gemini API, not the plan.
        drop = {"GEMINI_API_KEY", "GOOGLE_API_KEY"}
        env = {key: value for key, value in os.environ.items() if key not in drop}
        env |= {"HOME": str(home), "USERPROFILE": str(home)}
        pool = self.provider.resources.process_pool("agy")
        process = await pool.acquire(argv, env=env, prestart=False)
        session = self._session = _Agy(
            process,
            home=home,
            started_with=started_with,
            quiet_sec=self.quiet_sec,
        )
        self.provider.started(self)
        await session.prompt("\n\n".join(transcript(request.records, cli="agy")))
        return session

    def command(self, workdir: Path) -> list[str]:
        """Return the command line that starts ``agy`` in ``workdir``.

        Args:
          workdir: Where it starts; it reads rules and agents from there, and
            the caller's directory holds the caller's.

        Returns:
          argv: The command, every chosen setting ``agy`` takes on it.

        """
        return [
            "/bin/sh",
            "-c",
            'cd "$0" && exec "$@"',
            str(workdir),
            "agy",
            "--agent",
            "sagent",
            "--input-format",
            "stream-json",
            "--output-format",
            "stream-json",
            "--disable-slash-commands",
            "--model",
            self._model_id(),
        ]

    @override
    async def _stop(self) -> None:
        agy, self._session = self._session, None
        if self._mount is not None:
            self._mount.cancel()
        if agy is not None:
            agy.close()
            await self.provider.resources.process_pool("agy").release(agy.process)
            await asyncio.to_thread(shutil.rmtree, agy.home, ignore_errors=True)


class _Agy(Conversation):
    """One running ``agy``, its home, and the conversation it has seen."""

    def __init__(
        self,
        process: Process,
        *,
        home: Path,
        started_with: tuple[str, ...],
        quiet_sec: float,
    ) -> None:
        super().__init__(
            process,
            home=home,
            cli="agy",
            started_with=started_with,
            quiet_sec=quiet_sec,
        )
        # What the stream in flight has cost so far. A step reports its own call
        # before its stream ends; the compactor reads a reply's count as the
        # context's size, so a turn's calls summed would overstate it.
        self._spent = TokenCount()
        self._open = False  # pragma: no mutate[truthiness] -- Only truth is read.
        """Whether a tool step opened whose call has yet to reach our server."""

        self._call: asyncio.Task[ToolCall] | None = None

    @override
    async def cancel(self) -> None:
        """Let the current turn end without a protocol cancel."""

    @override
    async def prompt(self, text: str) -> None:
        """Start a turn.

        Args:
          text: What the user line says.

        """
        stdin = self.process.stdin
        # The pool starts every process with pipes.
        assert isinstance(stdin, asyncio.StreamWriter)
        line = json_dumps({"event": "user", "message": {"content": text}}).encode()
        try:
            stdin.write(line + b"\n")
            await stdin.drain()
        except (BrokenPipeError, ConnectionResetError):
            pass
        else:
            return
        # A failed drain cannot tell whether agy received the turn.
        message = await cli_exit_message("agy stdin write failed", process=self.process)
        raise RuntimeError(message)

    @override
    async def read(self, turn: Turn, *, mount: ToolMount) -> AsyncIterator[TextChunk]:
        """Collect ``turn`` until it ends or the model calls our tools.

        ``agy`` runs a reply's calls one at a time: each opens a ``tool`` step, and
        its call reaches our server before any other step opens (agy 1.5.14-1.5.16,
        9,026 tool steps, none open at once; bench-wiring/cli-calls-measure). The
        step's arguments are cut for display, so the call is read at our server.

        Args:
          turn: Collects the reply.
          mount: Where the model's calls of our tools arrive.

        Yields:
          chunk: Each piece of text, as the model writes it.

        Raises:
          DisconnectedError: ``agy`` exited, or went quiet too long.

        """
        while True:
            if self._open:
                call = await self._arrived(mount)
                if call is not None:
                    # It now waits on the held call, which the caller runs.
                    turn.calls.append(call)
                    turn.tokens, self._spent = self._spent, TokenCount()
                    return
            message = await self._next()
            event = message.get("event")
            if event == "result":
                result = _object(message.get("result"))
                if result.get("status") != "SUCCESS":
                    raise _failure(result)
                turn.tokens, self._spent = self._spent, TokenCount()
                return
            if event == "step_update":
                chunk = self._step(_object(message.get("step_update")), turn=turn)
                if chunk is not None:
                    yield chunk

    @override
    def close(self) -> None:
        """Stop waiting on the process and on our server."""
        super().close()
        if self._call is not None:
            _ = self._call.cancel()

    # ``None`` if a line comes first.
    async def _arrived(self, mount: ToolMount) -> ToolCall | None:
        """Return the open step's call once it reaches ``mount``."""
        # Kept across reads, as the line is: a cancelled wait could drop a call.
        if self._call is None:
            self._call = asyncio.ensure_future(mount.called())
        line = self._reading()
        done, _ = await asyncio.wait(
            {line, self._call},
            timeout=self._quiet_sec,
            return_when=asyncio.FIRST_COMPLETED,
        )
        if not done:
            raise DisconnectedError(f"agy went quiet for {self._quiet_sec:g} seconds")
        if line in done:
            return None
        call, self._call, self._open = self._call.result(), None, False
        return call

    def _step(self, step: Mapping[str, object], *, turn: Turn) -> TextChunk | None:
        """Take one ``step_update``; return the text it adds, if any."""
        usage = _object(step.get("usage"))
        if usage:
            self._spent += TokenCount(
                request=from_plain(usage.get("input_tokens"), int, default=0),
                response=from_plain(usage.get("output_tokens"), int, default=0),
                cache_read=from_plain(usage.get("cache_read_tokens"), int, default=0),
            )
        kind = step.get("step_type")
        # Only our tools are offered: a call of one is a call our server will hold.
        # A step agy refuses itself makes none, and needs no closing: while open,
        # ``read`` still takes each line first, and the next call has a step too.
        if kind == "tool" and step.get("state") == "ACTIVE":
            self._open = True
        text = str(step.get("text_delta") or "")
        if kind != "agent_response" or not text:
            return None
        turn.text.append(text)
        return TextChunk(text=text)


def _furnish(
    home: Path,
    *,
    system: Sequence[str],
    tools: Sequence[Tool],
    url: str,
) -> None:
    """Lay out a home for ``agy``: our agent, our tool server, its settings and login."""
    (home / "workdir").mkdir(mode=0o700)
    config = home / ".gemini" / "config"
    agent = config / "agents" / "sagent"
    agent.mkdir(parents=True, mode=0o700)
    described = _described(tools)
    preface = (
        "# Tools\n\nEach tool is on the MCP server `sagent`; call it through"
        " call_mcp_tool, with arguments as its input schema says. A relative path"
        " resolves against sagent's working directory, not the workspace agy names."
    )
    instructions = "\n\n".join(
        part for part in (*system, preface if tools else "", *described) if part
    )
    # ``tools: []`` gives the agent none of ``agy``'s own; its body is the prompt.
    (agent / "agent.md").write_text(
        "---\nname: sagent\ndescription: Answers as sagent asks, with sagent's tools.\n"
        f"mainAgent: true\ntools: []\n---\n{instructions}\n",
    )
    (config / "mcp_config.json").write_text(
        json_dumps({"mcpServers": {"sagent": {"serverUrl": url}}}),
    )
    settings = home / ".gemini" / "antigravity-cli"
    settings.mkdir(mode=0o700)
    # Our tools ask for no approval; the caller already decided.
    (settings / "settings.json").write_text(
        json_dumps(
            {
                "permissions": {"allow": ["mcp(sagent/*)"]},
                "showTips": False,
                "showFeedbackSurvey": False,
            },
        ),
    )
    # ``agy`` finds its login under ``$HOME``: in this file on a host with no
    # keyring, in the Keychain on macOS. Unlinked, every turn fails to sign in,
    # however recently ``login`` ran.
    for kept in (
        Path(".gemini/antigravity-cli/antigravity-oauth-token"),
        Path("Library/Keychains"),
    ):
        if (source := Path.home() / kept).exists():
            (home / kept).parent.mkdir(exist_ok=True)
            (home / kept).symlink_to(source)


# ``agy`` names each MCP tool to the model and keeps its schema in a file,
# so without this the model guesses arguments or spends a call reading it.
def _described(tools: Sequence[Tool]) -> list[str]:
    """Return each tool's section of the agent's instructions."""
    return [
        f"## {tool.name}\n\n{tool.description}\n\n"
        "Input schema: "
        + json_dumps(mutable(tool.schema), separators=(",", ":"), ensure_ascii=False)
        for tool in tools
    ]


def _failure(result: Mapping[str, object]) -> Exception:
    """Return the exception a failed ``result`` from ``agy`` means."""
    error = str(result.get("error") or result.get("status") or "agy failed")
    lowered = error.casefold()
    if "authenticat" in lowered or "sign in" in lowered:  # spellchecker:disable-line
        return AuthError(f"{error}; run agy once to sign in")
    if "resource_exhausted" in lowered or "quota" in lowered or "429" in lowered:
        return RateLimitedError(
            error,
            retry_after_sec=wire.reset_sec(lowered),
            limit=wire.quota_window(lowered),
        )
    # `agy` retries a reply Gemini blocks, then ends the turn so; it names no
    # ``finishReason`` the API path's ``stop_reason`` could read.
    if "blocked by content safety filters" in lowered:
        return RefusedError(error)
    return RuntimeError(f"agy: {error}")


async def _acp(
    process: Process,
    method: str,
    params: Mapping[str, object],
    *,
    asked: int,
) -> dict[str, object]:
    """Ask ``agy``'s ACP server ``method`` as request ``asked``; return its result."""
    stdin, stdout = process.stdin, process.stdout
    # The pool starts every process with pipes.
    assert isinstance(stdin, asyncio.StreamWriter)
    assert isinstance(stdout, asyncio.StreamReader)
    sent = {"jsonrpc": "2.0", "id": asked, "method": method, "params": params}
    stdin.write(json_dumps(sent).encode() + b"\n")
    await stdin.drain()
    async with asyncio.timeout(_ACP_SEC):
        # Its notes come between; only the answer to ``asked`` is read.
        while line := await stdout.readline():
            message = _object(json_loads(line) if line.strip() else {})
            if message.get("id") != asked:
                continue
            if "error" in message:
                said = _object(message["error"]).get("message")
                raise ValueError(f"agy acp {method}: {said}")
            return _object(message.get("result"))
    raise ValueError(f"agy acp ended before it answered {method}")


_ACP_SEC: Final = 60.0
"""How long ``agy``'s ACP server may take to answer one request."""


def _object(value: object) -> dict[str, object]:
    try:
        return from_plain(value, dict[str, object])
    except ReadError:
        return {}
