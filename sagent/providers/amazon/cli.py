"""Amazon's models through ``kiro-cli acp``, billed to the Kiro login it holds.

Each process is one ``kiro-cli acp`` on its V3 engine, speaking JSON-RPC over
stdio, in a home of its own. That home holds a custom agent whose prompt is our
system prompt and whose only tools are our MCP server's, and links the Kiro
login of the account asked for. A turn is one ``session/prompt``; its words
arrive as ``session/update`` notes, and the prompt's answer ends it. A tool call
reaches our MCP server, which holds the call, and ``stream`` returns it as a
``ToolCall``; the next ``stream`` hands the caller's result to the held call and
the same prompt goes on. Anything else -- a new system prompt, new tools,
another model or effort, a rewritten history -- starts a fresh ``kiro-cli``,
which reads the conversation as text.

Headless ``--no-interactive`` mode reads no input after its first prompt, so a
conversation that calls our tools cannot run on it.

Typical usage example:

  async with KiroCLI() as kiro:                  # kiro-cli login's own sign-in
      ergo = kiro["ergo-1.0"]
      async for event in ergo.stream(request):   # The same events as the API.
          ...

  work = KiroCLI(account="work")                # ~/.kiro-work/.local/share/kiro-cli/
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar, Final, override

import asyncio
import contextlib
import os
import shutil
import subprocess
import tempfile
import time

from treekle import ReadError, from_plain, json_dumps, json_loads

from sagent.journal.types import AssistantMessage, SessionRecord, ToolCall
from sagent.lib.userdirs import cache_dir, relocated_base_dir_variables
from sagent.model.cost import TokenCount
from sagent.model.exceptions import (
    AuthError,
    DisconnectedError,
    RateLimitedError,
    RefusedError,
)
from sagent.model.types import Response, TextChunk
from sagent.providers import amazon
from sagent.providers.amazon import login as kiro_login
from sagent.providers.cli_conversation import (
    Seen,
    answer_held,
    attachment_line,
    heard,
    prompt_line,
    tool_digest,
    transcript,
    unseen,
)
from sagent.providers.login import Logins
from sagent.providers.resources import SharedResources, cli_exit_message
from sagent.providers.retry import account_key, retried
from sagent.providers.table import HasModels
from sagent.types import AsyncResource


if TYPE_CHECKING:
    from asyncio.subprocess import Process
    from collections.abc import AsyncIterator, Iterator, Mapping, Sequence
    from types import ModuleType

    from sagent.journal.types import Attachment
    from sagent.model.capability import ModelCapability, ModelSettings
    from sagent.model.types import Request
    from sagent.providers.types import ProviderResources, ToolMount, UsageWindow


__all__ = ["KiroCLI", "KiroCLIModel", "kiro_warm"]


def kiro_warm(runtime_dir: Path, *, timeout_sec: float = 30.0) -> float:
    """Extract Kiro's bundled runtime into ``runtime_dir``; return how long it took.

    Run once before any timed turn, so no turn pays for the extraction. Measured
    on kiro-cli 3.8.2: an ACP ``initialize`` extracts it (no session, no credits);
    ``--version`` and ``whoami`` do not.

    Args:
      runtime_dir: Where the runtime goes, as ``KIRO_RUNTIME_DIR`` names it.
      timeout_sec: How long the server may stay up before it is stopped.

    Returns:
      wall_sec: The warm-up's wall time; a version bump makes it long once.

    """
    initialize: dict[str, object] = {
        "jsonrpc": "2.0",
        "id": 0,
        "method": "initialize",
        "params": {"protocolVersion": 1, "clientCapabilities": {}},
    }
    started = time.monotonic()
    # A server that stays up past its stdin's end has extracted all the same.
    with contextlib.suppress(subprocess.TimeoutExpired):
        _ = subprocess.run(
            ["kiro-cli", "acp"],  # noqa: S607 -- Found on PATH, as every launch is.
            input=json_dumps(initialize) + "\n",
            text=True,
            env={**os.environ, "KIRO_RUNTIME_DIR": str(runtime_dir)},
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=timeout_sec,
            check=False,
        )
    return time.monotonic() - started


class KiroCLI(HasModels, AsyncResource):
    """Amazon's models through ``kiro-cli``, billed to its login.

    Args:
      name: The name the catalog knows this provider by; the section by default.
      resources: What this shares with other providers; ``None`` makes and
        closes its own.
      account: A named account, its login kept beside Kiro's own; ``None``
        uses the login ``kiro-cli login`` keeps.

    """

    section: ClassVar[str] = "kiro-cli"
    aliases: ClassVar[tuple[str, ...]] = ("kcli",)
    package: ClassVar[ModuleType] = amazon

    def __init__(
        self,
        *,
        name: str = "",
        resources: ProviderResources | None = None,
        account: str | None = None,
    ) -> None:
        self._name = name or self.section
        self._owns_resources = resources is None
        self._resources = SharedResources() if resources is None else resources
        self._account = account
        # V3 keeps its sign-in in its global directory, ``~/.kiro`` unless
        # KIRO_HOME moves it (https://kiro.dev/docs/reference/settings/,
        # "Environment variables"); a named account's is ``~/.kiro-<account>``.
        # Its settings folder marks a directory that holds one.
        self._logins = Logins(Path.home() / ".kiro" / "settings", own_directory=True)
        # Stopped with the provider: a catalog closes providers before the pools
        # their processes run in.
        self._started: set[KiroCLIModel] = set()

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
        """Return ``()``: ``kiro-cli`` does not report the account's rate limits."""
        return ()

    @property
    def logins(self) -> Logins:
        """Return every Kiro account: ``kiro-cli``'s own, and each named one."""
        return self._logins

    @property
    def account(self) -> str | None:
        """Return the named account signed in as; ``None`` for ``kiro-cli``'s own."""
        return self._account

    @property
    def kiro_home(self) -> Path:
        """Return the account's Kiro directory: ``~/.kiro``, or ``~/.kiro-<account>``."""
        return kiro_login.home(self._account)

    @property
    def signed_in(self) -> Path:
        """Return the file holding the account's sign-in.

        Kiro keeps it under the data dir, not ``KIRO_HOME`` (measured on 3.8.2).
        A named account signs in apart, on each host, with
        ``XDG_DATA_HOME=~/.kiro-<account>/.local/share KIRO_HOME=~/.kiro-<account>
        kiro-cli login``; a copied file shares one refresh token, which rotation
        can void.
        """
        return kiro_login.signed_in(self._account)

    def __getitem__(self, model: str) -> KiroCLIModel:
        capability, settings = self.models().resolve(model)
        return KiroCLIModel(provider=self, capability=capability, settings=settings)

    def __iter__(self) -> Iterator[str]:
        return iter(self.models())

    async def login(self, *, headless: bool = False) -> None:
        """Sign in through Kiro's own login in this account's store.

        Args:
          headless: Print the sign-in address instead of opening a browser.

        """
        await kiro_login.sign_in(self._account, headless=headless)

    @override
    async def aclose(self) -> None:
        for model in tuple(self._started):
            await model.aclose()
        if self._owns_resources:
            await self._resources.aclose()

    def started(self, model: KiroCLIModel) -> None:
        """Remember ``model``, which started a ``kiro-cli`` this provider stops."""
        self._started.add(model)


class KiroCLIModel(AsyncResource):
    """One model, reached through one running ``kiro-cli`` at a time."""

    respawn_turns: ClassVar[int] = 100
    """Turns one ``kiro-cli`` serves before a fresh one replaces it."""

    respawn_fraction: ClassVar[float] = 0.5
    """Share of the window a conversation may fill before it is replaced."""

    quiet_sec: ClassVar[float] = 600.0
    """How long ``kiro-cli`` may say nothing before the turn counts as dropped."""

    def __init__(
        self,
        *,
        provider: KiroCLI,
        capability: ModelCapability,
        settings: ModelSettings,
    ) -> None:
        self._provider = provider
        self._capability = capability
        self._settings = settings
        self._mount: ToolMount | None = None
        self._kiro: _Kiro | None = None

    @property
    def provider(self) -> KiroCLI:
        """Return the provider serving this model."""
        return self._provider

    @property
    def capability(self) -> ModelCapability:
        """Return every setting this model offers."""
        return self._capability

    @property
    def settings(self) -> ModelSettings:
        """Return the settings chosen."""
        return self._settings

    @settings.setter
    def settings(self, settings: ModelSettings) -> None:
        """Choose ``settings``; raise unless the capability offers each choice."""
        self._capability.check(settings)
        self._settings = settings

    @override
    async def aclose(self) -> None:
        await self._stop()
        mount, self._mount = self._mount, None
        if mount is not None:
            await self.provider.resources.tool_server.unmount(mount)

    async def count(self, request: Request) -> int:
        """Return an estimate of the tokens ``request`` would send; Kiro cannot count.

        Args:
          request: What the model would be asked.

        Returns:
          tokens: The system prompt and conversation's estimated token count.

        """
        text = "\n\n".join(
            (
                *request.system,
                *transcript(
                    request.records,
                    cli="kiro-cli",  # pragma: no mutate[case-insensitive] -- Only its length feeds the estimate.
                ),
            ),
        )
        return int(len(text) / self.capability.approx_chars_per_token)

    def attachment_tokens(self, attachment: Attachment) -> int:
        """Return the tokens of the line naming ``attachment``: text alone is sent."""
        line = attachment_line(attachment, cli="kiro-cli")
        return int(len(line) / self.capability.approx_chars_per_token)

    async def stream(self, request: Request) -> AsyncIterator[TextChunk | Response]:
        """Yield the reply as it is written, then the finished ``Response``.

        Paced by the Kiro login it bills. Never started again, for the process
        holds the turn.

        Args:
          request: What the model is asked.

        Yields:
          event: Each ``TextChunk`` as the model writes it, then one ``Response``.

        """
        key = account_key(
            self.provider.section,
            model=self.capability.model_id,
            account=self.provider.account or "default",
        )
        async for event in retried(
            partial(self._stream, request),
            gate=self.provider.resources.gate,
            key=key,
            retries=0,
            recheck_quota=request.recheck_quota,
        ):
            yield event

    async def _stream(self, request: Request) -> AsyncIterator[TextChunk | Response]:
        """Yield one turn of ``kiro-cli``'s, unpaced."""
        records = tuple(request.records)
        mount = await self._mounted()
        mount.offer(request.tools)
        # A process serves one system prompt, one tool set, one model and effort.
        started_with = (
            *request.system,
            tool_digest(request.tools),
            self._model_id(),
            self.settings.thinking_effort,
        )
        turn = _Turn()
        try:
            session = self._kiro
            added = (
                session.unseen(records, started_with=started_with)
                if session is not None
                else None
            )
            # Read before answering, which empties it: answered calls continue
            # the prompt in flight, and a new prompt would start another.
            continuing = session is not None and bool(session.held)
            if (
                session is None
                or added is None
                or (not continuing and self._worn(session))
            ):
                session = await self._start(request, started_with=started_with)
            elif continuing:
                session.pending = (
                    *session.pending,
                    *await answer_held(
                        added,
                        held=session.held,
                        mount=mount,
                        cli="kiro-cli",
                    ),
                )
            else:
                await session.prompt(
                    "\n\n".join(
                        line
                        for record in (*session.pending, *added)
                        if (line := prompt_line(record, cli="kiro-cli"))
                    ),
                )
                session.pending = ()
            async for chunk in session.read(turn, mount=mount):
                yield chunk
            response = turn.response(capability=self.capability)
        except BaseException:
            # The process is mid-turn, so its conversation no longer matches.
            await self._stop()
            raise
        session.saw(
            records,
            response=response,
            context_tokens=await self.count(request),
        )
        yield response

    def _model_id(self) -> str:
        return self.capability.wire_model_id or self.capability.model_id

    async def _mounted(self) -> ToolMount:
        if self._mount is None:
            self._mount = await self.provider.resources.tool_server.mount()
        return self._mount

    async def _start(self, request: Request, *, started_with: tuple[str, ...]) -> _Kiro:
        """Start a fresh ``kiro-cli`` in a home of its own; tell it the conversation."""
        await self._stop()
        mount = await self._mounted()
        home = Path(tempfile.mkdtemp(prefix="sagent-kiro-"))
        await asyncio.to_thread(
            _furnish,
            home,
            system=request.system,
            url=mount.url,
            kiro_home=self.provider.kiro_home,
            signed_in=self.provider.signed_in,
        )
        # An API key would bill the key's account, not the login asked for.
        env = {k: v for k, v in os.environ.items() if k != "KIRO_API_KEY"}
        # Set, not inherited: an inherited KIRO_HOME or data dir would be another
        # account's. The runtime is shared and warmed by ``kiro_warm`` beforehand.
        env |= {
            "HOME": str(home),
            "USERPROFILE": str(home),
            "KIRO_HOME": str(home / ".kiro"),
            "KIRO_RUNTIME_DIR": str(cache_dir() / "kiro-cli"),
            **relocated_base_dir_variables(home),
        }
        pool = self.provider.resources.process_pool("kiro-cli")
        process = await pool.acquire(
            self.command(home / "workdir"),
            env=env,
            prestart=False,
        )
        self._kiro = _Kiro(
            process,
            home=home,
            started_with=started_with,
            quiet_sec=self.quiet_sec,
        )
        self.provider.started(self)
        await self._kiro.open(cwd=home / "workdir", model=self._model_id())
        await self._kiro.prompt(
            "\n\n".join(transcript(request.records, cli="kiro-cli")),
        )
        return self._kiro

    def command(self, workdir: Path) -> list[str]:
        """Return the command line that starts ``kiro-cli acp`` in ``workdir``.

        Args:
          workdir: Where it starts; it reads a workspace's agents from there.

        Returns:
          argv: The command, on the V3 engine: ``--agent`` and ``--model`` are V2's.

        """
        return [
            "/bin/sh",
            "-c",
            'cd "$0" && exec "$@"',
            str(workdir),
            "kiro-cli",
            "acp",
            "--agent-engine=v3",
        ]

    async def _stop(self) -> None:
        session, self._kiro = self._kiro, None
        if self._mount is not None:
            self._mount.cancel()
        if session is not None:
            await session.cancel()
            session.close()
            await self.provider.resources.process_pool("kiro-cli").release(
                session.process,
            )
            await asyncio.to_thread(shutil.rmtree, session.home, ignore_errors=True)

    # A long-lived ``kiro-cli`` accretes state of its own; a fresh one between
    # turns, told the conversation, starts clean before its window fills.
    def _worn(self, session: _Kiro) -> bool:
        """Whether ``session`` has served enough turns, or context, to retire."""
        window = self.capability.limits.max_request_tokens
        return (
            session.seen.turns >= self.respawn_turns
            or session.seen.context_tokens > window * self.respawn_fraction
        )


class _Kiro:
    """One running ``kiro-cli acp``, its home, its session, and what it has heard."""

    def __init__(
        self,
        process: Process,
        *,
        home: Path,
        started_with: tuple[str, ...],
        quiet_sec: float,
    ) -> None:
        self.process = process
        self.home = home
        self.started_with = started_with
        self.session_id = ""  # pragma: no mutate[truthiness] -- Only truth is read.
        self.served = ""
        """The model Kiro last said the session runs, as it names it."""

        self._quiet_sec = quiet_sec
        self._seen: Seen | None = None
        self.pending: tuple[SessionRecord, ...] = ()
        self._line: asyncio.Task[bytes] | None = None
        self._call: asyncio.Task[ToolCall] | None = None
        # ``initialize`` and ``session/new`` are requests 1 and 2.
        self._asked = 2
        # pragma: no mutate[truthiness] start -- Only truth is read.
        self._prompt_id: int | None = None
        self._expecting = False
        # pragma: no mutate end
        self._reported: dict[str, int] = {}

    @property
    def seen(self) -> Seen:
        """Return what this process has heard and said, as of its last reply."""
        # A process that never replied is stopped, so none is asked this.
        assert isinstance(self._seen, Seen)
        return self._seen

    @property
    def held(self) -> tuple[ToolCall, ...]:
        """Return the calls its last reply made, which wait for results."""
        return self.seen.held

    def unseen(
        self,
        records: Sequence[SessionRecord],
        *,
        started_with: tuple[str, ...],
    ) -> Sequence[SessionRecord] | None:
        """Return what ``records`` adds for this process; ``None`` if it cannot take it.

        Args:
          records: The whole conversation the next turn answers.
          started_with: What a process for that turn would be started with.

        Returns:
          unseen: The records this process has not seen, or ``None``.

        """
        if started_with != self.started_with:
            return None
        added = unseen(records, seen=self.seen)
        if added is None and self.pending and tuple(records) == self.seen.records:
            return list[SessionRecord]()
        return added

    async def open(self, *, cwd: Path, model: str) -> None:
        """Initialize the connection and open the session our agent runs in.

        Args:
          cwd: The session's working directory.
          model: The model's id, as Kiro names it.

        """
        _ = await self._result(
            "initialize",
            {"protocolVersion": 1, "clientCapabilities": {}},
            asked=1,
        )
        # Our server is the agent's own, in its file; a session's ``mcpServers``
        # would be a second. No effort is sent: Kiro offers Ergo none.
        session = await self._result(
            "session/new",
            {
                "cwd": str(cwd),
                "mcpServers": [],
                "_meta": {"kiro": {"modeId": "sagent", "modelId": model}},
            },
            asked=2,
        )
        self.session_id = str(session.get("sessionId") or "")
        if not self.session_id:
            raise DisconnectedError("kiro-cli returned no sessionId.")

    async def prompt(self, text: str) -> None:
        """Start a turn.

        Args:
          text: What the user line says.

        """
        self._asked += 1
        self._prompt_id = self._asked
        await self._send(
            {
                "jsonrpc": "2.0",
                "id": self._asked,
                "method": "session/prompt",
                "params": {
                    "sessionId": self.session_id,
                    "prompt": [{"type": "text", "text": text}],
                },
            },
        )

    async def read(self, turn: _Turn, *, mount: ToolMount) -> AsyncIterator[TextChunk]:
        """Collect ``turn`` until the prompt is answered or the model calls our tools.

        Args:
          turn: Collects the reply.
          mount: Where the model's calls of our tools arrive.

        Yields:
          chunk: Each piece of text, as the model writes it.

        Raises:
          DisconnectedError: ``kiro-cli`` exited, or went quiet too long.
          RateLimitedError: Kiro was throttled.
          AuthError: Kiro holds no login it can use.
          RefusedError: The model refused.

        """
        while True:
            message = await self._next(mount)
            if not isinstance(message, ToolCall) and (
                failure := _agent_failure(message)
            ):
                raise failure
            if isinstance(message, ToolCall):
                # It now waits on the held call, which the caller runs.
                turn.calls.append(message)
                turn.served = self.served
                return
            if "method" in message and "id" in message:
                await self._respond(message)
                continue
            if self._prompt_id is not None and message.get("id") == self._prompt_id:
                self._settled(message, turn=turn)
                return
            method = message.get("method")
            if method == "_kiro/error/rate_limit":
                said = _object(message.get("params")).get("message")
                raise RateLimitedError(
                    str(
                        said
                        or "kiro-cli was throttled",  # pragma: no mutate[diagnostic-text] -- Only a person reads it.
                    ),
                )
            if method == "session/update":
                update = _object(_object(message.get("params")).get("update"))
                chunk = self._update(update, turn=turn)
                if chunk is not None:
                    yield chunk

    def saw(
        self,
        records: Sequence[SessionRecord],
        *,
        response: Response,
        context_tokens: int,
    ) -> None:
        """Record that this process heard ``records`` and replied ``response``.

        Args:
          records: The conversation it was asked to answer.
          response: Its reply, which may stop at calls.
          context_tokens: About how many tokens that conversation fills.

        """
        self._seen = heard(
            self._seen,
            records,
            response=response,
            context_tokens=context_tokens,
        )

    async def cancel(self) -> None:
        """Cancel the turn in flight, if any; a process already gone is let be."""
        if not self.session_id:
            return
        stdin = self.process.stdin
        # The pool starts every process with pipes.
        assert isinstance(stdin, asyncio.StreamWriter)
        cancel = {
            "jsonrpc": "2.0",
            "method": "session/cancel",
            "params": {"sessionId": self.session_id},
        }
        with contextlib.suppress(BrokenPipeError, ConnectionResetError):
            stdin.write(json_dumps(cancel).encode() + b"\n")
            await stdin.drain()

    def close(self) -> None:
        """Stop waiting on the process and on our server."""
        for task in (self._line, self._call):
            if task is not None:
                task.cancel()

    def _settled(self, message: Mapping[str, object], *, turn: _Turn) -> None:
        """Take the prompt's answer: the turn's end, its usage, or its failure."""
        self._prompt_id = None
        reported = self._reported
        self._reported = {}
        if "error" in message:
            raise _failure(_object(message["error"]))
        if _object(message.get("result")).get("stopReason") == "refusal":
            raise RefusedError("kiro-cli: the model refused")
        turn.tokens = TokenCount(
            request=reported.get("request", 0),
            response=reported.get("response", 0),
            cache_read=reported.get("cache_read", 0),
        )
        turn.unreported = tuple(m for m in _METERS.values() if m not in reported)
        turn.served = self.served

    def _update(self, update: Mapping[str, object], *, turn: _Turn) -> TextChunk | None:
        """Take one ``session/update``; return the text it adds, if any."""
        kind = update.get("sessionUpdate")
        if kind == "agent_message_chunk":
            content = _object(update.get("content"))
            text = (
                str(content.get("text") or "") if content.get("type") == "text" else ""
            )
            if text:
                turn.text.append(text)
                return TextChunk(text=text)
        # Only our tools are offered: a call of one is a call our server will hold.
        elif kind == "tool_call":
            self._expecting = True
        elif kind == "config_option_update":
            self._served(update)
        elif kind == "session_info_update":
            self._usage(_object(_object(update.get("_meta")).get("kiro")))
        return None

    def _served(self, update: Mapping[str, object]) -> None:
        """Take the model a ``config_option_update`` lists as current."""
        options = from_plain(
            update.get("configOptions"),
            list[dict[str, object]],
            default=[],
        )
        model = next(
            (o for o in options if o.get("id") == "model"),
            dict[str, object](),
        )
        self.served = str(model.get("currentValue") or "") or self.served

    # Unverified: the field names of a ``turn_completion``'s summaries, which the
    # V3 ACP migration guide (https://kiro.dev/docs/cli/v3/acp-migration/,
    # "Handle session updates") names but does not spell; check them against a
    # real ``kiro-cli acp``. A meter none reports stays unknown, never zero.
    def _usage(self, meta: Mapping[str, object]) -> None:
        """Add a ``turn_completion``'s token counts to the prompt's."""
        if meta.get("kind") != "turn_completion":
            return
        for summary in from_plain(
            meta.get("promptTurnSummaries"),
            list[dict[str, object]],
            default=[],
        ):
            for name, meter in _METERS.items():
                value = summary.get(name)
                if isinstance(value, int):
                    self._reported[meter] = self._reported.get(meter, 0) + value

    async def _respond(self, message: Mapping[str, object]) -> None:
        """Answer a request ``kiro-cli`` makes of us, so it never waits on one."""
        method = str(message.get("method"))
        if method == "session/request_permission":
            options = from_plain(
                _object(message.get("params")).get("options"),
                list[dict[str, object]],
                default=[],
            )
            # The agent's permissions allow our tools; this is a backstop.
            chosen = next(
                (o.get("optionId") for o in options if o.get("kind") == "allow_once"),
                None,
            )
            outcome: dict[str, object] = (
                {"outcome": "selected", "optionId": chosen}
                if chosen is not None
                else {"outcome": "cancelled"}
            )
            reply: dict[str, object] = {"result": {"outcome": outcome}}
        else:
            reply = {
                "error": {"code": -32_601, "message": f"{method} is not supported"},
            }
        await self._send({"jsonrpc": "2.0", "id": message.get("id"), **reply})

    async def _send(self, message: Mapping[str, object]) -> None:
        stdin = self.process.stdin
        assert isinstance(stdin, asyncio.StreamWriter)
        try:
            stdin.write(json_dumps(message).encode() + b"\n")
            await stdin.drain()
        except (BrokenPipeError, ConnectionResetError):
            pass
        else:
            return
        # A failed drain cannot tell whether kiro-cli received the message.
        said = await cli_exit_message(
            "kiro-cli stdin write failed",
            process=self.process,
        )
        raise RuntimeError(said)

    async def _result(
        self,
        method: str,
        params: Mapping[str, object],
        *,
        asked: int,
    ) -> dict[str, object]:
        """Ask ``method`` as request ``asked``; return its result."""
        await self._send(
            {"jsonrpc": "2.0", "id": asked, "method": method, "params": params},
        )
        stdout = self.process.stdout
        assert isinstance(stdout, asyncio.StreamReader)
        async with asyncio.timeout(_ACP_SEC):
            # Its notes come between: the agent's failure and the model served
            # arrive before the answer to ``asked`` (measured on 3.8.2).
            while line := await stdout.readline():
                message = _line_object(line)
                if failure := _agent_failure(message):
                    raise failure
                update = _object(_object(message.get("params")).get("update"))
                if update.get("sessionUpdate") == "config_option_update":
                    self._served(update)
                if message.get("id") != asked:
                    continue
                if "error" in message:
                    raise _failure(_object(message["error"]))
                return _object(message.get("result"))
        said = await cli_exit_message(
            f"kiro-cli stdout closed before it answered {method}",
            process=self.process,
        )
        raise DisconnectedError(said)

    async def _next(self, mount: ToolMount) -> dict[str, object] | ToolCall:
        """Return the next message from ``kiro-cli``, or a call that reached our server."""
        stdout = self.process.stdout
        assert isinstance(stdout, asyncio.StreamReader)
        # Kept across calls: a read cancelled midway could drop part of a line.
        if self._line is None:
            self._line = asyncio.ensure_future(stdout.readline())
        waiting: set[asyncio.Future[bytes] | asyncio.Future[ToolCall]] = {self._line}
        if self._expecting:
            if self._call is None:
                self._call = asyncio.ensure_future(mount.called())
            waiting.add(self._call)
        # A model that goes quiet this long has dropped the turn.
        done, _ = await asyncio.wait(
            waiting,
            timeout=self._quiet_sec,
            return_when=asyncio.FIRST_COMPLETED,
        )
        if not done:
            raise DisconnectedError(
                f"kiro-cli went quiet for {self._quiet_sec:g} seconds",
            )
        if self._line not in done and self._call is not None:
            call, self._call = self._call.result(), None
            self._expecting = (
                False  # pragma: no mutate[truthiness] -- Only truth is read.
            )
            return call
        raw, self._line = self._line.result(), None
        if not raw:
            said = await cli_exit_message(
                "kiro-cli stdout closed before its answer",
                process=self.process,
            )
            raise DisconnectedError(said)
        return _line_object(raw)


_METERS: Final = {
    "inputTokens": "request",
    "outputTokens": "response",
    "cacheReadInputTokens": "cache_read",
}
"""Each usage field a turn's summary may carry, and the meter it counts."""

_ACP_SEC: Final = 60.0
"""How long ``kiro-cli`` may take to answer ``initialize`` or ``session/new``."""


@dataclass(slots=True, kw_only=True)
class _Turn:
    """One stream's share of a turn: its words, calls, and usage once it ends."""

    text: list[str] = field(default_factory=list[str])
    calls: list[ToolCall] = field(default_factory=list[ToolCall])
    tokens: TokenCount = field(default_factory=TokenCount)
    unreported: tuple[str, ...] = tuple(_METERS.values())
    """Meters no summary reported; all of them until the prompt is answered."""

    served: str = ""

    def response(self, *, capability: ModelCapability) -> Response:
        """Return this stream's reply, costed.

        Args:
          capability: The model replying, whose prices cost the reply.

        Returns:
          response: The text and calls, their tokens and cost, and the model served.

        """
        records: list[AssistantMessage | ToolCall] = []
        if self.text:
            records.append(AssistantMessage(content="".join(self.text)))
        records.extend(self.calls)
        return Response(
            records=tuple(records),
            tokens=self.tokens,
            spend=capability.prices[
                "auto",
                self.tokens.prompt,
                datetime.now(UTC).date(),
            ]
            * self.tokens,
            stop_reason="tool_use" if self.calls else "end_turn",
            model=self.served,
            unreported=self.unreported,
        )


def _furnish(
    home: Path,
    *,
    system: Sequence[str],
    url: str,
    kiro_home: Path,
    signed_in: Path,
) -> None:
    """Lay out a home for ``kiro-cli``: our agent, its settings, and the login."""
    (home / "workdir").mkdir(mode=0o700)
    agents = home / ".kiro" / "agents"
    agents.mkdir(parents=True, mode=0o700)
    agent = {
        "name": "sagent",
        "description": "Answers as sagent asks, with sagent's tools.",
        "tools": ["@sagent"],
        "includeMcpJson": False,
        "includePowers": False,
        # No ``requestTimeout``: kiro-cli 3.8.2 lists it in ``ignoredFields``
        # for http and stdio servers alike (bench-wiring/acp-agent-md{2,3,4}).
        "mcpServers": {"sagent": {"type": "http", "url": url}},
        # Our tools ask for no approval; the caller already decided.
        "permissions": {
            "rules": [{"capability": "mcp", "match": ["sagent/*"], "effect": "allow"}],
        },
    }
    # One Markdown agent, its front matter (JSON is YAML) the config and its body
    # the prompt. Kiro 3.8.2 refuses an absolute ``file://`` prompt, and reads
    # every ``.md`` beside an agent as an agent of its own.
    prompt = "\n\n".join(part for part in system if part)
    (agents / "sagent.md").write_text(f"---\n{json_dumps(agent)}\n---\n\n{prompt}\n")
    settings = home / ".kiro" / "settings"
    settings.mkdir(mode=0o700)
    (settings / "cli.json").write_text(
        json_dumps(
            {
                "chat.defaultAgent": "sagent",
                "chat.disableInheritingDefaultResources": True,
                "chat.enableKnowledge": False,
                "chat.enableCodeIntelligence": False,
                "chat.disableAutoCompaction": True,
                "telemetry.enabled": False,
                # Content collection is opt-out (kiro.dev/docs/reference/settings,
                # "Telemetry and privacy"); off, the session reports it disabled.
                "codeWhisperer.shareCodeWhispererContentWithAWS": False,
            },
        ),
    )
    # The account's state, but not its own agents and settings, so ours stay the
    # only ones; nor its sign-in's data dir, linked apart below.
    if kiro_home.is_dir():
        for kept in kiro_home.iterdir():
            if kept.name not in {"agents", "settings", "xdg-data"}:
                (home / ".kiro" / kept.name).symlink_to(kept)
    # The sign-in alone, where the relocated data home (``relocated_base_dir_variables``)
    # puts it; the runtime beside it is shared through KIRO_RUNTIME_DIR.
    if signed_in.exists():
        linked = home / ".local" / "share" / "kiro-cli" / signed_in.name
        linked.parent.mkdir(parents=True)
        linked.symlink_to(signed_in)


def _failure(error: Mapping[str, object]) -> Exception:
    """Return the exception a JSON-RPC error from ``kiro-cli`` means."""
    message = str(error.get("message") or "kiro-cli failed")
    # Unverified on ACP: where Kiro puts the classification its stream-json
    # ``runError`` carries (https://kiro.dev/docs/cli/headless/, "Error records").
    data = {**error, **_object(error.get("data"))}
    if (
        data.get("errorType") == "ThrottlingException"
        or data.get("retryErrorType") == "THROTTLING"
    ):
        return RateLimitedError(message)
    lowered = message.casefold()
    if "authenticat" in lowered or "sign in" in lowered or "log in" in lowered:
        return AuthError(f"{message}; run kiro-cli login")
    return RuntimeError(f"kiro-cli: {message}")


def _agent_failure(message: Mapping[str, object]) -> RuntimeError | None:
    """Return the failure a note of Kiro's means when our agent did not load."""
    params = _object(message.get("params"))
    method = message.get("method")
    if method == "_kiro/customAgent/config_error":
        said = params.get("error")
    elif method == "_kiro/customAgent/not_found":
        said = f"fell back to {params.get('fallbackAgent')}"
    else:
        return None
    # Kiro would run its own agent, with its own tools, in ours' place.
    return RuntimeError(f"kiro-cli: our agent did not load: {said}")


def _line_object(line: bytes) -> dict[str, object]:
    """Return one line as JSON; a line that is no JSON object, as a warning, is ``{}``."""
    try:
        return json_loads(line, dict[str, object])
    except ValueError:
        return {}


def _object(value: object) -> dict[str, object]:
    try:
        return from_plain(value, dict[str, object])
    except ReadError:
        return {}
