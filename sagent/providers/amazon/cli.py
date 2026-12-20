"""Amazon's models through ``kiro-cli acp``, billed to the Kiro login it holds.

Each process is one ``kiro-cli acp`` on its V3 engine, speaking JSON-RPC over
stdio, in a home of its own. That home holds a custom agent whose prompt is our
system prompt and whose only tools are our MCP server's, and links the Kiro
login of the account asked for; ``initialize`` pins each tool, which V3 would
otherwise hide behind its on-demand loader. A turn is one ``session/prompt``; its words
arrive as ``session/update`` notes, and the prompt's answer ends it. Kiro announces
each call of the model's reply, and our MCP server holds each one as it arrives;
``stream`` returns the reply's calls as ``ToolCall``s once Kiro notes the reply's
end. The next ``stream`` hands the caller's results to the held calls and the same
prompt goes on. Anything else -- a new system prompt, new tools,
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

from dataclasses import replace
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar, Final, override

import asyncio
import contextlib
import os
import shutil
import tempfile

from treekle import PlainTree, ReadError, from_plain, json_dumps

from sagent.journal.types import ToolCall
from sagent.lib.userdirs import cache_dir, relocated_base_dir_variables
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
    Conversation,
    ConversationModel,
    Turn,
    attachment_line,
    line_object,
    transcript,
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
    from sagent.model.types import Request
    from sagent.providers.types import ProviderResources, ToolMount, UsageWindow


__all__ = ["KiroCLI", "KiroCLIModel"]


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


class KiroCLIModel(ConversationModel[KiroCLI]):
    """One model, reached through one running ``kiro-cli`` at a time."""

    cli: ClassVar[str] = "kiro-cli"

    answer_sec: ClassVar[float] = 180.0
    """How long a turn's first message may take before the account counts as throttled.

    A throttled ``kiro-cli`` answers nothing at all and retries inside itself, so
    only the direct route's 429 names the wait; without this bound the turn sits
    until ``quiet_sec`` and reads as a disconnect.
    """

    @override
    def _turn(self) -> Turn:
        return Turn(unreported=_UNREPORTED)

    @override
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

    @override
    def _model_id(self) -> str:
        return self.capability.wire_model_id or self.capability.model_id

    @override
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
        # account's. The extracted runtime is shared across turns.
        env |= {
            "HOME": str(home),
            "USERPROFILE": str(home),
            "KIRO_HOME": str(home / ".kiro"),
            "KIRO_RUNTIME_DIR": str(cache_dir() / "kiro-cli"),
            # Else each session's first prompt also asks a second model, Kiro's
            # "simple-task", for the session's title (kiro-cli 3.10.0).
            "KIRO_DISABLE_SESSION_TITLE_LLM": "true",
            **relocated_base_dir_variables(home),
        }
        pool = self.provider.resources.process_pool("kiro-cli")
        process = await pool.acquire(
            self.command(home / "workdir"),
            env=env,
            prestart=False,
        )
        session = self._session = _Kiro(
            process,
            home=home,
            started_with=started_with,
            quiet_sec=self.quiet_sec,
            answer_sec=self.answer_sec,
        )
        self.provider.started(self)
        await session.open(
            cwd=home / "workdir",
            model=self._model_id(),
            tools=[tool.name for tool in request.tools],
        )
        await session.prompt("\n\n".join(transcript(request.records, cli="kiro-cli")))
        return session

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

    @override
    async def _stop(self) -> None:
        session, self._session = self._session, None
        if self._mount is not None:
            self._mount.cancel()
        if session is not None:
            await session.cancel()
            session.close()
            await self.provider.resources.process_pool("kiro-cli").release(
                session.process,
            )
            await asyncio.to_thread(shutil.rmtree, session.home, ignore_errors=True)


class _Kiro(Conversation):
    """One running ``kiro-cli acp``, its home, its session, and what it has heard."""

    def __init__(
        self,
        process: Process,
        *,
        home: Path,
        started_with: tuple[str, ...],
        quiet_sec: float,
        answer_sec: float = KiroCLIModel.answer_sec,
    ) -> None:
        super().__init__(
            process,
            home=home,
            cli="kiro-cli",
            started_with=started_with,
            quiet_sec=quiet_sec,
        )
        self._answer_sec = answer_sec
        self.session_id = ""  # pragma: no mutate[truthiness] -- Only truth is read.
        self.served = ""
        """The model Kiro last said the session runs, as it names it."""

        # ``initialize`` and ``session/new`` are requests 1 and 2.
        self._asked = 2
        self._prompt_id: int | None = None
        self._credits: float | None = None

    async def open(self, *, cwd: Path, model: str, tools: Sequence[str]) -> None:
        """Initialize the connection and open the session our agent runs in.

        Args:
          cwd: The session's working directory.
          model: The model's id, as Kiro names it.
          tools: The names of our tools, each offered to the model as it is.

        """
        # V3 defers every MCP tool behind load_resource and tool_call unless its
        # client pins it here; the agent's ``tools`` and cli.json's ``toolSearch``
        # keys leave it deferred (measured on 3.10.0, bench-wiring/kiro-deferred).
        never_defer = [f"{_SERVER}::{name}" for name in tools]
        search = {"toolSearch": {"enabled": False, "neverDefer": never_defer}}
        _ = await self._result(
            "initialize",
            {
                "protocolVersion": 1,
                "clientCapabilities": {"_meta": {"kiro": {"settings": search}}},
            },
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

    @override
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

    @override
    async def read(self, turn: Turn, *, mount: ToolMount) -> AsyncIterator[TextChunk]:
        """Collect ``turn`` until the prompt is answered or a reply that calls our tools ends.

        Kiro announces each call as a ``tool_call`` update while the model's reply
        streams, and runs them all at once; its ``context_usage`` note follows the
        reply's end, every call announced (measured on kiro-cli 3.9.0 and 3.10.0,
        bench-wiring/cli-calls-measure). The calls reach our server in their own
        time; each takes the result ``answer_held`` left for it there.

        Args:
          turn: Collects the reply.
          mount: Unused: Kiro's own stream says what the model called.

        Yields:
          chunk: Each piece of text, as the model writes it.

        Raises:
          DisconnectedError: ``kiro-cli`` exited, or went quiet too long.
          RateLimitedError: Kiro was throttled.
          AuthError: Kiro holds no login it can use.
          RefusedError: The model refused.

        """
        del mount
        first = True
        while True:
            if first:
                try:
                    async with asyncio.timeout(self._answer_sec):
                        message = await self._next()
                except TimeoutError:
                    raise RateLimitedError(
                        f"kiro-cli answered nothing within {self._answer_sec:g}"
                        " seconds; the account may be rate limited.",  # pragma: no mutate[diagnostic-text] -- Only a person reads it.
                    ) from None
                first = False
            else:
                message = await self._next()
            if failure := _agent_failure(message):
                raise failure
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
                if turn.calls and _kiro_kind(update) == "context_usage":
                    # It now waits on the held calls, which the caller runs.
                    turn.served = self.served
                    return

    @override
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

    def _settled(self, message: Mapping[str, object], *, turn: Turn) -> None:
        """Take the prompt's answer: the turn's end, its credit charge, or its failure."""
        self._prompt_id = None
        if "error" in message:
            raise _failure(_object(message["error"]))
        if _object(message.get("result")).get("stopReason") == "refusal":
            raise RefusedError("kiro-cli: the model refused")
        turn.unreported = _UNREPORTED
        turn.credits, self._credits = self._credits, None
        turn.served = self.served

    def _update(self, update: Mapping[str, object], *, turn: Turn) -> TextChunk | None:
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
        elif kind in {"tool_call", "tool_call_update"}:
            _called(update, turn=turn)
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
        """Add a ``turn_completion``'s credit charge to the prompt's."""
        if meta.get("kind") != "turn_completion":
            return
        for summary in from_plain(
            meta.get("promptTurnSummaries"),
            list[dict[str, object]],
            default=[],
        ):
            usage = summary.get("usage")
            if summary.get("unit") != "credit":
                continue
            if isinstance(usage, bool) or not isinstance(usage, (int, float)):
                continue
            self._credits = (self._credits or 0.0) + float(usage)

    async def _respond(self, message: Mapping[str, object]) -> None:
        """Answer a request ``kiro-cli`` makes of us, so it never waits on one."""
        method = str(message.get("method"))
        if method == "session/request_permission":
            options = from_plain(
                _object(message.get("params")).get("options"),
                list[dict[str, object]],
                default=[],
            )
            # The agent's permissions allow our tools; this is a backstop. kiro-cli
            # 3.10's question after 3 failed calls offers "cancel" then
            # "keep-iterating", both allow_once: continue, as kiro-cli headless does.
            chosen = next(
                (
                    o.get("optionId")
                    for o in options
                    if o.get("optionId") == "keep-iterating"
                ),
                None,
            ) or next(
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
                message = line_object(line)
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


_UNREPORTED: Final = ("request", "response", "cache_write", "cache_read")
"""Every token meter Ergo has, as Kiro reports credits and no token counts; its prompt
cache has one write tier (TTL 30 min), so a one-hour write is none, never unknown."""

_ACP_SEC: Final = 60.0
"""How long ``kiro-cli`` may take to answer ``initialize`` or ``session/new``."""

_SERVER: Final = "sagent"
"""The name our agent gives our MCP server, which prefixes each tool Kiro names."""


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
        "tools": [f"@{_SERVER}"],
        "includeMcpJson": False,
        "includePowers": False,
        # No ``requestTimeout``: kiro-cli 3.8.2 lists it in ``ignoredFields``
        # for http and stdio servers alike (bench-wiring/acp-agent-md{2,3,4}).
        "mcpServers": {_SERVER: {"type": "http", "url": url}},
        # Our tools ask for no approval; the caller already decided.
        "permissions": {
            "rules": [
                {"capability": "mcp", "match": [f"{_SERVER}/*"], "effect": "allow"},
            ],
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
    # spellchecker:ignore-next-line
    if "authenticat" in lowered or "sign in" in lowered or "log in" in lowered:
        return AuthError(f"{message}; run `sagent login --provider kiro-cli`")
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


# A ``tool_call`` note announces it; a later ``tool_call_update`` in the same reply
# restates its arguments, which then stand.
def _called(update: Mapping[str, object], *, turn: Turn) -> None:
    """Take a call of our tool that ``update`` announces into ``turn``."""
    call_id = str(update.get("toolCallId") or "")
    arguments = from_plain(update.get("rawInput"), dict[str, PlainTree], default={})
    for at, call in enumerate(turn.calls):
        if call.call_id == call_id:
            if "rawInput" in update:
                turn.calls[at] = replace(call, arguments=arguments)
            return
    title = str(update.get("title") or "")
    ours = f"@{_SERVER}/"
    if (
        update.get("sessionUpdate") == "tool_call"
        and call_id
        and title.startswith(ours)
    ):
        turn.calls.append(
            ToolCall(
                call_id=call_id,
                name=title.removeprefix(ours),
                arguments=arguments,
            ),
        )


def _kiro_kind(update: Mapping[str, object]) -> object:
    """Return the kind of note a ``session_info_update`` is, as Kiro names it."""
    if update.get("sessionUpdate") != "session_info_update":
        return None
    return _object(_object(update.get("_meta")).get("kiro")).get("kind")


def _object(value: object) -> dict[str, object]:
    try:
        return from_plain(value, dict[str, object])
    except ReadError:
        return {}
