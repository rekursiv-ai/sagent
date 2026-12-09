r"""What a CLI provider tells its CLI, and what a running CLI has heard.

A CLI that holds its own conversation hears it once as a transcript, then only
what each turn adds: results of the calls it holds, or, holding none, new user
lines. Anything else needs a fresh process that hears it all anew.

Typical usage example:

  first = "\n\n".join(transcript(request.records, cli="kiro-cli"))
  seen = heard(None, records, response=response, context_tokens=n)
  added = unseen(next_records, seen=seen)       # None: start a fresh process.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import TYPE_CHECKING, ClassVar, override

import asyncio
import hashlib

from treekle import json_dumps, json_loads, mutable

from sagent.journal.types import (
    AgentMessage,
    AssistantMessage,
    ContextClear,
    SessionContext,
    SessionRecord,
    SystemMessage,
    Thinking,
    ToolCall,
    ToolMessage,
    UserMessage,
    labeled_text,
)
from sagent.model.cost import CREDIT_USD, TokenCost, TokenCount
from sagent.model.exceptions import DisconnectedError
from sagent.model.types import Response
from sagent.providers.resources import cli_exit_message
from sagent.types import AsyncResource


if TYPE_CHECKING:
    from asyncio.subprocess import Process
    from collections.abc import AsyncIterator, Sequence
    from pathlib import Path

    from sagent.journal.types import Attachment
    from sagent.model.capability import ModelCapability, ModelSettings
    from sagent.model.types import Request, TextChunk
    from sagent.providers.types import Provider, ToolMount
    from sagent.tools.types import Tool


__all__ = [
    "Conversation",
    "ConversationModel",
    "Seen",
    "Turn",
    "answer_held",
    "attachment_line",
    "heard",
    "line_object",
    "prompt_line",
    "tool_digest",
    "transcript",
    "unseen",
]


@dataclass(frozen=True, slots=True, kw_only=True)
class Seen:
    """What one running CLI has heard and said, as of its last reply."""

    records: tuple[SessionRecord, ...]
    said: int
    """How many of ``records``, at their end, are its last reply."""

    held: tuple[ToolCall, ...]
    """The calls the last reply made, which wait for results."""

    turns: int
    """Turns it finished."""

    context_tokens: int
    """About how many tokens the conversation it holds fills."""


@dataclass(slots=True, kw_only=True)
class Turn:
    """One stream's share of a turn: its words, calls, usage, and model."""

    text: list[str] = field(default_factory=list[str])
    calls: list[ToolCall] = field(default_factory=list[ToolCall])
    tokens: TokenCount = field(default_factory=TokenCount)
    unreported: tuple[str, ...] = ()
    credits: float | None = None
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
            * self.tokens
            + TokenCost(request=(self.credits or 0.0) * CREDIT_USD),
            stop_reason="tool_use" if self.calls else "end_turn",
            model=self.served,
            unreported=self.unreported,
            credits=self.credits,
        )


class Conversation(ABC):
    """One running CLI process and what it has heard.

    Args:
      process: The CLI process, with stdin and stdout pipes.
      home: The process's temporary home.
      cli: The executable's name, used in disconnect errors.
      started_with: The prompt and settings this process alone can continue.
      quiet_sec: How long the CLI may say nothing before it counts as dropped.

    """

    def __init__(
        self,
        process: Process,
        *,
        home: Path,
        cli: str,
        started_with: tuple[str, ...],
        quiet_sec: float,
    ) -> None:
        self.process = process
        self.home = home
        self.started_with = started_with
        self.pending: tuple[SessionRecord, ...] = ()
        self._cli = cli
        self._quiet_sec = quiet_sec
        self._seen: Seen | None = None
        self._line: asyncio.Task[bytes] | None = None
        self._call: asyncio.Task[ToolCall] | None = None
        self._expecting = False

    @property
    def seen(self) -> Seen:
        """Return what this process has heard and said, as of its last reply."""
        assert isinstance(self._seen, Seen)
        return self._seen

    @property
    def held(self) -> tuple[ToolCall, ...]:
        """Return the calls its last reply made, which wait for results."""
        return self.seen.held

    @abstractmethod
    async def prompt(self, text: str) -> None:
        """Start a turn carrying ``text``."""

    @abstractmethod
    def read(self, turn: Turn, *, mount: ToolMount) -> AsyncIterator[TextChunk]:
        """Read the CLI until the turn ends or it calls our tools."""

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
        if (
            added is None
            and self.pending
            and len(records) == len(self.seen.records)
            and _continues(records, seen=self.seen)
        ):
            return list[SessionRecord]()
        return added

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

    @abstractmethod
    async def cancel(self) -> None:
        """Cancel the turn in flight if the CLI has a cancel operation."""

    def close(self) -> None:
        """Stop waiting on the process and on our server."""
        for task in (self._line, self._call):
            if task is not None:
                task.cancel()

    async def _next(self, mount: ToolMount) -> dict[str, object] | ToolCall:
        """Return the next CLI message, or a call that reached our server."""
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
        done, _ = await asyncio.wait(
            waiting,
            timeout=self._quiet_sec,
            return_when=asyncio.FIRST_COMPLETED,
        )
        if not done:
            raise DisconnectedError(
                f"{self._cli} went quiet for {self._quiet_sec:g} seconds",
            )
        if self._line not in done and self._call is not None:
            call, self._call = self._call.result(), None
            self._expecting = False
            return call
        raw, self._line = self._line.result(), None
        if not raw:
            said = await cli_exit_message(
                f"{self._cli} stdout closed before its answer",
                process=self.process,
            )
            raise DisconnectedError(said)
        return line_object(raw)


class ConversationModel[ProviderT: Provider](AsyncResource, ABC):
    """One model that reuses a running CLI only for turns it can continue."""

    cli: ClassVar[str]
    """The executable's name, used in prompts and disconnect errors."""

    respawn_turns: ClassVar[int] = 100
    """Turns one CLI serves before a fresh one replaces it."""

    respawn_fraction: ClassVar[float] = 0.5
    """Share of the window a conversation may fill before it is replaced."""

    quiet_sec: ClassVar[float] = 600.0
    """How long the CLI may say nothing before the turn counts as dropped."""

    def __init__(
        self,
        *,
        provider: ProviderT,
        capability: ModelCapability,
        settings: ModelSettings,
    ) -> None:
        self._provider = provider
        self._capability = capability
        self._settings = settings
        self._mount: ToolMount | None = None
        self._session: Conversation | None = None

    @property
    def provider(self) -> ProviderT:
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

    @abstractmethod
    async def count(self, request: Request) -> int:
        """Return an estimate of the tokens ``request`` would send."""

    async def _stream(self, request: Request) -> AsyncIterator[TextChunk | Response]:
        """Yield one CLI turn, unpaced."""
        records = tuple(request.records)
        mount = await self._mounted()
        mount.offer(request.tools)
        started_with = self._started_with(request)
        turn = self._turn()
        try:
            session = self._session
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
                        cli=self.cli,
                    ),
                )
            else:
                await session.prompt(
                    "\n\n".join(
                        line
                        for record in (*session.pending, *added)
                        if (line := prompt_line(record, cli=self.cli))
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

    def _started_with(self, request: Request) -> tuple[str, ...]:
        """Return the prompt and settings a process can continue."""
        return (
            *request.system,
            tool_digest(request.tools),
            self._model_id(),
            self.settings.thinking_effort,
        )

    def _turn(self) -> Turn:
        """Return an empty accumulator for one stream."""
        return Turn()

    @abstractmethod
    def _model_id(self) -> str:
        """Return the id the CLI takes."""

    async def _mounted(self) -> ToolMount:
        if self._mount is None:
            self._mount = await self.provider.resources.tool_server.mount()
        return self._mount

    @abstractmethod
    async def _start(
        self,
        request: Request,
        *,
        started_with: tuple[str, ...],
    ) -> Conversation:
        """Start a fresh CLI and tell it the conversation."""

    @abstractmethod
    async def _stop(self) -> None:
        """Stop the current CLI and cancel its tool mount."""

    # A long-lived CLI accretes state of its own; a fresh one between turns,
    # told the conversation, starts clean before its window fills.
    def _worn(self, session: Conversation) -> bool:
        """Whether ``session`` has served enough turns, or context, to retire."""
        window = self.capability.limits.max_request_tokens
        return (
            session.seen.turns >= self.respawn_turns
            or session.seen.context_tokens > window * self.respawn_fraction
        )


def heard(
    seen: Seen | None,
    records: Sequence[SessionRecord],
    *,
    response: Response,
    context_tokens: int,
) -> Seen:
    """Return what a CLI has heard once it answered ``records`` with ``response``.

    Args:
      seen: What it had heard before; ``None`` for a fresh process.
      records: The conversation it was asked to answer.
      response: Its reply, which may stop at calls.
      context_tokens: About how many tokens that conversation fills.

    Returns:
      seen: The conversation and reply, the calls held, and the turns finished.

    """
    held = tuple(r for r in response.records if isinstance(r, ToolCall))
    turns = seen.turns if seen is not None else 0
    return Seen(
        records=(*records, *response.records),
        said=len(response.records),
        held=held,
        # A turn that stops at calls goes on in the next stream.
        turns=turns if held else turns + 1,
        context_tokens=context_tokens,
    )


def unseen(
    records: Sequence[SessionRecord],
    *,
    seen: Seen,
) -> list[SessionRecord] | None:
    """Return what ``records`` adds for a CLI that heard ``seen``; ``None`` if it cannot.

    It takes the results of the calls it holds, or, holding none, new user
    messages, after what it heard and its reply as the runtime recorded them.
    Anything else needs a process that hears it all anew.

    Args:
      records: The whole conversation the next turn answers.
      seen: What the running CLI has heard.

    Returns:
      unseen: The records it has not heard, or ``None``.

    """
    if not _continues(records, seen=seen):
        return None
    # Usage and settings records are ours alone; the model never sees them.
    added: list[SessionRecord] = [
        record
        for record in records[len(seen.records) :]
        if isinstance(
            record,
            (
                UserMessage,
                AgentMessage,
                SystemMessage,
                SessionContext,
                AssistantMessage,
                Thinking,
                ToolCall,
                ToolMessage,
                ContextClear,
            ),
        )
    ]
    if seen.held:
        answered = {r.call_id for r in added if isinstance(r, ToolMessage)}
        # A note that arrives with the results waits for the next prompt.
        results = [
            r for r in added if not isinstance(r, (SystemMessage, SessionContext))
        ]
        exact = len(answered) == len(results) and answered == {
            c.call_id for c in seen.held
        }
        return added if exact else None
    if added and all(
        isinstance(r, (UserMessage, AgentMessage, SystemMessage, SessionContext))
        for r in added
    ):
        return added
    return None


async def answer_held(
    results: Sequence[SessionRecord],
    *,
    held: Sequence[ToolCall],
    mount: ToolMount,
    cli: str,
) -> tuple[SessionRecord, ...]:
    """Answer the calls ``held`` with ``results``; never replay a lost call.

    Args:
      results: The results and notes added since the calls were made.
      held: The calls waiting for those results.
      mount: Where those calls wait.
      cli: The CLI's name, used in a failure.

    Returns:
      notes: The notes to prepend to the next prompt.

    Raises:
      RuntimeError: A call is no longer waiting; replaying could repeat its work.

    """
    calls = {call.call_id: call for call in held}
    for result in results:
        if not isinstance(result, ToolMessage):
            continue
        try:
            await mount.answer(calls[result.call_id], result)
        except TimeoutError as exc:
            raise RuntimeError(
                f"{cli} is no longer waiting for {result.call_id};"
                " refusing to replay the turn",  # pragma: no mutate[diagnostic-text] -- Only a person reads it.
            ) from exc
    return tuple(
        result
        for result in results
        if isinstance(result, (SystemMessage, SessionContext))
    )


def transcript(records: Sequence[SessionRecord], *, cli: str) -> list[str]:
    """Return ``records`` as the lines a fresh ``cli`` reads the conversation from.

    Args:
      records: The conversation.
      cli: The CLI's name, which says it cannot send what an attachment holds.

    Returns:
      lines: One per record that says anything, labeled by who said it.

    """
    lines: list[str] = []
    for record in records:
        match record:
            case ContextClear(summary=str() as summary, history=history):
                lines.append(f"Summary of the conversation so far:\n{summary}")
                lines.extend(transcript(history, cli=cli))
            case ContextClear(history=history):
                lines.extend(transcript(history, cli=cli))
            # Labeled as a running process hears it (``prompt_line``).
            case (
                UserMessage(content=str() as text) | AgentMessage(content=str() as text)
            ) if text:
                lines.append(f"User: {prompt_line(record, cli=cli)}")
            case SystemMessage() | SessionContext():
                if note := _note(record):
                    lines.append(note)
            case AssistantMessage(content=str() as text) if text:
                lines.append(f"Assistant: {text}")
            case ToolCall(call_id=call_id, name=name, arguments=arguments):
                # The id pairs the call with the result line that names it.
                lines.append(
                    f"Assistant called {name} as {call_id}: {json_dumps(mutable(arguments))}",
                )
            case ToolMessage():
                lines.append(f"{record.call_id} returned: {record.text()}")
            case _:
                continue
    return lines


def prompt_line(record: SessionRecord, *, cli: str) -> str:
    """Return what a new prompt to ``cli`` carries for ``record``: words, or a reminder.

    Args:
      record: One record the running CLI has not heard.
      cli: The CLI's name, which says it cannot send what an attachment holds.

    Returns:
      line: The labeled words and each attachment named, a reminder for a note,
        or ``""`` for a record that says nothing.

    """
    if isinstance(record, UserMessage | AgentMessage):
        return "\n".join(
            [
                labeled_text(record),
                *(attachment_line(a, cli=cli) for a in record.attachments),
            ],
        )
    return _note(record)


def tool_digest(tools: Sequence[Tool]) -> str:
    """Return a digest of ``tools``' names, descriptions, and schemas."""
    offered = [(tool.name, tool.description, mutable(tool.schema)) for tool in tools]
    return hashlib.sha256(json_dumps(offered).encode()).hexdigest()


def attachment_line(attachment: Attachment, *, cli: str) -> str:
    """Return the line that stands for ``attachment`` in what ``cli`` is sent."""
    return f"[an {attachment.mime_descriptor} attachment, which {cli} cannot send]"


def line_object(line: bytes) -> dict[str, object]:
    """Return one JSON object line, or ``{}`` for a warning or other JSON value."""
    try:
        return json_loads(line, dict[str, object])
    except ValueError:
        return {}


def _continues(records: Sequence[SessionRecord], *, seen: Seen) -> bool:
    """Return whether ``records`` begin with what ``seen`` heard, then its reply in place."""
    told = len(seen.records) - seen.said
    reply = records[told : len(seen.records)]
    return (
        tuple(records[:told]) == seen.records[:told]
        and len(reply) == seen.said
        and all(map(_restates, reply, seen.records[told:]))
    )


# The runtime stamps each call it records, may rewrite its arguments or route it to
# another tool under the same id, and digests signed reasoning; the CLI still holds
# the reply it made. An edit of its words, or a call under a new id, is a rewrite.
def _restates(recorded: SessionRecord, said: SessionRecord) -> bool:
    """Return whether ``recorded`` is how the runtime keeps the CLI's ``said``."""
    if isinstance(recorded, ToolCall):
        return isinstance(said, ToolCall) and recorded.call_id == said.call_id
    if isinstance(recorded, AssistantMessage):
        return isinstance(said, AssistantMessage) and recorded.content == said.content
    return (
        isinstance(recorded, Thinking)
        and isinstance(said, Thinking)
        and recorded.content == said.content
    )


def _note(record: SessionRecord) -> str:
    """Return a note's reminder; ``""`` for a record that is no note or says nothing."""
    if isinstance(record, SystemMessage) and record.content is not None:
        return f"<system-reminder>\n{record.content}\n</system-reminder>"
    if isinstance(record, SessionContext) and record.text():
        return f"<system-reminder>\n{record.text()}\n</system-reminder>"
    return ""
