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

from dataclasses import dataclass
from typing import TYPE_CHECKING

import hashlib

from treekle import json_dumps, mutable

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


if TYPE_CHECKING:
    from collections.abc import Sequence

    from sagent.journal.types import Attachment
    from sagent.model.types import Response
    from sagent.providers.types import ToolMount
    from sagent.tools.types import Tool


__all__ = [
    "Seen",
    "answer_held",
    "attachment_line",
    "heard",
    "prompt_line",
    "tool_digest",
    "transcript",
    "unseen",
]


@dataclass(frozen=True, slots=True, kw_only=True)
class Seen:
    """What one running CLI has heard and said, as of its last reply."""

    records: tuple[SessionRecord, ...]
    held: tuple[ToolCall, ...]
    """The calls the last reply made, which wait for results."""

    turns: int
    """Turns it finished."""

    context_tokens: int
    """About how many tokens the conversation it holds fills."""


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
    messages. Anything else needs a process that hears it all anew.

    Args:
      records: The whole conversation the next turn answers.
      seen: What the running CLI has heard.

    Returns:
      unseen: The records it has not heard, or ``None``.

    """
    if tuple(records[: len(seen.records)]) != seen.records:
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


def _note(record: SessionRecord) -> str:
    """Return a note's reminder; ``""`` for a record that is no note or says nothing."""
    if isinstance(record, SystemMessage) and record.content is not None:
        return f"<system-reminder>\n{record.content}\n</system-reminder>"
    if isinstance(record, SessionContext) and record.text():
        return f"<system-reminder>\n{record.text()}\n</system-reminder>"
    return ""
