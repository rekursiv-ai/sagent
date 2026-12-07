"""What a model is asked, and how it answers.

The ``Model`` that answers lives in ``providers.types``, beside the provider
serving it.

Typical usage example:

  request = Request(system=("Be terse.",), records=tuple(context), tools=tools)
  async for event in model.stream(request):
      if isinstance(event, TextChunk):
          print(event.text, end="")
      elif isinstance(event, Response):
          session.append(*event.records)
      # A ``CallChunk`` is a call the model finished writing: a preview only.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import TYPE_CHECKING, Literal

import uuid

from treekle import PlainTree

from sagent.journal.types import (
    AssistantMessage,
    RequestMeasurement,
    SessionRecord,
    Thinking,
    ToolCall,
)
from sagent.model.cost import TokenCost, TokenCount
from sagent.tools.types import Tool


if TYPE_CHECKING:
    from sagent.model.capability import ModelLimits


__all__ = ["CallChunk", "Request", "Response", "TextChunk"]


@dataclass(frozen=True, slots=True, kw_only=True)
class Request:
    """Everything one model call reads."""

    system: tuple[str, ...] = ()
    """System prompt blocks, the most stable first, so their cache lasts."""

    records: Sequence[SessionRecord] = ()
    tools: Sequence[Tool] = ()

    allowed: frozenset[str] | None = None
    """The tools the model may call now; ``None`` allows every one offered."""

    max_response_tokens: int = 0
    """The most the reply may hold, as the window leaves room; ``0`` for the model's."""

    retry: bool = True
    """Allow transport retries before the first response event."""

    recheck_quota: bool = False
    """Recheck this account once despite a cached hold, at the user's request."""

    purpose: Literal["main", "compaction"] = "main"
    """Why the call is made: the agent's own turn, or a summary of its context."""

    summarize: bool = False
    """Ask the vendor's API to summarize ``records`` in place of a reply
    (``ModelSettings.compaction == "provider"``); the reply's ``summary`` holds it."""

    compaction: Literal["", "auto", "manual"] = ""
    """What started the compaction this call makes, or, on the first main call
    after one, what started that; ``""`` for neither."""

    session: str = ""
    """The conversation: its root agent's id, the same across compactions and resumes."""

    agent: str = ""
    """The id of the agent asking; a root's is ``session``."""

    parent: str = ""
    """The id of the agent that spawned the one asking; ``""`` for a root."""

    parent_turn: int = 0
    """The parent's ``turn`` when it spawned the one asking."""

    name: str = ""
    """Where the agent asking stands: ``/root``, a child ``/root/<label>``."""

    window: int = 0
    """How many compactions the asking agent's context has had."""

    turn: int = 0
    """How many messages the agent has been sent; a turn is the calls between two."""

    turn_started_ms: int = 0
    """When the turn began, in milliseconds since the epoch; ``0`` before any."""

    step: int = 0
    """How many calls the agent made earlier in this turn."""

    root_prompt: str = ""
    """The ``prompt_id`` of the root's turn that spawned this agent's line; ``""``
    for a root."""

    @property
    def prompt_id(self) -> str:
        """Return the id of the turn this call serves, the same on every resume."""
        return str(uuid.uuid5(uuid.NAMESPACE_URL, f"{self.agent}/{self.turn}"))

    @property
    def call_id(self) -> str:
        """Return the id of this call, its retries alike."""
        return str(
            uuid.uuid5(uuid.NAMESPACE_URL, f"{self.agent}/{self.turn}/{self.step}"),
        )

    def response_tokens(self, limits: ModelLimits) -> int:
        """Return the most the reply may hold: the model's limit, or this, if less."""
        cap, limit = self.max_response_tokens, limits.max_response_tokens
        if cap <= 0:
            return limit
        return min(cap, limit) if limit else cap


@dataclass(frozen=True, slots=True, kw_only=True)
class TextChunk:
    """A few words of the reply, sent as the model writes them."""

    text: str
    thinking: bool = False
    """Whether the words are the model's reasoning, not its reply."""

    record: int = 0
    """The index in ``Response.records`` of the record the words join."""


@dataclass(frozen=True, slots=True, kw_only=True)
class CallChunk:
    """A tool call the model finished writing, sent before the reply ends.

    A preview only: the ``Response`` holds the reply's records, and nothing runs, is
    stored or is billed from this. A viewer shows it the sooner, as when the call goes
    before a long one in the same reply.
    """

    call: ToolCall
    record: int = 0
    """The index in ``Response.records`` of the call."""


@dataclass(frozen=True, slots=True, kw_only=True)
class Response:
    """The finished reply."""

    records: tuple[AssistantMessage | Thinking | ToolCall, ...]
    tokens: TokenCount = field(default_factory=TokenCount)
    spend: TokenCost = field(default_factory=TokenCost)
    stop_reason: str
    """Why the model stopped: ``end_turn``, ``tool_use``, ``max_tokens``, or ``refusal``; another vendor reason as spelled."""

    stop_details: str = ""
    """What the vendor said of the stop, such as a refusal's category and explanation."""

    model: str = ""
    """The model the server says served the reply where the reader captures it;
    ``""`` when unavailable. The model asked for may differ: a router picks its own."""

    unreported: tuple[str, ...] = ()
    """The ``tokens`` meters the provider did not report, as ``TokenCount`` names
    them; each reads ``0`` in ``tokens`` but is unknown, not measured."""

    credits: float | None = None
    """The vendor's credit charge for the reply, where it bills credits instead of
    tokens (Kiro); ``None`` when it named none."""

    measurement: RequestMeasurement | None = field(default=None, compare=False)
    """The exact request's measured prompt, captured by the caller before streaming."""

    summary: Mapping[str, PlainTree] = field(
        default_factory=lambda: MappingProxyType[str, PlainTree]({}),
    )
    """The vendor's summary, as its API returned it, when the request asked to
    ``summarize``; empty otherwise."""
