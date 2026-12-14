"""The summary compactor: starts the session over from a summary of it.

The runtime calls :meth:`SummaryCompactor.compact` when it handles a
``SessionCompact``: on ``run``, or on its own before a model call the compactor says
is due. The summary keeps a recent tail verbatim when asked, restores the skills
the window loaded, and lists the jobs still running. It brings back no file the
model read: the model reads again, in one turn, what it still needs, as
``Write`` and ``Edit`` make it.

Two styles: ``summary`` condenses what the model sees, asked as its next
request so the prompt cache serves it; ``session-audit`` reads the whole
session from its journal -- every message the user sent, every reply, a line
per tool call -- and audits it, as the session-audit skill does. :func:`halve`
says how much of an audit too long for one request is summarized first.

Typical usage example:

  async with Agent(model=opus, compactor=SummaryCompactor) as agent:
      await agent.session.compactor.run("keep the API design")

  Agent(model=opus, compactor=partial(SummaryCompactor, keep_recent=6))
"""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass, replace
from functools import partial
from importlib.resources import files
from itertools import accumulate
from typing import TYPE_CHECKING, Literal, cast
from xml.sax.saxutils import escape

import asyncio
import logging
import math
import re

from treekle import PlainTree, from_plain, json_dumps, mutable

from sagent.agent.compaction.boundaries import safe_boundaries
from sagent.agent.compaction.usable import usable
from sagent.journal.types import (
    AgentMessage,
    AssistantMessage,
    Attachment,
    Cancelled,
    ContextCompaction,
    Failed,
    SessionContext,
    Succeeded,
    SystemMessage,
    ToolCall,
    ToolMessage,
    UserMessage,
)
from sagent.model.capability import ThinkingEffort, literal_members
from sagent.model.exceptions import ContextOverflowError, RetryableError
from sagent.model.token_accounting import bound, digest, request_chars
from sagent.model.types import Request, Response
from sagent.runtime import types
from sagent.runtime.context import resolve_context
from sagent.runtime.tape import (
    ContextSplice,
    calls,
    coalesce_roles,
    full_tape_mask,
    sent_records,
    unpaired_call_ids,
    unreadable,
)
from sagent.tools.skill import Skill


if TYPE_CHECKING:
    from collections.abc import Generator, Iterable, Mapping, Sequence

    from sagent.agent.types import Agent
    from sagent.journal.types import SessionRecord
    from sagent.providers.types import Model
    from sagent.runtime.tape import TapeRecord, TapeRef
    from sagent.runtime.types import Job, ModelContextEvent


__all__ = [
    "Style",
    "SummaryCompactor",
    "halve",
    "summary_parts",
    "summary_tokens",
    "text",
]


type Style = Literal["summary", "session-audit"]


logger = logging.getLogger(__name__)


def summary_tokens(
    body: float,
    *,
    max_share: float = 0.10,
    min_share: float = 0.05,
    power: float = 0.25,
    max_context: float = 1e6,
) -> float:
    """Return the room a summary of a ``body``-token context is assumed to need.

    The calculation is::

        S(B) = B · m·(C / clip(B, B₀, C))^p,  B₀ = C·(m / M)^(1/p)

    Clipping caps the share at ``M`` below the knee ``B₀``, floors it at ``m``
    past ``C``, and keeps the base positive. With ``p ≤ 1``, ``S`` never falls
    as ``B`` grows, as :meth:`SummaryCompactor.trigger_tokens` needs.

    Args:
      body: ``B``, the tokens summarized.
      max_share: ``M``, the share's cap.
      min_share: ``m``, the share at ``C`` and its floor past it.
      power: ``p``, how fast the share falls between ``B₀`` and ``C``.
      max_context: ``C``, the context size where the share reaches ``m``.

    Returns:
      tokens: ``S(B)``.

    Raises:
      ValueError: ``0 < m ≤ M`` or ``0 < p ≤ 1`` fails, NaN included.

    """
    if math.isnan(min_share) or min_share <= 0.0:
        raise ValueError(f"min_share must be > 0, got {min_share}.")
    if math.isnan(max_share) or max_share < min_share:
        raise ValueError(f"max_share must be >= min_share, got {max_share}.")
    if math.isnan(power) or power <= 0.0 or power > 1.0:
        raise ValueError(f"power must be in (0, 1], got {power}.")
    # Typeshed types ``float ** float`` as Any; both bases are positive above.
    knee = max_context * cast(float, (min_share / max_share) ** (1 / power))
    clip = min(max_context, max(knee, body))
    return body * min_share * cast(float, (max_context / clip) ** power)


class SummaryCompactor:
    """Starts its agent's session over from a summary of it.

    Args:
      agent: Whose session it compacts.
      prompt: The summary prompt; ``None`` uses ``assets/compactor.md``.
      partial_prompt: The prompt when a tail is kept; ``None`` uses
        ``assets/compactor_partial.md``.
      summary_tokens: ``S(B)``, the room held for the summary of a ``B``-token
        body; see :func:`summary_tokens`. ``B + S(B)`` must never fall as
        ``B`` grows: :meth:`trigger_tokens` bisects it.
      max_attempts: The most calls each summary, audit, or digest makes, as
        :func:`~sagent.agent.compaction.usable.usable` retries; an overflow, or a
        reply cut off before its summary, shortens a summary's prefix.
      keep_recent: Entries kept verbatim beside the summary.
      direction: ``"from"`` keeps the tail after the summary; ``"up_to"``
        keeps the head before it.
      proactive: Whether the continuation tells the model to carry on alone.
      verify_summary: Whether a second call checks the summary and fills gaps.
      model: What writes the summary; ``None`` uses the agent's model.
      effort: Thinking effort for the summary; ``None`` keeps the model's.
      style: ``summary`` condenses the context; ``session-audit`` audits the
        whole session from its journal. Assign ``compactor.style`` to switch.

    Raises:
      ValueError: ``max_attempts`` is below 1.

    """

    def __init__(
        self,
        agent: Agent,
        *,
        prompt: str | None = None,
        partial_prompt: str | None = None,
        summary_tokens: Callable[[float], float] = summary_tokens,
        max_attempts: int = 3,
        keep_recent: int = 0,
        direction: Literal["from", "up_to"] = "from",
        proactive: bool = False,
        verify_summary: bool = False,
        model: Model | None = None,
        effort: ThinkingEffort | None = None,
        style: Style = "summary",
    ) -> None:
        if max_attempts < 1:
            raise ValueError(f"max_attempts must be >= 1, got {max_attempts}.")
        self._agent = agent
        self._prompt = prompt
        self._partial_prompt = partial_prompt
        self._summary_tokens = summary_tokens
        self._max_attempts = max_attempts
        self._keep_recent = keep_recent
        self._direction: Literal["from", "up_to"] = direction
        self._proactive = proactive
        self._verify_summary = verify_summary
        self._model = model
        self._effort: ThinkingEffort | None = effort
        self.style: Style = style
        self._scales: dict[str, float] = {}
        """How many tokens each model counted per one estimated, by its overflows."""

    def should_run(self) -> bool:
        """Return whether the next request nears its token or its byte ceiling.

        Both are of the request as it is sent, without the signed thinking a
        prune or a summary strips. Its tokens, less the system prompt, are the
        measured part plus an estimate of the rest, against
        :meth:`trigger_tokens`. Its bytes are its text, plus its attachments as
        base64 sends them, against ``byte_share`` of the vendor's
        ``max_request_bytes``: images fill that long before they fill a window.
        A summary this provider cannot read makes it due at any size. Which test
        said so is logged, as nothing else records it.

        Returns:
          should: Whether to compact before the next model call.

        """
        held = self._held()
        trigger = self.trigger_tokens()
        if held >= trigger:
            logger.info("compaction due: %d tokens of %.0f", held, trigger)
            return True
        if self._wire_bytes_due():
            logger.info("compaction due: the request nears its byte ceiling")
            return True
        if any(
            unreadable(e, provider=self._agent.model.provider.name)
            for e in self._agent.runtime.tape.context().messages
        ):
            logger.info("compaction due: a summary this provider cannot read")
            return True
        return False

    # The splice that wrote one is left out, so what it replaced shows again.
    def _restored(
        self,
        tape: Sequence[TapeRecord],
        context: Sequence[ModelContextEvent],
    ) -> list[ModelContextEvent]:
        """Return ``context`` with each sealed summary the model cannot read undone."""
        provider = self._agent.model.provider.name
        while sealed := [e for e in context if unreadable(e, provider=provider)]:
            records: list[TapeRecord] = [
                r
                for r in tape
                if not (
                    isinstance(r, ContextSplice)
                    and any(s in r.replacement for s in sealed)
                )
            ]
            if len(records) == len(tape):
                break
            tape = records
            context = resolve_context(tape).messages
        return list(context)

    def _wire_bytes_due(self, *, byte_share: float = 0.8) -> bool:
        """Return whether the next request holds ``byte_share`` of the vendor's ceiling."""
        ceiling = self._agent.model.capability.limits.max_request_bytes
        if ceiling <= 0:
            return False
        request = self._agent.runtime.request(max_response_tokens=0)
        return request_chars(request) >= byte_share * ceiling

    def reply_room(self) -> int:
        """Return the most the next reply may hold, as the window leaves room.

        A vendor that stops a reply at the window needs no cap; one that may
        reject a request gets the remainder after a 5% estimation reserve.

        Returns:
          tokens: The reserved window less the request, at least one; ``0`` uncapped.

        """
        return _room(self._agent.model, self._held() + self._system_tokens())

    def _held(self) -> int:
        """Return the next request's size as it is sent, past its system prompt."""
        request = self._agent.runtime.request(max_response_tokens=0)
        return max(
            0,
            self._request_size(self._agent.model, request) - self._system_tokens(),
        )

    def headroom(self) -> float:
        """Return how far the next request, as it is sent, may grow before it compacts."""
        return self.trigger_tokens() - self._held()

    def trigger_tokens(self) -> float:
        """Return the request size, past the system prompt, at which compaction is due.

        The largest body whose summary call still fits: the body, the system
        prompt, and the summary prompt within the input limit, and with the
        summary's room, :func:`summary_tokens`, within the window's request
        ceiling::

            B* = max{B ∈ ℕ : B + s + p ≤ min(size, R),
                             B + s + p + S(B) ≤ ceiling}

        ``ceiling`` is ``C`` when the vendor stops a reply at its window, and
        95% of ``C`` when a reply is capped for estimation error.

        Returns:
          tokens: ``B*``; infinite for a model with no window.

        """
        return self._room(self._system_tokens() + self._prompt_tokens())

    # Infinite for a model with no window.
    def _room(self, fixed: float) -> float:
        """Return the largest body a summary call holding ``fixed`` more tokens fits."""
        model = self._agent.model
        limits = model.capability.limits
        if limits.max_request_tokens <= 0:
            return math.inf
        size = model.settings.context_size.tokens
        request = min(limits.max_request_tokens, size) - fixed
        # The summary and its reply share the ceiling the next reply is capped by.
        context = _request_ceiling(model) - fixed
        # B + S(B) rises with B, so the bodies that fit are a prefix: count them.
        return float(
            bisect_right(
                range(1, math.floor(min(request, context)) + 1),
                context,
                key=lambda b: b + self._summary_tokens(b),
            ),
        )

    def _system_tokens(self) -> int:
        """Return the system prompt's size in tokens."""
        system = [SystemMessage(content=s) for s in self._agent.runtime.system]
        return _tokens(self._agent.model, system)

    def _prompt_tokens(self) -> int:
        """Return the summary prompt's size in tokens."""
        body = self._body(to_keep=self._keep_recent > 0, direction=self._direction)
        return _tokens(self._agent.model, [UserMessage(content=_summary_prompt(body))])

    async def run(self, instructions: str = "") -> None:
        """Compact the session at the runtime's next safe point, and wait for it.

        Args:
          instructions: What the summary must keep.

        Raises:
          Exception: What the compaction raised, as its ``Failed`` outcome carried it.
          asyncio.CancelledError: The compaction was cancelled.

        """
        match await self._agent.runtime.ask(
            types.SessionCompact(summary_must_keep=instructions),
        ):
            case Failed(exception=exc):
                raise exc
            case Cancelled():
                raise asyncio.CancelledError
            case Succeeded():
                pass

    async def compact(
        self,
        tape: Sequence[TapeRecord],
        context: Sequence[ModelContextEvent],
        model: Model,
        mint_ref: Callable[[], TapeRef],
        custom_instructions: str | None = None,
    ) -> ContextSplice:
        """Return the splice that starts the session over from a summary.

        Args:
          tape: The runtime's tape; the splice masks all of it.
          context: What the model sees now.
          model: The runtime's model, used when the compactor has none.
          mint_ref: Mints the splice's ref.
          custom_instructions: What the summary must keep.

        Returns:
          splice: The summary, the kept tail, and the jobs still running.

        """
        summarizer = self._model if self._model is not None else model
        instructions = custom_instructions or ""
        self._scales.clear()
        context = self._restored(tape, context)
        # What no splice can undo, as after a resume, the journal still holds whole.
        sealed_left = any(
            unreadable(e, provider=self._agent.model.provider.name) for e in context
        )
        with _at_effort(summarizer, self._effort):
            written = None
            # The vendor's summary takes no instructions of ours.
            if (
                not sealed_left
                and self.style == "summary"
                and self._direction == "from"
                and summarizer.settings.compaction == "provider"
                and not instructions.strip()
            ):
                written = await self._provider_summary(
                    summarizer,
                    list(context),
                    keep=self._tail_len(context),
                )
            if written is not None:
                replacement, strategy, reason, kept = written
            elif sealed_left or self.style == "session-audit":
                replacement, strategy, reason, kept = await self._audit(
                    summarizer,
                    list(context),
                    instructions,
                )
            else:
                replacement, strategy, reason, kept = await self._summarize(
                    summarizer,
                    list(context),
                    instructions,
                    keep=self._tail_len(context),
                )
        splice = ContextSplice(
            ref=mint_ref(),
            mask=full_tape_mask(tape),
            insert_after=None,
            replacement=replacement,
            strategy=strategy,
            masked_tokens=self._size(summarizer, context),
            replacement_tokens=self._size(summarizer, replacement),
            summary_fallback_reason=reason,
            entries_kept_verbatim=kept,
            paired_externally=unpaired_call_ids(replacement),
        )
        # The next window's calls measure it exactly; a scale would count it twice.
        self._scales.clear()
        return splice

    # The request is the live one, its system prompt and tools too, so the vendor
    # accepts the thinking in the kept tail as made after its summary.
    async def _provider_summary(
        self,
        model: Model,
        history: list[ModelContextEvent],
        *,
        keep: int,
    ) -> tuple[tuple[ModelContextEvent, ...], str, str, int] | None:
        """Return the new window from the vendor's own summary; ``None`` if it gave none."""
        to_summarize, to_keep = _kept_tail(history, keep)
        # Sent, adjacent user-side messages are one turn, and the thinking after it
        # digests it whole; a cut between them would leave that thinking stale.
        while (
            to_summarize
            and to_keep
            and isinstance(to_summarize[-1], UserMessage | AgentMessage)
            and isinstance(to_keep[0], UserMessage | AgentMessage)
        ):
            to_keep.insert(0, to_summarize.pop())
        if not to_summarize:
            return None
        request = replace(
            self._agent.runtime.request(context=to_summarize, max_response_tokens=0),
            summarize=True,
            purpose="compaction",
        )
        try:
            response = await self._stream(model, request)
        except (ContextOverflowError, RetryableError) as exc:
            logger.warning("the provider's summary failed; writing our own: %s", exc)
            return None
        if response.stop_reason == "refusal":
            logger.warning(
                "the provider's summary was refused (%s); writing our own",
                response.stop_details or "no reason given",
            )
            return None
        if not response.summary:
            logger.warning("the provider returned no summary; writing our own")
            return None
        said = response.summary.get("content")
        summary = ContextCompaction(
            summary=said if isinstance(said, str) and said else None,
            provider=model.provider.name,
            block=response.summary,
            replaces=digest(bound(request).records),
        )
        replacement = self._enrich(coalesce_roles([summary, *to_keep]), history=history)
        return replacement, "provider_summary", "", len(to_keep)

    def _tail_len(self, history: Sequence[ModelContextEvent]) -> int:
        """Return the entries kept: ``keep_recent``, or the user's unanswered turn."""
        if self._direction == "from":
            return max(self._keep_recent, _trailing_user_tail_len(history))
        return self._keep_recent

    async def _summarize(
        self,
        model: Model,
        history: list[ModelContextEvent],
        instructions: str,
        *,
        keep: int,
    ) -> tuple[tuple[ModelContextEvent, ...], str, str, int]:
        """Return the fitted replacement, its strategy, any truncation note, and kept count."""
        direction = self._direction
        to_keep: list[ModelContextEvent] = []
        pending: list[ModelContextEvent] = []
        to_summarize = history
        if direction == "up_to":
            unanswered = _trailing_user_tail_len(history)
            if unanswered:
                to_summarize, pending = _kept_tail(history, unanswered)
        if keep > 0:
            if direction == "from":
                to_summarize, to_keep = _kept_tail(history, keep)
            else:
                to_keep, to_summarize = _kept_head(to_summarize, keep)
            if not to_keep:
                logger.warning(
                    "compaction keep_recent=%d kept no tail: an unanswered tool"
                    " call spans the boundary; summarizing everything.",
                    keep,
                )
        body = self._body(to_keep=bool(to_keep), direction=direction)
        if guidance := instructions.strip():
            body = _append_user_guidance(body, guidance)
        if not to_summarize:
            replacement = self._enrich(
                coalesce_roles([*to_keep, *pending]),
                history=history,
            )
            if not self._fits_replacement(replacement, [*to_keep, *pending]):
                raise ContextOverflowError("no nonempty prefix fits a summary call")
            return (
                replacement,
                "summary_fallback",
                "nothing to summarize",
                len(to_keep) + len(pending),
            )

        replacement, reason = await self._prefixes(
            model,
            to_summarize,
            instruction=_summary_prompt(body),
            render=partial(
                self._render_summary,
                direction=direction,
                to_keep=to_keep,
                pending=pending,
                history=history,
            ),
            fixed=to_keep if direction == "up_to" else (),
            pending=to_keep if direction == "from" else pending,
            force=True,
        )
        kept = len(to_keep) + len(pending)
        logger.info("compacted %d entries, kept %d", len(to_summarize), kept)
        return replacement, "summary", reason, kept

    def _render_summary(
        self,
        summaries: list[UserMessage],
        remaining: list[ModelContextEvent],
        *,
        direction: Literal["from", "up_to"],
        to_keep: list[ModelContextEvent],
        pending: list[ModelContextEvent],
        history: list[ModelContextEvent],
    ) -> tuple[ModelContextEvent, ...]:
        summary = "\n\n".join(s.content or "" for s in summaries)
        replacement = self._resumed(
            summary,
            direction=direction,
            to_keep=[*remaining, *to_keep] if direction == "from" else to_keep,
        )
        if direction == "up_to":
            replacement = coalesce_roles([*replacement, *remaining, *pending])
        return self._enrich(replacement, history=history)

    def _resumed(
        self,
        summary: str,
        *,
        direction: Literal["from", "up_to"],
        to_keep: list[ModelContextEvent],
    ) -> tuple[ModelContextEvent, ...]:
        """Return the new window: ``summary``, told how to resume, beside the kept entries."""
        continuation = _continuation(
            summary,
            recent_preserved=bool(to_keep),
            proactive=self._proactive,
            direction=direction,
        )
        return _beside(continuation, direction=direction, to_keep=to_keep)

    # The journal holds every window, so the audit reads what earlier compactions
    # summarized away; their summaries, and each window's restated start, are left out.
    async def _audit(
        self,
        model: Model,
        history: list[ModelContextEvent],
        instructions: str,
    ) -> tuple[tuple[ModelContextEvent, ...], str, str, int]:
        """Return the new window from an audit of the whole session, and how it went."""
        # A long session's journal takes seconds to read: a worker thread reads it.
        lines = await asyncio.to_thread(_extract, self._agent.session.history())
        _, to_keep = _kept_tail(history, _trailing_user_tail_len(history))
        body = _asset("compactor_session_audit")
        if guidance := instructions.strip():
            body = _append_user_guidance(body, guidance)
        summary = await self._audited(model, lines, body)
        replacement, reason = await self._prefixes(
            model,
            [UserMessage(content=summary)],
            instruction=_summary_prompt(self._body(to_keep=False, direction="from")),
            render=partial(self._render_audit, to_keep=to_keep, history=history),
            pending=to_keep,
        )
        logger.info("audited %d session lines, kept %d", len(lines), len(to_keep))
        return replacement, "session_audit", reason, len(to_keep)

    def _render_audit(
        self,
        summaries: list[UserMessage],
        remaining: list[ModelContextEvent],
        *,
        to_keep: list[ModelContextEvent],
        history: list[ModelContextEvent],
    ) -> tuple[ModelContextEvent, ...]:
        content = "\n\n".join(  # pragma: no mutate -- The separator between audit parts is not part of the summary's contract.
            text(entry) for entry in [*summaries, *remaining]
        )
        replacement = self._resumed(content, direction="from", to_keep=to_keep)
        return self._enrich(replacement, history=history)

    # An audit too long for one request has its older half summarized first, as a
    # compaction would, until the rest fits; each round must shrink it, or it fails.
    async def _audited(self, model: Model, lines: list[str], body: str) -> str:
        """Return the audit of ``lines``, as a summary."""
        per = model.capability.approx_chars_per_token
        budget = self._room((len(_asset("compactor_system")) + len(body)) / per)
        while k := halve([len(line) / per for line in lines], budget=budget):
            older = "\n".join(lines[:k])
            earlier = await self._audit_summary(
                model,
                f"{older}\n\n{_summary_prompt(_asset('compactor'))}",
            )
            shorter: list[str] = [f"[earlier lines, summarized] {earlier}", *lines[k:]]
            if sum(map(len, shorter)) >= sum(map(len, lines)):
                raise ContextOverflowError("The session audit could not be cut to fit.")
            lines = shorter
        joined = "\n".join(lines)
        return await self._audit_summary(
            model,
            f"{body}\n\n<session>\n{joined}\n</session>",
        )

    async def _audit_summary(self, model: Model, content: str) -> str:
        """Return the summary ``content`` asks for, asked as one tool-less message."""
        return await usable(
            partial(self._ask, model, [UserMessage(content=content)]),
            read=_summary,
            attempts=self._max_attempts,
            what="session audit",
        )

    async def _prefixes(
        self,
        model: Model,
        history: list[ModelContextEvent],
        *,
        instruction: str,
        render: Callable[
            [list[UserMessage], list[ModelContextEvent]],
            tuple[ModelContextEvent, ...],
        ],
        fixed: Sequence[ModelContextEvent] = (),
        pending: Sequence[ModelContextEvent] = (),
        force: bool = False,
    ) -> tuple[tuple[ModelContextEvent, ...], str]:
        """Consume fitting prefixes; revisit summaries only after each pass ends."""
        summaries: list[UserMessage] = []
        remaining: list[ModelContextEvent] = list(coalesce_roles(history))
        # Sent apart from what is selected after it, so each retained entry stays the
        # record the instruction counts, and no summary merges into the next turn.
        head = sent_records(
            fixed,
            keep_senders_apart=self._agent.runtime.model.capability.keeps_user_turns_apart,
            provider=model.provider.name,
        )
        pass_size = self._size(model, remaining)
        reason = ""
        while force or not self._fits_replacement(
            render(summaries, remaining),
            pending,
        ):
            if not remaining:
                size = self._size(model, summaries)
                if not summaries or size >= pass_size:
                    raise ContextOverflowError(
                        "the compaction pass did not shrink the context",
                    )
                remaining = list(summaries)
                summaries = []
                pass_size = size
            retained = [*head, *summaries]
            response, summary, taken = await self._prefix_summary(
                model,
                remaining,
                instruction=instruction,
                retained=retained,
            )
            finished = _finished(response)
            if self._verify_summary:
                try:
                    summary, finished = await self._verify(
                        model,
                        remaining[:taken],
                        _reply(response),
                        summary=summary,
                        finished=finished,
                        retained=retained,
                    )
                except Exception as exc:  # noqa: BLE001 -- The usable first summary stands if verification fails.
                    logger.warning(
                        "summary verification failed; using the original: %s",
                        exc,
                    )
            summaries.append(UserMessage(content=summary))
            remaining = remaining[taken:]
            if not finished:
                reason = "summary cut off"
            force = False
        return render(summaries, remaining), reason

    async def _prefix_summary(
        self,
        model: Model,
        remaining: list[ModelContextEvent],
        *,
        instruction: str,
        retained: Sequence[SessionRecord],
    ) -> tuple[Response, str, int]:
        """Send the largest fitting safe prefix, returning only a validated summary."""
        safe = safe_boundaries(remaining)
        ends = _Ends(
            ends=[i for i in range(1, len(remaining) + 1) if safe[i]],
            fits=partial(
                self._prefix_fits,
                model,
                remaining,
                instruction=instruction,
                retained=retained,
            ),
        )
        ends.select()
        response, summary = await usable(
            lambda: self._stream(
                model,
                self._prefix_request(
                    model,
                    remaining[: ends.taken],
                    instruction,
                    retained=retained,
                ),
            ),
            read=_summarized,
            attempts=self._max_attempts,
            what="summary",
            shorten=ends.shorten,
        )
        return response, summary, ends.taken

    def _prefix_fits(
        self,
        model: Model,
        remaining: Sequence[ModelContextEvent],
        taken: int,
        *,
        instruction: str,
        retained: Sequence[SessionRecord],
    ) -> bool:
        """Return whether a summary call of ``remaining[:taken]`` fits."""
        return self._fits_request(
            model,
            self._prefix_request(
                model,
                remaining[:taken],
                instruction,
                retained=retained,
            ),
        )

    def _prefix_request(
        self,
        model: Model,
        entries: Sequence[ModelContextEvent],
        instruction: str,
        *,
        retained: Sequence[SessionRecord] = (),
    ) -> Request:
        """Return the live request's frame holding ``retained``, then ``entries`` as sent."""
        if retained:
            instruction += (
                f"\n\nThe first {len(retained)} entries are already retained."
                " Use them only as context; summarize only the newly selected"
                " entries after them. Do not repeat the retained summaries."
            )
        request = self._agent.runtime.request(
            context=entries,
            after=(UserMessage(content=instruction),),
            max_response_tokens=0,
        )
        request = replace(
            request,
            records=[*retained, *request.records],
            purpose="compaction",
        )
        return replace(
            request,
            max_response_tokens=_room(model, self._request_size(model, request)),
        )

    def _request_size(self, model: Model, request: Request) -> int:
        """Measure unchanged blocks when available, otherwise estimate their size."""
        estimated = self._agent.runtime.token_accounting.estimate_request(
            request,
            model=model,
        )
        return math.ceil(estimated * self._scales.get(_named(model), 1.0))

    def _size(self, model: Model, context: Sequence[ModelContextEvent]) -> int:
        """Return the size of the next request were its context ``context``, as sent."""
        request = self._agent.runtime.request(context=context, max_response_tokens=0)
        return self._request_size(model, request)

    # Our summary starts a new chain of digests, so the signed thinking kept after it
    # is stripped from the request: sized after it, the kept part leaves that out.
    def _kept_size(
        self,
        model: Model,
        kept: Sequence[ModelContextEvent],
        *,
        after: Sequence[ModelContextEvent],
    ) -> int:
        """Return what ``kept`` adds to the next request, sent after ``after``."""
        return self._size(model, [*after, *kept]) - self._size(model, after)

    def _fits_request(self, model: Model, request: Request) -> bool:
        """Return whether a summary request and its predicted answer fit the reply ceiling."""
        limits = model.capability.limits
        if limits.max_request_tokens <= 0:
            return True
        held = self._request_size(model, request)
        size = model.settings.context_size.tokens
        return held <= min(
            size,
            limits.max_request_tokens,
        ) and held + self._summary_tokens(held) <= _request_ceiling(model)

    def _fits_replacement(
        self,
        replacement: Sequence[ModelContextEvent],
        pending: Sequence[ModelContextEvent],
    ) -> bool:
        """Leave room for the pending input or the next compaction, whichever is larger."""
        model = self._agent.model
        limits = model.capability.limits
        if limits.max_request_tokens <= 0:
            return True
        request = self._agent.runtime.request(
            context=replacement,
            max_response_tokens=0,
        )
        held = self._request_size(model, request)
        summary = [e for e in replacement if isinstance(e, ContextCompaction)]
        body = max(0, held - self._kept_size(model, pending, after=summary))
        prompt = self._prompt_tokens()
        size = model.settings.context_size.tokens
        return max(held, body + prompt) <= min(size, limits.max_request_tokens) and max(
            held,
            body + prompt + self._summary_tokens(body),
        ) <= _request_ceiling(model)

    def _body(self, *, to_keep: bool, direction: Literal["from", "up_to"]) -> str:
        """Return the summary prompt for a full or a partial compaction."""
        if not to_keep:
            return self._prompt if self._prompt is not None else _asset("compactor")
        body = (
            self._partial_prompt
            if self._partial_prompt is not None
            else _asset("compactor_partial")
        )
        if direction == "up_to":
            body = _filled("compactor_partial_up_to", body=body.rstrip())
        return body

    # Re-runs the model on the same entries plus its summary, asking it to fill gaps.
    # A replacement is taken only when it still meets the contract the original met:
    # verification may not turn a success into a failure.
    async def _verify(
        self,
        model: Model,
        entries: Sequence[ModelContextEvent],
        raw: str,
        *,
        summary: str,
        finished: bool,
        retained: Sequence[SessionRecord] = (),
    ) -> tuple[str, bool]:
        """Ask the model to check the complete selected prefix without dropping input."""
        response = await self._stream(
            model,
            self._prefix_request(
                model,
                entries,
                _filled("compactor_verify", summary=raw),
                retained=retained,
            ),
        )
        improved = _reply(response).strip()
        if not improved or improved.upper() == "IDENTICAL":
            return summary, finished
        improved_finished = _finished(response)
        formatted = _summary(response)
        if formatted is None:
            logger.warning("verifier returned no usable summary; keeping the original")
            return summary, finished
        if finished and not improved_finished:
            logger.warning("verifier's summary was cut off; keeping the original")
            return summary, finished
        return formatted, improved_finished

    async def _ask(
        self,
        model: Model,
        records: Sequence[ModelContextEvent],
    ) -> Response:
        """Ask ``model`` with no tools, its reply held to the room left; return it."""
        request = Request(
            system=(_asset("compactor_system").strip(),),
            records=sent_records(
                records,
                keep_senders_apart=model.capability.keeps_user_turns_apart,
                provider=model.provider.name,
            ),
            purpose="compaction",
        )
        return await self._stream(
            model,
            replace(
                request,
                max_response_tokens=_room(model, self._request_size(model, request)),
            ),
        )

    # Every call a compaction makes is the agent's, whichever model answers it.
    async def _stream(self, model: Model, request: Request) -> Response:
        """Ask ``model`` ``request``; return its reply, its cost spent by the agent."""
        runtime = self._agent.runtime
        request = runtime.sending(request)
        snapshot = runtime.token_accounting.capture(request, model=model)
        reply = None
        try:
            async for event in model.stream(request):
                if isinstance(event, Response):
                    reply = event
        except ContextOverflowError as exc:
            self._calibrate(model, request, counted=exc.tokens)
            raise
        if reply is None:
            raise RuntimeError("The model ended its stream without a reply.")
        measurement = runtime.token_accounting.observe(snapshot, tokens=reply.tokens)
        self._agent.charge(
            reply.spend,
            label=runtime.tool_context.label,
            measurement=measurement,
        )
        return replace(reply, measurement=measurement)

    # An overflow that names its count says how far off the estimate was: what
    # another model measured, or characters, can undercount by half. Each later
    # sizing of this compaction scales by it, so a retry cuts to what fits rather
    # than one entry shorter.
    def _calibrate(self, model: Model, request: Request, *, counted: int) -> None:
        """Scale ``model``'s sizings by the tokens it ``counted`` in ``request``."""
        estimated = self._request_size(model, request)
        if counted > estimated > 0:
            name = _named(model)
            self._scales[name] = self._scales.get(name, 1.0) * counted / estimated

    def _enrich(
        self,
        replacement: tuple[ModelContextEvent, ...],
        *,
        history: Sequence[ModelContextEvent],
    ) -> tuple[ModelContextEvent, ...]:
        """Return ``replacement`` with the skills in use restored and the running jobs named."""
        entries = list(replacement)
        skills, restored = self._skills_note(history)
        if skills:
            _append_note(entries, skills, skills=restored)
        jobs = _jobs_note(self._agent.runtime.jobs)
        if jobs:
            _append_note(entries, jobs)
        return coalesce_roles(entries)

    # A summary keeps what a skill said to do, not its steps; the steps come back
    # whole, newest first, while they fit a quarter of what the window may hold.
    # Returns ``("", [])`` for none.
    def _skills_note(
        self,
        history: Sequence[ModelContextEvent],
        *,
        share: float = 0.25,
    ) -> tuple[str, list[str]]:
        """Return the skills ``history`` loaded, their bodies read again, and their names."""
        tool = self._agent.tools.get("Skill")
        names = _skills_loaded(history)
        if not isinstance(tool, Skill) or not names:
            return "", []
        found = {
            s.name: s for s in tool.discover(self._agent.runtime.tool_context.origin)
        }
        room = share * self.trigger_tokens()
        blocks: list[str] = []
        restored: list[str] = []
        skipped: list[str] = []
        for name in names:
            info = found.get(name)
            if info is None:
                continue
            block = info.block()
            size = _tokens(self._agent.model, [UserMessage(content=block)])
            if size > room:
                skipped.append(name)
                continue
            room -= size
            blocks.append(block)
            restored.append(name)
        lines = (
            ["Skills loaded before compaction, restored:", *blocks] if blocks else []
        )
        if skipped:
            lines.append(
                "Skills loaded before compaction but too long to restore;"
                f" re-load with Skill: {', '.join(skipped)}.",
            )
        return "\n\n".join(lines), restored


# Before summaries were their own record, ours was a user message merged with the
# kept head before it, the user's unanswered turn after it, and the notes last. The
# template's first line opened it and the resume instruction closed it, as they read
# then: journals never change, so their words are kept here, not read from the
# templates. Journals the experimental sagent wrote, which ``journal.legacy_journal``
# upgrades, open with an earlier line, and one closed with an earlier instruction; a
# summary whose close is not known keeps the rest of the message.
def summary_parts(text: str) -> tuple[str, str, str] | None:
    """Return the text before our summary in ``text``, the summary, and what follows.

    Args:
      text: A user message's text, as an older sagent wrote a window's start.

    Returns:
      parts: The kept head's words, the summary with its notes, and the user's
        unanswered turn; ``None`` if ``text`` holds no summary of ours.

    """
    leads = (
        (
            "Another language model was working on this task and produced the"
            " handoff summary below before its context window filled. Use it to"
            " build on the work already done and avoid duplication. Trust the"
            " summary's factual claims about prior work but verify any state on disk"
            " before acting."
        ),
        (
            "This session resumes a prior conversation whose context window was"
            " exhausted."
        ),
        (
            "This session is being continued from a previous conversation that ran"
            " out of context."
        ),
    )
    # A summary starts the message or a line of it; one quoted mid-line is no summary.
    starts = [
        at
        for lead in leads
        if (at := text.find(lead)) == 0 or (at > 0 and text[at - 1] == "\n")
    ]
    if not starts:
        return None
    start = min(starts)
    closes = [
        at + len(end)
        for end in (
            (
                "Resume work immediately without preamble. Do not reference or"
                " acknowledge this summary, do not recap prior work, and do not use"
                ' transition phrases ("I\'ll continue", "picking up where we left'
                ' off", etc.). Proceed as though no interruption occurred.'
            ),
            (
                "Continue working autonomously. Do not ask the user any questions -"
                " resume directly from the last task. If uncertain, pick the most"
                " reasonable option and proceed."
            ),
            "Pick up the last task as if the break never happened.",
        )
        if (at := text.find(end, start)) >= 0
    ]
    end = min(closes, default=len(text))
    rest = text[end:].removeprefix("\n\n")
    notes = min(
        (
            at
            for head in (
                "Skills loaded before compaction",
                "Active background tasks (re-surfaced post-compaction):",
            )
            if (at := rest.find(head)) >= 0
        ),
        default=len(rest),
    )
    summary = "\n\n".join(part for part in (text[start:end], rest[notes:]) if part)
    return text[:start].rstrip("\n"), summary, rest[:notes].removesuffix("\n\n")


def halve(sizes: Sequence[float], *, budget: float) -> int:
    """Return how many leading lines of an audit to summarize first; none when it fits.

    ::

        sᵢ                              ∈ ℝ₊    # tokens of extract line i, i ∈ 1..m
        B                               ∈ ℝ     # tokens the audit request may hold
        E  = Σᵢ sᵢ                      ∈ ℝ₊    # tokens of the extract
        k  = 0                          if E ≤ B or m = 0
           = min{j : Σ_{i≤j} sᵢ ≥ E/2}  else    # the older half, by tokens

    Args:
      sizes: ``s``, one per extract line, oldest first.
      budget: ``B``.

    Returns:
      k: ``k``; ``0`` when the extract fits.

    """
    total = sum(sizes)
    if total <= budget or not sizes:
        return 0
    return next(i + 1 for i, run in enumerate(accumulate(sizes)) if run >= total / 2)


def text(entry: ModelContextEvent) -> str:
    """Return the characters of one history entry the model reads.

    Args:
      entry: The entry.

    Returns:
      text: Its words, a call's arguments as JSON, a result's text.

    """
    if isinstance(entry, (ToolMessage, SessionContext)):
        return entry.text()
    if isinstance(entry, Response):
        return "".join(
            json_dumps(mutable(r.arguments))
            if isinstance(r, ToolCall)
            else r.content or ""
            for r in entry.records
        )
    if isinstance(entry, ContextCompaction):
        return entry.summary or ""
    return entry.content or ""


def _trailing_user_tail_len(history: Sequence[ModelContextEvent]) -> int:
    """Count the user messages, and the notes among them, ending ``history``."""
    count = 0
    for entry in reversed(history):
        if not isinstance(
            entry,
            (UserMessage, AgentMessage, SystemMessage, SessionContext),
        ):
            break
        count += 1
    return count


# A cut that would leave a call apart from its result moves left until none does.
# A cut moved back to the start keeps nothing, unless ``keep`` asked for it all.
def _kept_tail(
    history: list[ModelContextEvent],
    keep: int,
) -> tuple[list[ModelContextEvent], list[ModelContextEvent]]:
    """Split ``history`` into what to summarize and its last ``keep`` entries."""
    cut = _safe_cut(history, max(0, len(history) - keep))
    if cut == 0 and keep < len(history):
        return history, []
    return history[:cut], history[cut:]


def _kept_head(
    history: list[ModelContextEvent],
    keep: int,
) -> tuple[list[ModelContextEvent], list[ModelContextEvent]]:
    """Split ``history`` into its first ``keep`` entries and what to summarize."""
    cut = _safe_cut(history, min(keep, len(history)))
    return history[:cut], history[cut:]


def _safe_cut(history: list[ModelContextEvent], cut: int) -> int:
    """Return ``cut`` moved left until no call before it lacks its result."""
    # The boundary before the first entry is always safe, so the walk stops there.
    safe = safe_boundaries(history)
    while not safe[cut]:
        cut -= 1
    return cut


def _markers(content: str, attachments: Sequence[Attachment]) -> str:
    """Return ``content`` followed by one marker per attachment."""
    marks = [_marker(a.mime_descriptor) for a in attachments]
    return " ".join([content, *marks] if content else marks)


def _marker(mime: str) -> str:
    """Return the marker for an attachment of ``mime``."""
    if mime.startswith("application/pdf"):
        return "[document]"
    if mime.startswith("image/"):
        return "[image]"
    return "[attachment]"


def _beside(
    content: str,
    *,
    direction: Literal["from", "up_to"],
    to_keep: list[ModelContextEvent],
) -> tuple[ModelContextEvent, ...]:
    """Return ``content`` as our summary before a kept tail, or after a kept head."""
    message = ContextCompaction(summary=content)
    return coalesce_roles(
        (message, *to_keep) if direction == "from" else (*to_keep, message),
    )


def _append_user_guidance(body: str, guidance: str) -> str:
    """Return ``body`` with the user's emphasis fenced as data."""
    return _filled(
        "compactor_user_guidance",
        body=body.rstrip(),
        guidance=escape(guidance),
    )


def _finished(response: Response) -> bool:
    """Return whether ``response`` ended on its own, not at its length limit."""
    return response.stop_reason != "max_tokens"


def _summary(response: Response) -> str | None:
    """Return a valid text-only summary, formatted; ``None`` if unusable."""
    if response.stop_reason == "refusal" or calls(response.records):
        return None
    return _format_summary(_reply(response), finished=_finished(response))


def _summarized(response: Response) -> tuple[Response, str] | None:
    """Return ``response`` and its summary; ``None`` if it has none."""
    summary = _summary(response)
    return None if summary is None else (response, summary)


@dataclass(slots=True, kw_only=True)
class _Ends:
    """Where a summary call's prefix may end, no call cut from its result, and where it does."""

    ends: list[int]
    fits: Callable[[int], bool]
    taken: int = 0

    def select(self) -> None:
        """End the prefix at the last end whose call fits; raise when none does."""
        # A measured size can undercut an estimate, so sizes need not grow with
        # the prefix: this finds an end that fits whose next one does not.
        fitting = bisect_left(self.ends, True, key=lambda end: not self.fits(end))
        if not fitting:
            raise ContextOverflowError("no nonempty prefix fits a summary call")
        self.taken = self.ends[fitting - 1]

    def shorten(self) -> None:
        """End the prefix earlier, after a call ending where it does overflowed."""
        self.ends = [end for end in self.ends if end < self.taken]
        self.select()


# A summary its limit cut off is kept, ending in a note that says so.
def _format_summary(raw: str, *, finished: bool) -> str | None:
    """Return the ``<summary>`` content, the ``<analysis>`` stripped."""
    match = _summary_match(raw)
    if match is None:
        return None
    body = match.group(1).strip()
    if not finished and not match.group(2):
        body += f"\n\n{_asset('compactor_cut_off')}"
    return re.sub(r"\n\n+", "\n\n", f"Summary:\n{body}").strip()


def _summary_match(raw: str) -> re.Match[str] | None:
    """Return the ``<summary>`` block of ``raw`` past its ``<analysis>``; ``None`` if empty."""
    text = re.sub(r"<analysis>[\s\S]*?</analysis>", "", raw)
    match = re.search(r"<summary>([\s\S]*?)(</summary>|\Z)", text)
    if match is None or not match.group(1).strip():
        logger.warning("compactor output has no usable <summary> (%d chars)", len(text))
        return None
    return match


@contextmanager
def _at_effort(model: Model, effort: ThinkingEffort | None) -> Generator[None]:
    """Run the body with ``model`` lowered to ``effort``, then put its own back."""
    before = model.settings
    ranked = cast(tuple[ThinkingEffort, ...], literal_members(ThinkingEffort))
    lowered = False
    if effort is not None and ranked.index(effort) < ranked.index(
        before.thinking_effort,
    ):
        try:
            model.settings = model.capability.with_choices(
                before,
                {"thinking_effort": effort},
            )
        except ValueError:
            logger.info(
                "the model does not offer effort %r; keeping %r",
                effort,
                before.thinking_effort,
            )
        else:
            lowered = True
    try:
        yield
    finally:
        if lowered:
            model.settings = model.capability.with_choices(
                model.settings,
                {"thinking_effort": before.thinking_effort},
            )


# A load naming no skill restores nothing, so it is not counted at all.
def _skills_loaded(history: Sequence[ModelContextEvent]) -> list[str]:
    """Return the skills ``history`` loaded or restored, newest first, once each."""
    loads: dict[str, str] = {}
    seen: list[str] = []
    for entry in history:
        if isinstance(entry, Response):
            loads.update(
                (r.call_id, name)
                for r in calls(entry.records)
                if r.name == "Skill"
                and isinstance(name := r.arguments.get("skill"), str)
            )
        elif isinstance(entry, ToolMessage) and entry.call_id in loads:
            if entry.state == "done" and not entry.is_error:
                seen.append(loads[entry.call_id])
        elif isinstance(
            entry,
            (UserMessage, AgentMessage, ContextCompaction, SystemMessage),
        ):
            # Restored blocks are written newest first. The names ride with the
            # message, not its text, which a user could have pasted.
            restored = from_plain(
                entry.extra.get("skills"),
                list[str],
                default=list[str](),
            )
            seen.extend(reversed(restored))
    return list(dict.fromkeys(reversed(seen)))


def _jobs_note(jobs: Mapping[str, Job]) -> str:
    """Return the jobs still running, as a note; ``""`` for none."""
    lines = [
        f"- [{call_id}] {job.call.name}: {job.status} ({int(job.elapsed_sec)}s since started)"
        for call_id, job in jobs.items()
    ]
    if not lines:
        return ""
    return "Active background tasks (re-surfaced post-compaction):\n" + "\n".join(lines)


# ``skills`` names the skills ``text`` restores, kept on the entry's ``extra``. A note
# is the harness's, never a user's message: a refusal withholds the user's turn and
# keeps it. Our summary takes it; with none, it is a note of its own, after a vendor's
# summary, which is sent as its block alone, and first.
def _append_note(
    entries: list[ModelContextEvent],
    text: str,
    *,
    skills: Sequence[str] = (),
) -> None:
    """Append ``text`` to our summary, or to the compaction's note, made if need be."""
    extra: dict[str, PlainTree] = {"skills": list(skills)} if skills else {}
    lead = 0
    while (
        lead < len(entries)
        and isinstance(lead_entry := entries[lead], ContextCompaction)
        and lead_entry.provider
    ):
        lead += 1
    for i, entry in enumerate(entries):
        if isinstance(entry, ContextCompaction) and not entry.provider:
            joined = f"{entry.summary}\n\n{text}" if entry.summary is not None else text
            entries[i] = replace(entry, summary=joined, extra={**entry.extra, **extra})
            return
    note = entries[lead] if lead < len(entries) else None
    if isinstance(note, SystemMessage) and note.subtype == "compaction":
        entries[lead] = replace(
            note,
            content=f"{note.content}\n\n{text}",
            extra={**note.extra, **extra},
        )
    else:
        entries.insert(
            lead,
            SystemMessage(content=text, subtype="compaction", extra=extra),
        )


# Each line is what someone said or did: the user verbatim, the agent's replies, and a
# call's name and arguments. Results, reasoning, notes, and each window's start, with
# the summary and history it restates, say nothing new.
def _extract(records: Iterable[SessionRecord]) -> list[str]:
    """Return the session as numbered lines, one per message or tool call."""
    lines: list[str] = []
    for record in records:
        if isinstance(record, UserMessage):
            who = "USER: " if record.sender is None else f"USER {record.sender}: "
            words = _markers(record.content or "", record.attachments)
        elif isinstance(record, AgentMessage):
            who, words = (
                f"{record.sender} to {record.recipient}: ",
                record.content or "",
            )
        elif isinstance(record, AssistantMessage):
            who, words = "AGENT: ", record.content or ""
        elif isinstance(record, ToolCall):
            args = json_dumps(mutable(record.arguments))[:200]
            who, words = "TOOL ", f"{record.name} {args}"
        else:
            continue
        if words:
            lines.append(f"L{len(lines) + 1} {who}{words}")
    return lines


def _asset(name: str) -> str:
    """Return the text of ``assets/<name>.md``."""
    asset = (
        files(
            __package__,  # pragma: no mutate -- files(None) infers the caller's package.
        )
        / "assets"
        / f"{name}.md"
    )
    return asset.read_bytes().decode()


def _filled(name: str, **slots: str) -> str:
    """Return ``assets/<name>.md`` with each ``{{slot}}`` filled, and stripped."""
    # One pass: a value that quotes ``{{slot}}`` stays literal.
    return re.sub(r"\{\{(\w+)\}\}", lambda m: slots[m.group(1)], _asset(name)).strip()


def _summary_prompt(body: str) -> str:
    """Return the summary request's last message: ``body`` between the no-tools rules."""
    return _asset("compactor_no_tools") + body + _asset("compactor_no_tools_reminder")


def _reply(response: Response) -> str:
    """Return what the model said in ``response``."""
    return "".join(
        r.content or "" for r in response.records if isinstance(r, AssistantMessage)
    )


def _continuation(
    summary: str,
    *,
    recent_preserved: bool,
    proactive: bool,
    direction: Literal["from", "up_to"],
) -> str:
    """Return the message the new window starts with, from its asset template."""
    recent = (
        f"\n\n{_asset(f'compactor_recent_{direction}').strip()}"
        if recent_preserved
        else ""
    )
    resume = (
        f"\n\n{_asset('compactor_resume_proactive')}"
        if proactive
        else f"\n{_asset('compactor_resume')}"
    )
    return _filled(
        "compactor_continuation",
        summary=summary,
        recent=recent,
        resume=resume,
    )


# A vendor that stops a reply at the window needs no cap; one that may reject a request
# whose reply could pass it, or is not known not to, keeps 5% of the window for the estimate.
def _request_ceiling(model: Model) -> int:
    """Return the most a request and its reply may hold together."""
    limits = model.capability.limits
    if limits.truncates_at_context is True:
        return limits.context_tokens
    return limits.context_tokens * 95 // 100


def _room(model: Model, request: int) -> int:
    """Return a reply cap; ``0`` uncapped, else 5% of the window held back."""
    limits = model.capability.limits
    if limits.truncates_at_context is True or limits.max_request_tokens <= 0:
        return 0
    return max(1, _request_ceiling(model) - request)


def _named(model: Model) -> str:
    """Return ``PROVIDER/MODEL``, the model a scale was learned of."""
    return f"{model.provider.name}/{model.capability.model_id}"


def _tokens(model: Model, entries: Sequence[ModelContextEvent]) -> int:
    """Return ``entries``' size in tokens: characters scaled, and each attachment's."""
    chars = sum(len(text(entry)) for entry in entries)
    return int(chars / model.capability.approx_chars_per_token) + sum(
        model.attachment_tokens(attachment)
        for entry in entries
        if isinstance(entry, (UserMessage, AgentMessage, ToolMessage))
        for attachment in entry.attachments
    )
