"""The status line under the prompt: time, tokens, the window, spend, and the wait.

``[53s 22↑ 2144↓ 72K↟ 383K↡ (84%↡ 36%↔) $0.48; waiting on model.]``, with a
spinner while a model call or a compaction runs. The tokens are the sums since
the model in use was chosen: request, response, cache written, cache read. Then
the share of prompt tokens the cache served, and how full the window is now.

Typical usage example:

  status = Status(agent.runtime)
  agent.runtime.observers.append(status)
  toolbar = status.frame                   # Polled by the prompt.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Final

import time

from sagent.journal.types import Succeeded
from sagent.model.cost import TokenCount
from sagent.providers.catalog import cache_key
from sagent.runtime import types


if TYPE_CHECKING:
    from sagent.providers.types import Model
    from sagent.runtime.runtime import Runtime


__all__ = ["Status", "count", "elapsed"]


_PROMPT_METERS: Final = frozenset(
    {"request", "cache_write", "cache_write_1h", "cache_read"},
)
"""The meters that sum to the prompt whose cache share is shown."""


class Status:
    """Totals of the session's model calls; meters and credits are the model's in use.

    Args:
      runtime: Whose calls it counts, and whose state names the wait.
      wait_after_sec: How long one call runs before the line names its wait.
      spinner: The frames turned while a call or compaction runs.
      spend: What the session spent before, in USD, as a resume restores it.

    """

    def __init__(
        self,
        runtime: Runtime,
        *,
        wait_after_sec: float = 15.0,
        spinner: str = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏",
        spend: float = 0.0,
    ) -> None:
        self.runtime = runtime
        self.wait_after_sec = wait_after_sec
        self.spinner = spinner
        self._model = runtime.model
        self.tokens = TokenCount()
        self.spend = spend
        self.credits = 0.0
        self.unreported: set[str] = set()
        """Meters a reply of the model in use left unreported, which are unknown,
        not zero."""
        # What the window holds: the last reply's prompt and reply, or what a
        # compaction left.
        self.held = 0
        # Time spent in model calls that ended.
        self.seconds = 0.0
        self._call: float | None = None
        # The model the call runs on: one switched away from mid-call still answers.
        self._call_model: Model | None = None
        self._compact: float | None = None
        # When the calls the model waits on started; the runtime says when they end.
        self._tools: float | None = None
        self._streamed = 0

    def __call__(self, event: types.RuntimeEvent) -> None:
        """Count ``event`` toward the totals."""
        now = time.monotonic()
        self._follow()
        if isinstance(event, types.ModelResponseStarted):
            self._call, self._streamed = now, 0
            self._call_model = self.runtime.model
        elif (
            isinstance(event, types.ModelResponseTextStreamed)
            and self._call is not None
        ):
            self._streamed += len(event.text)
        # A suspended call has ended too: the wait is the runtime's, not the call's.
        elif isinstance(
            event,
            (types.ModelResponseCompleted, types.ModelResponseSuspended),
        ):
            if isinstance(event, types.ModelResponseCompleted) and isinstance(
                event.outcome,
                Succeeded,
            ):
                response = event.outcome.value
                tokens = response.tokens
                self.spend += response.spend.total
                # A reply the model switched away from is billed here, but its meters
                # are that model's and would read as this one's.
                if self._call_model is None or cache_key(self._call_model) == cache_key(
                    self.runtime.model,
                ):
                    self.tokens += tokens
                    self.unreported |= set(response.unreported)
                    if response.credits is not None:
                        self.credits += response.credits
                    self.held = tokens.prompt + tokens.response
            if self._call is not None:
                self.seconds += now - self._call
            self._call = None
            self._call_model = None
        elif isinstance(event, types.ToolCohortStarted):
            self._tools = now
        elif isinstance(event, types.ToolCohortCompleted):
            self._tools = None
        elif isinstance(event, types.SessionCompactStarted):
            self._compact = now
        elif isinstance(event, types.SessionCompactCompleted):
            self._compact = None
            if (
                isinstance(event.outcome, Succeeded)
                and event.outcome.value.replacement_tokens
            ):
                self.held = event.outcome.value.replacement_tokens
        elif isinstance(event, types.SessionClearCompleted):
            self.held = 0
        # A child's calls arrive here as they are charged.
        elif isinstance(event, types.SessionSpendCharged):
            self.spend += event.spend.total

    def frame(self) -> str:
        """Return the status line, a spinner first while a call or a compaction runs.

        Returns:
          frame: ``line()``, after the spinner's turn while anything runs.

        """
        line = self.line()
        start = next(
            (t for t in (self._compact, self._call, self._tools) if t is not None),
            None,
        )
        if not line or start is None:
            return line
        now = time.monotonic()
        return f"{self.spinner[int((now - start) * 5) % len(self.spinner)]} {line}"

    def line(self) -> str:
        """Return the status line with no spinner, for a view that turns its own.

        Returns:
          line: The totals, the wait once named, and the calls running in the
            background; ``""`` before the first call of a session that has
            spent nothing.

        """
        rt = self.runtime
        self._follow()
        if (
            not self.seconds
            and not self.spend
            and self._call is None
            and self._compact is None
            and self._tools is None
        ):
            return ""
        now = time.monotonic()
        running = now - self._call if self._call is not None else 0.0
        # Only while the call runs: once it ends, its billed tokens include
        # what streamed, and adding the estimate too counted the reply twice.
        streamed = (
            int(self._streamed / self.runtime.model.capability.approx_chars_per_token)
            if self._call is not None
            else 0
        )
        t = self.tokens
        settings = rt.model.settings
        window = settings.context_size.tokens
        prompt_known = not (self.unreported & _PROMPT_METERS)
        cached = (
            f"{t.cache_read / t.prompt if t.prompt else 0:.0%}↡"
            if prompt_known
            else "–↡"
        )
        if window <= 0:
            filled = ""
        elif self.unreported:
            filled = " –↔"
        else:
            filled = f" {self.held / window:.0%}↔"
        metrics = (
            f"{elapsed(self.seconds + running)}"
            f" {self._meter('request', t.request)}↑"
            f" {self._meter('response', t.response + streamed)}↓"
            f" {self._meter('cache_write', t.cache_write + t.cache_write_1h)}↟"
            f" {self._meter('cache_read', t.cache_read)}↡"
            f" ({cached}{filled})"
            f" ${self.spend:.2f}" + (f" {self.credits:.2f}cr" if self.credits else "")
        )
        background = sum(job.status != "running" for job in rt.jobs.values())
        reason = " ".join(
            part
            for part in (
                self._wait(running, now=now),
                f"{background} in background." if background else "",
            )
            if part
        )
        return f"[{metrics}{f'; {reason}' if reason else ''}]"

    def _meter(self, name: str, tokens: int) -> str:
        """Return ``tokens`` as the status shows it; ``–`` where it is unknown."""
        return "–" if name in self.unreported else count(tokens)

    def _wait(self, running: float, *, now: float) -> str:
        """Return what the agent waits on, once that is worth saying."""
        rt = self.runtime
        until = rt.service_suspended_until
        if until is not None and until > time.time():
            return f"retrying in {elapsed(until - time.time())}."
        if self._compact is not None:
            return "compacting."
        if rt.inbox.gate_armed:
            return "waiting for input."
        if self._call is None:
            if self._tools is None or now - self._tools < self.wait_after_sec:
                return ""
            return "waiting on tools."
        if running < self.wait_after_sec:
            return ""
        if rt.running_tools:
            return "waiting on tools."
        return "waiting on model."

    # A token meter and a credit are one model's billing: a provider that reports none
    # leaves the sums unknown only while it serves, and a credit belongs to the model
    # that bills it. Time and spend stay, being the session's whichever model spent
    # them. A switch publishes no event, so the line asks instead.
    def _follow(self) -> None:
        """Start the meters over when the model in use is another."""
        model = self.runtime.model
        if cache_key(model) == cache_key(self._model):
            return
        self._model = model
        self.tokens = TokenCount()
        self.unreported.clear()
        self.held = 0
        self.credits = 0.0


def elapsed(seconds: float) -> str:
    """Return ``seconds`` as ``12s``, ``1m 23s``, ``2h 17m 4s``, or ``3d 1h 2m 5s``.

    Args:
      seconds: A duration; a fraction floors.

    Returns:
      text: The duration, seconds always shown.

    """
    days, rem = divmod(int(seconds), 86_400)
    hours, rem = divmod(rem, 3_600)
    minutes, secs = divmod(rem, 60)
    parts = [
        f"{days}d" if days else "",
        f"{hours}h" if days or hours else "",
        f"{minutes}m" if days or hours or minutes else "",
        f"{secs}s",
    ]
    return " ".join(p for p in parts if p)


def count(n: int) -> str:
    """Return ``n`` as ``412``, ``12K``, or ``1.8M``.

    Args:
      n: A token count.

    Returns:
      text: Whole under 10K; ``1.0M``, never ``1000K``, at 999,500.

    """
    if n < 10_000:
        return str(n)
    if n < 999_500:
        return f"{n / 1000:.0f}K"
    return f"{n / 1_000_000:.1f}M"
