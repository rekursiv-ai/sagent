"""Tests for the watch feed: what a watcher reads of the agent it watches, and when."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, override

import asyncio
import time

from treekle import PlainTree

import pytest

from sagent.agent.agent import Agent
from sagent.agent.team import Team
from sagent.journal.recording import RecordingJournal
from sagent.journal.types import (
    AgentIdle,
    AgentMessage,
    AssistantMessage,
    Cancelled,
    ContextClear,
    ContextCompaction,
    Failed,
    ModelIdle,
    SessionContext,
    Succeeded,
    SystemMessage,
    Thinking,
    ToolCall,
    ToolMessage,
    UncategorizedToolResult,
    UserMessage,
)
from sagent.model.exceptions import OverloadedError, RateLimitedError
from sagent.model.scripted import ScriptedProvider, reply
from sagent.providers.catalog import ModelCatalog
from sagent.runtime import types
from sagent.tools import watch
from sagent.tools.display import ToolDisplay
from sagent.tools.types import ToolOutput, ToolStreamingResult, whole_output
from sagent.tools.watch import Feed, lines, watched_reply


if TYPE_CHECKING:
    from collections.abc import Iterator

    from sagent.journal.types import SessionRecord
    from sagent.tools.types import ToolContext


@pytest.fixture(autouse=True)
def isolated_directory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep the agents' directive discovery outside the checkout."""
    monkeypatch.chdir(tmp_path)


@dataclass(slots=True, kw_only=True)
class _Bash:
    """A tool whose summary is its command."""

    name: str = "Bash"
    description: str = "Runs."
    schema: Mapping[str, PlainTree] = field(
        default_factory=lambda: {
            "type": "object",
            "properties": dict[str, PlainTree](),
        },
    )
    display: ToolDisplay = field(default_factory=ToolDisplay)

    def summary(self, arguments: Mapping[str, PlainTree]) -> str:
        return f"Bash {arguments.get('command', '')}"

    def serialize_key(
        self,
        context: ToolContext,
        arguments: Mapping[str, PlainTree],
    ) -> str | None:
        del context, arguments
        return None

    def call(
        self,
        context: ToolContext,
        arguments: Mapping[str, PlainTree],
    ) -> ToolStreamingResult[UncategorizedToolResult, object, object]:
        return whole_output(self._run(context, arguments))

    async def _run(
        self,
        context: ToolContext,
        arguments: Mapping[str, PlainTree],
    ) -> ToolOutput[UncategorizedToolResult, object, object]:
        del context, arguments
        return ToolOutput(stdout=("ok",), result=UncategorizedToolResult())


def test_the_feed_shows_what_the_user_sees_and_stubs_the_rest() -> None:
    long = "x " * 60
    shown = lines(
        [
            UserMessage(content="fix the parser"),
            Thinking(content="hidden"),
            AssistantMessage(content="Reading first."),
            AssistantMessage(content=""),
            ToolCall(call_id="c1", name="Bash", arguments={"command": "pytest"}),
            ToolMessage(
                call_id="c1",
                state="done",
                stdout=("hidden too",),
                result=UncategorizedToolResult(),
            ),
            ToolCall(call_id="c2", name="Gone"),
            AgentMessage(sender="kid", recipient="Agent", content="done"),
            SystemMessage(content=long, subtype="nudge"),
            ContextCompaction(summary="gist"),
            ContextClear(summary="gist"),
            ContextClear(),
            # As sagent writes one: its summary its own record, after a kept head.
            ContextClear(
                history=(
                    UserMessage(content="kept"),
                    ContextCompaction(summary="gist"),
                ),
            ),
            SessionContext(model="opus", effort="high", tools=("Read",), agents_md="x"),
            SystemMessage(content="a note", subtype="reminder"),
            SystemMessage(),
        ],
        start=10,
        label="Agent",
        tools={"Bash": _Bash()},
    )

    assert shown == [
        "> user: fix the parser",
        "Agent: Reading first.",
        "  r14 Bash pytest",
        "  r16 Gone",
        "> kid: done",
        f"r18 [nudge] {('x ' * 40).strip()}…",
        "r19 [compact]",
        "r20 [summary]",
        "r21 [clear]",
        "r22 [summary]",
        "r23 [settings: model=opus, effort=high, tools=Read, AGENTS.md=changed]",
        "r24 [reminder] a note",
        "r25 [system] ",
    ]


def test_a_message_with_no_content_shows_empty() -> None:
    shown = lines(
        [UserMessage(), AgentMessage(sender="kid", recipient="Agent")],
        start=0,
        label="Agent",
        tools={},
    )
    assert shown == ["> user: ", "> kid: "]


def test_a_person_who_is_not_the_session_s_user_is_shown_by_name() -> None:
    shown = lines(
        [UserMessage(sender="bob", content="hi")],
        start=0,
        label="Agent",
        tools={},
    )
    assert shown == ["> bob: hi"]


def test_settings_name_only_what_was_set() -> None:
    shown = lines(
        [
            SessionContext(cwd=Path("/w")),
            SessionContext(tools=("Read", "Edit")),
            SessionContext(tools=()),
            SessionContext(user="ann"),
        ],
        start=1,
        label="Agent",
        tools={},
    )
    assert shown == [
        "r1 [settings: cwd=/w]",
        "r2 [settings: tools=Read, Edit]",
        "r3 [settings: tools=]",
        "r4 [settings: user=ann]",
    ]


def test_a_note_of_exactly_80_characters_is_not_cut() -> None:
    note = "x" * 80
    shown = lines([SystemMessage(content=note)], start=1, label="Agent", tools={})
    assert shown == [f"r1 [system] {note}"]


def test_a_clear_after_the_first_record_is_shown() -> None:
    assert lines([ContextClear()], start=1, label="Agent", tools={}) == ["r1 [clear]"]


def _watched(journal: RecordingJournal | None = None) -> tuple[Team, Agent, Agent]:
    """Return a team of ``Agent``, journaled, and its ``watcher``, both unopened."""
    team = Team(catalog=ModelCatalog(factories={}))
    agent = Agent(
        model=ScriptedProvider()["scripted"],
        journal=journal if journal is not None else RecordingJournal(),
        tools=[_Bash()],
    )
    watcher = Agent(model=ScriptedProvider()["scripted"])
    _ = team.join(agent)
    _ = team.join(watcher, label="watcher")
    team.watch("watcher", "Agent")
    return team, agent, watcher


def _told(watcher: Agent) -> list[str]:
    return [
        m.content or ""
        for m in watcher.runtime.inbox.drain_nowait()
        if isinstance(m, AgentMessage)
    ]


def test_the_clear_that_opens_a_session_is_not_shown() -> None:
    assert lines([ContextClear()], start=0, label="Agent", tools={}) == []


def test_each_send_carries_only_what_is_new() -> None:
    team, agent, watcher = _watched()
    feed = Feed(team=team, watched="Agent", watcher="watcher")
    agent.session.append(UserMessage(content="go"))

    feed.send("how to watch")
    feed(AgentIdle())
    agent.session.append(AssistantMessage(content="done"))
    feed(AgentIdle())

    assert _told(watcher) == [
        "how to watch\n\n[watch]\n> user: go",
        "[watch]\nAgent: done",
    ]


class _Asked(RecordingJournal):
    """A journal that notes where each read of its history starts."""

    def __init__(self) -> None:
        super().__init__()
        self.starts: list[int] = []

    @override
    def history(self, start: int = 0) -> Iterator[SessionRecord]:
        self.starts.append(start)
        return super().history(start)


def test_each_send_reads_only_the_records_not_yet_sent() -> None:
    """A long session's journal is not read whole at every idle."""
    journal = _Asked()
    team, agent, watcher = _watched(journal)
    feed = Feed(team=team, watched="Agent", watcher="watcher")

    agent.session.append(UserMessage(content="go"))
    feed.send()
    sent = len(journal)
    agent.session.append(AssistantMessage(content="done"))
    feed.send()

    assert journal.starts == [0, sent]
    assert _told(watcher) == ["[watch]\n> user: go", "[watch]\nAgent: done"]


def test_a_turn_that_fails_is_told_at_once() -> None:
    team, _, watcher = _watched()
    feed = Feed(team=team, watched="Agent", watcher="watcher")

    feed(types.ModelResponseStarted())
    feed(ModelIdle(outcome=Failed(exception=ValueError("down"))))

    assert _told(watcher) == ["[watch]\n[failed] ValueError: down"]


@pytest.mark.parametrize(
    ("halt", "said"),
    [
        (types.ModelHalt(), "[halted by user]"),
        (types.ModelHalt(sender="Agent_0"), "[halted by Agent_0]"),
    ],
)
def test_a_halted_turn_is_told_at_once_with_who_halted_it(
    halt: types.ModelHalt,
    said: str,
) -> None:
    team, _, watcher = _watched()
    feed = Feed(team=team, watched="Agent", watcher="watcher")

    feed(types.ModelResponseStarted())
    feed(halt)
    feed(ModelIdle(outcome=Cancelled()))
    feed(types.ModelHaltCompleted(outcome=Succeeded(value=None)))

    assert _told(watcher) == [f"[watch]\n{said}"]
    feed(types.ModelHaltCompleted(outcome=Succeeded(value=None)))
    assert _told(watcher) == []


def test_a_turn_a_clear_stopped_is_told_as_the_clear_not_a_halt() -> None:
    """A halt that stopped nothing names no later stop, such as a clear's."""
    team, agent, watcher = _watched()
    feed = Feed(team=team, watched="Agent", watcher="watcher")

    feed(types.ModelHalt(sender="Agent_0"))
    feed(types.ModelHaltCompleted(outcome=Cancelled()))
    feed(types.ModelResponseStarted())
    feed(ModelIdle(outcome=Cancelled()))
    assert _told(watcher) == []
    agent.session.append(UserMessage(content="go"))
    feed(types.SessionClearCompleted(outcome=Succeeded(value=None)))

    assert _told(watcher) == ["[watch]\n> user: go"]
    feed(types.ModelHaltCompleted(outcome=Succeeded(value=None)))
    assert _told(watcher) == []


# Only the runtime knows whether a turn stopped: a compaction cancels a call, a
# failure may be got past, and a halt of an agent at rest stops nothing.
@pytest.mark.parametrize(
    "event",
    [
        types.ModelResponseCompleted(outcome=Cancelled()),
        types.ModelResponseCompleted(outcome=Failed(exception=ValueError("down"))),
        types.ModelHalt(),
        ModelIdle(outcome=Succeeded(value=None)),
    ],
    ids=["a-call-cancelled", "a-call-failed", "a-halt-asked", "finished"],
)
def test_nothing_but_a_turn_that_stopped_short_is_told_as_one(
    event: types.RuntimeEvent,
) -> None:
    team, agent, watcher = _watched()
    feed = Feed(team=team, watched="Agent", watcher="watcher")
    agent.session.append(UserMessage(content="go"))

    feed(types.ModelResponseStarted())
    feed(event)

    assert _told(watcher) == []
    assert feed.sent == 0


def test_a_wait_for_a_spent_quota_is_told_once_at_once() -> None:
    team, _, watcher = _watched()
    feed = Feed(team=team, watched="Agent", watcher="watcher")
    noon = time.mktime((2026, 10, 28, 12, 0, 0, 0, 0, -1))

    for exception, attempt in (
        (RateLimitedError("spent"), 1),
        (RateLimitedError("spent"), 2),
        (OverloadedError("busy"), 1),
    ):
        feed(
            types.ModelResponseSuspended(
                exception=exception,
                retry_at=datetime.fromtimestamp(noon + 5.0, UTC),
                failures_in_a_row=attempt,
            ),
        )

    assert _told(watcher) == [
        "[watch]\n[waiting until Wed Oct 28 12:00:05] RateLimitedError: spent",
    ]


@pytest.mark.parametrize(
    "event",
    [
        types.SessionCompactCompleted(
            outcome=Succeeded(value=types.SessionCompacted()),
        ),
        types.SessionClearCompleted(outcome=Succeeded(value=None)),
        AgentIdle(),
    ],
)
def test_a_compaction_clear_or_idle_sends_what_is_new(
    event: types.RuntimeEvent,
) -> None:
    team, agent, watcher = _watched()
    feed = Feed(team=team, watched="Agent", watcher="watcher")
    agent.session.append(UserMessage(content="go"))

    feed(event)

    assert _told(watcher) == ["[watch]\n> user: go"]


def test_other_events_and_an_off_or_gone_watcher_send_nothing() -> None:
    team, agent, watcher = _watched()
    feed = Feed(team=team, watched="Agent", watcher="watcher")
    agent.session.append(UserMessage(content="go"))

    feed(types.ToolCohortStarted())
    team.set_watching("watcher", sent=False)
    feed(AgentIdle())
    team.set_watching("watcher", sent=True)
    _ = team.leave("watcher")
    feed(AgentIdle())

    assert _told(watcher) == []
    assert feed.sent == 0


def test_a_watcher_never_turned_on_or_a_watched_agent_gone_sends_nothing() -> None:
    team, agent, watcher = _watched()
    feed = Feed(team=team, watched="Agent", watcher="watcher")
    agent.session.append(UserMessage(content="go"))

    team.set_watching("watcher", sent=False)
    feed(AgentIdle())
    team.set_watching("watcher", sent=True)
    feed(types.ModelResponseCompleted(outcome=Succeeded(value=reply("ok"))))
    _ = team.leave("Agent")
    feed(AgentIdle())

    assert _told(watcher) == []


def test_a_send_names_who_watches_whom_and_each_call_by_its_summary() -> None:
    team, agent, watcher = _watched()
    feed = Feed(team=team, watched="Agent", watcher="watcher")
    agent.session.append(
        ToolCall(call_id="c1", name="Bash", arguments={"command": "ls"}),
    )

    feed.send()

    (told,) = watcher.runtime.inbox.drain_nowait()
    assert told == AgentMessage(
        sender="Agent",
        recipient="watcher",
        content="[watch]\n  r0 Bash ls",
    )


def test_a_lead_with_nothing_new_goes_alone() -> None:
    team, _, watcher = _watched()
    feed = Feed(team=team, watched="Agent", watcher="watcher")

    feed.send("how to watch")

    assert _told(watcher) == ["how to watch"]


def test_nothing_new_sends_nothing() -> None:
    team, _, watcher = _watched()
    feed = Feed(team=team, watched="Agent", watcher="watcher")

    feed(AgentIdle())

    assert _told(watcher) == []


_WAITS = "[idle: Agent does nothing until messaged]"


def test_an_idle_after_work_ends_by_saying_the_agent_waits() -> None:
    team, agent, watcher = _watched()
    feed = Feed(team=team, watched="Agent", watcher="watcher")
    agent.session.append(UserMessage(content="go"))

    feed(types.ModelResponseCompleted(outcome=Succeeded(value=reply("ok"))))
    feed(AgentIdle())
    feed(AgentIdle())

    assert watcher.runtime.inbox.drain_nowait() == [
        AgentMessage(
            sender="Agent",
            recipient="watcher",
            content=f"[watch]\n> user: go\n{_WAITS}",
            extra={"watch_idle": True},
        ),
    ]


def test_an_idle_it_is_woken_from_at_once_still_tails_without_the_idle_line() -> None:
    """As a nudge, pushed as it idles, wakes it again: the watcher still sees it."""
    team, agent, watcher = _watched()
    feed = Feed(team=team, watched="Agent", watcher="watcher")
    agent.session.append(UserMessage(content="go"))
    feed(types.ModelResponseCompleted(outcome=Succeeded(value=reply("ok"))))

    agent.runtime.push(UserMessage(content="again"))
    feed(AgentIdle())
    assert _told(watcher) == ["[watch]\n> user: go"]
    _ = agent.runtime.inbox.drain_nowait()
    feed(AgentIdle())

    assert _told(watcher) == [f"[watch]\n{_WAITS}"]


@pytest.mark.asyncio
@pytest.mark.parametrize("has_watcher", [False, True])
async def test_watched_reply_returns_when_the_watcher_is_silent(
    has_watcher: bool,
) -> None:
    model = ScriptedProvider(replies=[reply("done")])["scripted"]
    agent = Agent(model=model)
    watcher = Agent(model=ScriptedProvider()["scripted"])
    async with agent, asyncio.timeout(1):
        before = list(agent.runtime.observers)
        reply_text = await watched_reply(
            agent,
            prompt="go",
            watcher=watcher if has_watcher else None,
            quiet_sec=0.01,
        )
        assert reply_text == "done"
        assert agent.runtime.observers == before
        assert watcher.runtime.observers == []


@pytest.mark.asyncio
async def test_a_queued_nudge_is_not_a_real_idle() -> None:
    _, agent, _ = _watched()
    review = watch._Review(agent=agent, quiet_sec=0.01)
    agent.runtime.push(SystemMessage(content="Reply.", subtype="nudge"))
    review.agent_event(AgentIdle())
    review.watcher_event(AgentMessage(sender="Agent"))
    review.watcher_event(AgentIdle())
    _ = agent.runtime.inbox.drain_nowait()
    assert await review.settled() is False

    review.agent_event(AgentIdle())
    notice = AgentMessage(sender="Agent", extra={"watch_idle": True})
    review.watcher_event(notice)
    review.watcher_event(AgentIdle())
    review.agent_event(types.ModelResponseStarted())
    assert await review.settled() is False
    review.agent_event(AgentIdle())
    review.quiet_sec = 1.0
    async with asyncio.timeout(0.1), asyncio.TaskGroup() as tasks:
        settled = tasks.create_task(review.settled())
        await asyncio.sleep(0)
        assert not settled.done()
        review.watcher_event(notice)
        review.watcher_event(AgentIdle())
        assert await settled is True


if __name__ == "__main__":
    from sagent.lib.testing.runner import test_main

    test_main(__file__)
