"""Tests for AgentSend: messages between the agents of a team, now or later."""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING
from unittest.mock import Mock

import asyncio
import logging
import re
import runpy

import pytest

from sagent.agent.agent import Agent
from sagent.agent.team import MessageKind, Team
from sagent.journal.types import (
    AgentIdle,
    AgentMessage,
    AgentSendResult,
    Succeeded,
    SystemMessage,
)
from sagent.model.scripted import ScriptedProvider, call, reply
from sagent.providers.catalog import ModelCatalog
from sagent.runtime import types
from sagent.tools import agent_send
from sagent.tools.agent_send import AgentSend
from sagent.tools.agent_spawn import AgentSpawn
from sagent.tools.types import ToolContext, settled


if TYPE_CHECKING:
    from collections.abc import Callable

    from treekle import PlainTree

    from sagent.runtime.types import RuntimeEvent


def _team(tmp_path: Path, *labels: str) -> Team:
    """Return a team of a root and a child of it per label."""
    team = Team(catalog=ModelCatalog(factories={"scripted": ScriptedProvider}))
    _ = team.join(_agent(tmp_path))
    for label in labels:
        _ = team.join(_agent(tmp_path), label=label, parent="Agent")
    return team


def _agent(tmp_path: Path) -> Agent:
    return Agent(
        model=ScriptedProvider()["scripted"],
        tool_context=ToolContext(cwd=tmp_path),
    )


def _context(tmp_path: Path, label: str = "Agent") -> ToolContext:
    return ToolContext(cwd=tmp_path, label=label)


def _inbox(team: Team, label: str) -> list[RuntimeEvent]:
    return team[label].runtime.inbox.drain_nowait()


@pytest.mark.parametrize(
    ("arguments", "summary"),
    [
        (
            {"to": "Bob", "content": "look   at\na.py\n"},
            "AgentSend →Bob\nlook   at\na.py",
        ),
        ({"to": "Bob"}, "AgentSend →Bob"),
        ({"content": "hi"}, "AgentSend"),
    ],
)
def test_the_summary_names_the_target_and_the_words(
    tmp_path: Path,
    arguments: dict[str, str],
    summary: str,
) -> None:
    send = AgentSend(team=Mock(spec=Team))

    assert send.summary(arguments) == summary
    assert send.serialize_key(_context(tmp_path), arguments) is None


def test_the_reminder_names_the_caller_and_who_it_can_reach(tmp_path: Path) -> None:
    send = AgentSend(team=_team(tmp_path, "bob", "alice"))

    assert send.reminder(_context(tmp_path)) == "You: Agent. Peers: alice, bob."
    assert send.reminder(_context(tmp_path, label="")) == "Peers: Agent, alice, bob."
    assert AgentSend(team=_team(tmp_path)).reminder(_context(tmp_path)) == "You: Agent."


# Other sessions name this one's agents LABEL#SESSION; one that left peer messaging
# is reached by none of them.
def test_the_reminder_gives_the_caller_as_other_sessions_name_it(
    tmp_path: Path,
) -> None:
    team = _team(tmp_path, "bob")
    team.reach("p#s2", relay=_Relayed(suffix="#6cd7"))
    send = AgentSend(team=team)
    assert send.reminder(_context(tmp_path)) == "You: Agent#6cd7. Peers: bob, p#s2."
    team.reach("q#s3", relay=_Relayed(suffix="@laptop#6cd7"))
    assert send.reminder(_context(tmp_path)) == (
        "You: Agent#6cd7, Agent@laptop#6cd7. Peers: bob, p#s2, q#s3."
    )
    team.set_peer_messaging("Agent", False)
    assert send.reminder(_context(tmp_path)) == "You: Agent. Peers: bob."


@pytest.mark.asyncio
async def test_an_agent_named_as_other_sessions_name_it_is_sent_to_here(
    tmp_path: Path,
) -> None:
    team, relay = _team(tmp_path, "bob"), _Relayed(suffix="#6cd7")
    team.relay = relay
    team.reach("p#s2", relay=relay)
    result = await settled(
        AgentSend(team=team).call(
            _context(tmp_path),
            {"to": "bob#6cd7", "content": "look at a.py"},
        ),
    )
    assert result.text() == "Delivered to bob."
    assert relay.sent == []
    assert _inbox(team, "bob") == [
        AgentMessage(sender="Agent", recipient="bob", content="look at a.py"),
    ]


def test_the_reminder_says_what_each_agent_is_about(tmp_path: Path) -> None:
    team, relay = _team(tmp_path, "bob"), _Relayed()
    team.reach("lead#412", relay=relay)
    team.set_status("bob", "Fixing the parser")
    team.set_status("lead#412", "Renaming stop to kill")
    team.set_status("Agent", "Reviewing")
    assert AgentSend(team=team).reminder(_context(tmp_path)) == (
        "You: Agent. Peers: bob (Fixing the parser), lead#412 (Renaming stop to kill)."
    )


@dataclass(slots=True, kw_only=True)
class _Relayed:
    """A relay to another machine that keeps what it was given."""

    sent: list[tuple[str, str, str, MessageKind]] = field(
        default_factory=list[tuple[str, str, str, "MessageKind"]],
    )
    suffix: str = ""

    def send(
        self,
        *,
        sender: str,
        recipient: str,
        content: str,
        kind: MessageKind,
    ) -> None:
        self.sent.append((sender, recipient, content, kind))


@pytest.mark.asyncio
async def test_an_agent_on_another_machine_is_listed_and_sent_to(
    tmp_path: Path,
) -> None:
    team, relay = _team(tmp_path, "bob"), _Relayed()
    team.reach("worker", relay=relay)
    send = AgentSend(team=team)
    assert send.reminder(_context(tmp_path)) == ("You: Agent. Peers: bob, worker.")
    said = await settled(
        send.call(_context(tmp_path), {"to": "worker", "content": "go"}),
    )
    assert said.text() == "Sent to worker; you are told if it does not arrive."
    assert relay.sent == [("Agent", "worker", "go", "ask")]


def test_another_session_s_linked_agent_is_listed_with_peer_messaging_on(
    tmp_path: Path,
) -> None:
    team, relay = _team(tmp_path), _Relayed()
    team.reach("worker", relay=relay)
    team.reach("lead#412", relay=relay)
    send = AgentSend(team=team)
    assert send.reminder(_context(tmp_path)) == ("You: Agent. Peers: lead#412, worker.")
    team.set_peer_messaging("Agent", False)
    assert send.reminder(_context(tmp_path)) == ("You: Agent. Peers: worker.")


@pytest.mark.asyncio
async def test_a_delayed_reply_crosses_to_another_machine_as_a_reply(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scheduled: list[tuple[Callable[..., object], tuple[object, ...]]] = []

    def later(delay: float, callback: Callable[..., object], *args: object) -> None:
        del delay
        scheduled.append((callback, args))

    monkeypatch.setattr(asyncio.get_running_loop(), "call_later", later)
    team, relay = _team(tmp_path), _Relayed()
    team.reach("worker", relay=relay)
    team.receive(sender="worker", recipient="Agent", content="ok?", kind="ask")
    _ = await settled(
        AgentSend(team=team).call(
            _context(tmp_path),
            {"to": "worker", "content": "yes", "delay": 1},
        ),
    )
    ((deliver, args),) = scheduled
    deliver(*args)
    assert relay.sent == [("Agent", "worker", "[delayed 1s] yes", "reply")]


@pytest.mark.asyncio
async def test_another_session_s_agent_is_sent_to_now_or_later_and_never_listed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scheduled: list[tuple[Callable[..., object], tuple[object, ...]]] = []

    def later(delay: float, callback: Callable[..., object], *args: object) -> None:
        del delay
        scheduled.append((callback, args))

    monkeypatch.setattr(asyncio.get_running_loop(), "call_later", later)
    team, relay = _team(tmp_path), _Relayed()
    team.relay = relay
    send = AgentSend(team=team)
    now = await settled(
        send.call(_context(tmp_path), {"to": "lead#412", "content": "status?"}),
    )
    team.receive(sender="worker#415", recipient="Agent", content="ok?", kind="ask")
    _ = await settled(
        send.call(
            _context(tmp_path),
            {"to": "worker#415", "content": "yes", "delay": 1},
        ),
    )
    ((deliver, args),) = scheduled
    deliver(*args)
    assert now.text() == "Sent to lead#412; you are told if it does not arrive."
    assert send.reminder(_context(tmp_path)) == (
        "You: Agent. Another session's agent is LABEL#SESSION: its"
        " label, then its session, as Agent#412."
    )
    team.set_peer_messaging("Agent", False)
    assert send.reminder(_context(tmp_path)) == "You: Agent."
    assert relay.sent == [
        ("Agent", "lead#412", "status?", "ask"),
        ("Agent", "worker#415", "[delayed 1s] yes", "reply"),
    ]


def test_a_child_is_told_its_parent_and_whom_it_owes(tmp_path: Path) -> None:
    team = _team(tmp_path, "helper")
    send = AgentSend(team=team)
    team.send("Agent", "helper", "check the parser please")

    assert send.reminder(_context(tmp_path, label="helper")) == (
        "You: helper. Your parent is 'Agent'. Peers: Agent. You owe a reply, by"
        " AgentSend, to: Agent ('check the parser please')."
    )
    assert "owe" not in send.reminder(_context(tmp_path))


@pytest.mark.asyncio
async def test_a_reply_settles_what_was_owed_and_creates_no_debt(
    tmp_path: Path,
) -> None:
    team = _team(tmp_path, "helper")
    send = AgentSend(team=team)
    _ = await settled(
        send.call(_context(tmp_path), {"to": "helper", "content": "status?"}),
    )
    assert team.owes("helper") == {"Agent": "status?"}

    _ = await settled(
        send.call(
            _context(tmp_path, label="helper"),
            {"to": "parent", "content": "all green"},
        ),
    )

    assert (team.owes("helper"), team.owes("Agent")) == ({}, {})
    assert [m for m in _inbox(team, "Agent") if isinstance(m, AgentMessage)] == [
        AgentMessage(sender="helper", recipient="Agent", content="all green"),
    ]


@pytest.mark.asyncio
async def test_a_blank_reply_is_refused_settles_nothing_and_is_nudged(
    tmp_path: Path,
) -> None:
    team = _team(tmp_path)
    send = AgentSend(team=team)
    # A debtor without AgentSend is answered for, not nudged.
    _ = team.join(
        Agent(
            model=ScriptedProvider()["scripted"],
            tools=[send],
            tool_context=ToolContext(cwd=tmp_path),
        ),
        label="helper",
        parent="Agent",
    )
    helper = _context(tmp_path, label="helper")
    team.send("Agent", "helper", "status?")
    blank = {"to": "parent", "content": " "}

    with pytest.raises(ValueError, match="'content' is blank"):
        _ = await send.call(helper, blank).result
    runtime = team["helper"].runtime
    runtime.publish(
        types.ModelResponseCompleted(
            outcome=Succeeded(value=reply(calls=[call("AgentSend", **blank)])),
        ),
    )
    runtime.publish(AgentIdle())

    assert team.owes("helper") == {"Agent": "status?"}
    assert _inbox(team, "Agent") == []
    assert [
        m.subtype for m in _inbox(team, "helper") if isinstance(m, SystemMessage)
    ] == ["nudge"]
    _ = await settled(send.call(helper, {"to": "parent", "content": "all green"}))
    assert team.owes("helper") == {}
    assert _inbox(team, "Agent") == [
        AgentMessage(sender="helper", recipient="Agent", content="all green"),
    ]


@pytest.mark.asyncio
async def test_a_root_has_no_parent_to_send_to(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="You have no parent"):
        _ = (
            await AgentSend(team=_team(tmp_path))
            .call(_context(tmp_path), {"to": "parent", "content": "hi"})
            .result
        )


@pytest.mark.asyncio
async def test_a_root_that_may_spawn_starts_its_watcher_to_reach_its_parent(
    tmp_path: Path,
) -> None:
    team = Team(catalog=ModelCatalog(factories={"scripted": ScriptedProvider}))
    send = AgentSend(team=team)
    root = Agent(
        model=ScriptedProvider()["scripted"],
        tools=[send, AgentSpawn(team=team)],
        tool_context=ToolContext(cwd=tmp_path),
    )
    _ = team.join(root)
    async with team:
        first = await settled(
            send.call(
                _context(tmp_path),
                {"to": "parent", "content": "hold me to the goal"},
            ),
        )
        again = await settled(
            send.call(_context(tmp_path), {"to": "parent", "content": "and"}),
        )

        assert first.text() == (
            "Started your watcher, watcher, now your parent. Delivered to watcher."
        )
        assert again.text() == "Delivered to watcher."
        assert team.resolve("parent", by="Agent") == ["watcher"]
        assert team.owes("watcher") == {"Agent": "and"}
        watcher = team["watcher"]
        told = [
            m.content or ""
            for m in (*watcher.session, *_inbox(team, "watcher"))
            if isinstance(m, AgentMessage)
        ]
        assert told[0].startswith("<skill name='watch' source='builtin'>")
        assert told[1:] == ["hold me to the goal", "and"]
        assert list(team["watcher"].tools) == list(root.tools)


@pytest.mark.asyncio
async def test_a_root_kept_from_spawning_starts_no_watcher(tmp_path: Path) -> None:
    team = Team(catalog=ModelCatalog(factories={"scripted": ScriptedProvider}))
    send = AgentSend(team=team)
    root = Agent(
        model=ScriptedProvider()["scripted"],
        tools=[send, AgentSpawn(team=team)],
        allowed=["AgentSend"],
        tool_context=ToolContext(cwd=tmp_path),
    )
    _ = team.join(root)

    with pytest.raises(ValueError, match="You have no parent"):
        _ = await send.call(
            _context(tmp_path),
            {"to": "parent", "content": "hi"},
        ).result
    assert list(team) == ["Agent"]


def test_sends_to_the_parent_go_one_at_a_time(tmp_path: Path) -> None:
    # Two in one reply from a root would otherwise race to start two watchers.
    send = AgentSend(team=Mock(spec=Team))
    context = _context(tmp_path)

    assert send.serialize_key(context, {"to": "parent", "content": "a"}) == "parent"
    assert send.serialize_key(context, {"to": "Bob", "content": "a"}) is None


@pytest.mark.asyncio
async def test_user_is_told_on_the_screen_once_one_watches(tmp_path: Path) -> None:
    team = _team(tmp_path)
    send = AgentSend(team=team)
    with pytest.raises(ValueError, match="No user is watching"):
        _ = await send.call(_context(tmp_path), {"to": "user", "content": "hi"}).result
    shown: list[tuple[str, str]] = []
    team.to_user = lambda sender, text: shown.append((sender, text))
    team.ask("Agent", "what broke?")

    result = await settled(
        send.call(_context(tmp_path), {"to": "user", "content": "the parser"}),
    )

    assert result.text() == "Delivered to user."
    assert shown == [("Agent", "the parser")]
    assert team.owes("Agent") == {}


@pytest.mark.asyncio
async def test_a_message_reaches_the_inbox_signed_by_its_sender(tmp_path: Path) -> None:
    team = _team(tmp_path, "bob")

    result = await settled(
        AgentSend(team=team).call(
            _context(tmp_path),
            {"to": "bob", "content": "look at a.py"},
        ),
    )

    assert result.text() == "Delivered to bob."
    assert result.is_error is False
    assert result.result == AgentSendResult(to="bob")
    assert _inbox(team, "bob") == [
        AgentMessage(sender="Agent", recipient="bob", content="look at a.py"),
    ]


@pytest.mark.asyncio
async def test_a_message_to_oneself_without_a_delay_is_flagged(tmp_path: Path) -> None:
    team = _team(tmp_path)

    result = await settled(
        AgentSend(team=team).call(
            _context(tmp_path),
            {"to": "Agent", "content": "note to self"},
        ),
    )

    assert result.text().startswith("Delivered to Agent. Note: you sent yourself")
    assert len(_inbox(team, "Agent")) == 1


@pytest.mark.asyncio
async def test_an_unnamed_sender_signs_as_unknown_and_is_never_itself(
    tmp_path: Path,
) -> None:
    team = _team(tmp_path, "unknown")

    result = await settled(
        AgentSend(team=team).call(
            _context(tmp_path, label=""),
            {"to": "unknown", "content": "hi"},
        ),
    )

    assert result.text() == "Delivered to unknown."
    (message,) = _inbox(team, "unknown")
    assert isinstance(message, AgentMessage)
    assert message.sender == "unknown"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("arguments", "match"),
    [
        ({"to": "", "content": "hi"}, "'to' is required"),
        ({"to": "bob", "content": ""}, "'content' is blank"),
        ({"to": "bob", "content": " "}, "'content' is blank"),
        ({"to": "bob", "content": "\n\t ", "delay": 5}, "'content' is blank"),
        (
            {"to": "carol", "content": "hi"},
            r"Unknown agent 'carol'. Active: \['Agent', 'bob'\]",
        ),
        ({"to": "bob", "content": "hi", "delay": -1}, "'delay' must be at least 0"),
        ({"to": "bob"}, "Missing argument 'content'"),
    ],
)
async def test_a_send_that_cannot_be_delivered_is_refused(
    tmp_path: Path,
    arguments: dict[str, PlainTree],
    match: str,
) -> None:
    team = _team(tmp_path, "bob")

    with pytest.raises(ValueError, match=match):
        _ = await AgentSend(team=team).call(_context(tmp_path), arguments).result
    assert _inbox(team, "bob") == []


@pytest.mark.asyncio
async def test_a_delayed_message_reaches_whoever_holds_the_label_then(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    scheduled: list[tuple[float, Callable[..., object], tuple[object, ...]]] = []

    def later(delay: float, callback: Callable[..., object], *args: object) -> None:
        scheduled.append((delay, callback, args))

    monkeypatch.setattr(asyncio.get_running_loop(), "call_later", later)
    team = _team(tmp_path, "bob")
    old = team["bob"]

    result = await settled(
        AgentSend(team=team).call(
            _context(tmp_path),
            {"to": "bob", "content": "check back", "delay": 5},
        ),
    )
    assert _inbox(team, "bob") == []
    (delay, deliver, args) = scheduled[0]
    _ = team.leave("bob")
    new = _agent(tmp_path)
    _ = team.join(new, label="bob", parent="Agent")
    deliver(*args)
    _ = team.leave("bob")
    with caplog.at_level(logging.WARNING):
        deliver(*args)

    assert result.text() == "Scheduled for bob in 5s."
    assert result.result == AgentSendResult(to="bob", delay_sec=5)
    assert delay == 5
    assert new.runtime.inbox.drain_nowait() == [
        AgentMessage(
            sender="Agent",
            recipient="bob",
            content="[delayed 5s] check back",
        ),
    ]
    assert old.runtime.inbox.drain_nowait() == []
    assert any("which has left" in m for m in caplog.messages)


@pytest.mark.asyncio
async def test_a_delayed_reply_settles_the_debt_when_sent_not_when_it_lands(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scheduled: list[tuple[Callable[..., object], tuple[object, ...]]] = []

    def later(delay: float, callback: Callable[..., object], *args: object) -> None:
        del delay
        scheduled.append((callback, args))

    monkeypatch.setattr(asyncio.get_running_loop(), "call_later", later)
    team = _team(tmp_path, "bob")
    team.send("bob", "Agent", "status?")
    _ = _inbox(team, "Agent")

    _ = await settled(
        AgentSend(team=team).call(
            _context(tmp_path),
            {"to": "bob", "content": "done", "delay": 5},
        ),
    )
    assert team.owes("Agent") == {}
    ((deliver, args),) = scheduled
    deliver(*args)

    assert _inbox(team, "bob") == [
        AgentMessage(sender="Agent", recipient="bob", content="[delayed 5s] done"),
    ]
    assert team.owes("bob") == {}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("label", "arguments", "message"),
    [
        ("Agent", {"to": "", "content": "hi"}, "'to' is required."),
        (
            "Agent",
            {"to": "user", "content": " "},
            "'content' is blank: write the message.",
        ),
        ("Agent", {"to": "parent", "content": "hi"}, "You have no parent."),
        ("stranger", {"to": "parent", "content": "hi"}, "You have no parent."),
        (
            "Agent",
            {"to": "user", "content": "hi"},
            "No user is watching; there is no one to tell.",
        ),
    ],
)
async def test_each_refusal_says_exactly_why(
    tmp_path: Path,
    label: str,
    arguments: dict[str, PlainTree],
    message: str,
) -> None:
    with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
        _ = (
            await AgentSend(team=_team(tmp_path))
            .call(_context(tmp_path, label), arguments)
            .result
        )


@pytest.mark.asyncio
async def test_every_result_is_for_no_call_and_a_self_send_says_why_it_is_odd(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def later(delay: float, callback: Callable[..., object], *args: object) -> None:
        del delay, callback, args

    monkeypatch.setattr(asyncio.get_running_loop(), "call_later", later)
    team = _team(tmp_path, "bob")
    send = AgentSend(team=team)
    results = [
        await settled(send.call(_context(tmp_path), {"to": "Agent", "content": "x"})),
        await settled(send.call(_context(tmp_path), {"to": "bob", "content": "x"})),
        await settled(
            send.call(_context(tmp_path), {"to": "bob", "content": "x", "delay": 1}),
        ),
    ]
    assert [r.call_id for r in results] == ["", "", ""]
    assert [r.result for r in results] == [
        AgentSendResult(to="Agent"),
        AgentSendResult(to="bob"),
        AgentSendResult(to="bob", delay_sec=1),
    ]
    assert results[0].text() == (
        "Delivered to Agent. Note: you sent yourself a message without a delay;"
        " this is likely not intentional."
    )


def test_what_is_owed_to_two_is_listed_in_turn(tmp_path: Path) -> None:
    team = _team(tmp_path, "a", "b")
    team.send("Agent", "a", "one")
    team.send("b", "a", "two")
    assert (
        AgentSend(team=team)
        .reminder(_context(tmp_path, "a"))
        .endswith("You owe a reply, by AgentSend, to: Agent ('one'), b ('two').")
    )


def test_a_summary_keeps_the_message_s_trailing_spaces() -> None:
    send = AgentSend(team=Mock(spec=Team))
    assert send.summary({"to": "b", "content": "x  \n"}) == "AgentSend →b\nx  "


def test_a_message_for_one_who_left_is_logged_with_both_names(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    team = _team(tmp_path)
    with caplog.at_level(logging.WARNING, logger=agent_send.__name__):
        AgentSend(team=team)._deliver("gone", "Agent", "hi", "ask")
    assert caplog.messages == ["message from Agent to 'gone', which has left"]


def test_the_description_reads_as_utf8_whatever_the_locale(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    asked = _Asked()
    with monkeypatch.context() as patched:
        patched.setattr(Path, "read_text", asked)
        _ = runpy.run_path(
            agent_send.__file__ or "",
            run_name=f"{agent_send.__name__}_fresh",
        )

    assert asked.encodings["agentsend.md"] == "utf-8"
    assert agent_send.AgentSend is AgentSend


@dataclass(slots=True, kw_only=True)
class _Asked:
    """Read text as UTF-8, noting the encoding each read asked for."""

    encodings: dict[str, str | None] = field(default_factory=dict)

    def __get__(self, path: Path, owner: type[Path] | None = None) -> partial[str]:
        """Bind to the path read, as the method it stands in for would."""
        del owner
        return partial(self, path)

    def __call__(
        self,
        path: Path,
        encoding: str | None = None,
        errors: str | None = None,
        newline: str | None = None,
    ) -> str:
        del errors, newline
        self.encodings[path.name] = encoding
        return path.read_bytes().decode()


if __name__ == "__main__":
    from sagent.lib.testing.runner import test_main

    test_main(__file__)
