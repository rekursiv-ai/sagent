"""Tests for the views: which agent the screen shows, and what follows the focus."""

from __future__ import annotations

from contextlib import AsyncExitStack
from typing import TYPE_CHECKING
from unittest.mock import MagicMock, PropertyMock, patch

import asyncio
import functools
import logging

from prompt_toolkit.keys import Keys

import pytest
import pytest_asyncio

from sagent.agent.agent import Agent
from sagent.agent.team import Team
from sagent.journal.types import AgentIdle, AssistantMessage, UserMessage
from sagent.model.scripted import ScriptedProvider, reply
from sagent.providers.catalog import ModelCatalog
from sagent.runtime import types
from sagent.tui import views as views_module
from sagent.tui.console import Title
from sagent.tui.prompt import Navigation
from sagent.tui.recording import RecordingPrinter
from sagent.tui.theme import ThemeState
from sagent.tui.views import Views


if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path

    from sagent.tui.slash import Commands


@pytest.fixture(autouse=True)
def working_directory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)


def _catalog() -> ModelCatalog:
    return ModelCatalog(factories={})


async def _open(stack: AsyncExitStack, *replies: str) -> Agent:
    provider = ScriptedProvider(replies=[reply(r) for r in replies])
    return await stack.enter_async_context(Agent(model=provider["scripted"]))


def _alone(root: Agent) -> Team:
    """Return a team of ``root`` alone, as a session with no child holds it."""
    team = Team(catalog=_catalog())
    _ = team.join(root)
    return team


async def _team(stack: AsyncExitStack) -> Team:
    """Return ``Agent``, and ``kid`` under it, a persistent child the team closes."""
    team = Team(catalog=_catalog())
    _ = team.join(await _open(stack, "root says"))
    kid = Agent(model=ScriptedProvider(replies=[reply("kid says")])["scripted"])
    closing = AsyncExitStack()
    await closing.enter_async_context(kid)
    _ = team.join(kid, label="kid", parent="Agent", closing=closing)
    stack.push_async_callback(team.aclose)
    return team


async def _idle(agent: Agent) -> None:
    """Wait until ``agent`` next goes idle."""
    idle = asyncio.Event()

    def watch(event: types.RuntimeEvent) -> None:
        if isinstance(event, AgentIdle):
            idle.set()

    agent.runtime.observers.append(watch)
    try:
        await asyncio.wait_for(idle.wait(), timeout=5)
    finally:
        agent.runtime.observers.remove(watch)


@pytest_asyncio.fixture
async def stack() -> AsyncIterator[AsyncExitStack]:
    async with AsyncExitStack() as stack:
        yield stack


@pytest.mark.asyncio
async def test_the_root_is_shown_first_its_session_replayed(
    stack: AsyncExitStack,
) -> None:
    root = await _open(stack)
    root.session.append(UserMessage(content="earlier"))
    printer = RecordingPrinter()

    views = Views(root, team=_alone(root), printer=printer, catalog=_catalog())

    assert views.current.agent is root
    assert views.theme.current.name == "default"
    assert "earlier" in printer.text
    assert views.toolbar() == views.current.status.frame()
    for observer in (views.current.scrollback, views.current.status, views.title):
        assert observer in root.runtime.observers
    root.runtime.observers.remove(views.current.status)
    await views.aclose()
    for observer in (views.current.scrollback, views.current.status, views.title):
        assert observer not in root.runtime.observers


@pytest.mark.asyncio
async def test_a_message_to_the_user_names_the_user_as_its_recipient(
    stack: AsyncExitStack,
) -> None:
    team = await _team(stack)
    printer = RecordingPrinter()
    views = Views(team["Agent"], team=team, printer=printer, catalog=_catalog())

    team.send("kid", "user", "pong")

    assert "kid→user: pong" in printer.text
    await views.aclose()
    assert team.to_user is None


@pytest.mark.asyncio
async def test_focus_moves_the_scrollback_and_what_is_typed(
    stack: AsyncExitStack,
) -> None:
    team = await _team(stack)
    root, kid = team["Agent"], team["kid"]
    kid.session.append(AssistantMessage(content="kid before"))
    printer, switched = RecordingPrinter(), list[str]()
    views = Views(
        root,
        team=team,
        printer=printer,
        catalog=_catalog(),
        switched=lambda: switched.append(views.current.label),
    )
    before = views.current

    views.focus("kid")
    views.focus("kid")

    shown = views.current
    assert (shown.label, shown.agent, shown.parent, switched) == (
        "kid",
        kid,
        "Agent",
        ["kid"],
    )
    assert printer.text.index("── kid ──") < printer.text.index("kid before")
    assert before.scrollback not in root.runtime.observers
    assert before.status in root.runtime.observers
    assert shown.scrollback in kid.runtime.observers
    assert views.title in kid.runtime.observers
    assert views.title not in root.runtime.observers
    await shown.commands("hello kid")
    await _idle(kid)
    assert "kid says" in printer.text
    assert "root says" not in printer.text

    views.focus("Agent")

    assert views.current is before
    await views.aclose()
    for agent in (root, kid):
        assert not {before.status, before.scrollback, views.title} & set(
            agent.runtime.observers,
        )


@pytest.mark.asyncio
async def test_slash_focus_reaches_the_views(stack: AsyncExitStack) -> None:
    team = await _team(stack)
    views = Views(
        team["Agent"],
        team=team,
        printer=RecordingPrinter(),
        catalog=_catalog(),
    )

    await views.current.commands("/focus kid")

    assert views.current.label == "kid"
    await views.aclose()


@pytest.mark.asyncio
async def test_an_unknown_label_is_refused(stack: AsyncExitStack) -> None:
    root = await _open(stack)
    views = Views(
        root,
        team=_alone(root),
        printer=RecordingPrinter(),
        catalog=_catalog(),
    )

    with pytest.raises(KeyError):
        views.focus("nobody")
    await views.aclose()


@pytest.mark.asyncio
async def test_when_the_shown_agent_leaves_its_parent_is_shown(
    stack: AsyncExitStack,
) -> None:
    team = await _team(stack)
    printer = RecordingPrinter()
    views = Views(team["Agent"], team=team, printer=printer, catalog=_catalog())
    views.focus("kid")
    gone = views.current

    await team.kill("kid")
    views.follow()

    assert views.current.label == "Agent"
    assert "[kid stopped]" in printer.text
    assert gone.status not in gone.agent.runtime.observers
    await views.aclose()


@pytest.mark.asyncio
async def test_with_its_parent_gone_too_the_root_is_shown(
    stack: AsyncExitStack,
) -> None:
    team = await _team(stack)
    grand = await _open(stack)
    _ = team.join(grand, label="grand", parent="kid")
    views = Views(
        team["Agent"],
        team=team,
        printer=RecordingPrinter(),
        catalog=_catalog(),
    )
    views.focus("grand")

    _ = team.leave("grand")
    _ = team.leave("kid")
    views.follow()

    assert views.current.label == "Agent"
    await views.aclose()


@pytest.mark.asyncio
async def test_a_gone_grandchild_hands_the_focus_to_its_parent_not_the_root(
    stack: AsyncExitStack,
) -> None:
    team = await _team(stack)
    _ = team.join(await _open(stack), label="grand", parent="kid")
    views = Views(
        team["Agent"],
        team=team,
        printer=RecordingPrinter(),
        catalog=_catalog(),
    )
    views.focus("grand")

    _ = team.leave("grand")
    views.follow()

    assert (views.current.label, views.current.agent) == ("kid", team["kid"])
    await views.aclose()


@pytest.mark.asyncio
async def test_a_label_taken_by_a_new_agent_gets_a_new_view(
    stack: AsyncExitStack,
) -> None:
    team = await _team(stack)
    views = Views(
        team["Agent"],
        team=team,
        printer=RecordingPrinter(),
        catalog=_catalog(),
    )
    views.focus("kid")
    old = views.current
    views.focus("Agent")

    _ = team.leave("kid")
    _ = team.join(await _open(stack), label="kid", parent="Agent")
    views.follow()
    assert old.status not in old.agent.runtime.observers
    views.focus("kid")

    assert views.current is not old
    assert views.current.agent is team["kid"]
    await views.aclose()


@pytest.mark.asyncio
async def test_watch_follows_until_cancelled(stack: AsyncExitStack) -> None:
    team = await _team(stack)
    views = Views(
        team["Agent"],
        team=team,
        printer=RecordingPrinter(),
        catalog=_catalog(),
    )
    views.focus("kid")
    watching = asyncio.create_task(views.watch(interval_sec=0))

    await team.kill("kid")
    for _ in range(5):
        await asyncio.sleep(0)

    assert views.current.label == "Agent"
    watching.cancel()
    await views.aclose()


@pytest.mark.asyncio
async def test_watch_ticks_each_fifth_of_a_second_by_default(
    stack: AsyncExitStack,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = await _open(stack)
    views = Views(
        root,
        team=_alone(root),
        printer=RecordingPrinter(),
        catalog=_catalog(),
    )
    waits: list[float] = []

    async def cancelled(delay_sec: float) -> None:
        waits.append(delay_sec)
        raise asyncio.CancelledError

    with monkeypatch.context() as patched:
        patched.setattr(asyncio, "sleep", cancelled)
        with pytest.raises(asyncio.CancelledError):
            await views.watch()

    assert waits == [0.2]
    await views.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize(("show", "printed"), [(True, True), (False, False)])
async def test_what_happens_while_held_prints_on_release_if_shown(
    stack: AsyncExitStack,
    show: bool,
    printed: bool,
) -> None:
    root = await _open(stack, "said while held")
    printer = RecordingPrinter()
    views = Views(root, team=_alone(root), printer=printer, catalog=_catalog())

    views.hold()
    root.runtime.push(UserMessage(content="go"))
    await _idle(root)
    assert "said while held" not in printer.text
    views.release(show=show)

    assert ("said while held" in printer.text) is printed
    assert views.current.scrollback in root.runtime.observers
    await views.aclose()


@pytest.mark.asyncio
async def test_kill_refuses_the_root_and_a_child_its_spawner_closes(
    stack: AsyncExitStack,
) -> None:
    team = await _team(stack)
    _ = team.join(await _open(stack), label="oneshot", parent="Agent")
    views = Views(
        team["Agent"],
        team=team,
        printer=RecordingPrinter(),
        catalog=_catalog(),
    )

    assert views.kill("Agent") == "Agent ends with /quit"
    assert views.kill("oneshot") == "oneshot is not a persistent agent"
    assert views.kill("kid") == "killing kid"
    await views.aclose()

    assert "kid" not in team


@pytest.mark.asyncio
async def test_a_lone_agent_cannot_be_killed(stack: AsyncExitStack) -> None:
    root = await _open(stack)
    views = Views(
        root,
        team=_alone(root),
        printer=RecordingPrinter(),
        catalog=_catalog(),
    )

    assert views.kill("Agent") == "Agent ends with /quit"
    await views.aclose()


@pytest.mark.asyncio
async def test_a_kill_that_fails_prints_why(
    stack: AsyncExitStack,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    team = await _team(stack)
    printer = RecordingPrinter(width=22)
    views = Views(team["Agent"], team=team, printer=printer, catalog=_catalog())

    async def fail(label: str) -> None:
        raise RuntimeError(f"cannot kill {label}")

    monkeypatch.setattr(team, "kill", fail)
    _ = views.kill("kid")
    await views.aclose()

    # A sentence wraps between words, never inside one.
    assert "RuntimeError:" in printer.text
    assert "cannot kill kid" in printer.text


@pytest.mark.asyncio
async def test_cancel_ends_a_job_or_says_it_already_ended(
    stack: AsyncExitStack,
) -> None:
    root = await _open(stack)
    views = Views(
        root,
        team=_alone(root),
        printer=RecordingPrinter(),
        catalog=_catalog(),
    )
    cancelled = MagicMock()
    jobs = {"w1": MagicMock(spec=types.Job, cancel=cancelled)}
    with patch.object(
        type(root.runtime),
        "jobs",
        new_callable=PropertyMock,
        return_value=jobs,
    ):
        assert views.cancel("Agent", "w1") == "cancelled w1"
        cancelled.assert_called_once_with()
        del jobs["w1"]
        assert views.cancel("Agent", "w1") == "w1 already ended"
        cancelled.assert_called_once_with()
    await views.aclose()


@pytest.mark.asyncio
async def test_each_agent_has_its_own_screen_and_the_shown_one_rules(
    stack: AsyncExitStack,
) -> None:
    team = await _team(stack)
    printer = RecordingPrinter()
    views = Views(team["Agent"], team=team, printer=printer, catalog=_catalog())

    seen: list[bool] = []
    await views.current.commands("/send kid /screen.thinking show")
    seen.append(printer.show_thinking)
    views.focus("kid")
    seen.append(printer.show_thinking)
    await views.current.commands("/screen.thinking hide")
    seen.append(printer.show_thinking)
    views.focus("Agent")
    await views.current.commands("/send kid /screen.thinking show")
    seen.append(printer.show_thinking)

    assert seen == [False, True, False, False]
    assert views.screen("kid").show_thinking is True
    await views.aclose()


@pytest.mark.asyncio
async def test_an_agent_that_joins_takes_up_what_its_ancestors_chose(
    stack: AsyncExitStack,
) -> None:
    team = await _team(stack)
    views = Views(
        team["Agent"],
        team=team,
        printer=RecordingPrinter(),
        catalog=_catalog(),
    )
    await views.current.commands("/screen.thinking hide")
    _ = team.join(await _open(stack), label="late", parent="kid")

    views.follow()
    await views.aclose()

    assert views.screen("late").show_thinking is False
    assert views.screen("kid").show_thinking is False


@pytest.mark.asyncio
async def test_a_view_is_built_on_its_own_agent_s_parts(stack: AsyncExitStack) -> None:
    team = await _team(stack)
    catalog = _catalog()
    views = Views(team["Agent"], team=team, printer=RecordingPrinter(), catalog=catalog)
    team["kid"].spend_usd = 0.75
    views.focus("kid")
    view, kid = views.current, team["kid"]

    assert views.catalog is catalog
    assert isinstance(views.title, Title)
    assert views.title in kid.runtime.observers
    assert view.status in kid.runtime.observers
    assert view.status.spend == kid.spend_usd
    assert "$0.75" in views.toolbar()
    assert view.scrollback.tools is kid.tools
    assert view.scrollback.home == kid.runtime.tool_context.origin
    assert view.deferred.runtime is kid.runtime
    assert view.deferred.panes is view.panes
    # Enter while the agent is busy stages what was typed in this view's panes.
    enter = next(b for b in view.keys.bindings if b.keys == (Keys.ControlM,))
    handler = enter.handler
    assert isinstance(handler, functools.partial)
    assert handler.args[:2] == (kid.runtime, view.panes)
    assert isinstance(handler.args[2], Navigation)
    commands = view.commands
    assert (commands.agent, commands.catalog, commands.team) == (kid, catalog, team)
    assert commands.panes is view.panes
    assert commands.screen is views.screen("kid")
    await views.aclose()


@pytest.mark.asyncio
async def test_closing_drops_what_was_held_and_keeps_the_team_s_other_listener(
    stack: AsyncExitStack,
) -> None:
    root = await _open(stack, "said while held")
    printer = RecordingPrinter()
    views = Views(root, team=_alone(root), printer=printer, catalog=_catalog())
    views.hold()
    root.runtime.push(UserMessage(content="go"))
    await _idle(root)
    held = views._held
    assert held is not None
    root.runtime.observers.remove(held.append)

    await views.aclose()

    assert "said while held" not in printer.text
    team = await _team(stack)
    other = Views(team["Agent"], team=team, printer=printer, catalog=_catalog())

    def listener(sender: str, text: str) -> None:
        del sender, text

    team.to_user = listener
    await other.aclose()
    assert team.to_user is listener


@pytest.mark.asyncio
async def test_focusing_the_shown_label_anew_for_a_new_agent_shows_it(
    stack: AsyncExitStack,
) -> None:
    team = await _team(stack)
    views = Views(
        team["Agent"],
        team=team,
        printer=RecordingPrinter(),
        catalog=_catalog(),
    )
    views.focus("kid")
    old = views.current
    _ = team.leave("kid")
    _ = team.join(await _open(stack), label="kid", parent="Agent")

    views.focus("kid")

    assert views.current is not old
    assert views.current.agent is team["kid"]
    await views.aclose()


@pytest.mark.asyncio
async def test_an_agent_gone_and_back_takes_up_its_ancestors_choices_again(
    stack: AsyncExitStack,
) -> None:
    team = await _team(stack)
    views = Views(
        team["Agent"],
        team=team,
        printer=RecordingPrinter(),
        catalog=_catalog(),
    )
    views.focus("kid")
    views.focus("Agent")
    await views.current.commands("/screen.thinking hide")
    await views.current.commands("/send kid /screen.thinking show")
    _ = team.leave("kid")
    views.follow()
    _ = team.join(await _open(stack), label="kid", parent="Agent")

    views.follow()
    await views.aclose()

    assert views.screen("kid").show_thinking is False


@pytest.mark.asyncio
async def test_an_agent_that_takes_a_gone_one_s_label_takes_none_of_its_screen(
    stack: AsyncExitStack,
) -> None:
    team = await _team(stack)
    views = Views(
        team["Agent"],
        team=team,
        printer=RecordingPrinter(),
        catalog=_catalog(),
    )
    views.screen("Agent").show_thinking = True
    await views.current.commands("/send kid /screen.thinking show")
    assert views.screen("kid").show_thinking is True
    await team.kill("kid")
    views.follow()
    _ = team.join(await _open(stack), label="kid", parent="Agent")
    views.follow()
    assert views.screen("kid").show_thinking is False
    # A shown agent whose label is taken again before the screen next looks.
    views.focus("kid")
    await views.current.commands("/screen.thinking show")
    views.focus("Agent")
    _ = team.leave("kid")
    _ = team.join(await _open(stack), label="kid", parent="Agent")

    views.follow()
    await views.aclose()

    assert views.screen("kid").show_thinking is False
    assert views.screen("Agent").show_thinking is True


@pytest.mark.asyncio
async def test_each_agent_inherits_once(
    stack: AsyncExitStack,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    team = await _team(stack)
    views = Views(
        team["Agent"],
        team=team,
        printer=RecordingPrinter(),
        catalog=_catalog(),
    )
    asked: list[str] = []
    root = views.current.commands

    async def counted(of: Team, label: str) -> Commands:
        assert of is team
        asked.append(label)
        return root

    monkeypatch.setattr(root, "child_commands", counted)
    _ = team.join(await _open(stack), label="late", parent="Agent")
    views.follow()
    views.follow()
    await views.aclose()

    assert asked.count("late") == 1


@pytest.mark.asyncio
async def test_an_agent_that_leaves_before_it_inherits_is_skipped(
    stack: AsyncExitStack,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    team = await _team(stack)
    views = Views(
        team["Agent"],
        team=team,
        printer=RecordingPrinter(),
        catalog=_catalog(),
    )
    asked: list[str] = []
    root = views.current.commands

    async def counted(of: Team, label: str) -> Commands:
        assert of is team
        asked.append(label)
        return root

    monkeypatch.setattr(root, "child_commands", counted)
    _ = team.join(await _open(stack), label="brief", parent="Agent")
    views.follow()
    _ = team.leave("brief")

    await views.aclose()

    assert "brief" not in asked


@pytest.mark.asyncio
async def test_a_failed_kill_is_logged_with_its_trace(
    stack: AsyncExitStack,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    team = await _team(stack)
    views = Views(
        team["Agent"],
        team=team,
        printer=RecordingPrinter(),
        catalog=_catalog(),
    )

    async def fail(label: str) -> None:
        raise RuntimeError(f"cannot kill {label}")

    monkeypatch.setattr(team, "kill", fail)
    with caplog.at_level(logging.WARNING, logger=views_module.__name__):
        _ = views.kill("kid")
        await views.aclose()

    (record,) = caplog.records
    assert record.getMessage() == "a task of the views failed"
    assert isinstance(record.exc_info, tuple)
    assert record.exc_info[0] is RuntimeError
    assert not views._tasks


@pytest.mark.asyncio
async def test_theme_belongs_to_the_terminal_across_agent_focus(
    stack: AsyncExitStack,
) -> None:
    team = await _team(stack)
    theme = ThemeState()
    theme.select("light")
    views = Views(
        team["Agent"],
        team=team,
        printer=RecordingPrinter(),
        catalog=_catalog(),
        theme=theme,
    )
    await views.current.commands("/screen.theme dark")
    assert theme.current.name == "dark"
    assert "screen.theme" not in team.choices.get("Agent", {})
    views.focus("kid")
    await views.current.commands("/screen.theme default")
    assert theme.current.name == "default"
    views.focus("Agent")
    assert views.theme is theme
    await views.aclose()


if __name__ == "__main__":
    from sagent.lib.testing.runner import test_main

    test_main(__file__)
