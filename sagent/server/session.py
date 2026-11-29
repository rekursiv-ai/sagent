"""Ownership and lifecycle for one live daemon session."""

from __future__ import annotations

from contextlib import AsyncExitStack
from pathlib import Path
from typing import TYPE_CHECKING, Self, cast

import asyncio

from wesearch.fetch import FetchSession

from sagent.agent.agent import Agent, default_system_prompt
from sagent.agent.agents_md import AgentsMdConfig
from sagent.agent.compaction.compactor import SummaryCompactor
from sagent.agent.compaction.pruner import Pruner
from sagent.agent.team import Team
from sagent.journal.jsonl import JsonlJournal
from sagent.providers.catalog import ModelCatalog, default_provider
from sagent.server.controller import AgentSessionController, Submission, SubmissionMode
from sagent.tools.builtin import builders
from sagent.tools.remote import RemoteSession
from sagent.tools.skill import Skill
from sagent.tools.types import ToolContext

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    from sagent.journal.types import Attachment
    from sagent.runtime import types

__all__ = ["AgentSession"]


class AgentSession:
    """Own native catalog, team, agent, remote tools, and journal resources."""

    def __init__(
        self,
        *,
        resources: AsyncExitStack,
        catalog: ModelCatalog,
        team: Team,
        agent: Agent,
        path: Path,
        controller: AgentSessionController,
    ) -> None:
        self._resources = resources
        self.catalog = catalog
        self.team = team
        self.agent = agent
        self.path = path
        self.controller = controller
        self._close_lock = asyncio.Lock()
        self._closed = False

    @classmethod
    async def open(
        cls,
        *,
        cwd: Path,
        path: Path,
        model_name: str,
        allowed_providers: str = "",
        tool_names: Sequence[str] | None = None,
        system_prompt: str | None = None,
        append_system_prompt: str = "",
        skill_directories: Sequence[Path] = (),
    ) -> Self:
        resources = AsyncExitStack()
        await resources.__aenter__()
        try:
            catalog = await resources.enter_async_context(ModelCatalog())
            if allowed_providers:
                catalog.allow(_comma_list(allowed_providers))
            team = await resources.enter_async_context(Team(catalog=catalog))
            fetch = await resources.enter_async_context(FetchSession())
            remote = await resources.enter_async_context(
                RemoteSession((), journal=path, team=team),
            )
            journal = await resources.enter_async_context(JsonlJournal(path))
            built = builders(cwd=cwd, team=team, remote=remote)
            if skill_directories:
                built["Skill"] = lambda: Skill(
                    additional_dirs=tuple(skill_directories),
                )
            names = list(built) if tool_names is None else list(tool_names)
            if names == ["none"]:
                names = []
            unknown = sorted(set(names) - set(built))
            if unknown:
                raise ValueError(
                    f"unknown tools {', '.join(unknown)}; known: {', '.join(built)}",
                )
            system = system_prompt
            if append_system_prompt:
                base = system if system is not None else default_system_prompt()
                system = f"{base}\n\n{append_system_prompt}"
            model = catalog.model(model_name, current=default_provider())
            agent = Agent(
                model=model,
                tools=[built[name]() for name in names],
                journal=journal,
                compactor=SummaryCompactor,
                pruner=Pruner,
                tool_context=ToolContext(cwd=cwd, fetch_session=fetch),
                agents_md=AgentsMdConfig(additional_dirs=tuple(skill_directories)),
                system_prompt=system,
                persistent_retry=True,
            )
            await agent.recall(catalog)
            await resources.enter_async_context(agent)
            team.join(agent, label="Agent")
            return cls(
                resources=resources,
                catalog=catalog,
                team=team,
                agent=agent,
                path=path,
                controller=AgentSessionController(team),
            )
        except BaseException:
            await resources.aclose()
            raise

    async def close(self) -> None:
        async with self._close_lock:
            if self._closed:
                return
            self.controller.unsubscribe_all()
            await self._resources.aclose()
            self._closed = True

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.close()

    @property
    def agents(self) -> Mapping[str, Agent]:
        return self.controller.agents

    def submit(
        self,
        text: str,
        *,
        agent_label: str = "Agent",
        mode: SubmissionMode = "immediate",
        attachments: tuple[Attachment, ...] = (),
    ) -> Submission:
        return self.controller.send(
            text,
            agent_label=agent_label,
            mode=mode,
            attachments=attachments,
        )

    def halt(self, *, agent_label: str = "Agent") -> bool:
        return self.controller.halt(agent_label=agent_label)

    def subscribe(
        self,
        observer: Callable[[str, types.RuntimeEvent], None],
        *,
        agent_label: str | None = None,
    ) -> Callable[[], None]:
        return self.controller.subscribe(observer, agent_label=agent_label)


def _comma_list(value: str) -> list[str]:
    return [part.strip() for part in value.split(",") if part.strip()]
