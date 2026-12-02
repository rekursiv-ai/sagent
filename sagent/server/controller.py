"""UI-neutral control over live native Sagent agents."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from sagent.journal.types import AgentIdle, Attachment, ModelIdle, UserMessage
from sagent.runtime import types

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from sagent.agent.agent import Agent

__all__ = ["AgentSessionController", "Submission", "SubmissionMode"]

type SubmissionMode = Literal["immediate", "queued", "deferred"]


@dataclass(frozen=True, slots=True)
class Submission:
    """A receipt for input accepted by one native runtime."""

    id: str
    agent_label: str
    text: str
    mode: SubmissionMode


class AgentSessionController:
    """Dispatch input and observe agents without owning their resources."""

    def __init__(self, agents: Mapping[str, Agent]) -> None:
        self._agents = agents
        self._sequence = 0
        self._subscriptions: dict[
            str,
            dict[
                Callable[[types.RuntimeEvent], None],
                tuple[Agent, Callable[[types.RuntimeEvent], None]],
            ],
        ] = {}

    @property
    def agents(self) -> Mapping[str, Agent]:
        return self._agents

    def send(
        self,
        text: str,
        *,
        agent_label: str = "Agent",
        mode: SubmissionMode = "immediate",
        attachments: tuple[Attachment, ...] = (),
    ) -> Submission:
        if not text.strip():
            raise ValueError("text must be a non-empty string")
        agent = self._agent(agent_label)
        due_after = {
            "immediate": None,
            "queued": ModelIdle,
            "deferred": AgentIdle,
        }.get(mode)
        if mode not in ("immediate", "queued", "deferred"):
            raise ValueError(f"unknown submission mode {mode!r}")
        self._sequence += 1
        agent.runtime.push(
            UserMessage(content=text, attachments=attachments, due_after=due_after),
        )
        return Submission(
            id=f"submission-{self._sequence}",
            agent_label=agent_label,
            text=text,
            mode=mode,
        )

    def halt(self, *, agent_label: str = "Agent") -> bool:
        agent = self._agent(agent_label)
        if agent.runtime.is_idle:
            return False
        agent.runtime.halt()
        return True

    def subscribe(
        self,
        observer: Callable[[str, types.RuntimeEvent], None],
        *,
        agent_label: str | None = None,
    ) -> Callable[[], None]:
        labels = (agent_label,) if agent_label is not None else tuple(self._agents)
        entries: list[tuple[str, Callable[[types.RuntimeEvent], None]]] = []
        for label in labels:
            agent = self._agent(label)
            existing = self._subscriptions.get(label, {}).get(observer)
            if existing is not None and existing[1] in agent.runtime.observers:
                continue

            def forward(event: types.RuntimeEvent, label: str = label) -> None:
                observer(label, event)

            agent.runtime.observers.append(forward)
            self._subscriptions.setdefault(label, {})[observer] = (agent, forward)
            entries.append((label, forward))

        def remove() -> None:
            for label, forward in entries:
                agent = self._subscriptions.get(label, {}).get(observer, (None, None))[0]
                if agent is not None and forward in agent.runtime.observers:
                    agent.runtime.observers.remove(forward)
                subscriptions = self._subscriptions.get(label)
                current = subscriptions.get(observer) if subscriptions is not None else None
                if current is not None and current[1] is forward:
                    subscriptions.pop(observer, None)
                    if not subscriptions:
                        self._subscriptions.pop(label, None)

        return remove

    def unsubscribe_all(self) -> None:
        for label, subscriptions in tuple(self._subscriptions.items()):
            for agent, forward in subscriptions.values():
                if forward in agent.runtime.observers:
                    agent.runtime.observers.remove(forward)
        self._subscriptions.clear()

    def refresh(self) -> None:
        """Reconcile subscriptions after native Team membership changes."""
        current = set(self._agents)
        for label, subscriptions in tuple(self._subscriptions.items()):
            if label in current:
                continue
            for agent, forward in subscriptions.values():
                if forward in agent.runtime.observers:
                    agent.runtime.observers.remove(forward)
            self._subscriptions.pop(label, None)
        observers = {
            observer
            for subscriptions in self._subscriptions.values()
            for observer in subscriptions
        }
        for observer in observers:
            self.subscribe(observer)

    def _agent(self, label: str) -> Agent:
        try:
            return self._agents[label]
        except KeyError:
            raise ValueError(f"unknown agent {label!r}") from None
