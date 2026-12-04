from abc import ABC, abstractmethod
from pathlib import Path
from typing import ClassVar

import logging

from harbor.agents.capabilities import AgentCapabilities
from harbor.agents.options import AgentOptions
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext

class BaseAgent(ABC):
    logs_dir: Path
    model_name: str | None
    logger: logging.Logger
    session_id: str | None
    options: AgentOptions | None
    capabilities: ClassVar[AgentCapabilities]
    options_model: ClassVar[type[AgentOptions] | None]
    def __init__(
        self,
        logs_dir: Path,
        model_name: str | None = None,
        logger: logging.Logger | None = None,
        **kwargs: object,
    ) -> None: ...
    # A staticmethod in Harbor; every caller calls it with no arguments, so a
    # classmethod types the same calls and admits the house-style override.
    @classmethod
    @abstractmethod
    def name(cls) -> str: ...
    @abstractmethod
    def version(self) -> str | None: ...
    @abstractmethod
    async def setup(self, environment: BaseEnvironment) -> None: ...
    @abstractmethod
    async def run(
        self,
        instruction: str,
        environment: BaseEnvironment,
        context: AgentContext,
    ) -> None: ...
