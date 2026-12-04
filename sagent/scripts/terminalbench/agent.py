"""Keep sagent and its subscription logins on the host of a Harbor trial."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, ClassVar, override

from harbor.agents.base import BaseAgent
from harbor.agents.capabilities import AgentCapabilities
from harbor.agents.options import AgentOptions

from sagent.agent.agent import Agent
from sagent.agent.agents_md import AgentsMdConfig
from sagent.agent.compaction.compactor import SummaryCompactor
from sagent.agent.compaction.pruner import Pruner
from sagent.journal.jsonl import JsonlJournal
from sagent.providers.catalog import ModelCatalog
from sagent.scripts.swebench.cli import usage
from sagent.scripts.terminalbench.shell import ContainerBash
from sagent.tools.types import ToolContext


if TYPE_CHECKING:
    from harbor.environments.base import BaseEnvironment
    from harbor.models.agent.context import AgentContext


class Sagent(BaseAgent):
    """Run sagent on the host with only Bash in the trial environment."""

    capabilities: ClassVar[AgentCapabilities] = AgentCapabilities(reasoning_effort=True)
    options_model: ClassVar[type[AgentOptions] | None] = AgentOptions

    @classmethod
    @override
    def name(cls) -> str:
        return "sagent"

    @override
    def version(self) -> str | None:
        return None

    @override
    async def setup(self, environment: BaseEnvironment) -> None:
        """Leave the task environment unchanged."""
        del environment

    @override
    async def run(
        self,
        instruction: str,
        environment: BaseEnvironment,
        context: AgentContext,
    ) -> None:
        """Run the trial and record token use in Harbor.

        Args:
          instruction: The task prompt.
          environment: The sandbox that handles Bash calls.
          context: Harbor's writable result for this trial.

        """
        provider, _, model_id = (self.model_name or "").partition("/")
        if (provider, model_id) not in {
            ("anthropic-cli", "opus-5.5"),
            ("openai-sub", "sol-6.2"),
            ("google-cli", "gemini-neon-4.0"),
        }:
            raise ValueError("Select the sagent model for the opus, sol, or neon pair.")
        options = self.options
        effort = None if options is None else options.reasoning_effort
        workdir = await environment.exec("pwd")
        if workdir.return_code != 0 or workdir.stdout is None or workdir.stdout == "":
            raise RuntimeError(
                "Harbor could not determine the trial working directory.",
            )
        try:
            async with (
                ModelCatalog() as catalog,
                JsonlJournal(self.logs_dir / "session.jsonl") as journal,
            ):
                model = catalog[provider][model_id]
                if effort is not None:
                    model.settings = model.capability.with_choices(
                        model.settings,
                        {"thinking_effort": effort},
                    )
                async with Agent(
                    model=model,
                    tools=[ContainerBash(environment=environment)],
                    journal=journal,
                    compactor=SummaryCompactor,
                    pruner=Pruner,
                    tool_context=ToolContext(cwd=Path(workdir.stdout.strip())),
                    agents_md=AgentsMdConfig(tiers=frozenset()),
                ) as agent:
                    await agent.send(instruction)
        finally:
            spent = usage("sagent", self.logs_dir)
            if spent is not None:
                context.n_input_tokens = spent.input_tokens
                context.n_output_tokens = spent.output_tokens
                context.cost_usd = spent.cost_usd
