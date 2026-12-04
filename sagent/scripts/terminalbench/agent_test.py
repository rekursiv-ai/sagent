"""Test the Harbor adapter without installing Harbor or starting a trial."""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass, field
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING, Final, Protocol, TypedDict, cast
from unittest.mock import AsyncMock, Mock

import sys

import pytest

from sagent.agent.agent import Agent
from sagent.agent.compaction.compactor import SummaryCompactor
from sagent.agent.compaction.pruner import Pruner
from sagent.scripts.swebench.cli import Usage
from sagent.scripts.terminalbench.shell import ContainerBash


if TYPE_CHECKING:
    from sagent.agent.agents_md import AgentsMdConfig
    from sagent.tools.types import ToolContext


_THIS: Final[Path] = Path(__file__).resolve()
_CWD: Final[Path] = _THIS.parent


@dataclass(frozen=True, slots=True, kw_only=True)
class _ExecResult:
    return_code: int = 0
    stdout: str | None = "/app\n"
    stderr: str | None = None


@dataclass(slots=True, kw_only=True)
class _TrialContext:
    n_input_tokens: int | None = None
    n_output_tokens: int | None = None
    cost_usd: float | None = None


class _BaseAgent:
    def __init__(self, logs_dir: Path, model_name: str | None = None) -> None:
        self.logs_dir = logs_dir
        self.model_name = model_name
        self.options: _Options | None = None


@dataclass(slots=True, kw_only=True)
class _Capabilities:
    reasoning_effort: bool = False


@dataclass(slots=True, kw_only=True)
class _Options:
    reasoning_effort: str | None = None


@dataclass(slots=True, kw_only=True)
class _Environment:
    result: _ExecResult = _ExecResult()
    calls: list[tuple[str, int | None]] = field(default_factory=list)

    async def exec(
        self,
        command: str,
        *,
        timeout_sec: int | None = None,
    ) -> _ExecResult:
        self.calls.append((command, timeout_sec))
        return self.result


class _TrialAgent(Protocol):
    options: _Options | None
    capabilities: _Capabilities

    def name(self) -> str: ...

    def version(self) -> str | None: ...

    async def setup(self, environment: _Environment) -> None: ...

    async def run(
        self,
        instruction: str,
        environment: _Environment,
        context: _TrialContext,
    ) -> None: ...


class _CreateAgent(Protocol):
    def __call__(self, logs_dir: Path, *, model_name: str | None) -> _TrialAgent: ...


class _Adapter(Protocol):
    Sagent: _CreateAgent


@dataclass(frozen=True, slots=True, kw_only=True)
class _Capability:
    with_choices: Mock


@dataclass(slots=True, kw_only=True)
class _Model:
    settings: object
    capability: _Capability


class _RunnerArgs(TypedDict):
    model: _Model
    journal: object
    compactor: type[SummaryCompactor]
    pruner: type[Pruner]
    tool_context: ToolContext
    agents_md: AgentsMdConfig
    tools: list[ContainerBash]


@pytest.fixture
def adapter(monkeypatch: pytest.MonkeyPatch) -> _Adapter:
    for cls, module_name, symbol in (
        (_BaseAgent, "harbor.agents.base", "BaseAgent"),
        (_Capabilities, "harbor.agents.capabilities", "AgentCapabilities"),
        (_Options, "harbor.agents.options", "AgentOptions"),
    ):
        fake = ModuleType(module_name)
        vars(fake)[symbol] = cls
        monkeypatch.setitem(sys.modules, module_name, fake)
    spec = spec_from_file_location(__name__.removesuffix("_test"), _CWD / "agent.py")
    assert spec is not None
    assert spec.loader is not None
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return cast(_Adapter, module)


@pytest.mark.asyncio
@pytest.mark.parametrize("model", [None, "openai-sub/other", "other/sol-6.2"])
async def test_rejects_unsupported_models(
    adapter: _Adapter,
    tmp_path: Path,
    model: str | None,
) -> None:
    agent = adapter.Sagent(tmp_path, model_name=model)
    environment = _Environment()
    with pytest.raises(ValueError, match="Select the sagent model"):
        await agent.run("task", environment, _TrialContext())
    assert environment.calls == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "result",
    [_ExecResult(return_code=1), _ExecResult(stdout=None), _ExecResult(stdout="")],
)
async def test_rejects_missing_trial_directory(
    adapter: _Adapter,
    tmp_path: Path,
    result: _ExecResult,
) -> None:
    agent = adapter.Sagent(tmp_path, model_name="openai-sub/sol-6.2")
    environment = _Environment(result=result)
    with pytest.raises(RuntimeError, match="trial working directory"):
        await agent.run("task", environment, _TrialContext())
    assert environment.calls == [("pwd", None)]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("model_name", "effort", "failed"),
    [
        ("openai-sub/sol-6.2", "high", True),
        ("anthropic-cli/opus-5.5", None, False),
        ("google-cli/gemini-neon-4.0", "low", False),
    ],
)
async def test_runs_in_trial_and_reports_spend(
    adapter: _Adapter,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    model_name: str,
    effort: str | None,
    failed: bool,
) -> None:
    environment = _Environment()
    agent = adapter.Sagent(tmp_path, model_name=model_name)
    if effort is not None:
        agent.options = _Options(reasoning_effort=effort)
    assert agent.name() == "sagent"
    assert agent.version() is None
    assert agent.capabilities.reasoning_effort
    await agent.setup(environment)
    assert environment.calls == []

    provider, model_id = model_name.split("/")
    original_settings, selected_settings, journal = object(), object(), object()
    with_choices = Mock(return_value=selected_settings)
    model = _Model(
        settings=original_settings,
        capability=_Capability(with_choices=with_choices),
    )
    monkeypatch.setattr(
        adapter,
        "ModelCatalog",
        Mock(return_value=nullcontext({provider: {model_id: model}})),
    )
    open_journal = Mock(return_value=nullcontext(journal))
    monkeypatch.setattr(adapter, "JsonlJournal", open_journal)
    send = AsyncMock(side_effect=RuntimeError("trial failed") if failed else None)
    start_agent = Mock(return_value=nullcontext(Mock(spec=Agent, send=send)))
    monkeypatch.setattr(adapter, "Agent", start_agent)
    spent = Usage(cost_usd=0.25, input_tokens=10, output_tokens=20) if failed else None
    usage = Mock(return_value=spent)
    monkeypatch.setattr(adapter, "usage", usage)

    context = _TrialContext()
    if failed:
        with pytest.raises(RuntimeError, match="trial failed"):
            await agent.run("task", environment, context)
    else:
        await agent.run("task", environment, context)
    if effort is None:
        with_choices.assert_not_called()
        assert model.settings is original_settings
    else:
        with_choices.assert_called_once_with(
            original_settings,
            {"thinking_effort": effort},
        )
        assert model.settings is selected_settings
    send.assert_awaited_once_with("task")
    assert environment.calls == [("pwd", None)]
    open_journal.assert_called_once_with(tmp_path / "session.jsonl")
    usage.assert_called_once_with("sagent", tmp_path)
    assert start_agent.call_args is not None
    kwargs = cast(_RunnerArgs, start_agent.call_args.kwargs)
    assert kwargs["model"] is model
    assert kwargs["journal"] is journal
    assert kwargs["compactor"] is SummaryCompactor
    assert kwargs["pruner"] is Pruner
    assert kwargs["tool_context"].cwd == Path("/app")
    assert kwargs["agents_md"].tiers == frozenset()
    assert kwargs["tools"] == [ContainerBash(environment=environment)]
    assert context == (
        _TrialContext(n_input_tokens=10, n_output_tokens=20, cost_usd=0.25)
        if failed
        else _TrialContext()
    )


if __name__ == "__main__":
    from sagent.lib.testing.runner import test_main

    test_main(__file__)
