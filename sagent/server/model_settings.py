"""Project Sagent's native model settings owner over the daemon protocol."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, cast

from sagent.providers.types import HasLogin
from sagent.settings.model import AgentModel

if TYPE_CHECKING:
    from treekle import PlainTree

    from sagent.agent.agent import Agent
    from sagent.agent.team import Team
    from sagent.model.capability import ModelCapability, ModelSettingName
    from sagent.providers.types import ModelCatalog

__all__ = ["apply", "snapshot", "usage"]


async def snapshot(agent: Agent, team: Team) -> dict[str, object]:
    """Return current model settings using the native model/settings objects."""
    model = agent.model
    capability = model.capability
    settings = model.settings
    provider = model.provider
    owner = AgentModel(agent=agent, catalog=team.catalog)
    accounts = ["default"]
    if isinstance(provider, HasLogin):
        accounts.extend(a for a in provider.logins.accounts() if a != "default")
    return {
        "status": "ready",
        "agentLabel": agent.runtime.tool_context.label,
        "availableScopes": ["current-agent"],
        "selectedScope": "current-agent",
        "provider": {
            "providers": list(team.catalog.factories),
            "configuredProviders": list(team.catalog.factories),
            "currentProvider": provider.name,
            "accounts": accounts,
            "currentAccount": agent.account or team.catalog.account or "default",
        },
        "model": {
            "models": list(provider),
            "currentModel": capability.model_id,
        },
        "capability": {
            "modelId": capability.model_id,
            "contextSizes": [
                _context_size_payload(size, is_default=size == capability.default.context_size)
                for size in capability.prices.sizes(settings.service_tier)
            ],
            "thinkingEfforts": _setting_values(capability, "thinking_effort"),
            "thinkingBudgets": _setting_values(capability, "thinking_budget"),
            "thinkingOutputs": _setting_values(capability, "thinking_output"),
            "serviceTiers": _setting_values(capability, "service_tier"),
            "cacheTtlSeconds": _setting_values(capability, "cache_ttl_sec"),
            "manageContextServerSide": _setting_values(
                capability,
                "manage_context_server_side",
            ),
            "defaults": _settings_payload(capability.default),
            "limits": {
                "maxRequestTokens": capability.limits.max_request_tokens,
                "maxResponseTokens": capability.limits.max_response_tokens,
                "maxContextTokens": capability.limits.context_tokens,
            },
        },
        "settings": _settings_payload(settings),
        "writableSettings": [
            _setting_name(setting.name)
            for setting in owner.settings()
            if setting.value is not None and setting.name
        ],
        "usage": _usage_payload(provider.name, team.catalog.account, provider.usage),
        "diagnostics": {
            "label": agent.runtime.tool_context.label,
            "model": f"{provider.name}/{capability.model_id}",
            "context": settings.context_size.display_name,
            "thinking": {
                "budget": settings.thinking_budget,
                "output": settings.thinking_output,
                "effort": settings.thinking_effort,
            },
            "serviceTier": settings.service_tier,
            "cacheTtlSeconds": settings.cache_ttl_sec,
            "limits": {
                "maxRequestTokens": capability.limits.max_request_tokens,
                "maxResponseTokens": capability.limits.max_response_tokens,
                "maxContextTokens": capability.limits.context_tokens,
            },
            "cwd": str(agent.runtime.tool_context.cwd),
            "tools": list(agent.tools),
        },
    }


async def usage(agent: Agent) -> dict[str, object]:
    """Return the provider's native rate-limit windows."""
    provider = agent.model.provider
    return {"usage": _usage_payload(provider.name, agent.account, provider.usage)}


async def apply(
    agent: Agent,
    team: Team,
    params: Mapping[str, object],
) -> dict[str, object]:
    """Apply one action through the same native owner used by the TUI."""
    if params.get("scope", "current-agent") != "current-agent":
        raise ValueError("only current-agent settings are supported")
    action = _required_object(params.get("action"), "action")
    name, value = _action_setting(action)
    if name is not None:
        owner = AgentModel(agent=agent, catalog=team.catalog)
        setting = next(
            (candidate for candidate in owner.settings() if _setting_name(candidate.name) == name),
            None,
        )
        if setting is None or setting.apply is None:
            raise ValueError(f"setting {name!r} is not available")
        await setting.apply(value)
    return await snapshot(agent, team)


def _action_setting(action: Mapping[str, object]) -> tuple[str | None, str]:
    kind = action.get("type")
    if kind == "select-model":
        return "", _required_string(action, "model")
    if kind == "select-provider":
        return "provider", _required_string(action, "provider")
    if kind == "select-account":
        return "provider.account", _required_string(action, "account")
    if kind == "set-setting":
        name = action.get("name")
        value = action.get("value")
        if not isinstance(name, str) or not isinstance(value, (str, int, float, bool)):
            raise ValueError("settings action requires a name and scalar value")
        return name, str(value)
    if kind in {"configure-custom-provider", "select-acp-server"}:
        raise ValueError(f"{kind} is not registered in the current Sagent catalog")
    if kind in {"select-scope", "refresh"}:
        return None, ""
    raise ValueError(f"unknown model settings action {kind!r}")


def _setting_values(capability: ModelCapability, name: ModelSettingName) -> list[object]:
    return list(capability.values(name))


def _settings_payload(settings: object) -> dict[str, object]:
    return {
        "context": _context_size_payload(settings.context_size),
        "thinkingEffort": settings.thinking_effort,
        "thinkingBudget": settings.thinking_budget,
        "thinkingOutput": settings.thinking_output,
        "serviceTier": settings.service_tier,
        "cacheTtlSeconds": settings.cache_ttl_sec,
        "manageContextServerSide": settings.manage_context_server_side,
    }


def _setting_name(name: tuple[str, ...]) -> str:
    return ".".join(name)


def _usage_payload(
    provider: str,
    account: str | None,
    windows: object,
) -> dict[str, object] | None:
    items = list(windows)
    if not items:
        return None
    details = [
        f"{window.label}: {window.utilization:.0%}"
        if window.utilization is not None
        else window.label
        for window in items
    ]
    return {
        "provider": provider,
        "account": account,
        "summary": "; ".join(details),
        "details": details,
        "raw": {
            window.label: {
                "utilization": window.utilization,
                "resetsAt": window.resets_at,
                "blocked": window.blocked,
            }
            for window in items
        },
    }


def _context_size_payload(size: object, *, is_default: bool = False) -> dict[str, object]:
    context_name = getattr(size, "context_name", None)
    tokens = getattr(size, "tokens", None)
    display_name = getattr(size, "display_name", None)
    if not isinstance(context_name, str) or not isinstance(tokens, int) or not isinstance(display_name, str):
        raise TypeError("invalid Sagent context size")
    return {
        "name": context_name,
        "tokens": tokens,
        "displayName": display_name,
        "isDefault": is_default,
    }


def _required_object(value: object, name: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{name} must be an object")
    return cast("Mapping[str, object]", value)


def _required_string(values: Mapping[str, object], name: str) -> str:
    value = values.get(name)
    if not isinstance(value, str) or not value:
        raise ValueError(f"settings action {name} must be a non-empty string")
    return value
