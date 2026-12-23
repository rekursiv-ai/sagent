"""Read the tool calls a local model wrote into its text, without I/O.

Qwen3 writes ``<tool_call>{"name": ..., "arguments": {...}}</tool_call>``.
Qwen3.5 and later write ``<tool_call><function=NAME><parameter=KEY>VALUE</parameter>
</function></tool_call>``, each value as text, which the tool's schema types as
vLLM's ``qwen3_coder`` parser does. DeepSeek and Kimi write
``<｜tool▁calls▁begin｜>`` blocks of ``function`` calls with fenced JSON arguments.

Typical usage example:

  calls, said = read_calls(text, offered={"Read": read.schema})
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from functools import partial
from typing import TYPE_CHECKING, cast

import re
import uuid

from treekle import from_plain, immutable, json_loads

from sagent.journal.types import ToolCall


if TYPE_CHECKING:
    from collections.abc import Callable

    from treekle import PlainTree


__all__ = ["read_calls", "settled_text"]


def read_calls(
    text: str,
    *,
    offered: Mapping[str, Mapping[str, PlainTree]],
) -> tuple[list[ToolCall], str]:
    """Return the tool calls written in ``text``, and the text without them.

    Args:
      text: What the model wrote.
      offered: Each tool offered, by name, with the JSON schema of its
        arguments. A call names one in any case, and takes the offered
        spelling, as the runtime looks tools up by it.

    Returns:
      calls: Each call read, in the order written.
      said: The text without those calls. A block that does not parse, or
        calls a tool not offered, stays in it.

    """
    names = {name.lower(): name for name in offered}
    calls, text = _strip(
        text,
        pattern=r"<tool_call>(.*?)</tool_call>",
        parse=partial(_qwen_calls, offered=offered, names=names),
        names=names,
    )
    more, text = _strip(
        text,
        pattern="<｜tool▁calls▁begin｜>(.*?)<｜tool▁calls▁end｜>",
        parse=_deepseek_calls,
        names=names,
    )
    return [*calls, *more], text.strip()


def settled_text(text: str) -> str:
    """Return the part of a reply still being written that no call can claim.

    That is ``text`` up to its first call block, less a tail that may yet open
    one or finish a character the tokenizer has only part of.

    Args:
      text: What the model has written so far.

    Returns:
      settled: A prefix of ``text`` that later tokens cannot change.

    """
    openers: tuple[str, ...] = ("<tool_call>", "<｜tool▁calls▁begin｜>")
    text = text.removesuffix("\ufffd")
    for opener in openers:
        text = text.partition(opener)[0]
    for opener in openers:
        prefix = opener
        while prefix := prefix[:-1]:
            if text.endswith(prefix):
                return text[: -len(prefix)]
    return text


def _strip(
    text: str,
    *,
    pattern: str,
    parse: Callable[[str], list[ToolCall] | None],
    names: Mapping[str, str],
) -> tuple[list[ToolCall], str]:
    """Take each block ``pattern`` matches out of ``text`` that ``parse`` reads."""
    calls: list[ToolCall] = []

    def taken(match: re.Match[str]) -> str:
        """Return what replaces the block: nothing once read, else the block."""
        parsed = parse(match.group(1))
        if parsed is None or any(call.name.lower() not in names for call in parsed):
            return match.group(0)
        calls.extend(replace(call, name=names[call.name.lower()]) for call in parsed)
        return ""

    return calls, re.sub(pattern, taken, text, flags=re.DOTALL)


def _qwen_calls(
    body: str,
    *,
    offered: Mapping[str, Mapping[str, PlainTree]],
    names: Mapping[str, str],
) -> list[ToolCall] | None:
    """Read ``{"name": ..., "arguments": {...}}``, or its XML form."""
    function = re.fullmatch(
        r"\s*<function=([^>\s]+)>(.*)</function>\s*",
        body,
        flags=re.DOTALL,
    )
    if function is not None:
        name = names.get(function.group(1).lower())
        if name is None:
            return None
        properties = from_plain(
            offered[name].get("properties", {}),
            dict[str, dict[str, object]],
        )
        parameters = cast(
            "list[tuple[str, str]]",
            re.findall(
                r"<parameter=([^>\s]+)>\n?(.*?)\n?</parameter>",
                function.group(2),
                flags=re.DOTALL,
            ),
        )
        return [
            _tool_call(
                name,
                {
                    key: _typed(value, _admitted(properties.get(key, {})))
                    for key, value in parameters
                },
            ),
        ]
    try:
        payload = json_loads(body.strip(), dict[str, object])
        name = from_plain(payload.get("name"), str)
        arguments = from_plain(payload.get("arguments") or {}, dict[str, object])
    except ValueError:
        return None
    # A name no tool has, the empty one included, is refused with the block.
    return [_tool_call(name, arguments)]


# A value reads as JSON only into a type its schema admits; otherwise it stays text,
# for the tool's own validation to report. A schema that names no type admits any.
def _typed(value: str, kinds: frozenset[str]) -> PlainTree:
    """Return a parameter's text as the type its schema admits."""
    if kinds == frozenset({"string"}):
        return value
    if "boolean" in kinds and value.lower() in ("true", "false"):
        value = value.lower()
    try:
        parsed = immutable(json_loads(value))
    except ValueError:
        return value
    return parsed if not kinds or _kinds(parsed) & kinds else value


def _admitted(schema: Mapping[str, object]) -> frozenset[str]:
    """Return the JSON types a parameter's schema admits, its ``anyOf`` included."""
    members = from_plain(schema.get("anyOf", []), list[dict[str, object]])
    kinds: set[str] = set()
    for member in (schema, *members):
        kind = member.get("type", [])
        kinds.update(from_plain([kind] if isinstance(kind, str) else kind, list[str]))
    return frozenset(kinds)


def _kinds(value: PlainTree) -> frozenset[str]:
    """Return the JSON schema types ``value`` satisfies."""
    if isinstance(value, bool):
        return frozenset({"boolean"})
    if isinstance(value, int):
        return frozenset({"integer", "number"})
    if isinstance(value, float):
        return frozenset({"number"})
    if isinstance(value, str):
        return frozenset({"string"})
    if value is None:
        return frozenset({"null"})
    return frozenset({"object" if isinstance(value, Mapping) else "array"})


def _deepseek_calls(body: str) -> list[ToolCall] | None:
    r"""Read each ``function\n{name}\n```json\n{arguments}\n``` `` call of a block."""
    calls: list[ToolCall] = []
    for match in re.finditer(
        "<｜tool▁call▁begin｜>(.*?)<｜tool▁call▁end｜>",
        body,
        flags=re.DOTALL,
    ):
        name = re.search(r"function\s*\n\s*([A-Za-z0-9_]+)", match.group(1))
        arguments = re.search(r"```json\s*(.*?)\s*```", match.group(1), flags=re.DOTALL)
        if name is None or arguments is None:
            return None
        try:
            parsed = json_loads(arguments.group(1), dict[str, object])
        except ValueError:
            return None
        calls.append(_tool_call(name.group(1), parsed))
    return calls or None


def _tool_call(name: str, arguments: Mapping[str, object]) -> ToolCall:
    return ToolCall(
        call_id=f"call_{uuid.uuid4().hex[:12]}",
        name=name,
        arguments=immutable(dict(arguments)),
    )
