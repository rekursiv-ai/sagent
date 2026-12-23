"""Tests for reading the tool calls a local model writes into its text."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from sagent.providers.selfhosted.calls import read_calls, settled_text


if TYPE_CHECKING:
    from collections.abc import Mapping

    from treekle import PlainTree


def _ds(*calls: str) -> str:
    """Return a DeepSeek block of ``calls``, each ``name`` and its JSON."""
    inner = "".join(f"<｜tool▁call▁begin｜>{call}<｜tool▁call▁end｜>" for call in calls)
    return f"<｜tool▁calls▁begin｜>{inner}<｜tool▁calls▁end｜>"


def _call(name: str, arguments: str) -> str:
    return f"function\n{name}\n```json\n{arguments}\n```"


def _named(text: str) -> list[tuple[str, dict[str, object]]]:
    calls, _ = read_calls(text, offered=_offered())
    return [(call.name, dict(call.arguments)) for call in calls]


@pytest.mark.parametrize(
    ("text", "settled"),
    [
        ("Hello wor", "Hello wor"),
        ("a < b", "a < b"),
        ("Reading <tool", "Reading "),
        ('Reading <tool_call>{"name": "Read"', "Reading "),
        ("Reading <tool_call>x</tool_call> then", "Reading "),
        ("Read <tool_call>x</tool_call> then <tool_call>y", "Read "),
        ("Run <", "Run "),
        ("Run <tool_call", "Run "),
        ("<to", ""),
        ("Run <｜tool▁calls", "Run "),
        ("word\ufffd", "word"),
    ],
)
def test_settled_text_holds_back_what_may_become_a_call(
    text: str,
    settled: str,
) -> None:
    """A reply streams its words, never a tool call's opening half."""
    assert settled_text(text) == settled


def test_qwen_calls_are_taken_out_of_the_text_in_order() -> None:
    text = (
        'Reading. <tool_call>{"name": "Read", "arguments": {"file_path": "a"}}</tool_call>'
        ' then <tool_call>\n{"name": "Bash", "arguments": {"command": "ls"}}\n</tool_call> done.'
    )
    calls, said = read_calls(text, offered=_offered())
    assert [(call.name, dict(call.arguments)) for call in calls] == [
        ("Read", {"file_path": "a"}),
        ("Bash", {"command": "ls"}),
    ]
    assert said == "Reading.  then  done."
    ids = [call.call_id for call in calls]
    assert len(set(ids)) == 2
    assert all(call_id.startswith("call_") and len(call_id) == 17 for call_id in ids)


def test_a_call_takes_the_offered_tools_own_spelling() -> None:
    # The runtime looks tools up by their exact name.
    assert _named('<tool_call>{"name": "read", "arguments": {}}</tool_call>') == [
        ("Read", {}),
    ]
    assert _named(_ds(_call("BASH", '{"command": "ls"}'))) == [
        ("Bash", {"command": "ls"}),
    ]


def test_a_call_with_null_arguments_has_none() -> None:
    assert _named('<tool_call>{"name": "Read", "arguments": null}</tool_call>') == [
        ("Read", {}),
    ]
    assert _named('<tool_call>{"name": "Read"}</tool_call>') == [("Read", {})]


@pytest.mark.parametrize(
    "block",
    [
        "<tool_call>{not json}</tool_call>",
        '<tool_call>["Read"]</tool_call>',
        '<tool_call>{"name": "", "arguments": {}}</tool_call>',
        '<tool_call>{"name": 7, "arguments": {}}</tool_call>',
        '<tool_call>{"name": "Read", "arguments": [1]}</tool_call>',
        '<tool_call>{"name": "Write", "arguments": {}}</tool_call>',
        _ds(),
        _ds(_call("Read", '{"file_path": "a"}'), _call("Write", "{}")),
        _ds(_call("Read", "{bad json}")),
        _ds(_call("Read", "[1]")),
        _ds("function\nRead\nno fence"),
        _ds("no function line\n```json\n{}\n```"),
    ],
)
def test_a_block_that_is_no_call_to_an_offered_tool_stays_in_the_text(
    block: str,
) -> None:
    calls, said = read_calls(f"before {block} after", offered=_offered())
    assert calls == []
    assert said == f"before {block} after"


def test_deepseek_blocks_yield_every_call_they_hold() -> None:
    text = (
        "a "
        + _ds(_call("Read", '{"file_path": "x"}'), _call("Bash", '{"command": "pwd"}'))
        + " b"
    )
    calls, said = read_calls(text, offered=_offered())
    assert [(call.name, dict(call.arguments)) for call in calls] == [
        ("Read", {"file_path": "x"}),
        ("Bash", {"command": "pwd"}),
    ]
    assert said == "a  b"


def test_a_refused_block_leaves_the_next_to_be_read() -> None:
    text = (
        '<tool_call>{"name": "Write", "arguments": {}}</tool_call> then '
        '<tool_call>{"name": "Read", "arguments": {}}</tool_call>'
    )
    calls, said = read_calls(text, offered=_offered())
    assert [call.name for call in calls] == ["Read"]
    assert said == '<tool_call>{"name": "Write", "arguments": {}}</tool_call> then'


def test_deepseek_arguments_may_span_lines() -> None:
    spread = '{\n  "command": "ls"\n}'
    assert _named(_ds(_call("Bash", spread))) == [("Bash", {"command": "ls"})]


def test_both_dialects_in_one_reply_are_read_qwen_first() -> None:
    text = (
        _ds(_call("Bash", "{}"))
        + '<tool_call>{"name": "Read", "arguments": {}}</tool_call>'
    )
    assert [name for name, _ in _named(text)] == ["Read", "Bash"]


def test_text_without_calls_is_returned_trimmed() -> None:
    assert read_calls("  just words \n", offered={}) == ([], "just words")


def test_qwen3_5_xml_calls_are_read_as_their_tools_schema_types() -> None:
    """Qwen3.5 and later write each argument as text under its name."""
    text = (
        "Reading. "
        + _xml(
            "Read",
            file_path="notes/a b.txt",
            limit="10",
            offset="1.5",
            recursive="True",
            lines="[1, 2]",
        )
        + " "
        + _xml("Bash", command="echo 1\necho 2")
    )
    calls, said = read_calls(text, offered=_offered())
    assert [(call.name, dict(call.arguments)) for call in calls] == [
        (
            "Read",
            {
                "file_path": "notes/a b.txt",
                "limit": 10,
                "offset": 1.5,
                "recursive": True,
                "lines": (1, 2),
            },
        ),
        ("Bash", {"command": "echo 1\necho 2"}),
    ]
    assert said == "Reading."


@pytest.mark.parametrize(
    ("value", "read"),
    [("12", "12"), ("false", "false"), ('"q"', '"q"'), ("", "")],
)
def test_a_string_argument_stays_text_whatever_it_spells(value: str, read: str) -> None:
    assert _named(_xml("Bash", command=value)) == [("Bash", {"command": read})]


@pytest.mark.parametrize(
    ("name", "value", "read"),
    [
        ("limit", "ten", "ten"),
        ("lines", "[1,", "[1,"),
        ("unlisted", "[1]", (1,)),
        ("unlisted", "plain", "plain"),
        ("recursive", "false", False),
    ],
)
def test_an_argument_its_schema_type_cannot_read_stays_text(
    name: str,
    value: str,
    read: object,
) -> None:
    """The tool's own validation then reports it, as it would a JSON call's."""
    assert _named(_xml("Read", **{name: value})) == [("Read", {name: read})]


@pytest.mark.parametrize(
    ("value", "read"),
    [
        ("12", "12"),
        ("null", "null"),
        ("true", "true"),
        ("False", "False"),
        ('{"a": 1}', '{"a": 1}'),
        ('"quoted"', "quoted"),
        ("[3]", (3,)),
        ("plain", "plain"),
    ],
)
def test_a_union_argument_reads_as_json_only_where_its_schema_admits_that_type(
    value: str,
    read: object,
) -> None:
    """An MCP tool's optional string is ``anyOf`` string and null; a list joins one."""
    offered: dict[str, Mapping[str, PlainTree]] = {
        "Tag": {
            "properties": {
                "label": {
                    "anyOf": [
                        {"type": "string"},
                        {"type": "array", "items": {"type": "integer"}},
                    ],
                },
            },
        },
    }
    calls, _ = read_calls(_xml("Tag", label=value), offered=offered)
    assert [dict(call.arguments) for call in calls] == [{"label": read}]


@pytest.mark.parametrize(
    ("value", "read"),
    [
        ("3", 3),
        ("null", None),
        ('{"a": 1}', {"a": 1}),
        ("True", True),
        ("False", False),
    ],
)
def test_each_json_type_a_union_admits_reads_as_that_type(
    value: str,
    read: object,
) -> None:
    kinds = ["number", "null", "object", "boolean"]
    offered: dict[str, Mapping[str, PlainTree]] = {
        "Tag": {"properties": {"v": {"anyOf": [{"type": kind} for kind in kinds]}}},
    }
    calls, _ = read_calls(_xml("Tag", v=value), offered=offered)
    assert [dict(call.arguments) for call in calls] == [{"v": read}]


def test_a_tool_whose_schema_lists_no_properties_reads_each_value_as_json() -> None:
    calls, _ = read_calls(_xml("Ping", count="3", host="a"), offered={"Ping": {}})
    assert [dict(call.arguments) for call in calls] == [{"count": 3, "host": "a"}]


@pytest.mark.parametrize(
    "block",
    [
        "<tool_call>\n<function=Write>\n</function>\n</tool_call>",
        "<tool_call>\n<function=Read>\n<parameter=limit>\n1\n</tool_call>",
        "<tool_call>\n<parameter=limit>\n1\n</parameter>\n</tool_call>",
    ],
)
def test_an_xml_block_that_is_no_call_to_an_offered_tool_stays(block: str) -> None:
    calls, said = read_calls(f"before {block} after", offered=_offered())
    assert calls == []
    assert said == f"before {block} after"


def _xml(name: str, **parameters: str) -> str:
    """Return a call as Qwen3.5's chat template writes one."""
    inner = "".join(
        f"<parameter={key}>\n{value}\n</parameter>\n"
        for key, value in parameters.items()
    )
    return f"<tool_call>\n<function={name}>\n{inner}</function>\n</tool_call>"


def _offered() -> dict[str, Mapping[str, PlainTree]]:
    """Return the offered tools, by name, with their argument schemas."""
    return {
        "Read": {
            "type": "object",
            "properties": {
                "file_path": {"type": "string"},
                "limit": {"type": "integer"},
                "offset": {"type": "number"},
                "recursive": {"type": "boolean"},
                "lines": {"type": "array", "items": {"type": "integer"}},
            },
        },
        "Bash": {"type": "object", "properties": {"command": {"type": "string"}}},
    }


if __name__ == "__main__":
    from sagent.lib.testing.runner import test_main

    test_main(__file__)
