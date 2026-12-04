"""Interact with wesearch's persistent Chrome through the calling session."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Annotated

import asyncio
import sys

from treekle import PlainTree, json_dumps
from wesearch import browser
from wesearch.browser import BrowserAction, BrowserError, BrowserMode, BrowserResult
from wesearch.mcp.types import BrowserParamsSchema, browser_data
from wesearch.types.errors import FetchError

from sagent.journal.types import Attachment, WebBrowserResult
from sagent.lib.files.grep import GrepError, Query, grep_text
from sagent.tools.display import ToolDisplay
from sagent.tools.types import (
    Arg,
    ToolOutput,
    ToolStreamingResult,
    json_schema,
    parse,
    whole_output,
)


if TYPE_CHECKING:
    from collections.abc import Mapping

    from sagent.tools.types import ToolContext


__all__ = ["WebBrowser"]


@dataclass(frozen=True, slots=True, kw_only=True)
class WebBrowser:
    """Interact with a persistent tab without owning Chrome's lifecycle."""

    @dataclass(frozen=True, slots=True, kw_only=True)
    class Arguments:
        """What the model passes."""

        action: Annotated[BrowserAction, BrowserParamsSchema.action.description]
        tab_id: Annotated[str, BrowserParamsSchema.tab_id.description] = ""
        url: Annotated[str, BrowserParamsSchema.url.description] = ""
        selector: Annotated[str, BrowserParamsSchema.selector.description] = ""
        text: Annotated[str, BrowserParamsSchema.text.description] = ""
        key: Annotated[str, BrowserParamsSchema.key.description] = ""
        mode: Annotated[BrowserMode | None, BrowserParamsSchema.mode.description] = None
        restart: Annotated[bool, BrowserParamsSchema.restart.description] = False
        max_chars: Annotated[
            int,
            BrowserParamsSchema.max_chars.description,
            Arg(minimum=1),
        ] = 20_000
        timeout_sec: Annotated[float, BrowserParamsSchema.timeout_sec.description] = 30
        pattern: Annotated[
            str,
            "For inspect/scroll: return only the lines of the page's text this"
            " regex matches, as Grep does, numbered; max_chars bounds the matches.",
        ] = ""
        ignore_case: Annotated[bool, "Ignore case (rg -i).", Arg(key="-i")] = False
        after: Annotated[
            int,
            "Lines after each match (rg -A).",
            Arg(minimum=0, key="-A"),
        ] = 0
        before: Annotated[
            int,
            "Lines before each match (rg -B).",
            Arg(minimum=0, key="-B"),
        ] = 0
        context: Annotated[
            int,
            "Lines around each match (rg -C).",
            Arg(minimum=0, key="-C"),
        ] = 0
        invert: Annotated[
            bool,
            "Select lines that do not match (rg -v).",
            Arg(key="-v"),
        ] = False
        word: Annotated[bool, "Match whole words only (rg -w).", Arg(key="-w")] = False
        fixed: Annotated[
            bool,
            "Read pattern as literal text, not a regex (rg -F).",
            Arg(key="-F"),
        ] = False
        only_matching: Annotated[
            bool,
            "One line per match, holding just the match (rg -o).",
            Arg(key="-o"),
        ] = False
        max_count: Annotated[
            int,
            "Stop after N selected lines (rg -m). Omit or 0 for no cap.",
            Arg(minimum=0, key="-m"),
        ] = 0
        multiline: Annotated[
            bool,
            "Let . match newlines and patterns span lines (rg -U --multiline-dotall).",
        ] = False

    name = "WebBrowser"
    description = (
        "Interact with the existing persistent Chrome. List tabs, open/navigate, "
        "inspect visible text and controls, click, fill, press a key, scroll down "
        "one screen to load more of a feed, screenshot, "
        "or explicitly close a tab. Inspect/scroll take a CSS selector to return only "
        "each match's numbered text, and a Grep-style pattern (-i, -A/-B/-C, -v, -w, "
        "-F, -o, -m) to return only matching lines. "
        "Use stable tab ids and inspection selectors. "
        "Action='mode' reports actual mode; supply mode to request headed/headless. "
        "Changing mode requires restart=True and user consent before interrupting "
        "shared Chrome. Restart invalidates tab ids, restores tabs best-effort, "
        "and preserves the profile. Otherwise tabs survive calls and disconnects. "
        "Screenshots are native images. Reads need no approval. Obtain user approval "
        "before purchases, accepting terms, account changes, or other consequential "
        "externally visible actions. "
        "Never include filled text in summaries; it may be a password or key."
    )
    schema = json_schema(Arguments)
    display: ToolDisplay = field(default=ToolDisplay())

    def summary(self, arguments: Mapping[str, PlainTree]) -> str:
        """Return the action, target/mode, and selector, never filled text."""
        if arguments.get("action") == "mode":
            return f"WebBrowser mode {arguments.get('mode') or ''}".rstrip()
        target = arguments.get("tab_id") or arguments.get("url", "")
        return f"WebBrowser {arguments.get('action', '')} {target} {arguments.get('selector', '')}".rstrip()

    def serialize_key(
        self,
        context: ToolContext,
        arguments: Mapping[str, PlainTree],
    ) -> str | None:
        """Serialize tabs independently, and an explicit restart against all calls."""
        del context
        if arguments.get("action") == "mode" and arguments.get("restart") is True:
            return "*"
        tab_id = arguments.get("tab_id")
        return f"browser:{tab_id}" if isinstance(tab_id, str) and tab_id else None

    def call(
        self,
        context: ToolContext,
        arguments: Mapping[str, PlainTree],
    ) -> ToolStreamingResult[WebBrowserResult, Attachment | str, str]:
        """Forward one action through the calling agent's fetch session.

        Args:
          context: The calling agent's state and shared fetch session.
          arguments: What the model passed, as WebBrowser.Arguments.

        Returns:
          streaming_result: Structured inspection text with any PNG as an attachment.

        """
        return whole_output(self._run(context, arguments))

    async def _run(
        self,
        context: ToolContext,
        arguments: Mapping[str, PlainTree],
    ) -> ToolOutput[WebBrowserResult, Attachment | str, str]:
        a = parse(arguments, WebBrowser.Arguments)
        try:
            result = await asyncio.to_thread(_browse, context, a)
        except (BrowserError, FetchError, GrepError, ValueError, OSError) as error:
            return ToolOutput(
                stderr=(f"WebBrowser failed: {error}",),
                result=WebBrowserResult(action=a.action, exit_code=1),
            )
        return ToolOutput(
            stdout=(
                json_dumps(browser_data(result)),
                *(
                    (Attachment(mime_descriptor="image/png", data=result.screenshot),)
                    if result.screenshot
                    else ()
                ),
            ),
            result=WebBrowserResult(action=a.action),
        )


def _browse(context: ToolContext, a: WebBrowser.Arguments) -> BrowserResult:
    """Run one action through the caller's session; grep its text for a pattern."""
    if a.pattern and a.action not in ("inspect", "scroll"):
        raise ValueError(
            "pattern is accepted only for inspect/scroll.",  # pragma: no mutate[diagnostic-text] -- Only the model reads it.
        )
    result = browser.browser(
        a.action,
        tab_id=a.tab_id,
        url=a.url,
        selector=a.selector,
        text=a.text,
        key=a.key,
        mode=a.mode,
        restart=a.restart,
        # A pattern searches the whole page; only its matches are bounded.
        max_chars=sys.maxsize if a.pattern else a.max_chars,
        timeout_sec=a.timeout_sec,
        session=context.fetch_session,
    )
    return _grepped(result, a) if a.pattern else result


def _grepped(result: BrowserResult, a: WebBrowser.Arguments) -> BrowserResult:
    """Return ``result`` with its text cut to the lines ``a.pattern`` selects."""
    query = Query(
        pattern=a.pattern,
        output_mode="content",
        context_before=max(a.before, a.context),
        context_after=max(a.after, a.context),
        case_insensitive=a.ignore_case,
        multiline=a.multiline,
        invert=a.invert,
        word=a.word,
        fixed=a.fixed,
        only_matching=a.only_matching,
        max_count=a.max_count,
    )
    found = "\n".join(grep_text(result.text, query)) or "(no matches)"
    return replace(
        result,
        text=found[: a.max_chars],
        truncated=len(found) > a.max_chars,
    )
