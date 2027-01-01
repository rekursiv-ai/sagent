"""Compare a provider catalog with what its vendor publishes.

Each ``check_*`` reads the vendor's own pages through ``fetch`` and returns one
``Finding`` per fact it compares. A fact a page no longer states, because its
layout changed or it never said, is reported ``unstated``, never a silent match.

Typical usage example:

  findings = check_openai(table, fetch=fetch, today=date.today())
  [f for f in findings if f.status == "mismatch"]
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Iterator, Mapping
from dataclasses import dataclass
from datetime import date, timedelta
from typing import TYPE_CHECKING, Literal, cast

import dataclasses
import html
import math
import re
import time

from sagent.model.capability import (
    ModelCapability,
    ThinkingBudget,
    ThinkingEffort,
    literal_members,
)
from sagent.model.cost import ServiceTier, TokenPrice


if TYPE_CHECKING:
    from sagent.providers.table import ModelTable


__all__ = [
    "Fetch",
    "Finding",
    "NewPrice",
    "NewRow",
    "Status",
    "check_anthropic",
    "check_google",
    "check_google_cli",
    "check_openai",
    "check_vertex",
    "waivers",
]


type Fetch = Callable[[str], str]
type Status = Literal["ok", "mismatch", "unstated", "waived"]
type _Facts = dict[str, tuple[object, object | None]]


@dataclass(frozen=True, slots=True, kw_only=True)
class NewPrice:
    """One rate card of a model the catalog lacks, per million tokens."""

    service_tier: str
    effective_date: str = ""
    """The day it starts, ``YYYY-MM-DD``; ``""`` for from the start."""

    effective_prompt_tokens: int = 0
    """The prompt length it starts at; ``0`` for every prompt."""

    request: float
    response: float
    cache_write: float
    cache_write_1h: float
    cache_read: float


@dataclass(frozen=True, slots=True, kw_only=True)
class NewRow:
    """A model the catalog lacks, as its vendor's pages state it."""

    model_id: str
    wire_model_id: str
    knowledge_cutoff: str
    limits: Mapping[str, int]
    """Only the limits the pages state."""

    thinking_effort: tuple[ThinkingEffort, ...]
    thinking_effort_default: ThinkingEffort
    thinking_budget: tuple[ThinkingBudget, ...] | None = None
    """``None`` where the pages state no budget modes."""

    thinking_budget_default: ThinkingBudget | None = None
    thinking_off_max_effort: ThinkingEffort | None = None
    """The highest effort thinking may be off at; ``None`` for any."""

    prices: tuple[NewPrice, ...]


@dataclass(frozen=True, slots=True, kw_only=True)
class Finding:
    """One fact as the catalog states it, beside what its source says."""

    provider: str
    model_id: str
    field: str
    catalog: str
    source: str | None
    """What the source says; ``None`` when it says nothing about the fact."""

    url: str
    waiver: str = ""
    """Why the catalog departs from the source on purpose; empty for none."""

    # ``dataclasses.field``: the bare name is the ``field`` above, in this body.
    row: NewRow | None = dataclasses.field(default=None, compare=False, hash=False)
    """For a model the catalog lacks, the row its vendor's pages state; ``None``
    when they state too little to write one."""

    @property
    def status(self) -> Status:
        """Whether the two agree, disagree, disagree on purpose, or cannot be told."""
        if self.source is None:
            return "unstated"
        if self.catalog == self.source:
            return "ok"
        return "waived" if self.waiver else "mismatch"


def check_anthropic(table: ModelTable, *, fetch: Fetch, today: date) -> list[Finding]:
    """Return the findings for every row of an Anthropic catalog section.

    Args:
      table: The section's rows.
      fetch: Returns a URL's text.
      today: The day whose prices are compared.

    Returns:
      findings: Each fact of each row, beside its model page and guides.

    """
    docs = "https://platform.claude.com/docs/en"
    guide = f"{docs}/build-with-claude/thinking/reference/configuration.md"
    budgets = _claude_budgets(fetch(guide))
    efforts = _claude_efforts(fetch(f"{docs}/build-with-claude/effort.md"))
    fast = _claude_fast(
        fetch(f"{docs}/about-claude/pricing.md"),
        availability=fetch(f"{docs}/build-with-claude/fast-mode.md"),
    )
    vision = fetch(f"{docs}/build-with-claude/vision.md")
    # "MB" is 2**20 bytes: 134,217,728 bytes were taken and one more refused
    # (413), measured 2026-11-18; the image cap is read the same way.
    mib = 1 << 20
    request_mb = _count(
        _match(
            r"^\| Messages, Token Counting\s*\|\s*(\d+)\s+MB",
            fetch(f"{docs}/api/overview.md"),
        ),
    )
    # The guide puts a no-break space between a number and its unit.
    image_mb = _count(
        _match(r"(\d+)\s+MB \(base64-encoded\) on the Claude API", vision),
    )
    edges = _claude_image_edges(vision)
    names: set[str] = set()

    def model_page(wire: str) -> tuple[str, str]:
        url = f"{docs}/models/{wire.removeprefix('claude-')}/overview.md"
        return url, fetch(url)

    def facts(row: ModelCapability) -> tuple[str, _Facts]:
        url, page = model_page(row.wire_model_id)
        cells = _cells(page)
        name = _match(r"^title: (.+)$", page) or ""
        names.add(name)
        thinking = budgets.get(name)
        stated: _Facts = {
            "knowledge_cutoff": (
                row.knowledge_cutoff,
                _month_start(cells.get("Reliable knowledge cutoff")),
            ),
            "max_request_tokens": (
                row.limits.max_request_tokens,
                _count(cells.get("Context window")),
            ),
            "max_response_tokens": (
                row.limits.max_response_tokens,
                _count(cells.get("Max output")),
            ),
            "thinking_budget": (
                row.thinking_budget,
                None if thinking is None else thinking.budgets,
            ),
            "thinking_budget_default": (
                row.default.thinking_budget,
                None if thinking is None else thinking.unasked,
            ),
            # Where neither side lets thinking be off, the cap means nothing.
            **(
                {
                    "thinking_off_max_effort": (
                        row.thinking_off_max_effort or "any",
                        thinking.off_max_effort,
                    ),
                }
                if thinking is not None
                and ("none" in thinking.budgets or row.thinking_off_max_effort)
                else {}
            ),
            "thinking_effort": (
                row.thinking_effort,
                _claude_effort_levels(name, row.wire_model_id, efforts=efforts),
            ),
            "thinking_effort_default": (
                row.default.thinking_effort,
                _claude_default_effort(cells.get("Default effort")),
            ),
        }
        stated |= _claude_prices(row, cells=cells, today=today)
        stated |= _claude_fast_prices(row, name=name, fast=fast, today=today)
        stated |= {
            "max_request_bytes": (
                row.limits.max_request_bytes,
                None if request_mb is None else request_mb * mib,
            ),
            # A base64 image of n bytes holds 3n/4 raw ones, the cap sagent holds.
            "max_image_bytes": (
                row.limits.max_image_bytes,
                None if image_mb is None else image_mb * mib * 3 // 4,
            ),
            "max_image_edge_px": (
                row.limits.max_image_edge_px,
                _claude_image_edge(name, edges=edges),
            ),
        }
        return url, stated

    findings: list[Finding] = []
    for row in table.rows:
        url, stated = facts(row)
        findings += _findings("anthropic", row, url=url, facts=stated)
    # The thinking types table names every model the API serves; a page that
    # names no model leaves each one it lists maybe that one.
    missing = set(budgets) - names
    known = "" not in names
    ids = {name: _claude_ids(name) for name in missing}
    return findings + _uncatalogued(
        "anthropic",
        missing,
        url=guide,
        known=known,
        rows={
            name: None
            if pair is None
            else _new_row(
                pair[0],
                model_id=pair[1],
                facts=facts,
                long_tokens=_claude_band(_cells(model_page(pair[0])[1])),
                # Fast mode states input and output only; every catalogued row's
                # cache rates scale with them (Opus 5.0, Fable 5.2: 2x).
                scaled=("priority",),
            )
            for name, pair in ids.items()
        },
    )


def check_openai(table: ModelTable, *, fetch: Fetch, today: date) -> list[Finding]:
    """Return the findings for every row of an OpenAI catalog section.

    Args:
      table: The section's rows.
      fetch: Returns a URL's text.
      today: The day whose prices are compared.

    Returns:
      findings: Each fact of each row, beside its model page and the price page.

    """
    docs = "https://developers.openai.com/api/docs"
    pricing = f"{docs}/pricing.md"
    prices = _openai_prices(fetch(pricing))
    extended = _openai_extended(fetch(f"{docs}/guides/prompt-caching.md"))
    served: set[str] = set()

    def facts(row: ModelCapability) -> tuple[str, _Facts]:
        url = f"{docs}/models/{row.wire_model_id}.md"
        page = fetch(url)
        # An alias's page is its target's; the price table names only the target.
        model = _match(r"^Model ID: `([^`]+)`", page) or row.wire_model_id
        served.update({row.wire_model_id, model})
        levels, default = _openai_efforts(page)
        cap = _count(_match(r"^- Maximum input tokens: ([\d,]+)", page))
        window = _count(_match(r"^- ([\d,]+) context window", page))
        cutoff = _match(r"^- (\w{3} \d{1,2}, \d{4}) knowledge cutoff", page)
        # Measured 2026-10-27 on 1.05M windows: 921,013 input tokens were served
        # and 921,913 refused though the page says 922,000, so the catalog keeps
        # 1,000 back there; no smaller window was measured short.
        margin = 1_000 if window == 1_050_000 else 0
        stated: _Facts = {
            "knowledge_cutoff": (
                row.knowledge_cutoff,
                None if cutoff is None else _day(cutoff),
            ),
            "context_tokens": (row.limits.context_tokens, window),
            "max_request_tokens": (
                row.limits.max_request_tokens,
                None if cap is None else cap - margin,
            ),
            "max_response_tokens": (
                row.limits.max_response_tokens,
                _count(_match(r"^- ([\d,]+) max output tokens", page)),
            ),
            "thinking_effort": (row.thinking_effort, levels),
            "thinking_effort_default": (row.default.thinking_effort, default),
            "cache_ttl_sec": (
                row.cache_ttl_sec,
                _openai_cache_ttl(model, extended=extended),
            ),
        }
        stated |= _openai_row_prices(row, cards=prices.get(model, {}), today=today)
        return url, stated

    findings: list[Finding] = []
    for row in table.rows:
        url, stated = facts(row)
        findings += _findings("openai", row, url=url, facts=stated)
    # Text models only: the price tables also list audio, image, and realtime
    # models, and each model again under its dated snapshots.
    text = {
        m
        for m in prices
        if re.fullmatch(r"(?:gpt-\d|o\d)[\w.-]*", m)
        and not re.search(
            r"-(?:\d{4}-\d{2}-\d{2}|audio|image|realtime|transcribe|tts|live"
            r"|diarize|translate|whisper)",
            m,
        )
    }
    missing = text - served
    return findings + _uncatalogued(
        "openai",
        missing,
        url=pricing,
        rows={
            wire: _new_row(
                wire,
                model_id=_openai_model_id(wire),
                facts=facts,
                # OpenAI writes a cache for 30 minutes or 12 hours; sagent asks
                # for no 12-hour write, so it never pays one.
                unbilled=("cache_write_1h",),
                long_tokens=272_000,
            )
            for wire in missing
        },
    )


def check_google(table: ModelTable, *, fetch: Fetch, today: date) -> list[Finding]:
    """Return the findings for every row of a Google catalog section.

    Args:
      table: The section's rows.
      fetch: Returns a URL's text.
      today: The day whose prices are compared.

    Returns:
      findings: Each fact of each row, beside its model page, card, and guides.

    """
    docs = "https://aistudio.google.com/docs"
    guide = f"{docs}/thinking.md"
    thinking = _gemini_thinking(fetch(guide))
    prices = _gemini_prices(fetch(f"{docs}/pricing.md"))

    def facts(row: ModelCapability) -> tuple[str, _Facts]:
        url = f"{docs}/models/{row.wire_model_id}.md"
        page = fetch(url)
        # Gemini 4 states one window shared by input and output; earlier models
        # state an input limit, their context then being ``0`` (the input bounds both).
        shared = _count(_match(r"input and output token limit\)\*\* ([\d,]+)", page))
        apart = _count(_match(r"\*\*Input token limit\*\* ([\d,]+)", page))
        stated: _Facts = {
            "knowledge_cutoff": (row.knowledge_cutoff, _gemini_cutoff(page, fetch)),
            "max_request_tokens": (row.limits.max_request_tokens, shared or apart),
            "max_context_tokens": (
                row.limits.max_context_tokens,
                shared if apart is None else 0,
            ),
            "max_response_tokens": (
                row.limits.max_response_tokens,
                _count(
                    _match(r"\*\*(?:Output token limit|Max output)\*\* ([\d,]+)", page),
                ),
            ),
        }
        stated |= _gemini_thinking_facts(
            row,
            row_thinking=thinking.get(row.wire_model_id),
        )
        stated |= _gemini_row_prices(
            row,
            cards=prices.get(row.wire_model_id),
            today=today,
        )
        return url, stated

    findings: list[Finding] = []
    for row in table.rows:
        url, stated = facts(row)
        findings += _findings("google", row, url=url, facts=stated)
    # The thinking guide's table names every model that reasons; an image
    # model in it answers no chat.
    listed = {m for m in thinking if not m.endswith("-image")}
    served = {row.wire_model_id for row in table.rows}
    return findings + _uncatalogued(
        "google",
        listed - served,
        url=guide,
        rows={
            wire: _new_row(
                wire,
                model_id=_gemini_model_id(wire),
                facts=facts,
                # Gemini caches implicitly: no write is billed.
                unbilled=("cache_write", "cache_write_1h"),
                long_tokens=200_000,
                inherit=True,
            )
            for wire in listed - served
        },
    )


def check_vertex(table: ModelTable, *, fetch: Fetch, today: date) -> list[Finding]:
    """Return the findings for every row of the ``vertex`` section, from Vertex's pages.

    The section serves every catalogued model, and one Vertex retired fails with its
    own error; a role must name one it still serves, or the role always fails.

    Args:
      table: The section's rows.
      fetch: Returns a URL's text.
      today: The day whose prices, and retirements, are compared.

    Returns:
      findings: Each role's model, retired or not; each row's token limits beside
        its model page, and its global Standard rates beside the price page.

    """
    pages = (
        "https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/gemini"
    )
    prices = _vertex_prices(fetch("https://cloud.google.com/model-garden/pricing"))
    # Each row's page, and whether Vertex still serves it: ``None`` for a page that
    # could not be read.
    served: dict[str, tuple[str, str | None]] = {}
    findings: list[Finding] = []
    for row in table.rows:
        slug = row.wire_model_id.removeprefix("gemini-").removesuffix("-preview")
        url = f"{pages}/{slug.replace('.', '-')}.md"
        page = fetch(url)
        gone = _vertex_day(page)
        retired = gone is not None and gone <= today.isoformat()
        state = ("retired" if retired else "offered") if page else None
        served[row.model_id] = (url, state)
        # Vertex serves a model it retired to no one, so its limits and rates are moot.
        if state == "retired":
            continue
        stated: _Facts = {
            "max_request_tokens": (
                row.limits.max_request_tokens,
                _count(_match(r"Context window \| ([\d,]+) \|", page)),
            ),
            "max_response_tokens": (
                row.limits.max_response_tokens,
                _count(_match(r"Maximum output tokens \| ([\d,]+) \|", page)),
            ),
        }
        stated |= _gemini_row_prices(
            row,
            cards=prices.get(row.wire_model_id),
            today=today,
        )
        findings += _findings("vertex", row, url=url, facts=stated)
    for role in sorted(table.roles):
        row = table[role]
        url, state = served[row.model_id]
        findings.append(
            Finding(
                provider="vertex",
                model_id=row.model_id,
                field=f"roles.{role}",
                catalog="offered",
                source=state,
                url=url,
            ),
        )
    return findings


def check_google_cli(table: ModelTable, *, listed: Collection[str]) -> list[Finding]:
    """Return what ``agy`` offers beside the ``google-cli`` section's roles and rows.

    The section serves every catalogued model, and one ``agy`` does not offer fails
    with its own error; a role must name one it offers, or the role always fails.

    Args:
      table: The ``google-cli`` section's rows.
      listed: What ``agy`` offers now, as ``GoogleCLI.available`` returns it:
        ``gemini-4-neon-high`` is Neon at high.

    Returns:
      findings: Each role's model, offered or not; each offered row's effort
        levels; and each Gemini model offered that the catalog lacks.

    """
    url = "agy acp"
    ladder: tuple[ThinkingEffort, ...] = literal_members(ThinkingEffort)

    def offered(row: ModelCapability) -> frozenset[ThinkingEffort]:
        return frozenset(e for e in ladder if f"{row.wire_model_id}-{e}" in listed)

    findings = [
        Finding(
            provider="google-cli",
            model_id=table[role].model_id,
            field=f"roles.{role}",
            catalog="offered",
            source="offered" if offered(table[role]) else "unoffered",
            url=url,
        )
        for role in sorted(table.roles)
    ]
    for row in table.rows:
        if levels := offered(row):
            findings += _findings(
                "google-cli",
                row,
                url=url,
                facts={"thinking_effort": (row.thinking_effort, levels)},
            )
    served = {row.wire_model_id for row in table.rows}
    gemini = {
        head if last in ladder else name
        for name in listed
        if name.startswith("gemini-")
        for head, _, last in (name.rpartition("-"),)
    }
    return findings + _uncatalogued("google-cli", gemini - served, url=url)


def waivers() -> Mapping[tuple[str, str, str], str]:
    """Return the facts each catalog departs from on purpose, with the reason.

    Returns:
      waivers: Each reason, by provider, model, and field.

    """
    claude_code = "Claude Code's default, which anthropic.yaml starts at"  # pragma: no mutate[diagnostic-text] -- Only a person reads a waiver.
    codex = "Codex's default, which openai.yaml starts at"  # pragma: no mutate[diagnostic-text] -- Only a person reads a waiver.
    image_cap = (
        "10 MB read as 10**6, below the 2**20 reading: unmeasured, and an"  # pragma: no mutate[diagnostic-text] -- Only a person reads a waiver.
        " image shrunk a little more costs less than one refused"  # pragma: no mutate[diagnostic-text] -- Only a person reads a waiver.
    )
    # Claude Code turns thinking on for the 4.x models, which think only when asked.
    budgets = {
        ("anthropic", model_id, "thinking_budget_default"): claude_code
        for model_id in (
            "opus-4.8",
            "opus-4.7",
            "opus-4.6",
            "opus-4.5",
            "sonnet-4.6",
            "haiku-4.5",
        )
    }
    return (
        budgets
        | {
            # ``*`` is every model of the provider.
            ("anthropic", "*", "max_image_bytes"): image_cap,
            # A model left out of a catalog, by the id its vendor lists it under.
            ("anthropic", "Claude Mythos Preview", "catalogued"): (
                "a research preview served only to invited partners"  # pragma: no mutate[diagnostic-text] -- Only a person reads a waiver.
            ),
            ("anthropic", "Claude Sonnet 4.5", "catalogued"): (
                "retired November 30, 2026; the deprecations page says so"  # pragma: no mutate[diagnostic-text] -- Only a person reads a waiver.
            ),
            ("google", "gemini-3-pro-preview", "catalogued"): (
                "shut down; its page says so"  # pragma: no mutate[diagnostic-text] -- Only a person reads a waiver.
            ),
            ("google", "gemini-robotics-er-2-preview", "catalogued"): (
                "an embodied-reasoning model for robots, not a chat model"  # pragma: no mutate[diagnostic-text] -- Only a person reads a waiver.
            ),
            ("google", "gemini-helium", "catalogued"): (
                "an id with no version, and a catalog id is family-major.minor"  # pragma: no mutate[diagnostic-text] -- Only a person reads a waiver.
            ),
            **{
                ("google", model, "catalogued"): (
                    "an image generation model, not a chat model"  # pragma: no mutate[diagnostic-text] -- Only a person reads a waiver.
                )
                for model in ("gemini-nano-banana-3", "gemini-nano-banana-2.1")
            },
            # Vertex states Gemini 4's output as a long decode, which sagent never
            # follows past its first 64K segment.
            **{
                ("vertex", model, "max_response_tokens"): (
                    "a long decode's span; one request's segment is 65,536"  # pragma: no mutate[diagnostic-text] -- Only a person reads a waiver.
                )
                for model in (
                    "gemini-neon-4.0",
                    "gemini-hydrogen-4.0",
                    "gemini-carbon-4.0",
                    "gemini-argon-4.0",
                )
            },
            # agy's own agents, each over a Gemini model, not models of their own.
            **{
                ("google-cli", agent, "catalogued"): (
                    "agy's orchestrator agent, not a model"  # pragma: no mutate[diagnostic-text] -- Only a person reads a waiver.
                )
                for agent in (
                    "gemini-pro-orchestrator",
                    "gemini-pro-orchestrator-neon",
                    "gemini-pro-orchestrator-argon",
                )
            },
            ("anthropic", "fable-5.2", "thinking_effort_default"): claude_code,
            ("anthropic", "sonnet-5.5", "thinking_effort_default"): claude_code,
            ("anthropic", "opus-4.7", "thinking_effort_default"): claude_code,
            ("openai", "sol-6.2", "thinking_effort_default"): codex,
            ("openai", "sol-6.1", "thinking_effort_default"): codex,
            ("openai", "sol-5.6", "thinking_effort_default"): codex,
            ("openai", "gpt-5.6", "thinking_effort_default"): codex,
        }
    )


def _waiver(provider: str, model: str, field: str) -> str:
    """Return why ``field`` of ``model`` departs on purpose, its own or the provider's."""
    known = waivers()
    return known.get((provider, model, field)) or known.get((provider, "*", field), "")


# Each is unstated where the catalog's own models are not ``known`` by name.
def _uncatalogued(
    provider: str,
    models: set[str],
    *,
    url: str,
    known: bool = True,
    rows: Mapping[str, NewRow | None] | None = None,
) -> list[Finding]:
    """Return one finding per model the vendor lists at ``url`` and the catalog lacks."""
    return [
        Finding(
            provider=provider,
            model_id=model,
            field="catalogued",
            catalog="absent",
            source="listed" if known else None,
            url=url,
            waiver=_waiver(provider, model, "catalogued"),
            row=None if rows is None else rows.get(model),
        )
        for model in sorted(models)
    ]


# The facts a check reads for a row, read for a row that has only an id: what the
# vendor's pages state is the row. A meter a vendor does not bill is ``unbilled``.
def _new_row(
    wire: str,
    *,
    model_id: str | None,
    facts: Callable[[ModelCapability], tuple[str, _Facts]],
    unbilled: tuple[str, ...] = (),
    long_tokens: int,
    inherit: bool = False,
    scaled: tuple[str, ...] = (),
) -> NewRow | None:
    """Return the row the vendor's pages state for ``wire``; ``None`` if too little."""
    if model_id is None:
        return None
    blank = ModelCapability(wire_model_id=wire, effort_as_level=True)
    stated = {name: source for name, (_, source) in facts(blank)[1].items()}
    efforts: tuple[ThinkingEffort, ...] = literal_members(ThinkingEffort)
    modes: tuple[ThinkingBudget, ...] = literal_members(ThinkingBudget)
    cutoff = stated.get("knowledge_cutoff")
    offered = stated.get("thinking_effort")
    default: ThinkingEffort | None = _member(
        stated.get("thinking_effort_default"),
        efforts,
    )
    limits = {
        name: count
        for name in ("max_request_tokens", "max_context_tokens", "max_response_tokens")
        if isinstance(count := stated.get(name), int) and count
    }
    # A window wider than the input cap is the context the two share.
    window = stated.get("context_tokens")
    if isinstance(window, int) and window != limits.get("max_request_tokens"):
        limits["max_context_tokens"] = window
    prices = _new_prices(
        stated,
        unbilled=unbilled,
        long_tokens=long_tokens,
        inherit=inherit,
        scaled=scaled,
    )
    # A default that is no level (Gemini 2.5's ``Off`` or ``dynamic``) is a budget
    # model's, which levels misdescribe.
    if (
        not isinstance(cutoff, str)
        or not isinstance(offered, frozenset)
        or default is None
        or "max_request_tokens" not in limits
        or "max_response_tokens" not in limits
        or not prices
    ):
        return None
    budgets = stated.get("thinking_budget")
    return NewRow(
        model_id=model_id,
        wire_model_id=wire,
        knowledge_cutoff=cutoff,
        limits=limits,
        thinking_effort=tuple(e for e in efforts if e in offered),
        thinking_effort_default=default,
        thinking_budget=tuple(b for b in modes if b in budgets)
        if isinstance(budgets, frozenset)
        else None,
        thinking_budget_default=_member(stated.get("thinking_budget_default"), modes),
        # ``any`` is no member: thinking may be off at every effort.
        thinking_off_max_effort=_member(stated.get("thinking_off_max_effort"), efforts),
        prices=prices,
    )


def _member[T](value: object, members: tuple[T, ...]) -> T | None:
    """Return the member ``value`` is, typed as one; ``None`` for no member."""
    return next((member for member in members if member == value), None)


# ``price.auto.request``, ``price.auto.long.request``, ``price.auto@2026-12-01.request``,
# ``price.priority@2027-03-01.long.request``: one card per tier, start, and band.
# With ``inherit``, a band's or a later date's unstated meter is its tier's base rate:
# the vendor states only what changes. A ``scaled`` tier's unstated meter is the
# standard card's, scaled as its stated input is.
def _new_prices(
    stated: Mapping[str, object],
    *,
    unbilled: tuple[str, ...],
    long_tokens: int,
    inherit: bool,
    scaled: tuple[str, ...],
) -> tuple[NewPrice, ...]:
    """Return the price list the stated rates make; ``()`` without a whole base card."""
    meters = ("request", "response", "cache_write", "cache_write_1h", "cache_read")
    cards: dict[tuple[str, str, bool], dict[str, float]] = {}
    for name, rate in stated.items():
        if not name.startswith("price.") or not isinstance(rate, float):
            continue
        tier_part, *qualifiers, meter = name.split(".")[1:]
        tier, _, day = tier_part.partition("@")
        cards.setdefault((tier, day, "long" in qualifiers), {})[meter] = rate
    prices: list[NewPrice] = []
    for (tier, day, long), rates in sorted(cards.items()):
        base = cards.get((tier, "", False), {}) if inherit else {}
        if tier in scaled and "request" in rates:
            # Every meter of the tier is the base card's times one factor.
            standard = cards.get(("auto", day, long), {})
            factor = rates["request"] / standard.get("request", math.inf)
            base = {m: round(rate * factor, 6) for m, rate in standard.items()}
        whole = {
            m: rate
            for m in meters
            if (rate := rates.get(m, base.get(m, 0.0 if m in unbilled else None)))
            is not None
        }
        if whole.keys() != set(meters):
            # A card missing a meter is left out: a tier unpriced is unoffered.
            continue
        prices.append(
            NewPrice(
                service_tier=tier,
                effective_date=day,
                effective_prompt_tokens=long_tokens if long else 0,
                **whole,
            ),
        )
    # Only an undated, unbanded ``auto`` card prices every small prompt every day.
    based = ("auto", "", 0) in {
        (p.service_tier, p.effective_date, p.effective_prompt_tokens) for p in prices
    }
    return tuple(prices) if based else ()


def _findings(
    provider: str,
    row: ModelCapability,
    *,
    url: str,
    facts: _Facts,
) -> Iterator[Finding]:
    """Yield one finding per fact, each side as text, waived where on purpose."""
    for field_name, (catalog, source) in facts.items():
        yield Finding(
            provider=provider,
            model_id=row.model_id,
            field=field_name,
            catalog=_text(catalog),
            source=None if source is None else _text(source),
            url=url,
            waiver=_waiver(provider, row.model_id, field_name),
        )


def _text(value: object) -> str:
    """Return ``value`` as one comparable string: sets sorted, floats exact."""
    if isinstance(value, frozenset):
        return ",".join(sorted(str(v) for v in value))
    if isinstance(value, float):
        # The shortest text that reads back as the same float; ``2.0`` reads ``2``.
        return repr(value).removesuffix(".0")
    return str(value)


def _match(pattern: str, text: str | None) -> str | None:
    """Return the first group of the first line ``pattern`` matches, or ``None``."""
    found = None if text is None else re.search(pattern, text, flags=re.MULTILINE)
    return None if found is None else str(found[1]).strip()


def _all(pattern: str, text: str) -> list[str]:
    """Return the first group of every match of ``pattern``, line-anchored."""
    return [str(m[1]) for m in re.finditer(pattern, text, flags=re.MULTILINE)]


# Each count and rate pattern takes only text ``float`` reads: a count groups its
# thousands, a rate in dollars (``\d+(?:\.\d+)?``) does not.
def _count(text: str | None) -> int | None:
    """Return ``1M``, ``128K``, or ``1,050,000`` (any trailing words) as a count."""
    if text is None:
        return None
    found = re.match(r"(\d[\d,]*(?:\.\d+)?)\s*([KM]?)", text.strip())
    if found is None:
        return None
    scale = {"": 1, "K": 1_000, "M": 1_000_000}[found[2]]
    return round(float(found[1].replace(",", "")) * scale)


def _month_start(text: str | None) -> str | None:
    """Return ``Jun 2026`` or ``March 2026`` as ``2026-06-01``; ``None`` for no month."""
    found = None if text is None else re.search(r"([A-Z][a-z]+) (\d{4})", text)
    return None if found is None else _day(f"{found[1]} 1, {found[2]}")


def _day(text: str) -> str | None:
    """Return ``Jun 01, 2026`` or ``March 1, 2027`` as ``2026-06-01``; ``None`` for no day."""
    month, _, rest = text.partition(" ")
    try:
        parsed = time.strptime(f"{month[:3]} {rest}", "%b %d, %Y")
    except ValueError:
        return None
    return date(parsed.tm_year, parsed.tm_mon, parsed.tm_mday).isoformat()


def _cells(page: str) -> dict[str, str]:
    """Return a page's two-column table rows, ``| key | value |``, first row winning."""
    cells: dict[str, str] = {}
    for found in re.finditer(
        r"^\|([^|\n]+)\|([^|\n]+)\|\s*$",
        page,
        flags=re.MULTILINE,
    ):
        key = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", found[1]).strip()
        cells.setdefault(key, found[2].strip())
    return cells


def _price_facts(
    prefix: str,
    price: TokenPrice | None,
    stated: Mapping[str, float | None],
) -> _Facts:
    """Return each meter ``stated`` names, beside ``price``'s; ``absent`` if unpriced."""
    return {
        f"{prefix}.{meter}": (
            "absent" if price is None else _meter(price, meter),
            value,
        )
        for meter, value in stated.items()
    }


def _meter(price: TokenPrice, meter: str) -> float:
    """Return one meter's rate, by its field name."""
    rates = {
        "request": price.request,
        "response": price.response,
        "cache_write": price.cache_write,
        "cache_write_1h": price.cache_write_1h,
        "cache_read": price.cache_read,
    }
    return rates[meter]


def _price(
    row: ModelCapability,
    tier: ServiceTier,
    *,
    tokens: int,
    at: date,
) -> TokenPrice | None:
    """Return the row's price of a ``tokens`` prompt at ``tier`` on ``at``, if any."""
    try:
        return row.prices[tier, tokens, at]
    except KeyError:
        return None


# Anthropic.


@dataclass(frozen=True, slots=True, kw_only=True)
class _ClaudeThinking:
    """One model's row of the thinking types table."""

    budgets: frozenset[str]
    unasked: str | None
    """The budget the model thinks at when sent no ``thinking``; ``None``, unknown."""

    off_max_effort: str
    """The highest effort ``disabled`` is taken at; ``any`` when the cell names none."""


# A row names its model ``[Opus 5.6](url)``, or bare where it has no page; the
# model pages' titles say ``Claude Opus 5.6``.
def _claude_budgets(page: str) -> dict[str, _ClaudeThinking]:
    """Return each model's budget modes, by name, from the thinking types table."""
    # An unreachable page reads empty and is named unreachable already.
    if not page:
        return {}
    section = _match(r"(?s)^## Thinking types by model$(.*?)(?:^## |\Z)", page)
    if section is None:
        raise ValueError(
            "Anthropic's thinking page has no 'Thinking types by model'.",  # pragma: no mutate[diagnostic-text] -- Only a person reads it.
        )
    unasked = {"Off": "none", "Adaptive": "auto", "Extended": "fixed"}
    budgets: dict[str, _ClaudeThinking] = {}
    for found in re.finditer(
        r"^\| (?:\[([^\]]+)\]\([^)]*\)|(\w[^|]*?))\s*\|([^|]+)\|([^|]+)\|([^|]+)"
        r"\|([^|]+)\|\s*$",
        section,
        flags=re.MULTILINE,
    ):
        name = found[1] or found[2]
        if name == "Model":
            continue
        omitted, adaptive, disabled, enabled = found[3], found[4], found[5], found[6]
        offered = {
            mode
            for mode, cell in (
                ("auto", adaptive),
                ("fixed", enabled),
                ("none", disabled),
            )
            if "400 error" not in cell
        }
        budgets.setdefault(
            f"Claude {name}",
            _ClaudeThinking(
                budgets=frozenset(offered),
                unasked=next(
                    (
                        b
                        for cell, b in unasked.items()
                        if omitted.strip().startswith(cell)
                    ),
                    None,
                ),
                off_max_effort=_match(r"at `(\w+)` or lower", disabled) or "any",
            ),
        )
    return budgets


def _claude_image_edges(page: str) -> tuple[int | None, int | None]:
    """Return the vision guide's long edge for 4.7 and later models, and for the rest."""
    later = _count(
        _match(r"^\| [\w-]+\s*\| Claude 4\.7 and later models\s*\| ([\d,]+) px", page),
    )
    other = _count(_match(r"^\| [\w-]+\s*\| All other models\s*\| ([\d,]+) px", page))
    return later, other


def _claude_image_edge(
    name: str,
    *,
    edges: tuple[int | None, int | None],
) -> int | None:
    """Return the long edge a model's resolution tier downscales to; ``None`` unstated."""
    version = _claude_version(name)
    if version is None:
        return None
    later, other = edges
    return later if version >= (4, 7) else other


def _claude_version(name: str) -> tuple[int, int] | None:
    """Return ``Claude Opus 4.7`` as ``(4, 7)``, ``Claude Opus 5`` as ``(5, 0)``."""
    version = re.fullmatch(r"Claude \w+ (\d+)(?:\.(\d+))?", name)
    if version is None:
        return None
    # pragma: no mutate start -- A missing minor read as 0 or 1 orders against x.7 alike.
    minor = int(version[2] or 0)
    # pragma: no mutate end
    return int(version[1]), minor


@dataclass(frozen=True, slots=True, kw_only=True)
class _ClaudeEfforts:
    """The effort guide: which ids take effort, and which take the top levels."""

    ids: tuple[str, ...]
    both_since: tuple[int, ...] | None
    """The version from which every model takes ``xhigh`` and ``max``; ``None``,
    unstated."""

    max_only: frozenset[str]
    """The names of the earlier models that take ``max`` and not ``xhigh``."""


# The guide's "Models that support `max` and `xhigh`" section: "Claude 4.7 and later
# models support both levels. The only other models that support `max` are A, B, and
# C. They don't support `xhigh`."
def _claude_efforts(page: str) -> _ClaudeEfforts:
    """Return the effort guide's supported ids and who takes ``xhigh`` and ``max``."""
    # Only the front matter's model list: platform lists follow it.
    front = _match(r"(?s)\A(.*?)supportedPlatforms:", page)
    since = _match(r"^Claude ([\d.]+) and later models support both levels\.", page)
    listed = _match(r"The only other models that support `max` are (.+?)\. ", page)
    return _ClaudeEfforts(
        ids=() if front is None else tuple(_all(r"^\s+- (claude-[\w-]+)$", front)),
        both_since=None if since is None else tuple(map(int, since.split("."))),
        max_only=frozenset()
        if listed is None
        else frozenset(re.split(r",\s*(?:and\s+)?|\s+and\s+", listed)),
    )


# A guide that no longer says which models take the top levels leaves the levels
# unstated: read as none, every model taking them would be a false mismatch.
def _claude_effort_levels(
    name: str,
    wire_model_id: str,
    *,
    efforts: _ClaudeEfforts,
) -> frozenset[str] | None:
    """Return the levels a model takes; ``{none}`` when it takes no effort."""
    if not efforts.ids:
        return None
    # Pinned snapshots are listed dated: ``claude-opus-4-5-20251101``.
    if not any(
        i == wire_model_id or i.startswith(f"{wire_model_id}-2") for i in efforts.ids
    ):
        return frozenset({"none"})
    if efforts.both_since is None:
        return None
    version = _claude_version(name)
    levels = {"low", "medium", "high"}
    if version is not None and version >= efforts.both_since:
        levels |= {"xhigh", "max"}
    levels |= {"max"} if name in efforts.max_only else set()
    return frozenset(levels)


def _claude_default_effort(cell: str | None) -> str | None:
    """Return a backquoted level bare, and ``Not supported`` as ``none``."""
    return "none" if cell == "Not supported" else _match(r"`(\w+)`", cell)


def _claude_prices(
    row: ModelCapability,
    *,
    cells: Mapping[str, str],
    today: date,
) -> _Facts:
    """Return the base rates of a model page's price table, by prompt band."""
    meters = {
        "request": "Input",
        "response": "Output",
        "cache_write": "5m cache write",
        "cache_write_1h": "1h cache write",
        "cache_read": "Cache read",
    }
    blank = ""  # pragma: no mutate -- A missing cell holds no rate, whatever stands in for it.
    stated = {meter: cells.get(cell, blank) for meter, cell in meters.items()}
    small = {m: _first_rate(text, index=0) for m, text in stated.items()}
    price = _price(
        row,
        "auto",
        tokens=1,  # pragma: no mutate -- Any prompt under the band is priced alike.
        at=today,
    )
    facts = _price_facts("price.auto", price, small)
    over = _claude_band(cells)
    if over:
        large = {m: _first_rate(text, index=1) for m, text in stated.items()}
        price = _price(
            row,
            "auto",
            tokens=over + 1,  # pragma: no mutate -- Any prompt past it prices alike.
            at=today,
        )
        facts |= _price_facts("price.auto.long", price, large)
    return facts


# ``None`` unversioned.
#
# ``claude-opus-5-6`` and ``opus-5.6``; ``Claude Opus 5`` is ``claude-opus-5`` and
# ``opus-5.0``.
def _claude_ids(name: str) -> tuple[str, str] | None:
    """Return the API id and catalog name of ``Claude Opus 5.6``."""
    found = re.fullmatch(r"Claude (\w+) (\d+)(?:\.(\d+))?", name)
    if found is None:
        return None
    family, major, minor = found[1].lower(), found[2], found[3]
    wire = f"claude-{family}-{major}" + ("" if minor is None else f"-{minor}")
    return wire, f"{family}-{major}.{minor or 0}"


def _claude_band(cells: Mapping[str, str]) -> int:
    """Return the prompt length a page's long-prompt rates start past; ``0`` for none."""
    return _count(_match(r"over ([\d,]+) tokens", cells.get("Input"))) or 0


def _first_rate(text: str, *, index: int) -> float | None:
    """Return the ``index``-th ``$X / MTok`` rate of a cell, or ``None``."""
    rates = _all(r"\$(\d+(?:\.\d+)?) / MTok", text)
    return float(rates[index]) if len(rates) > index else None


# The price table also prices models only a cloud platform serves in fast mode (Opus 5.6,
# 2026-12-22); the Claude API answers a fast request to one of those with an error.
def _claude_fast(
    page: str,
    *,
    availability: str,
) -> dict[str, tuple[float, float]] | None:
    """Return the Claude API's fast input and output rates, by model name; ``None`` unstated."""
    # An unreachable page reads empty and is named unreachable already.
    if not availability:
        return None
    fast: dict[str, tuple[float, float]] = {}
    for found in re.finditer(
        r"^\| (Claude [^|]+?)\s*\| \$(\d+(?:\.\d+)?) USD / MTok\s*"
        r"\| \$(\d+(?:\.\d+)?) USD / MTok\s*\|",
        page,
        flags=re.MULTILINE,
    ):
        for name in found[1].split(" / "):
            fast[name.strip()] = (float(found[2]), float(found[3]))
    served = _claude_fast_models(availability)
    offered = served.get(("Claude API", "Messages API"))
    if offered is None:
        raise ValueError(
            "Anthropic's fast mode page lists no model for the Claude API.",  # pragma: no mutate[diagnostic-text] -- Only a person reads it.
        )
    if unlisted := fast.keys() - frozenset().union(*served.values()):
        raise ValueError(
            f"Anthropic prices fast mode for {', '.join(sorted(unlisted))}, which its"  # pragma: no mutate[diagnostic-text] -- Only a person reads it.
            " fast mode page lists on no platform.",  # pragma: no mutate[diagnostic-text] -- Only a person reads it.
        )
    return {name: rates for name, rates in fast.items() if name in offered}


# ``#### Claude API`` over ``| [Messages API](url) | Available | [Claude Opus 5.5](url) |``.
def _claude_fast_models(page: str) -> dict[tuple[str, str], frozenset[str]]:
    """Return the models fast mode serves, by platform and API."""
    unlinked = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", page)
    section = _match(r"(?s)^### API support$(.*?)(?:^### |\Z)", unlinked)
    served: dict[tuple[str, str], frozenset[str]] = {}
    if section is None:
        return served
    platform = ""  # pragma: no mutate -- Each table's heading replaces it.
    for found in re.finditer(
        r"^#### (.+)$|^\| ([^|\n]+) \| [^|\n]+ \| ([^|\n]+) \|$",
        section,
        flags=re.MULTILINE,
    ):
        if found[1]:
            platform = found[1]
            continue
        key = (platform, found[2])
        served[key] = served.get(key, frozenset()) | set(found[3].split(", "))
    return served


def _claude_fast_prices(
    row: ModelCapability,
    *,
    name: str,
    fast: Mapping[str, tuple[float, float]] | None,
    today: date,
) -> _Facts:
    """Return fast mode's rates beside the row's ``priority`` card."""
    price = _price(
        row,
        "priority",
        tokens=1,  # pragma: no mutate -- Fast mode prices every prompt alike.
        at=today,
    )
    if fast is None or name not in fast:
        unoffered = None if fast is None else "absent"
        return {"price.priority": ("absent" if price is None else "priced", unoffered)}
    request, response = fast[name]
    return _price_facts(
        "price.priority",
        price,
        {"request": request, "response": response},
    )


# OpenAI.


type _OpenAICards = dict[tuple[ServiceTier, date], dict[str, float]]


def _openai_prices(page: str) -> dict[str, _OpenAICards]:
    """Return each model's rate cards, by tier and start date, from the price tables."""
    tiers: dict[str, ServiceTier] = {
        "Standard": "auto",
        "Flex": "flex",
        "Fast": "priority",
        "Ultrafast": "ultrafast",
        "Ultrafast promotion": "ultrafast",
        "Ultrafast list": "ultrafast",
    }
    starts = _match(r"times the Standard rate starting (\w+ \d{1,2}, \d{4})", page)
    day = None if starts is None else _day(starts)
    listed = date.max if day is None else date.fromisoformat(day)
    cards: dict[str, _OpenAICards] = {}
    # A tier's table sits under its own ``### Flex pricing data``, or under a
    # ``#### Flex`` of another tier's section: the page moved Flex under Batch's.
    for section in re.split(r"^#{3,} ", page, flags=re.MULTILINE)[1:]:
        heading = _match(r"\A(.+?)(?: pricing data)?$", section)
        if heading not in tiers:
            continue
        at = listed if heading == "Ultrafast list" else date.min
        for model, rates in _openai_table_rows(section):
            cards.setdefault(model, {})[tiers[heading], at] = rates
    return cards


def _openai_table_rows(section: str) -> Iterator[tuple[str, dict[str, float]]]:
    """Yield each model row of a section's tables, its rates keyed by meter."""
    columns = {
        "Short context input": "request",
        "Input": "request",
        "Short context output": "response",
        "Output": "response",
        "Short context cached input": "cache_read",
        "Cached input": "cache_read",
        "Short context 30m write": "cache_write",
        "Long context input": "long.request",
        "Long context output": "long.response",
        "Long context cached input": "long.cache_read",
        "Long context 30m write": "long.cache_write",
    }
    # Sagent sends no ``prompt_cache_options.ttl``, so it never pays the 12h write.
    unread = {"Model", "Short context 12h write", "Long context 12h write"}
    header: list[str] = []  # pragma: no mutate -- The header row replaces it.
    for line in section.splitlines():
        if not line.startswith("|") or line.startswith("| ---"):
            continue
        inner = line.strip("|")  # pragma: no mutate -- Cells hold no ``X``.
        cells = [cell.strip() for cell in inner.split("|")]
        if cells[0] == "Model":
            for name in cells:
                if name not in columns and name not in unread:
                    raise ValueError(
                        f"OpenAI's price tables have a new column {name!r}.",
                    )
            header = cells
            continue
        model = re.sub(r"\s*\(.*\)$", "", cells[0])
        # A short-context ``-`` is a meter not charged (no cache discount, no
        # write fee); a long-context ``-`` is a band the tier does not publish;
        # any other cell that is no ``$rate`` states nothing.
        rates: dict[str, float] = {}
        for name, cell in zip(header, cells, strict=True):
            rate = re.fullmatch(r"\$(\d+(?:\.\d+)?)", cell)
            if name not in columns or (cell == "-" and name.startswith("Long")):
                continue
            if cell == "-":
                rates[columns[name]] = 0.0
            elif rate is not None:
                rates[columns[name]] = float(rate[1])
        yield model, rates


def _openai_extended(page: str) -> frozenset[str] | None:
    """Return the models the caching guide gives extended retention; ``None`` unstated."""
    listed = _match(r"Extended retention is supported by (.+)\.$", page)
    return None if listed is None else frozenset(_all(r"`([\w.-]+)`", listed))


def _openai_cache_ttl(
    model: str,
    *,
    extended: frozenset[str] | None,
) -> frozenset[float] | None:
    """Return how long an unasked cache lasts: 30 minutes if retention is extended."""
    if extended is None:
        return None
    version = re.match(r"gpt-(\d+)(?:\.(\d+))?", model)
    # GPT-5.6 and later keep at least 30 minutes, listed or not.
    recent = version is not None and (
        int(version[1]),
        int(version[2] or 0),  # pragma: no mutate -- Minor 0 or 1 is below 5.6 alike.
    ) >= (5, 6)
    return frozenset({1800.0 if recent or model in extended else 300.0})


def _openai_efforts(page: str) -> tuple[frozenset[str] | None, str | None]:
    """Return the effort levels a model page lists, and the one it marks default."""
    # A model that does not reason says so by lacking this bullet.
    if not re.search(r"^- Reasoning token support$", page, flags=re.MULTILINE):
        return frozenset({"none"}), "none"
    flat = " ".join(page.replace("`", "").split())
    found = re.search(
        r"effort:? supports:? ([^.]+)\.|supports reasoning\.effort: ([^.]+)\.",
        flat,
    )
    if found is None:
        return None, None
    listed = found[1] or found[2]
    # OpenAI's ``minimal`` is sagent's ``min``.
    names = {"minimal": "min"}
    levels = _all(r"\b(none|minimal|low|medium|high|xhigh|max)\b", listed)
    default = _match(r"\b(\w+) \(default\)", listed)
    offered = frozenset(names.get(level, level) for level in levels)
    if default is None:
        return offered, None
    return offered, names.get(default, default)


# ``gpt-6.2-astra`` is ``astra-6.2``, ``gpt-5.4-mini`` ``gpt-mini-5.4``, ``gpt-4o``
# ``gpt-omni-4.0``, ``o3-pro`` ``o-pro-3.0``, ``gpt-5.6`` itself.
def _openai_model_id(wire: str) -> str | None:
    """Return the catalog's name for an OpenAI id; ``None`` for no known naming."""
    found = re.fullmatch(r"gpt-(\d+)(?:\.(\d+))?(o)?(?:-([a-z]+))?", wire)
    if found is not None:
        version = f"{found[1]}.{found[2] or 0}"
        omni = "omni" if found[3] is not None else None
        kinds = [str(k) for k in (omni, found[4]) if k is not None]
        if not kinds:
            return f"gpt-{version}"
        if kinds[-1] in ("mini", "nano", "pro", "omni"):
            return f"gpt-{'-'.join(kinds)}-{version}"
        return f"{kinds[-1]}-{version}"
    found = re.fullmatch(r"o(\d+)(?:-([a-z]+))?", wire)
    if found is not None:
        return f"o-{found[2]}-{found[1]}.0" if found[2] else f"o-{found[1]}.0"
    return None


def _openai_row_prices(
    row: ModelCapability,
    *,
    cards: _OpenAICards,
    today: date,
) -> _Facts:
    """Return each published card beside the row's, and the row's unpublished tiers."""
    facts: _Facts = {}
    for (tier, at), rates in cards.items():
        when = max(at, today)
        label = f"price.{tier}" if at == date.min else f"price.{tier}@{at.isoformat()}"
        short = {m: v for m, v in rates.items() if not m.startswith("long.")}
        smallest = _price(
            row,
            tier,
            tokens=1,  # pragma: no mutate -- Any short prompt is priced alike.
            at=when,
        )
        facts |= _price_facts(label, smallest, short)
        long = {
            m.removeprefix("long."): v
            for m, v in rates.items()
            if m.startswith("long.")
        }
        if long:
            price = _price(
                row,
                tier,
                tokens=272_001,  # pragma: no mutate -- Any long prompt is priced alike.
                at=when,
            )
            facts |= _price_facts(f"{label}.long", price, long)
    published = {tier for tier, _ in cards}
    for tier in sorted(row.prices.service_tiers - published - {"default"}):
        facts[f"price.{tier}"] = ("priced", "absent")
    return facts


# Google.


def _gemini_cutoff(page: str, fetch: Fetch) -> str | None:
    """Return a model page's cutoff, or else the one its model card states."""
    stated = _match(r"Knowledge cutoff\s*\{% /section %\}\s*\*\s*(\w+ \d{4})", page)
    if stated is not None:
        return _month_start(stated)
    card = _match(r"\[Model card\]\((https://deepmind\.google/[^)]+)\)", page)
    if card is None:
        return None
    raw = fetch(card)
    stated = _card_cutoff(raw)
    # Point releases defer their limitations to the base model's PDF card.
    limits = re.search(
        r"Known Limitations.*?href=\"?(https://[^\"\s>]+\.pdf)",
        raw,
        re.DOTALL,
    )
    if stated is None and limits is not None:
        stated = _card_cutoff(fetch(limits[1]))
    return _month_start(stated)


def _card_cutoff(raw: str) -> str | None:
    """Return the ``Month YYYY`` a model card's prose gives as its cutoff."""
    text = " ".join(html.unescape(re.sub(r"<[^>]+>", " ", raw)).split())
    found = re.search(
        r"knowledge cutoff (?:date )?(?:for .{0,60}? )?(?:is|was) (\w+ \d{4})",  # pragma: no mutate[case-insensitive] -- Searched with ``re.IGNORECASE``.
        text,
        flags=re.IGNORECASE,
    )
    return None if found is None else str(found[1])


def _gemini_model_id(wire: str) -> str | None:
    """Return the catalog's name for a Gemini id: ``gemini-5-krypton`` is ``gemini-krypton-5.0``."""
    found = re.fullmatch(r"gemini-(\d+)(?:\.(\d+))?-([a-z][a-z-]*?)(?:-preview)?", wire)
    if found is None:
        return None
    return f"gemini-{found[3]}-{found[1]}.{found[2] or 0}"


def _gemini_thinking(page: str) -> dict[str, tuple[str, frozenset[str]]]:
    """Return each model's default thinking and its levels, by model id."""
    names = {"minimal": "min"}
    rows: dict[str, tuple[str, frozenset[str]]] = {}
    for found in re.finditer(
        r"^\| (gemini-[\w.-]+) \| ([^|]+?) \| ([^|]+?) \|$",
        page,
        flags=re.MULTILINE,
    ):
        levels = frozenset(names.get(v, v) for v in found[3].split(", "))
        rows[found[1]] = (found[2], levels)
    # Read empty, the list of models served would hide each new one.
    if page and not rows:
        raise ValueError(
            "Google's thinking guide lists no model.",  # pragma: no mutate[diagnostic-text] -- Only a person reads it.
        )
    return rows


def _gemini_thinking_facts(
    row: ModelCapability,
    *,
    row_thinking: tuple[str, frozenset[str]] | None,
) -> _Facts:
    """Return a row's levels and default thinking beside the thinking guide's."""
    if row_thinking is None:
        return {"thinking_effort": (row.thinking_effort, None)}
    default, levels = row_thinking
    if not row.effort_as_level:
        # A budget row is steered by token count; the guide says only on or off.
        return {
            "thinking_off_by_default": (
                row.default.thinking_budget == "none",
                default == "Off",
            ),
        }
    names = {"minimal": "min"}
    level = _match(r"\((\w+)\)", default)
    return {
        "thinking_effort": (row.thinking_effort, levels),
        "thinking_effort_default": (
            row.default.thinking_effort,
            level and names.get(level, level),
        ),
    }


type _GeminiCards = dict[str, list[tuple[float, str]]]


def _gemini_prices(page: str) -> dict[str, _GeminiCards]:
    """Return each model's Standard paid rates, by meter, from the price page."""
    meters = {
        "Input price": "request",
        "Output price": "response",
        "Context caching price": "cache_read",
    }
    cards: dict[str, _GeminiCards] = {}
    for section in re.split(r"^## ", page, flags=re.MULTILINE)[1:]:
        # The models a section prices are named above its rule; later mentions
        # are cross-references ("priced the same as ...").
        head = _match(r"(?s)\A(.*?)\{% hr /%\}", section) or section
        tab = r'(?s)\{% tab title="Standard" %\}(.*?)\{% /tab %\}'
        rates: _GeminiCards = {}
        for block in (_match(tab, section) or section).split("\n  ---"):
            items = re.split(r"^  \* ", block, flags=re.MULTILINE)[1:]
            if len(items) < 3:
                continue
            feature = re.sub(r" \(.*", "", items[0].strip())
            if feature in meters:
                rates[meters[feature]] = _gemini_rates(" ".join(items[2].split()))
        for model in _all(r"\[`(gemini-[\w.-]+)`\]", head):
            cards.setdefault(model, rates)
    return cards


def _gemini_rates(text: str) -> list[tuple[float, str]]:
    """Return a paid cell's per-token rates, each tagged ``base``, ``long``, or a date."""
    rates: list[tuple[float, str]] = []
    for found in re.finditer(r"\$(\d+(?:\.\d+)?)([^$]*)", text):
        qualifier = found[2]
        if "per hour" in qualifier or qualifier.lstrip().startswith("(audio"):
            continue
        starting = _match(r"starting (\w+ \d{1,2}, \d{4})", qualifier)
        if starting is not None:
            # A start that is no date says nothing of when the rate holds.
            day = _day(starting)
            if day is not None:
                rates.append((float(found[1]), day))
        elif re.search(r">\s*200k", qualifier):
            rates.append((float(found[1]), "long"))
        else:
            rates.append((float(found[1]), "base"))
    return rates


def _gemini_row_prices(
    row: ModelCapability,
    *,
    cards: _GeminiCards | None,
    today: date,
) -> _Facts:
    """Return a row's base, long-prompt, and dated rates beside the price page's."""
    if cards is None:
        return {"price.auto": ("priced", None)}
    starts = sorted(
        {tag for rates in cards.values() for _, tag in rates} - {"base", "long"},
    )
    # The base rate is the one in force until the first dated change.
    base_day = (
        min(
            today,
            date.fromisoformat(starts[0])
            - timedelta(days=1),  # pragma: no mutate -- Any earlier day prices alike.
        )
        if starts
        else today
    )
    # pragma: no mutate start -- Any short, or any long, prompt prices alike.
    bands: list[tuple[str, date, int]] = [
        ("base", base_day, 1),
        ("long", base_day, 200_001),
    ]
    bands += [(s, date.fromisoformat(s), 1) for s in starts]
    # pragma: no mutate end
    facts: _Facts = {}
    for tag, at, tokens in bands:
        # Only the meters this band or date prices: Gemini states no long-prompt
        # output rate for a model that has none, rather than a zero.
        stated: dict[str, float | None] = {
            meter: next(rate for rate, t in rates if t == tag)
            for meter, rates in cards.items()
            if any(t == tag for _, t in rates)
        }
        if stated:
            label = {"base": "price.auto", "long": "price.auto.long"}.get(
                tag,
                f"price.auto@{tag}",
            )
            price = _price(row, "auto", tokens=tokens, at=at)
            facts |= _price_facts(label, price, stated)
    return facts


def _vertex_day(page: str) -> str | None:
    """Return the day a Vertex model page says the model was retired, as ISO."""
    found = re.search(r"retired on (\w+) (\d{1,2})(?:st|nd|rd|th)?,? (\d{4})", page)
    return None if found is None else _day(f"{found[1]} {found[2]}, {found[3]}")


# Each table is a full grid: a model's later rows leave its name and type empty. The
# first table under a family's heading is the Standard tab's; Priority's and Batch's
# follow it.
def _vertex_prices(page: str) -> dict[str, _GeminiCards]:
    """Return each Gemini model's global Standard rates, by meter, from the price page."""
    write_day = _day(
        _match(r"\*\*\* Pricing for cache write effective (\w+ \d{1,2}, \d{4})", page)
        or "",
    )
    cards: dict[str, _GeminiCards] = {}
    for heading in re.finditer(r"(?s)<h2[^>]*>(.*?)</h2>", page):
        if re.fullmatch(r"Gemini [\d.]+", _plain(heading[1])) is None:
            continue
        table = _match(r"(?s)\A.*?<table[^>]*>(.*?)</table>", page[heading.end() :])
        rows = [
            [
                _plain(cell)
                for cell in cast(
                    list[str],
                    re.findall(r"(?s)<t[dh][^>]*>(.*?)</t[dh]>", row),
                )
            ]
            for row in cast(
                list[str],
                re.findall(r"(?s)<tr[^>]*>(.*?)</tr>", table or ""),
            )
        ]
        model, tag, kind = "", "base", ""
        for cells in rows[1:]:
            named = dict(zip(rows[0], cells, strict=False))
            if stated := named.get("Model", ""):
                model, tag = _vertex_model(stated)
            kind = named.get("Type", "") or kind
            if named.get("Region", "Global") != "Global" or not model:
                continue
            for column, value in named.items():
                rate = _match(r"\$(\d+(?:\.\d+)?)", value)
                meter = _vertex_meter(column, kind)
                if rate is None or meter is None:
                    continue
                band = "long" if ">" in column else tag
                if meter == "cache_write" and "***" in value and write_day is not None:
                    band = write_day
                cards.setdefault(model, {}).setdefault(meter, []).append(
                    (float(rate), band),
                )
    return cards


def _vertex_model(cell: str) -> tuple[str, str]:
    """Return a price row's model id and its band: ``base``, or the day it starts."""
    name = str(re.split(r"[*(,]| through | [Ss]tarting ", cell)[0]).strip()
    starting = _match(r"[Ss]tarting (\w+ \d{1,2}, \d{4})", cell)
    day = None if starting is None else _day(starting)
    return name.lower().replace(" ", "-"), day or "base"


def _vertex_meter(column: str, kind: str) -> str | None:
    """Return the meter a price column holds for a row of ``kind``; ``None`` for none."""
    if "Price" not in column:
        return None
    if "Cache write" in column:
        return "cache_write" if kind.startswith("Input (text") else None
    if "Cache read" in column or "cached" in column:
        return "cache_read" if kind.startswith("Input (text") else None
    if kind.startswith("Input (text"):
        return "request"
    return "response" if kind.startswith("Text output") else None


def _plain(cell: str) -> str:
    """Return a table cell's text: tags dropped, entities read, spaces joined."""
    return " ".join(html.unescape(re.sub(r"<[^>]+>", " ", cell)).split())
