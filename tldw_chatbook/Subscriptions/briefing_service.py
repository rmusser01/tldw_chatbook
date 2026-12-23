"""Turn a briefing selection into a stored briefing (spec #2 phase 1).

This module is the pipeline's only writer. `briefing_selection` answers
"what does the next briefing cover?" and writes nothing; this module inserts
the `briefings` row, builds the prompt, makes exactly one chat call, and
records the outcome -- or records the failure. Three rules shape it:

**1. Every outcome is a row.** `generating` -> `complete`, `empty`, or
`failed` (+ error text). An empty window is a visible row saying "nothing
arrived", not an absent artifact the user has to interpret; a provider
outage is a failed row with a safe diagnosis. Silence is never a
state (spec §Error-handling ethos). There are no new `persist_event` names
here: statuses *are* the observability, deliberately, because the ADR-029
amendment admits exactly six events and this design must not widen a
privacy boundary the owner signs.

**2. Failure never advances the coverage window.** A `failed` row records no
`covers_through_item_id` and no junction rows, so `latest_completed_watermark`
still returns the last *delivered* line and the next attempt re-selects the
same items. This is the spec's named invariant, and it is why the junction
rows are written on the success path only -- a briefing that never reached
the user has covered nothing.

**3. The overflow note is the service's, not the model's.** The prompt asks
for it, and the service appends it to the body regardless. A model that
ignores the instruction would otherwise turn a stated truncation into a
silent one, which is precisely the failure the cap was designed not to have.

Zombie recovery (`fail_interrupted_briefings`) lives here but is *not*
called by `generate_briefing`: startup reconciles abandoned durable claims
before invoking generation (and on Artifacts load). The database partial
index is the cross-process authority; the in-process set below remains an
execution optimization.

Egress, stated plainly (spec §Egress): building the prompt sends item
titles, excerpts and diffs to whichever provider is configured. That is the
user's choice of provider; local providers are the private option. Nothing
here is logged with content -- and that claim is pinned by a test rather
than merely asserted here, because the obvious way to log a provider failure
breaks it: this app's file sink runs with `diagnose=True`, so
`logger.opt(exception=True)` dumps the failing frame's locals, and the frame
at the failure site holds the prompt. See
`test_a_failed_generation_logs_no_item_content`.
"""

from __future__ import annotations

import asyncio
import inspect
import re
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from datetime import datetime
from typing import TYPE_CHECKING, Any, Callable, Collection, Iterator, Mapping, Sequence

from loguru import logger

from ..Chat.Chat_Functions import chat_api_call, extract_response_content
from ..DB.Subscriptions_DB import BriefingProvenanceRow
from ..Utils.timestamps import utc_now_iso
from ..model_capabilities import (
    deepseek_model_thinks_by_default,
    resolve_deepseek_effective_model,
)
from .briefing_selection import (
    BriefingSelection,
    select_briefing_items,
    stored_selection_mode,
)

if TYPE_CHECKING:  # pragma: no cover - typing only
    from ..DB.Subscriptions_DB import SubscriptionsDB
    from ..Scheduling.services.briefing_projection import ScheduledBriefingClaim

#: Statuses a `briefings` row can hold. `generating` is the insert default.
STATUS_GENERATING = "generating"
STATUS_COMPLETE = "complete"
STATUS_EMPTY = "empty"
STATUS_FAILED = "failed"

#: The error text a zombie row is failed with, so the UI can say *why*.
INTERRUPTED_ERROR = "interrupted"

#: Per-item body cap, in characters (spec §4: "per-item excerpt cap").
#: Keeps one scraped page from consuming the whole context window and
#: turning a bounded call into what looks like a provider outage.
EXCERPT_CHAR_CAP = 800

#: Completion budget for the single call.
BRIEFING_MAX_TOKENS = 2000

#: Reasoning-typed models burn completion budget on thinking before any
#: visible text (TASK-21515): give them headroom so the same output
#: length still fits.
BRIEFING_REASONING_MAX_TOKENS = 12000

#: Low but non-zero: a briefing is summarization, not creative writing.
BRIEFING_TEMPERATURE = 0.3

#: Provider errors can carry a whole HTML error page. The row holds a
#: message a human reads in a status line, not a document.
ERROR_CHAR_CAP = 1000

_TRUNCATION_MARKER = "\n[... truncated at {cap} characters ...]"

_SYSTEM_PROMPT = """\
You are writing a briefing over items collected by a user's watchlist.

Write markdown. Group related items under short thematic headings rather \
than listing every item in turn. Cite every claim to the item it came from \
using its bracketed id exactly as given, e.g. [item 42]; never invent an id.

The items are of two kinds and must not be conflated:

- An **article** item is something a source published. Report what it says.
- A **page change** item is a diff of a monitored web page. Report what \
changed on that page -- the page did not publish an article, it was edited. \
Added lines begin with '+' and removed lines with '-'.

Items listed under "Queued by you" were picked out by the user and must be \
covered first and in more detail than the rest. Write only from the items \
given; if the material does not support a claim, leave it out.
"""


def _overflow_note(count: int) -> str:
    """The exact sentence the spec puts in the body for dropped items."""
    if count == 1:
        return "1 more item arrived in this window and is not covered."
    return f"{count} more items arrived in this window and are not covered."


def _excerpt(body: Any) -> str:
    """Item body, capped, with the truncation stated rather than hidden."""
    text = str(body or "").strip()
    if not text:
        return "(no body captured)"
    if len(text) <= EXCERPT_CHAR_CAP:
        return text
    return text[:EXCERPT_CHAR_CAP] + _TRUNCATION_MARKER.format(cap=EXCERPT_CHAR_CAP)


def _item_block(item: Mapping[str, Any]) -> str:
    """One item's section of the prompt, shaped by its `content_kind`.

    TASK-1343 made `content` the *diff* for change items, so formatting a
    change item like an article hands the model a wall of `+`/`-` lines with
    nothing to say they are a page's edits -- and the briefing then reads as
    if the page had published them. The kind is therefore stated in words,
    not merely implied by the shape of the text.
    """
    item_id = item.get("item_id")
    if item.get("editorial"):
        return f"### [item {item_id}] Editorial warning · {item['editorial']}. Findings withheld. Do not cite as support."
    title = str(item.get("title") or "Untitled")
    source = str(item.get("source_name") or "unknown source")
    lines = [f"### [item {item_id}] {title}"]

    if str(item.get("content_kind") or "") == "change":
        lines.append(
            f'Kind: page change. This is a diff of the monitored page "{title}" '
            f"({source}) -- it is not an article. Report what changed on the page."
        )
        headline = []
        percentage = item.get("change_percentage")
        if percentage is not None:
            try:
                headline.append(f"{float(percentage):.0f}% of the page changed")
            except (TypeError, ValueError):
                # Degrade by omitting the number rather than failing the
                # whole briefing over one headline field.
                pass
        if item.get("change_type"):
            headline.append(str(item["change_type"]))
        if item.get("diff_summary"):
            headline.append(str(item["diff_summary"]))
        if headline:
            lines.append("Change: " + "; ".join(headline))
        if item.get("url"):
            lines.append(f"Page: {item['url']}")
        lines.append("Diff:")
    else:
        if item.get("radar_event"):
            lines.append("Kind: academic publication update")
            if revisions := item.get("revision_sources"):
                lines.append("Abstract changed. Revision sources:")
                for key, receipts in revisions.items():
                    lines.append(f"[item {key}] " + " · ".join(receipts))
        elif item.get("matches"):
            from .radar_briefing import evidence_note

            lines.append("Kind: academic paper")
            lines.append(evidence_note(item))
            if item.get("card"):
                lines.append(item["card"])
        else:
            lines.append("Kind: article")
        lines.append(f"Source: {source}")
        if item.get("url"):
            lines.append(f"URL: {item['url']}")
        if item.get("published_date"):
            lines.append(f"Published: {item['published_date']}")
        lines.append(f"Excerpt (up to {EXCERPT_CHAR_CAP} characters):")

    if excerpt := item.get("radar_excerpt"):
        if excerpt.get("url"):
            lines.append(f"Abstract URL: {excerpt['url']}")
        lines.append(_excerpt(excerpt["content"]))
    else:
        lines.append(_excerpt(item.get("content")))
    return "\n".join(lines)


def build_briefing_prompt(
    items: Sequence[Mapping[str, Any]],
    featured_ids: set[int],
    overflow_count: int,
) -> tuple[str, str]:
    """Build the (system, user) prompt for one briefing. Pure.

    Ordering is performed here rather than inherited from the caller: the
    builder is tested directly, and "featured first" is a property of the
    prompt, so it must hold for any input order.

    Args:
        items: Normalized watchlist item dicts (`briefing_selection`'s
            `items`). `item_id`, `title`, `source_name`, `url`,
            `content`, `content_kind` and the three change columns are read.
        featured_ids: Raw item ids the user queued; these lead the prompt
            under a "Queued by you" heading.
        overflow_count: Items the cap dropped. Stated in the prompt so the
            model can close on it -- and stated again by the service in the
            body, so the note survives a model that ignores this.

    Returns:
        `(system_prompt, user_prompt)`.
    """
    items = [item for item in items if not item.get("duplicate_evidence")]
    featured = [item for item in items if item.get("item_id") in featured_ids]
    rest = [item for item in items if item.get("item_id") not in featured_ids]

    sections: list[str] = []
    if featured:
        sections.append(
            "## Queued by you\n\n"
            "The user picked these out. Cover them first, and in more detail.\n\n"
            + "\n\n".join(_item_block(item) for item in featured)
        )
    if rest:
        heading = "## Also in this window" if featured else "## In this window"
        sections.append(
            heading + "\n\n" + "\n\n".join(_item_block(item) for item in rest)
        )
    if overflow_count > 0:
        sections.append(
            "## Coverage note\n\n"
            f"{_overflow_note(overflow_count)} "
            "State this at the end of the briefing."
        )

    return _SYSTEM_PROMPT, "\n\n".join(sections)


#: The exact citation convention `_SYSTEM_PROMPT` asks the model to use --
#: `[item 42]`, digits only, "never invent an id". `extract_citation_ids` is
#: this convention's own parser (spec #2 phase 2a, Task 6): turning the same
#: bracketed ids the prompt asked the model to write back into ids a reader
#: can navigate to. Case-insensitive (Qodo review): the prompt asks for
#: lowercase `item`, but models drift to `[Item 12]`/`[ITEM 7]` in practice,
#: and matching only the exact case would silently yield zero citations for
#: an otherwise well-formed reply.
_CITATION_ID_PATTERN = re.compile(r"\[item (\d+)\]", re.IGNORECASE)


def extract_citation_ids(body_markdown: str) -> list[int]:
    """Every `[item N]` id a briefing body cites, in first-seen order.

    Pure: no I/O, and no opinion on whether any of these ids still resolve
    to a live `subscription_items` row -- that is entirely the caller's
    question (Task 6's `WatchlistsCollectionsScreen._load_briefings`, via
    `SubscriptionsDB.get_subscription_items_by_ids`), since only the caller
    has a database to ask. This function only reads the text the model
    wrote.

    Matching is case-insensitive on the `item` keyword (`[Item 12]`,
    `[ITEM 7]`, and `[item 3]` all match the same convention) -- dedup is
    by the parsed integer id, so two differently-cased citations of the
    same id contribute only one entry, at the position of the first.

    `[item x]`/`[item]` (no digits) are not a citation under this prompt's
    own convention and are silently ignored: the model was never asked to
    write anything but a digit (see `_SYSTEM_PROMPT`), so treating a
    non-numeric bracket as a malformed citation would be inventing a case
    the prompt never produces.

    Args:
        body_markdown: A briefing's `body_markdown`, or any text. Read as
            plain text -- markdown syntax and Rich markup in it are never
            interpreted, only the literal `[item N]` substring is matched.

    Returns:
        Deduplicated ids, in the order they first appear in the text.
    """
    seen: set[int] = set()
    ordered: list[int] = []
    for match in _CITATION_ID_PATTERN.finditer(body_markdown or ""):
        item_id = int(match.group(1))
        if item_id not in seen:
            seen.add(item_id)
            ordered.append(item_id)
    return ordered


def _append_overflow(body: str, overflow_count: int) -> str:
    """Append the overflow sentence to the model's body.

    Deliberately unconditional on what the model wrote: asking for the note
    in the prompt makes it likely, appending it here makes it certain. A
    truncation the user is not told about is the exact failure the item cap
    would otherwise introduce.
    """
    if overflow_count <= 0:
        return body
    return f"{body.rstrip()}\n\n---\n\n{_overflow_note(overflow_count)}\n"


def resolve_persisted_briefing_defaults() -> tuple[str, str]:
    """Resolve the persisted provider/model pair for a no-preset briefing.

    This is deliberately a call-time disk read. First Run and Settings persist
    the selected provider/model under ``chat_defaults`` and the provider's own
    section; an active Console or conversation selection is session state and
    must never silently redirect recurring briefing egress. The remembered
    model resolver also supplies the provider-owned model fallback without
    borrowing a model from another provider.

    Raises:
        RuntimeError: The persisted provider or its model is unavailable.
    """
    from ..Chat.provider_setup_persistence import (
        canonical_provider_key,
        resolve_remembered_provider_model,
    )
    from ..config import load_cli_config_and_ensure_existence

    persisted = load_cli_config_and_ensure_existence(force_reload=True)
    defaults = persisted.get("chat_defaults")
    raw_provider = defaults.get("provider") if isinstance(defaults, Mapping) else None
    try:
        provider = canonical_provider_key(raw_provider)
        model = resolve_remembered_provider_model(persisted, provider)
    except (TypeError, ValueError) as exc:
        raise RuntimeError("Persisted briefing provider/model is unavailable.") from exc
    if not provider or not model:
        raise RuntimeError("Persisted briefing provider/model is unavailable.")
    return provider, model


@dataclass(frozen=True, slots=True)
class BriefingProvider:
    """Public route and configuration status, never credentials or responses."""

    provider: str = ""
    model: str = ""
    endpoint: str = ""
    issue: str = ""

    @property
    def ready(self) -> bool:
        """Whether a call can be attempted, independently of past success."""
        return bool(self.endpoint and self.model and not self.issue)

    @property
    def model_used(self) -> str:
        """Canonical identity in the format stored on completed briefings."""
        return f"{self.provider}/{self.model}" if self.model else self.provider


REVIEW_CHANGED_ERROR = "Briefing inputs or model changed. Review the current setup before generating again."


def briefing_source_ids(db: "SubscriptionsDB", watchlist_id: int) -> tuple[int, ...]:
    """Return stable membership evidence for a fetch-and-generate review."""
    with db.transaction() as conn:
        return tuple(
            row[0]
            for row in conn.execute(
                "SELECT subscription_id FROM watchlist_sources WHERE watchlist_id = ? ORDER BY subscription_id",
                (watchlist_id,),
            )
        )


@dataclass(frozen=True, slots=True)
class BriefingReview:
    """In-memory consent for specific items or a demo's approved feed set."""

    watchlist_id: int
    preset_id: int | None
    mode: str
    provider: BriefingProvider
    item_ids: tuple[int, ...] | None = None
    source_ids: tuple[int, ...] | None = None

    def matches_scope(
        self,
        db: "SubscriptionsDB",
        watchlist_id: int,
        mode: str,
        selection: BriefingSelection,
    ) -> bool:
        """Check the same database snapshot used to build the prompt."""
        current = db.get_briefing_schedule(watchlist_id)
        if (
            not current
            or self.watchlist_id != watchlist_id
            or self.mode != mode
            or self.preset_id != current["default_briefing_preset_id"]
        ):
            return False
        if self.item_ids is not None:
            return self.item_ids == tuple(item["item_id"] for item in selection.items)
        return self.source_ids == briefing_source_ids(db, watchlist_id)


def inspect_briefing_provider(
    preset: Mapping[str, Any] | None = None,
    *,
    defaults: Callable[[], tuple[str, str]] | None = None,
) -> BriefingProvider:
    """Check the saved route off the event loop without sending a request.

    Args:
        preset: Optional overrides. A provider without a model can use only
            its own saved model, never a model from another provider.
        defaults: Optional persisted-defaults loader for command receipts.

    Returns:
        The public pair, its chat handler key and a safe configuration issue.
    """
    from ..Chat.console_provider_support import resolve_console_provider_identity
    from ..Chat.provider_readiness import get_provider_readiness
    from ..Chat.provider_setup_persistence import (
        is_writable_model_id,
        resolve_remembered_provider_model,
    )
    from ..config import load_settings

    provider = ""
    model = ""
    try:
        overrides = preset or {}
        raw_provider = overrides.get("provider")
        fallback_model = None
        if not raw_provider:
            raw_provider, fallback_model = (
                defaults or resolve_persisted_briefing_defaults
            )()
        identity = resolve_console_provider_identity(raw_provider)
        # Registry IDs use Console's separate connection resolver. Only
        # routes with a real chat handler can be billed by a briefing.
        if not identity.is_supported or identity.display_key.startswith("custom-ep:"):
            return BriefingProvider(issue="Choose a supported briefing provider")
        provider = identity.readiness_key
        candidate = overrides.get("model") or fallback_model
        if candidate:
            if not is_writable_model_id(candidate):
                return BriefingProvider(provider, issue="Choose a saved model")
            model = candidate
        settings = load_settings()
        if not model:
            model = resolve_remembered_provider_model(settings, provider) or ""
        if not model:
            return BriefingProvider(provider, issue="Choose a saved model")
        readiness = get_provider_readiness(provider, settings)
        if not readiness.ready:
            return BriefingProvider(provider, model, issue=readiness.reason)
        return BriefingProvider(provider, model, identity.execution_key)
    except Exception as exc:  # noqa: BLE001 - settings errors may contain secrets
        logger.warning(f"Briefing provider setup unavailable: {type(exc).__name__}")
        return BriefingProvider(provider, model, issue="Check provider and model")


def default_briefing_provider() -> str:
    """Return the call-time persisted provider used by no-preset briefings."""
    return resolve_persisted_briefing_defaults()[0]


# --- In-process generation claims (spec #2 phase 4, Locked decision 1) -----
#
# Manual generation (the screen) and, from phase 4 on, the scheduler share
# one process and one event loop (`app.py`'s `SchedulerLoop.run()` runs as a
# coroutine worker). A module-level `set[int]` of watchlist ids currently
# being generated is enough to stop every IN-PROCESS collision -- the
# accepted phase-1 limitation about a *second app instance* against the same
# database file is untouched by this: a claim cannot outlive the process, so
# a genuine crash still looks exactly like a crash to
# `fail_interrupted_briefings`.
#
# Mutated ONLY on the event loop. `_claim_briefing` below never awaits
# between its membership check and its `.add()`, so two coroutines can never
# interleave between them -- that is the whole reason this needs no lock.
# Never mutate `_ACTIVE_BRIEFING_CLAIMS` from a thread (e.g. from inside a
# function `asyncio.to_thread` runs, such as `_start_generation`): doing so
# would race with the event-loop-only invariant this comment states.

_ACTIVE_BRIEFING_CLAIMS: set[int] = set()

# Task-1812, AC #3: `watchlist_id -> briefings.id` for the SAME live claim
# above, but scoped to the actual ROW a live generation is writing rather
# than merely the watchlist it belongs to. `_ACTIVE_BRIEFING_CLAIMS` alone
# cannot tell a fresh live row apart from a crash-zombie row left by a PRIOR
# process for the SAME watchlist (the crash predates the claim) -- both
# read `generating` and share one `watchlist_id`, so a watchlist-scoped
# `exclude` incidentally shields the zombie too. An entry here is added
# only once the row actually exists (`generate_briefing` records it right
# after `_start_generation`'s `INSERT` returns -- see that call site's own
# comment on timing), and popped in `_claim_briefing`'s `finally`, alongside
# the watchlist-level claim itself, so it never outlives the claim it
# belongs to. `fail_interrupted_briefings`'s `exclude` (via `active_
# briefing_claim_row_ids` below) reads from THIS registry, not `_ACTIVE_
# BRIEFING_CLAIMS`.
_ACTIVE_BRIEFING_CLAIM_ROW_IDS: dict[int, int] = {}


class GenerationInFlightError(RuntimeError):
    """Raised when a watchlist already has a briefing generation claimed.

    In-process only (Locked decision 1): this means "this same process,
    this same event loop, already has a `generate_briefing` call in flight
    for this watchlist" -- not "some other process is writing to the
    database" (spec #2 phase 1's accepted limitation for that case is
    unchanged). `str(exc)` names the watchlist id, since that is safe to
    show a user verbatim, mirroring `ScriptCastError`'s and
    `AudioGenerationError`'s own honest-message contracts.
    """


def active_briefing_claims() -> frozenset[int]:
    """Snapshot of watchlist ids a live `generate_briefing` call currently holds.

    A plain, already-copied `frozenset` -- safe to read from any thread,
    unlike `_ACTIVE_BRIEFING_CLAIMS` itself. Callers take this snapshot on
    the event loop, before handing control to a thread. Used for the "is
    THIS watchlist already claimed" question -- the scheduler's own
    duplicate-dispatch guard (`BriefingJobHandler`) and `_claim_briefing`'s
    own check below both ask exactly that, watchlist-granular, question.

    NOT what `fail_interrupted_briefings`'s `exclude` wants any more
    (task-1812, AC #3): a watchlist-scoped snapshot cannot tell a fresh live
    row apart from a crash-zombie row a PRIOR process left behind for the
    SAME watchlist, so passing this here would incidentally shield the
    zombie too. Callers of the sweep want `active_briefing_claim_row_ids()`
    instead.
    """
    return frozenset(_ACTIVE_BRIEFING_CLAIMS)


def active_briefing_claim_row_ids() -> frozenset[int]:
    """Snapshot of `briefings.id`s a live `generate_briefing` call has
    actually inserted (task-1812, AC #3).

    A plain, already-copied `frozenset` -- safe to read from any thread,
    unlike `_ACTIVE_BRIEFING_CLAIM_ROW_IDS` itself. Callers take this
    snapshot on the event loop, before handing control to a thread, and
    pass it as `fail_interrupted_briefings`'s `exclude`: that function is
    sync and runs under `asyncio.to_thread`, while the registry is mutated
    only on the event loop, so a cross-thread read of the live registry
    would be racy in a way a snapshot taken beforehand never is.

    Row-scoped, not watchlist-scoped -- see `active_briefing_claims`'s own
    docstring for why that distinction is the whole point: a genuine crash
    zombie and a fresh live claim can coexist for one watchlist, and only
    naming the live row itself, rather than its whole watchlist, lets a
    sweep tell them apart.

    A watchlist whose claim has been taken but whose row has not been
    recorded yet -- the window inside `_start_generation`'s own
    `asyncio.to_thread` hop, from the moment its `INSERT` runs until
    `generate_briefing`'s coroutine resumes on the event loop to record the
    id -- is not represented here: there is no id for it to report until
    `generate_briefing` records one. That window is not unprotected,
    though (whole-branch review, `chore/briefings-residuals-1810-1812`,
    Important 1): `pending_briefing_claim_watchlist_ids()` below names
    exactly those watchlists, and `fail_interrupted_briefings`'s
    `exclude_watchlists` closes the gap this function's row-scoping alone
    cannot.
    """
    return frozenset(_ACTIVE_BRIEFING_CLAIM_ROW_IDS.values())


def pending_briefing_claim_watchlist_ids() -> frozenset[int]:
    """Snapshot of watchlist ids with a live claim whose row id is not yet
    recorded (whole-branch review, `chore/briefings-residuals-1810-1812`,
    Important 1).

    `_claim_briefing` adds `watchlist_id` to `_ACTIVE_BRIEFING_CLAIMS` before
    `generate_briefing` ever calls `_start_generation`, but `generate_
    briefing` only records the row id
    (`_ACTIVE_BRIEFING_CLAIM_ROW_IDS[watchlist_id] = briefing_id`) once that
    call's WHOLE `asyncio.to_thread` hop returns -- and the `INSERT` is that
    hop's FIRST statement, with four more DB operations after it
    (`stored_selection_mode`, `latest_completed_watermark`, `select_briefing_
    items`, `get_briefing_preset`). For that whole span the watchlist is
    claimed and its row exists and reads `generating`, but is named by
    nothing: `active_briefing_claim_row_ids()` is empty (no id recorded
    yet), and `active_briefing_claims()` is watchlist-scoped -- passing it
    as `fail_interrupted_briefings`'s row-scoped `exclude` does not even
    type-check, and passing it as `exclude_watchlists` unconditionally
    would resurrect the exact over-protection task-1812 removed (shielding
    a genuine same-watchlist crash zombie alongside the live row).

    This is the set difference: claimed, but not yet recorded. Callers pass
    it as `fail_interrupted_briefings`'s `exclude_watchlists`, ALONGSIDE
    `exclude=active_briefing_claim_row_ids()`, never instead of it -- the
    moment a watchlist's row id lands, it drops out of this set and the
    row-scoped `exclude` alone protects it, which is exactly what keeps the
    task-1812 coexistence fix (a zombie and a live claim on the SAME
    watchlist, swept and spared respectively) intact.

    A plain, already-copied `frozenset`, computed with no `await` between
    reading the two registries -- safe only when called from the event
    loop, same as the other two accessors in this section.
    """
    return frozenset(_ACTIVE_BRIEFING_CLAIMS) - frozenset(
        _ACTIVE_BRIEFING_CLAIM_ROW_IDS
    )


@contextmanager
def _claim_briefing(
    watchlist_id: int, *, briefing_id: int | None = None
) -> Iterator[None]:
    """Claim `watchlist_id` for the duration of one generation attempt.

    Raises before the caller does anything else -- in particular, before
    `generate_briefing` ever inserts a `briefings` row -- so a refused
    attempt never orphans one (the phase-1 no-orphan-row contract, extended
    to the claim itself). The check-then-add pair below contains no
    `await`, so it is atomic with respect to every other coroutine on this
    event loop; that is the whole reason this needs no lock (see the
    section comment above).

    Used as `generate_briefing`'s own claim, and directly by tests that need
    to simulate another in-process caller already holding a watchlist (e.g.
    a scheduled run) without going through a real generation.

    Task-1812, AC #3: this context manager's `finally` is also where
    `_ACTIVE_BRIEFING_CLAIM_ROW_IDS`' entry for `watchlist_id` is cleared,
    on every exit path, alongside the watchlist-level claim itself -- so
    the row-id registry can never outlive the claim it belongs to. `.pop(...,
    None)` is a safe no-op whenever no id was ever recorded (e.g. a
    `GenerationInFlightError` refusal here, or a DB error inside `_start_
    generation` before `generate_briefing` gets a chance to record one).

    Args:
        watchlist_id: The watchlist about to be generated for.
        briefing_id: The `briefings.id` this claim protects, if already
            known at entry. `generate_briefing` itself never passes this --
            its own row does not exist until AFTER this context manager is
            entered (`_start_generation`'s `INSERT` runs inside the `with`
            block), so it records the id into `_ACTIVE_BRIEFING_CLAIM_
            ROW_IDS` itself, mid-block, once `_start_generation` returns.
            This parameter exists for the OTHER caller named above: a test
            simulating another in-process claim against a row that already
            exists (there is no "generation in progress" to run through) can
            pass it here so `active_briefing_claim_row_ids()` reports the
            row exactly as a real claim eventually would.

    Raises:
        GenerationInFlightError: If `watchlist_id` is already claimed.
    """
    if watchlist_id in _ACTIVE_BRIEFING_CLAIMS:
        raise GenerationInFlightError(
            f"a briefing is already being generated for watchlist {watchlist_id}"
        )
    _ACTIVE_BRIEFING_CLAIMS.add(watchlist_id)
    if briefing_id is not None:
        _ACTIVE_BRIEFING_CLAIM_ROW_IDS[watchlist_id] = briefing_id
    try:
        yield
    finally:
        _ACTIVE_BRIEFING_CLAIMS.discard(watchlist_id)
        _ACTIVE_BRIEFING_CLAIM_ROW_IDS.pop(watchlist_id, None)


def _error_text(exc: BaseException) -> str:
    """The exception's message, capped -- never a traceback.

    The row is rendered in a status line the user reads, so it holds what
    went wrong, not where. The stack goes to the log.
    """
    message = str(exc).strip() or exc.__class__.__name__
    if len(message) > ERROR_CHAR_CAP:
        message = message[:ERROR_CHAR_CAP] + " [...]"
    return message


def _effective_max_tokens(endpoint: str, model: str | None) -> int:
    """The completion budget for one call, reasoning-aware (TASK-21515).

    The DeepSeek handler's ``max_tokens`` is the whole, reasoning-inclusive
    completion budget and has no effort lever, so a reasoning-typed default
    model handed ``BRIEFING_MAX_TOKENS`` spends it all thinking and returns
    an empty completion. Only the native ``deepseek`` endpoint is widened:
    another provider serving a deepseek-named model has its own budget
    semantics, which this must not guess at.

    Qodo #7/#8: a ``model=None`` call does not run "no model" -- the handler
    resolves its own configured default, which is reasoning-typed -- so the
    predicate is consulted on the RESOLVED model
    (:func:`model_capabilities.resolve_deepseek_effective_model`), never on
    the literal ``None``.
    """
    endpoint_normalized = str(endpoint or "").strip().lower()
    if endpoint_normalized == "deepseek" and deepseek_model_thinks_by_default(
        resolve_deepseek_effective_model(model)
    ):
        return BRIEFING_REASONING_MAX_TOKENS
    return BRIEFING_MAX_TOKENS


async def _invoke_chat(
    chat: Callable[..., Any],
    *,
    endpoint: str,
    model: str | None,
    system: str,
    user: str,
    radar_db=None,
) -> Any:
    """Make the one chat call, accepting a sync or async seam.

    The real `chat_api_call` is synchronous and does blocking network I/O,
    so it is offloaded to a thread rather than run on the event loop. The
    system prompt travels in `system_message`, not as a message role: that
    is the app's own division of labour (`Chat_Functions` "PHILOSOPHY"
    comment) -- each provider handler decides whether its API wants a system
    turn prepended or a separate top-level field.
    """
    kwargs: dict[str, Any] = {
        "api_endpoint": endpoint,
        "messages_payload": [{"role": "user", "content": user}],
        "system_message": system,
        "model": model,
        "streaming": False,
        "max_tokens": _effective_max_tokens(endpoint, model),
        "temp": BRIEFING_TEMPERATURE,
    }
    if radar_db is not None:
        from .radar_execution import invoke

        return await invoke(radar_db, chat, **kwargs)
    if inspect.iscoroutinefunction(chat):
        return await chat(**kwargs)
    result = await asyncio.to_thread(chat, **kwargs)
    if inspect.isawaitable(result):  # a sync callable returning an awaitable
        return await result
    return result


# --- Sync DB work, grouped for `asyncio.to_thread` (whole-branch review ----
# fix 1) -----------------------------------------------------------------
#
# `generate_briefing` is `async`, but every one of these calls is a plain
# synchronous SQLite call. Before this fix they ran directly on the caller's
# event loop -- the screen dispatches `generate_briefing` from a Textual
# worker (`watchlists_collections_screen.py`'s `_generate_briefing`), so a
# contended write blocked the whole UI. Grouped into one `to_thread` hop per
# stage rather than one hop per statement: Task 4's `_sweep_and_guard`
# already proved this `db` object is safe to drive from a worker thread.
# Each helper below is plain -- no `db.transaction()` spanning a hop, no
# `await` inside one -- so it is safe to run on whichever thread
# `asyncio.to_thread` picks.


def _start_generation(
    db: "SubscriptionsDB",
    briefing_id: int,
    watchlist_id: int,
    preset_id: int | None,
    now: datetime | None,
    review: BriefingReview | None,
) -> tuple[
    str,
    int | None,
    BriefingSelection,
    dict[str, Any] | None,
    bool,
    str | None,
]:
    """Read the prompt inputs and validate any reviewed scope."""
    # Ordinary SQLite reads here do not begin a transaction. Keep membership
    # stable across selection and consent checks, then release before model I/O.
    from .radar_briefing import annotate, empty_coverage

    with db.transaction(immediate=review is not None), db.artifact_read_snapshot():
        receipt = db.get_briefing(briefing_id)
        if receipt is None or int(receipt["watchlist_id"]) != int(watchlist_id):
            raise KeyError(f"Briefing not found: {briefing_id}")
        if receipt["status"] != STATUS_GENERATING:
            raise ValueError(f"Briefing is not generating: {briefing_id}")
        mode = stored_selection_mode(db, watchlist_id)
        prior_watermark = db.latest_completed_watermark(watchlist_id)
        selection = select_briefing_items(db, watchlist_id, mode=mode, now=now)
        preset = db.get_briefing_preset(preset_id) if preset_id is not None else None
        matches = review is None or review.matches_scope(
            db, watchlist_id, mode, selection
        )
        coverage = None if selection.items else empty_coverage(db, watchlist_id, mode)
        if matches:
            annotate(db, watchlist_id, selection.items)
    return mode, prior_watermark, selection, preset, matches, coverage


def _accept_briefing(
    db: "SubscriptionsDB",
    watchlist_id: int,
    preset_id: int | None,
    *,
    validate_preset: bool,
    scheduled_claim: "ScheduledBriefingClaim | None" = None,
) -> dict[str, Any]:
    """Validate and commit or resolve one database-owned briefing claim."""
    if scheduled_claim is not None:
        from ..Scheduling.services.briefing_projection import BriefingNotDue

        preset = db.get_briefing_preset(preset_id) if preset_id is not None else None
        if not inspect_briefing_provider(preset).ready:
            raise BriefingNotDue
        return db.accept_briefing(
            watchlist_id,
            preset_id=preset_id,
            created_at=utc_now_iso(),
            scheduled_claim=scheduled_claim,
        )
    with db.transaction() as conn:
        if (
            conn.execute(
                "SELECT 1 FROM watchlists WHERE id = ?", (watchlist_id,)
            ).fetchone()
            is None
        ):
            raise KeyError(f"Watchlist not found: {watchlist_id}")
        if (
            validate_preset
            and preset_id is not None
            and conn.execute(
                "SELECT 1 FROM briefing_presets WHERE id = ?", (preset_id,)
            ).fetchone()
            is None
        ):
            raise KeyError(f"Briefing preset not found: {preset_id}")
    return db.accept_briefing(
        watchlist_id,
        preset_id=preset_id if validate_preset else None,
        created_at=utc_now_iso(),
    )


async def accept_briefing(
    db: "SubscriptionsDB", watchlist_id: int, preset_id: int | None = None
) -> dict[str, Any]:
    """Commit or resolve one durable generating receipt before return."""
    return await asyncio.to_thread(
        _accept_briefing,
        db,
        int(watchlist_id),
        int(preset_id) if preset_id is not None else None,
        validate_preset=True,
    )


def _finish_empty(
    db: "SubscriptionsDB",
    briefing_id: int,
    mode: str,
    preset_id: int | None,
    covers_through: int | None,
    selection: BriefingSelection,
    coverage: str | None = None,
) -> dict[str, Any]:
    """Record the empty-window outcome and read the finished row back."""
    row = db.transition_briefing(
        briefing_id,
        status=STATUS_EMPTY,
        body_markdown=coverage,
        item_count=0,
        featured_count=0,
        overflow_count=selection.overflow_count,
        covers_through_item_id=covers_through,
        covers_from_ts=selection.covers_from_ts,
        selection_mode=mode,
        preset_id=preset_id,
    )
    return row or db.get_briefing(briefing_id)


def _finish_success(
    db: "SubscriptionsDB",
    briefing_id: int,
    mode: str,
    preset_id: int | None,
    model_used: str,
    covers_through: int | None,
    selection: BriefingSelection,
    body: str,
) -> dict[str, Any]:
    """Atomically snapshot provenance and publish the completed briefing."""
    from .radar_briefing import finalize, recheck

    guard = (
        db.transaction(immediate=True)
        if any("radar_input" in i for i in selection.items)
        else nullcontext()
    )
    with guard:
        body = recheck(db, selection.items, body)
        # Read citations before the evidence section names every selected paper.
        citation_positions = {
            item_id: position
            for position, item_id in enumerate(extract_citation_ids(body))
        }
        body = finalize(body, selection.items, _CITATION_ID_PATTERN)
        # Reopening resolves the same papers. A shorter list here would differ.
        papers = [i["item_id"] for i in selection.items if "radar_input" in i]
        if papers:
            from .radar_pairs import briefing_reviews

            reviews = briefing_reviews(db, papers)
            if reviews:
                body += "\n\n## Paper comparisons\n\n" + reviews
        body_markdown = _append_overflow(body, selection.overflow_count)
        sources: dict[int, dict[str, Any] | None] = {}
        provenance: list[BriefingProvenanceRow] = []
        for position, item in enumerate(selection.items):
            source_id = item.get("source_id")
            if source_id is not None and source_id not in sources:
                sources[source_id] = db.get_subscription(source_id)
            source = sources.get(source_id) or {}
            item_id = int(item["item_id"])
            provenance.append(
                BriefingProvenanceRow(
                    item_id=item_id,
                    selection_position=position,
                    citation_position=citation_positions.get(item_id),
                    featured=item_id in selection.featured_ids,
                    cited=item_id in citation_positions,
                    item_title=item.get("title"),
                    item_url=item.get("url"),
                    item_published_date=item.get("published_date"),
                    item_created_at=item.get("created_at"),
                    item_effective_date=item.get("effective_date"),
                    source_id=source_id,
                    source_name=item.get("source_name"),
                    source_type=item.get("source_type"),
                    source_url=source.get("source"),
                )
            )
        published = db.complete_briefing(
            briefing_id,
            body_markdown=body_markdown,
            model_used=model_used,
            covers_through_item_id=covers_through,
            covers_from_ts=selection.covers_from_ts,
            selection_mode=mode,
            preset_id=preset_id,
            overflow_count=selection.overflow_count,
            provenance=provenance,
        )
        for item in selection.items:
            if item.get("passages") and not item.get("editorial"):
                db.conn.executemany(
                    """INSERT INTO radar_passages
                    (briefing_id,item_id,field,job_key,version,section,start_offset,end_offset)
                    VALUES(?,?,?,?,?,?,?,?)""",
                    [(briefing_id, item["item_id"], *ref) for ref in item["passages"]],
                )
        return published


def _finish_failure(
    db: "SubscriptionsDB",
    briefing_id: int,
    mode: str,
    preset_id: int | None,
    model_used: str,
    message: str,
) -> dict[str, Any]:
    """Record the failure outcome and read the finished row back.

    No `covers_through_item_id` and no junction rows: a briefing that never
    reached the user covered nothing, so the next attempt re-selects the
    same items. The spec's named invariant.
    """
    row = db.transition_briefing(
        briefing_id,
        status=STATUS_FAILED,
        error=message,
        selection_mode=mode,
        preset_id=preset_id,
        model_used=model_used,
    )
    return row or db.get_briefing(briefing_id)


async def _execute_accepted_briefing(
    db: "SubscriptionsDB",
    briefing_id: int,
    watchlist_id: int,
    *,
    review: BriefingReview | None = None,
    chat: Callable[..., Any] = chat_api_call,
    provider: str | None = None,
    model: str | None = None,
    preset_id: int | None = None,
    now: datetime | None = None,
    claim_held: bool = False,
    scrub_failures: bool = False,
) -> dict[str, Any]:
    """Execute one accepted row while holding its in-process claim.

    Never raises for a provider failure: the failure becomes the row's
    status and error, because a briefing the user can see failed is worth
    more than an exception they cannot.

    The caller is expected to have run `fail_interrupted_briefings` and to
    hold the one-generation-per-watchlist guard; this function does not
    check either (see the module docstring).

    Args:
        db: An open `SubscriptionsDB`.
        watchlist_id: The watchlist to brief.
        chat: The chat seam. Defaults to `Chat_Functions.chat_api_call`;
            may be sync or async. The only seam faked in tests.
        provider: Chat endpoint to use. Wins over the preset's own provider
            when given. Defaults to the preset's provider, then the app's
            configured default endpoint.
        model: Model name to pass through. Wins over the preset's own model
            when given. Defaults to the preset's model, then the saved
            model for this provider.
        preset_id: A `briefing_presets.id` (spec #2 phase 2a) to resolve
            provider/model defaults and style guidance from. A preset that
            no longer resolves (deleted between being chosen and this call)
            is treated exactly like no preset at all -- generation proceeds
            on `provider`/`model`/the app default, and the row records
            `preset_id=None` rather than the stale, dangling id: a deleted
            preset must not brick generation. `None` (the default) skips
            preset resolution entirely.
        now: Injected clock, forwarded to selection (the first briefing's
            7-day floor). Defaults to the current UTC time.

    Returns:
        The finished `briefings` row as a dict, whatever its status.

    Raises:
        GenerationInFlightError: If another in-process caller (this same
            event loop -- e.g. a second dispatch, or, from phase 4 on, a
            scheduled run) already holds `watchlist_id`'s claim. Raised
            BEFORE any row is inserted, mirroring the pre-row-insert refusal
            shape `ScriptCastError`/`AudioGenerationError` already use for
            their own pre-flight checks -- so a refused attempt never
            orphans a `generating` row.

    Whole-branch review fix 1: every DB call here is plain synchronous
    SQLite, and the only genuinely async step is `_invoke_chat` (which
    itself offloads the real network call). Each stage's DB work is grouped
    into one small plain function and run in a single `asyncio.to_thread`
    hop -- not one hop per statement -- so the caller's event loop (a
    Textual worker thread, in the shipping caller) is never blocked by
    sqlite contention. The error boundary is unchanged: the `try/except`
    below still wraps `_invoke_chat` ONLY, so a database error from any of
    the `to_thread` calls still propagates to the caller uncaught, exactly
    as it did when these were plain statements.

    Phase 4: the whole body runs inside `_claim_briefing(watchlist_id)`, so
    the claim is held from before the first `await` through every return
    path -- success, chat failure, and a DB error escaping uncaught -- and
    released in that context manager's own `finally`. Releasing any earlier
    (e.g. right before the chat call) would let a second concurrent caller
    for the same watchlist slip past the check while this attempt is still
    running, defeating the whole point of the claim.
    """
    claim = nullcontext() if claim_held else _claim_briefing(watchlist_id)
    with claim:
        mode, prior_watermark, selection, preset, matches, coverage = await asyncio.to_thread(
            _start_generation,
            db,
            briefing_id,
            watchlist_id,
            preset_id,
            now,
            review,
        )
        # Task-1812, AC #3: record the row THIS claim is now writing, as the
        # very next statement after the `to_thread` hop above returns (no
        # `await` in between) -- so nothing else on this event loop can
        # observe the claim without the row it now protects. From here
        # until `_claim_briefing`'s `finally` pops it back out, `fail_
        # interrupted_briefings`'s row-scoped `exclude` (`active_briefing_
        # claim_row_ids`) can tell this row apart from any OTHER `generating`
        # row on the same watchlist -- in particular a crash-zombie left by
        # a prior process, which does not belong here and must still be
        # swept.
        #
        # Whole-branch review (`chore/briefings-residuals-1810-1812`),
        # Important 1: for the ENTIRE `to_thread` hop above -- from
        # `_start_generation`'s `INSERT` through its three other DB reads --
        # this watchlist's id sits in `_ACTIVE_BRIEFING_CLAIMS` with no
        # corresponding entry here yet, so `active_briefing_claim_row_ids()`
        # alone cannot protect the row this exact call just inserted. That
        # window is what `pending_briefing_claim_watchlist_ids()` names and
        # `fail_interrupted_briefings`'s `exclude_watchlists` closes -- both
        # screen call sites pass it alongside `exclude=active_briefing_
        # claim_row_ids()`.
        _ACTIVE_BRIEFING_CLAIM_ROW_IDS[watchlist_id] = briefing_id
        # The id actually recorded on the row: `None` for both "no preset was
        # requested" and "the requested preset no longer resolves" -- a stale
        # back-reference to a deleted preset is worse than no reference at all.
        recorded_preset_id = preset_id if preset is not None else None
        preset_provider = preset.get("provider") if preset else None
        preset_model = preset.get("model") if preset else None
        style_notes = preset.get("style_notes") if preset else None

        # `None` means "selection found no line to record" -- curated mode with
        # no prior briefing, or a genuinely empty window. Writing the prior
        # watermark back keeps the row self-describing (it states the line it
        # covers through) without moving the line: `latest_completed_watermark`
        # takes a MAX, so an echo is a no-op to it either way.
        covers_through = selection.covers_through_item_id
        if covers_through is None:
            covers_through = prior_watermark

        route = (
            await asyncio.to_thread(
                inspect_briefing_provider,
                {
                    "provider": provider or preset_provider,
                    "model": model or preset_model,
                },
            )
            if selection.items or review is not None
            else None
        )
        if review is not None and (
            not matches
            or review.preset_id != recorded_preset_id
            or review.provider != route
        ):
            return await asyncio.to_thread(
                _finish_failure,
                db,
                briefing_id,
                mode,
                recorded_preset_id,
                "",
                REVIEW_CHANGED_ERROR,
            )

        if not selection.items:
            row = await asyncio.to_thread(
                _finish_empty,
                db,
                briefing_id,
                mode,
                recorded_preset_id,
                prior_watermark if coverage else covers_through,
                selection,
                coverage,
            )
            logger.info(
                f"briefing {briefing_id}: empty window for watchlist {watchlist_id}"
            )
            return row

        system, user = build_briefing_prompt(
            selection.items, selection.featured_ids, selection.overflow_count
        )
        if style_notes:
            # Appended rather than folded into `build_briefing_prompt` (whose
            # contract phase 1 owns and phase 2a does not touch): the preset's
            # guidance is a property of THIS call's cast, not of prompt assembly
            # itself.
            system = f"{system}\n\n## Style notes\n\n{style_notes}"
        assert route is not None
        model_used = route.model_used
        if not route.ready:
            return await asyncio.to_thread(
                _finish_failure,
                db,
                briefing_id,
                mode,
                recorded_preset_id,
                model_used,
                f"Briefing unavailable. {route.issue}. Review Settings.",
            )
        endpoint = route.endpoint
        resolved_model = route.model

        try:
            raw = await _invoke_chat(
                chat,
                endpoint=endpoint,
                model=resolved_model,
                system=system,
                user=user,
                radar_db=db
                if any("radar_input" in i for i in selection.items)
                else None,
            )
        except Exception as exc:  # noqa: BLE001 - every provider failure is a row
            from .briefing_outcomes import safe_provider_failure

            # No traceback: the log file sink runs with diagnose=True, which would
            # dump frame locals into the log file -- and the frame here is
            # `_invoke_chat`, whose locals are the prompt. That would put item
            # titles and excerpts in a file the user never chose to send anywhere,
            # falsifying this module's egress claim. Real provider payloads
            # also stay out of the durable receipt.
            logger.warning(
                f"briefing {briefing_id}: generation failed against {endpoint}: "
                f"{type(exc).__name__}"
            )
            return await asyncio.to_thread(
                _finish_failure,
                db,
                briefing_id,
                mode,
                recorded_preset_id,
                model_used,
                (
                    safe_provider_failure(exc)
                    if scrub_failures or chat is chat_api_call
                    else _error_text(exc)
                ),
            )

        body = extract_response_content(raw).strip()
        if not body:
            # Recording this `complete` would show an empty artifact with no
            # error to explain it -- and would advance the window past items
            # nothing ever reported.
            logger.warning(
                f"briefing {briefing_id}: {endpoint} returned an empty response"
            )
            return await asyncio.to_thread(
                _finish_failure,
                db,
                briefing_id,
                mode,
                recorded_preset_id,
                model_used,
                f"{endpoint} returned an empty response",
            )

        row = await asyncio.to_thread(
            _finish_success,
            db,
            briefing_id,
            mode,
            recorded_preset_id,
            model_used,
            covers_through,
            selection,
            body,
        )
        logger.info(
            f"briefing {briefing_id}: complete -- {len(selection.items)} items, "
            f"{selection.overflow_count} overflow, watermark {covers_through}"
        )
        return row


async def execute_accepted_briefing(
    db: "SubscriptionsDB",
    briefing_id: int,
    *,
    review: BriefingReview | None = None,
    chat: Callable[..., Any] = chat_api_call,
    provider: str | None = None,
    model: str | None = None,
    now: datetime | None = None,
    scrub_failures: bool = False,
) -> dict[str, Any]:
    """Generate exactly one already accepted durable briefing receipt."""
    receipt = await asyncio.to_thread(db.get_briefing, int(briefing_id))
    if receipt is None:
        raise KeyError(f"Briefing not found: {briefing_id}")
    return await _execute_accepted_briefing(
        db,
        int(briefing_id),
        int(receipt["watchlist_id"]),
        chat=chat,
        provider=provider,
        model=model,
        preset_id=receipt.get("preset_id"),
        now=now,
        scrub_failures=scrub_failures,
        review=review,
    )


async def generate_briefing(
    db: "SubscriptionsDB",
    watchlist_id: int,
    *,
    review: BriefingReview | None = None,
    chat: Callable[..., Any] = chat_api_call,
    provider: str | None = None,
    model: str | None = None,
    preset_id: int | None = None,
    now: datetime | None = None,
    scheduled_claim: "ScheduledBriefingClaim | None" = None,
) -> dict[str, Any]:
    """Compatibility facade that accepts, then executes, one briefing."""
    with _claim_briefing(int(watchlist_id)):
        receipt = await asyncio.to_thread(
            _accept_briefing,
            db,
            int(watchlist_id),
            int(preset_id) if preset_id is not None else None,
            validate_preset=False,
            scheduled_claim=scheduled_claim,
        )
        if not receipt["_claim_acquired"]:
            if scheduled_claim is not None:
                raise GenerationInFlightError("Another briefing already owns this run.")
            return receipt
        if scheduled_claim is not None:
            now = datetime.fromisoformat(receipt["created_at"])
        return await _execute_accepted_briefing(
            db,
            int(receipt["id"]),
            int(watchlist_id),
            chat=chat,
            provider=provider,
            model=model,
            preset_id=preset_id,
            now=now,
            claim_held=True,
            review=review,
        )


def fail_interrupted_briefings(
    db: "SubscriptionsDB",
    watchlist_id: int | None = None,
    *,
    exclude: Collection[int] = (),
    exclude_watchlists: Collection[int] = (),
    max_row_id: int | None = None,
) -> int:
    """Fail every `generating` briefing as `interrupted`; return the count.

    Zombie recovery, TASK-1090's shape: a worker that crashed mid-generation
    leaves a `generating` row that would wedge the one-generation-at-a-time
    guard shut forever. Only `generating` rows are touched -- finished
    history keeps its status, its body, its watermark and its own error text.

    Args:
        db: An open `SubscriptionsDB`.
        watchlist_id: Scope the sweep to one watchlist. `None` sweeps all,
            which is what a startup pass wants.
        exclude: `briefings.id`s to spare even though their row reads
            `generating` -- phase 4's claim-aware sweep (Locked decision 2),
            row-scoped since task-1812 (AC #3). A `generating` row whose OWN
            id is in this collection is a LIVE, in-process generation, not
            a crash zombie, and must survive unconditionally, in every
            scope. Callers snapshot `active_briefing_claim_row_ids()` on
            the event loop and pass the result here; this function is sync
            and runs under `asyncio.to_thread`, so it never reads the live
            claim registry itself. Defaults to `()`, so every pre-phase-4
            caller is unchanged.

            Prior to the durable partial index this was watchlist-scoped
            (`active_briefing_claims()`), which could over-protect duplicate
            historical rows. V2 prevents new duplicates; row scoping remains
            the precise compatibility behavior for reconciliation.
        exclude_watchlists: Watchlist ids to spare even though a row reads
            `generating`, regardless of that row's own id (whole-branch
            review, `chore/briefings-residuals-1810-1812`, Important 1).
            Closes a window row-scoped `exclude` alone cannot: between a
            claim being taken and its row's id being recorded,
            `generate_briefing` has already inserted the row (`_start_
            generation`'s first statement) but has not yet resumed on the
            event loop to record it (three more DB reads later) -- for that
            whole span the row exists, reads `generating`, and is named by
            no row id at all. Callers pass `pending_briefing_claim_
            watchlist_ids()` here, snapshotted on the event loop exactly
            like `exclude` -- NEVER `active_briefing_claims()` itself, which
            would resurrect the pre-task-1812 over-protection `exclude` was
            narrowed away from (shielding a same-watchlist crash zombie
            alongside the live row). The set is empty for any watchlist
            whose row id has already been recorded, so passing both
            together preserves the task-1812 coexistence fix: only the
            watchlist named here for the brief unrecorded window, and only
            the row named in `exclude` once recorded. Defaults to `()`, so
            every caller that predates this fix is unchanged.

        max_row_id: The highest row id this sweep may touch. The startup
            reconcile passes the boundary it captured before this process
            could insert anything (``Subscriptions/startup_reconcile.py``),
            which is what stops it failing rows this process's own scheduler
            created moments earlier (Qodo, PR #1972). The UI-gated callers
            pass ``startup_reconcile.latest_row_id`` read before their claim snapshot,
            which spares a row a generation inserts after that snapshot
            (TASK-45545). ``None`` is unbounded.

    Returns:
        How many rows were failed.
    """
    sql = (
        "UPDATE briefings SET status = ?, error = ?, updated_at = CURRENT_TIMESTAMP "
        "WHERE status = ?"
    )
    params: list[Any] = [STATUS_FAILED, INTERRUPTED_ERROR, STATUS_GENERATING]
    if watchlist_id is not None:
        sql += " AND watchlist_id = ?"
        params.append(watchlist_id)
    if exclude:
        placeholders = ",".join("?" for _ in exclude)
        sql += f" AND id NOT IN ({placeholders})"
        params.extend(exclude)
    if exclude_watchlists:
        placeholders = ",".join("?" for _ in exclude_watchlists)
        sql += f" AND watchlist_id NOT IN ({placeholders})"
        params.extend(exclude_watchlists)
    if max_row_id is not None:
        sql += " AND id <= ?"
        params.append(int(max_row_id))

    with db.transaction() as conn:
        count = conn.execute(sql, params).rowcount
    if count:
        logger.info(f"failed {count} interrupted briefing(s)")
    return count
