"""Pure display state for the Console Default/unassigned conversation browser."""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import datetime, timezone
from functools import total_ordering
from typing import Iterable, Mapping, Protocol

from .models import DEFAULT_WORKSPACE_ID
from .conversation_attention import (
    ConversationAttentionFact,
    present_conversation_attention,
)


CONSOLE_CONVERSATION_BROWSER_RESULT_LIMIT = 75
CONSOLE_CONVERSATION_BROWSER_GROUP_ROW_LIMIT = 12
#: Nominal (minimum) height of one browser row in terminal lines: title line
#: + metadata line + the row's bottom margin. Rows whose titles wrap render
#: taller. This constant intentionally stays at the minimum: it only feeds
#: the visible-row-count heuristic below, where a slight overestimate merely
#: loads a row or two more than fits (the rail scrolls); it must NOT be used
#: for layout math (the tray derives real heights from the wrap result --
#: see console_workspace_context.py, same contract as
#: ``CONSOLE_WORKSPACE_CONVERSATION_ROW_HEIGHT`` in display_state.py).
CONSOLE_CONVERSATION_BROWSER_ROW_HEIGHT = 3
#: Fixed chrome the Chats tray mounts around its rows (search input, section
#: header, status copy, frame border). Subtracted from the section budget
#: before converting to rows so the built list fits its half of the rail
#: without the bounded section scrolling the tail rows out of view.
CONSOLE_CONVERSATION_BROWSER_CHROME_LINES = 8
#: The historical bounded-section ceiling (``MAX_SECTION_CONTENT_LINES`` in
#: Widgets/Console/console_bounded_section.py). The adaptive budget never
#: drops below it, so short or unmeasured rails keep today's behaviour.
CONSOLE_RAIL_SECTION_MIN_BUDGET_LINES = 20


def console_rail_section_height_budget(body_height: int | None) -> int:
    """Return one peer rail section's adaptive height budget in lines.

    The rail's two peer list sections -- Workspaces and Conversations --
    each get half the measured rail body height as their growth ceiling, so
    on a tall terminal both expand to fill the available space together
    instead of stopping at the historical fixed ceilings. Small or
    unmeasured heights keep the historical ceiling, so short terminals see
    no change.

    Args:
        body_height: Available rail body height in terminal lines, or
            ``None`` when the rail body has not been measured yet.

    Returns:
        A line budget: never below
        ``CONSOLE_RAIL_SECTION_MIN_BUDGET_LINES``, and on tall rails about
        half the available lines.
    """
    if body_height is None or int(body_height) <= 0:
        return CONSOLE_RAIL_SECTION_MIN_BUDGET_LINES
    return max(
        CONSOLE_RAIL_SECTION_MIN_BUDGET_LINES,
        int(body_height) // 2,
    )


def console_conversation_browser_group_row_limit(body_height: int | None) -> int:
    """Return the adaptive visible-row cap for the Chats browser section.

    Converts the Chats section's share of the rail
    (`console_rail_section_height_budget`) into visible rows at the nominal
    row height, minus the tray's fixed chrome, so the list fills its half of
    a tall rail instead of stopping at the historical 12-row default. Small
    or unmeasured heights keep that default, so short terminals see no
    change.

    Args:
        body_height: Available rail body height in terminal lines, or
            ``None`` when the rail body has not been measured yet.

    Returns:
        A visible-row cap: never below
        ``CONSOLE_CONVERSATION_BROWSER_GROUP_ROW_LIMIT``, and on tall rails
        about half the available lines (less chrome) converted to rows.
    """
    budget = console_rail_section_height_budget(body_height)
    adaptive_rows = (
        budget - CONSOLE_CONVERSATION_BROWSER_CHROME_LINES
    ) // CONSOLE_CONVERSATION_BROWSER_ROW_HEIGHT
    return max(CONSOLE_CONVERSATION_BROWSER_GROUP_ROW_LIMIT, adaptive_rows)


def parse_browser_timestamp(value: str) -> datetime | None:
    """Parse a browser-row timestamp, defaulting a naive value to UTC.

    Public (task-32177): ``Library/library_notes_state.py`` needs this same
    parse for its own absolute-timestamp label and previously imported the
    underscore-prefixed name directly out of this module.

    Args:
        value: An ISO-8601 timestamp as stored on a browser row, with either
            a ``+00:00`` or a trailing ``Z`` offset, or none at all.
            Surrounding whitespace is ignored.

    Returns:
        The parsed timestamp, made timezone-aware in UTC when the value
        carried no offset of its own; ``None`` when the value is empty or
        is not an ISO-8601 timestamp.
    """
    text = str(value or "").strip()
    if not text:
        return None
    try:
        parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed


# TASK-356: ONE state vocabulary for persisted-but-not-archived chats across
# the rail AND the Ctrl+K switcher. Rows reach here with a workspace-
# membership role ("workspace-thread"/"workspace") or the "in-progress"
# state normalize_conversation_row assigns — all meaning "a chat saved
# locally, not open in a tab". The switcher used the raw status
# ("in-progress"), contradicting the rail's "saved chat"; both now call this.
_CONSOLE_CONVERSATION_STATUS_DETAIL = {
    "workspace-thread": "saved chat",
    "workspace": "saved chat",
    "in-progress": "saved chat",
    "active": "active session",
    "open": "open session",
}

#: The default state a persisted-but-not-open conversation reports. Rows in this
#: state are the common case, so the rail suppresses it from the per-row subtitle
#: (TASK-374) -- only a non-default state ("active session"/"open session") is a
#: differentiator worth the vertical space.
CONSOLE_DEFAULT_CONVERSATION_DETAIL = "saved chat"

#: Display label for the synthetic non-workspace bucket (global/default rows).
#: ChatScreen._console_browser_workspace_label assigns it as the
#: ``workspace_label`` of rows that belong to no real workspace, and the
#: browser's flat global section uses it as its header label. Named once here
#: so ``_selected_summary`` can recognize the bucket (TASK-2154.3, LY-05).
_CHATS_BUCKET_LABEL = "Chats"

# --- TASK-18924: Chats date dividers -------------------------------------
#
# Hermes-parity sidebar date headers. Buckets are computed from each row's
# last-activity timestamp (``updated_sort``) against the builder's reference
# ``now``, in UTC calendar dates (the same clock ``parse_browser_timestamp``
# normalizes to). Boundaries are deterministic: Today = same UTC date,
# Yesterday = exactly one UTC date back, This week = 2-6 dates back, Older =
# everything earlier. A missing/unparseable timestamp falls to Older; a
# future timestamp (clock skew) counts as Today so it never sorts into Older.

DATE_BUCKET_TODAY = "Today"
DATE_BUCKET_YESTERDAY = "Yesterday"
DATE_BUCKET_THIS_WEEK = "This week"
DATE_BUCKET_OLDER = "Older"


def console_conversation_date_bucket(value: str, *, now: datetime) -> str:
    """Return the date-bucket label for one row timestamp (TASK-18924).

    Args:
        value: ISO-8601-ish timestamp text (``updated_sort``); naive values
            are treated as UTC by ``parse_browser_timestamp``.
        now: Reference time; a naive value is treated as UTC.

    Returns:
        One of the four bucket labels; ``DATE_BUCKET_OLDER`` for a
        missing/unparseable timestamp, ``DATE_BUCKET_TODAY`` for a future
        one.
    """
    parsed = parse_browser_timestamp(value)
    if parsed is None:
        return DATE_BUCKET_OLDER
    if now.tzinfo is None:
        now = now.replace(tzinfo=timezone.utc)
    if parsed > now:
        return DATE_BUCKET_TODAY
    day_delta = (now.date() - parsed.date()).days
    if day_delta <= 0:
        return DATE_BUCKET_TODAY
    if day_delta == 1:
        return DATE_BUCKET_YESTERDAY
    if day_delta < 7:
        return DATE_BUCKET_THIS_WEEK
    return DATE_BUCKET_OLDER


def console_conversation_date_dividers(
    rows: Iterable[ConsoleConversationBrowserInputRow], *, now: datetime
) -> tuple[tuple[int, str], ...]:
    """Compute ``(row_index, label)`` divider pairs for a visible row order.

    A divider renders before the first row of every bucket run: whenever a
    row's bucket differs from the previous row's, a divider is emitted at
    that row's index. The order of ``rows`` is the caller's display order,
    so this is correct for recency sorts, starred-first sorts, and filtered
    subsets alike; a single-bucket list still gets its one leading divider
    (the "Today" header at the top of the list), and empty buckets never
    appear because only buckets with rows emit dividers.

    TASK-18924 AC#2 decision (pinned by tests): dividers STAY while search
    filtering is active — the display order remains recency-based under a
    filter, so the buckets stay truthful, and the list keeps its structure
    instead of reflowing the moment a query is typed.
    """
    dividers: list[tuple[int, str]] = []
    previous: str | None = None
    for index, row in enumerate(rows):
        bucket = console_conversation_date_bucket(row.updated_sort, now=now)
        if bucket != previous:
            dividers.append((index, bucket))
            previous = bucket
    return tuple(dividers)


def console_conversation_status_detail(status: str) -> str:
    """Return the shared friendly state label for a conversation row status.

    The one vocabulary used by both the rail conversation browser and the
    Ctrl+K switcher (TASK-356) so the two surfaces never contradict each other:
    ``saved chat`` / ``active session`` / ``open session``.

    Args:
        status: Raw persisted/internal status (e.g. ``in-progress``,
            ``workspace-thread``, ``active``); ``None`` is tolerated.

    Returns:
        The friendly label, an empty string for a blank status, or the status
        with dashes spaced out when it is not a known state.
    """
    normalized = str(status or "").strip().lower()
    if not normalized:
        return ""
    return _CONSOLE_CONVERSATION_STATUS_DETAIL.get(
        normalized, normalized.replace("-", " ")
    )


def format_console_relative_age(value: str, *, now: datetime) -> str:
    """Return a compact age label such as ``2m``, ``1h``, ``3d`` for a timestamp.

    Args:
        value: ISO-8601-ish timestamp text; naive values are treated as UTC.
        now: Reference time for age calculation.

    Returns:
        Compact age label, or an empty string when the value is unparseable.
    """
    parsed = parse_browser_timestamp(value)
    if parsed is None:
        return ""
    if now.tzinfo is None:
        now = now.replace(tzinfo=timezone.utc)
    total_seconds = max(0.0, (now - parsed).total_seconds())
    minutes = int(total_seconds // 60)
    if minutes < 1:
        return "now"
    if minutes < 60:
        return f"{minutes}m"
    hours = minutes // 60
    if hours < 24:
        return f"{hours}h"
    days = hours // 24
    if days < 7:
        return f"{days}d"
    weeks = days // 7
    if days < 365:
        return f"{weeks}w"
    return f"{days // 365}y"


def console_persisted_row_updated_sort(item: Mapping[str, object]) -> str:
    """Return the recency timestamp for a persisted conversation browser row.

    The rail orders conversations recency-first and derives their age labels
    from this value, so it must reflect last *activity*. TASK-355: the persisted
    payload comes from ``normalize_conversation_row``, which exposes
    ``last_modified``/``created_at`` but NO ``updated_at`` key — so reading only
    ``updated_at`` silently degraded every persisted row to its creation time
    (a just-used conversation looked stale and sorted wrong). ``last_modified``
    (bumped to now on every conversation write) is the recency field; it is
    preferred over ``created_at`` while an explicit ``updated_at`` still wins for
    any caller that does provide one.

    Args:
        item: Normalized conversation row mapping.

    Returns:
        The best available recency timestamp as a string, or ``""`` when none is
        present. ``None`` values in any field are skipped, never stringified.
    """
    for key in ("updated_at", "last_modified", "created_at", "last_updated"):
        value = item.get(key)
        if value:
            return str(value)
    return ""


@dataclass(frozen=True)
class ConsoleConversationBrowserInputRow:
    """Input row used to build the grouped Console conversation browser.

    Attributes:
        row_key: Stable display identity for this row.
        conversation_id: Persisted conversation id, when the row can be resumed.
        native_session_id: Unsaved native session id, when the row is draft-only.
        title: Conversation title shown in the browser.
        scope_type: Conversation scope, such as ``"workspace"`` or ``"global"``.
        workspace_id: Workspace id associated with the row, if any.
        workspace_label: Workspace label shown to the user.
        status: Small status copy for the row.
        updated_label: Human-readable age/update label.
        selected: Whether this row represents the active conversation.
        starred: Whether this row is locally starred.
        star_enabled: Whether the UI may toggle a local star for this row.
        source_kind: Source of the row, such as persisted, native, or membership.
        starred_sort: Timestamp-like value used for starred section ordering.
        updated_sort: Timestamp-like value used for normal ordering.
    """

    row_key: str
    conversation_id: str | None
    native_session_id: str | None
    title: str
    scope_type: str
    workspace_id: str | None
    workspace_label: str
    status: str = ""
    updated_label: str = ""
    selected: bool = False
    starred: bool = False
    star_enabled: bool = True
    source_kind: str = "persisted"
    starred_sort: str = ""
    updated_sort: str = ""
    #: TASK-717: False when a prior open attempt proved the conversation
    #: record is missing; the row renders visibly broken and inert.
    openable: bool = True
    #: Parallel-agents spec PA-T8: the resolved fleet run-marker glyph for a
    #: live native session (empty for every other row -- membership/persisted
    #: rows have no live session to mark). Already resolved via
    #: ``CONSOLE_RUN_MARKER_GLYPHS[controller.run_marker_for(session_id)]`` by
    #: the caller building this row, so the display layer needs no enum/model
    #: import to render it.
    run_marker: str = ""
    attention: tuple[ConversationAttentionFact, ...] = ()
    manual_unread: bool | None = None
    #: Content-free count of unsent prompts for a live native session.
    queued_count: int = 0
    #: task-31207: sanitized custom icon glyph for this conversation ("" when
    #: unset). Supplied by the controller from ``conversations.metadata``
    #: (``console_appearance``); the display layer renders it as-is.
    icon: str = ""
    #: task-31207: canonical ``#rrggbb`` tint for the icon ("" when unset).
    color: str = ""
    #: TASK-32309: local character id for character conversations (None for
    #: every other row). The flat Conversations lane excludes these rows;
    #: the Character section owns them (workspace-scoped character rows stay
    #: in their workspace Tree node -- workspace wins).
    character_id: str | None = None
    #: TASK-32309: character display name ("" when unknown).
    character_label: str = ""


@dataclass(frozen=True)
class ConsoleConversationBrowserRow:
    """Rendered row in a Console conversation browser section or group.

    Attributes:
        row_key: Stable display identity for this row.
        conversation_id: Persisted conversation id, when available.
        native_session_id: Unsaved native session id, when available.
        title: Conversation title shown in the browser.
        scope_type: Conversation scope.
        workspace_id: Workspace id associated with the row, if any.
        workspace_label: Workspace label shown to the user.
        status: Small status copy for the row.
        updated_label: Human-readable age/update label.
        selected: Whether this row represents the active conversation.
        starred: Whether this row is locally starred.
        star_enabled: Whether the UI may toggle a local star for this row.
        source_kind: Source of the row.
        subagent_count: Historical sub-agent count for this conversation, when
            known. Only persisted rows can carry a non-zero count.
    """

    row_key: str
    conversation_id: str | None
    native_session_id: str | None
    title: str
    scope_type: str
    workspace_id: str | None
    workspace_label: str
    status: str
    updated_label: str
    selected: bool = False
    starred: bool = False
    star_enabled: bool = True
    source_kind: str = "persisted"
    subagent_count: int = 0
    #: Session-only pending reports, separate from saved sub-agent runs.
    progress_count: int = 0
    #: TASK-717: False when the conversation record is known to be missing.
    openable: bool = True
    #: Parallel-agents spec PA-T8: resolved fleet run-marker glyph, or "".
    run_marker: str = ""
    attention: tuple[ConversationAttentionFact, ...] = ()
    manual_unread: bool | None = None
    #: Content-free count of unsent prompts for a live native session.
    queued_count: int = 0
    #: task-31207: sanitized custom icon glyph ("" when unset). Part of row
    #: value equality so the tray's structural recompose guard repaints on an
    #: appearance change instead of skipping it as a no-op.
    icon: str = ""
    #: task-31207: canonical ``#rrggbb`` icon tint ("" when unset).
    color: str = ""
    #: TASK-32309: local character id for character conversations (None for
    #: every other row). Part of row value equality so identity changes
    #: repaint instead of skipping as a no-op.
    character_id: str | None = None
    #: TASK-32309: character display name ("" when unknown).
    character_label: str = ""


@dataclass(frozen=True)
class ConsoleConversationBrowserGroup:
    """Workspace group in the Console conversation browser.

    Attributes:
        group_id: Stable group id, normally prefixed with ``"workspace:"``.
        label: Workspace label shown in the browser.
        collapsed: Whether rows are hidden for the current render.
        rows: Visible rows after group capping.
        count: Total rows available in this group.
        hidden_count: Rows hidden by collapse or per-group capping.
        preference_collapsed: Persisted collapse preference before query expansion.
        empty_copy: Empty-state copy for the group.
    """

    group_id: str
    label: str
    collapsed: bool
    rows: tuple[ConsoleConversationBrowserRow, ...]
    count: int
    #: Stable registry identity for typed workspace actions.  Rendering must
    #: never recover authority from ``label`` or from a list position.
    workspace_id: str = ""
    hidden_count: int = 0
    preference_collapsed: bool = False
    empty_copy: str = ""
    #: PA-T8 review fix round 1 (IMPORTANT 2): the single most-urgent
    #: `run_marker` glyph among ALL of this group's rows (not just the
    #: post-collapse-cap `rows` above, which are empty while collapsed) --
    #: computed from the full row set before collapsing hides it. Empty
    #: when no row in the group carries a marker. The tray widget only
    #: renders this on the group HEADER when `collapsed` is True; an
    #: expanded group already shows every row's own marker.
    run_marker: str = ""
    attention: tuple[ConversationAttentionFact, ...] = ()
    #: TASK-912 AC#2: the single most-urgent `run_marker` glyph among the
    #: rows beyond `CONSOLE_CONVERSATION_BROWSER_GROUP_ROW_LIMIT` (i.e. the
    #: rows a non-collapsed group's cap still hides). An expanded group with
    #: more rows than the cap shows no header marker today, so a marked row
    #: pushed past the cap was invisible -- unlike `run_marker` above (the
    #: full-group aggregate borrowed onto a COLLAPSED header), this is
    #: scoped to only the hidden overflow: a visible marked row already
    #: shows its own glyph and must not also echo on the header.
    capped_run_marker: str = ""


@dataclass(frozen=True)
class ConsoleConversationBrowserSection:
    """Top-level section in the Console conversation browser.

    Attributes:
        section_id: Stable section id, such as ``"starred"``.
        label: Section label shown in the browser.
        collapsed: Whether this section is currently collapsed.
        rows: Visible rows for row-based sections.
        groups: Workspace groups for grouped sections.
        count: Total row count represented by the section.
        hidden_count: Rows hidden by collapse or row capping.
        empty_copy: Empty-state copy for the section.
        run_marker: Most-urgent `run_marker` glyph among ALL of this
            section's contents (its own rows plus every workspace group's
            full pre-cap rows), regardless of collapse state. Same
            "computed unconditionally, rendered only when collapsed" split
            as `ConsoleConversationBrowserGroup.run_marker` (TASK-912 AC#1):
            collapsing a whole section hides every marker beneath it, so
            the header borrows the single most-urgent one.
        capped_run_marker: Most-urgent `run_marker` glyph among only this
            section's OWN rows beyond the row cap (empty for the
            `"workspaces"` section, whose rows live in `groups` instead --
            each group already carries its own `capped_run_marker`).
            TASK-912 review fix round 1: the identical cap bug the group
            fix addressed also applies to flat row-based sections (Starred/
            Chats) -- `_build_row_section` caps `rows` with the same
            `CONSOLE_CONVERSATION_BROWSER_GROUP_ROW_LIMIT`, so an expanded
            Chats section (the common case once it has rows) could push a
            marked row past the cap with no marker surfaced anywhere. Same
            "rendered only when expanded and non-empty" split as
            `ConsoleConversationBrowserGroup.capped_run_marker`.
    """

    section_id: str
    label: str
    collapsed: bool
    rows: tuple[ConsoleConversationBrowserRow, ...] = ()
    groups: tuple[ConsoleConversationBrowserGroup, ...] = ()
    count: int = 0
    hidden_count: int = 0
    empty_copy: str = ""
    run_marker: str = ""
    attention: tuple[ConversationAttentionFact, ...] = ()
    capped_run_marker: str = ""
    #: TASK-18924: ``(row_index, label)`` date-divider pairs for the Chats
    #: section — a divider renders immediately before ``rows[index]``.
    #: Indices address the VISIBLE (post-cap, non-collapsed) row tuple.
    #: Empty for every other section and for a collapsed one (no rows are
    #: visible, so no dividers either). Part of section value equality so a
    #: row aging across a date boundary repaints the tray.
    date_dividers: tuple[tuple[int, str], ...] = ()


@dataclass(frozen=True)
class ConsoleConversationBrowserState:
    """Immutable grouped Console conversation browser display state.

    Attributes:
        query: The active search text exactly as the user typed it (case
            and spacing kept; TASK-33622.6). A rebuilt filter input is
            seeded from it, so it is never normalized here; matching
            normalizes its own copy.
        sections: Ordered browser sections.
        selected_summary: Human-readable summary of the active row.
        status_copy: Search/result status copy.
        error_copy: Recoverable error copy for the browser.
        marks_available: Whether local star state is available.
        result_total_count: Total matched rows when known.
        result_limit: Caller fetch cap retained for diagnostics/UI state.
    """

    query: str
    sections: tuple[ConsoleConversationBrowserSection, ...]
    selected_summary: str
    status_copy: str = ""
    error_copy: str = ""
    marks_available: bool = True
    result_total_count: int | None = None
    result_limit: int = CONSOLE_CONVERSATION_BROWSER_RESULT_LIMIT


def build_console_conversation_browser_state(
    *,
    rows: Iterable[ConsoleConversationBrowserInputRow],
    active_workspace_id: str | None,
    group_collapse_preferences: Mapping[str, bool] | None = None,
    query: str = "",
    marks_available: bool = True,
    error_copy: str = "",
    result_total_count: int | None = None,
    result_limit: int = CONSOLE_CONVERSATION_BROWSER_RESULT_LIMIT,
    group_row_limit: int = CONSOLE_CONVERSATION_BROWSER_GROUP_ROW_LIMIT,
    subagent_counts: Mapping[str, int] | None = None,
    progress_counts: Mapping[str, int] | None = None,
    now: datetime | None = None,
) -> ConsoleConversationBrowserState:
    """Build the deterministic flat Default/unassigned browser snapshot.

    Args:
        rows: Input rows from the eventual controller layer. The builder does
            not query services or mutate UI preferences.
        active_workspace_id: Retained compatibility input; ownership no longer
            depends on the active named workspace.
        group_collapse_preferences: Flat Chats collapse preference mapping.
        query: Search text, matched against row titles only (TASK-33622.6;
            see ``console_conversation_title_matches_query``).
        marks_available: Whether local star state is available for rendering.
        error_copy: Optional scoped recovery copy.
        result_total_count: Total matched rows when the caller already knows a
            larger search result count.
        result_limit: Caller-level result cap retained on the resulting state.
        group_row_limit: Maximum visible rows per section or workspace group.
        subagent_counts: Historical sub-agent count keyed by conversation id.
            Only persisted rows can carry a non-zero count; missing/None
            entries default to 0.
        progress_counts: Body-free pending reports keyed by live native session identity.
        now: Reference time for computing relative age labels. Defaults to now.

    Returns:
        Flat, capped, immutable display state with one Chats section.
    """

    preferences = dict(group_collapse_preferences or {})
    counts = dict(subagent_counts or {})
    normalized_query = str(query or "").strip().lower()
    query_active = bool(normalized_query)
    safe_result_limit = max(1, int(result_limit))
    safe_group_row_limit = max(0, int(group_row_limit))
    reference_now = now or datetime.now(timezone.utc)
    all_prepared_rows = _dedupe_rows(
        _normalize_input_row(row, now=reference_now) for row in rows
    )
    prepared_rows = tuple(row for row in all_prepared_rows if _belongs_to_chats(row))
    filtered_rows = tuple(
        row
        for row in prepared_rows
        if not query_active or _row_matches(row, normalized_query)
    )

    chat_input_rows = _sort_normal_rows(filtered_rows)
    chat_preference_collapsed = _resolve_collapsed(
        preferences,
        "section:chats",
        default_collapsed=not bool(chat_input_rows),
    )
    chats_section = _build_row_section(
        section_id="chats",
        label=_CHATS_BUCKET_LABEL,
        rows=chat_input_rows,
        preference_collapsed=chat_preference_collapsed,
        query_active=query_active,
        group_row_limit=safe_group_row_limit,
        empty_copy="No Default or unassigned conversations. Named-workspace conversations are under Workspaces.",
        counts=counts,
        progress_counts=progress_counts,
        now=reference_now,
    )

    sections = (chats_section,)
    effective_total_count = (
        _safe_non_negative_int(result_total_count)
        if result_total_count is not None
        else len(_dedupe_rows(filtered_rows))
    )
    status_copy = _build_status_copy(
        query_active=query_active,
        total_count=effective_total_count,
        displayed_count=_displayed_row_count(sections),
        capped_hidden_count=_capped_hidden_count(sections),
    )

    return ConsoleConversationBrowserState(
        # TASK-33622.6: the raw text, not `normalized_query` -- a rebuilt
        # filter input shows this value, and 'OK' must not come back as 'ok'.
        query=str(query or ""),
        sections=sections,
        # TASK-47870: the active chat may live outside this lane (a named
        # workspace, a character chat); the line still names it.
        selected_summary=_selected_summary(all_prepared_rows),
        status_copy=status_copy,
        error_copy=str(error_copy or ""),
        marks_available=bool(marks_available),
        result_total_count=effective_total_count
        if query_active
        else result_total_count,
        result_limit=safe_result_limit,
    )


def _normalize_input_row(
    row: ConsoleConversationBrowserInputRow, *, now: datetime
) -> ConsoleConversationBrowserInputRow:
    conversation_id = _text_or_none(row.conversation_id)
    native_session_id = _text_or_none(row.native_session_id)
    source_kind = str(row.source_kind or "persisted")
    star_enabled = bool(row.star_enabled and conversation_id)
    return ConsoleConversationBrowserInputRow(
        row_key=str(row.row_key or ""),
        conversation_id=conversation_id,
        native_session_id=native_session_id,
        title=str(row.title or ""),
        scope_type=str(row.scope_type or ""),
        workspace_id=_text_or_none(row.workspace_id),
        workspace_label=str(row.workspace_label or ""),
        status=str(row.status or ""),
        updated_label=(
            str(row.updated_label or "")
            or format_console_relative_age(str(row.updated_sort or ""), now=now)
        ),
        selected=bool(row.selected),
        starred=bool(row.starred),
        star_enabled=star_enabled,
        source_kind=source_kind,
        starred_sort=str(row.starred_sort or ""),
        updated_sort=str(row.updated_sort or ""),
        openable=bool(row.openable),
        run_marker=str(row.run_marker or ""),
        attention=row.attention,
        manual_unread=row.manual_unread,
        queued_count=max(0, int(row.queued_count)),
        icon=str(row.icon or ""),
        color=str(row.color or ""),
        character_id=_text_or_none(row.character_id),
        character_label=str(row.character_label or ""),
    )


def _to_browser_row(
    row: ConsoleConversationBrowserInputRow,
    counts: Mapping[str, int] | None = None,
    progress_counts: Mapping[str, int] | None = None,
) -> ConsoleConversationBrowserRow:
    subagent_count = int((counts or {}).get(row.conversation_id or "", 0))
    return ConsoleConversationBrowserRow(
        row_key=row.row_key,
        conversation_id=row.conversation_id,
        native_session_id=row.native_session_id,
        title=row.title,
        scope_type=row.scope_type,
        workspace_id=row.workspace_id,
        workspace_label=row.workspace_label,
        status=row.status,
        updated_label=row.updated_label,
        selected=row.selected,
        starred=row.starred,
        star_enabled=row.star_enabled,
        source_kind=row.source_kind,
        subagent_count=subagent_count,
        progress_count=max(
            0, int((progress_counts or {}).get(row.native_session_id or "", 0))
        ),
        openable=bool(row.openable),
        run_marker=str(row.run_marker or ""),
        attention=row.attention,
        manual_unread=row.manual_unread,
        queued_count=max(0, int(row.queued_count)),
        icon=str(row.icon or ""),
        color=str(row.color or ""),
        character_id=_text_or_none(row.character_id),
        character_label=str(row.character_label or ""),
    )


def _build_row_section(
    *,
    section_id: str,
    label: str,
    rows: tuple[ConsoleConversationBrowserInputRow, ...],
    preference_collapsed: bool,
    query_active: bool,
    group_row_limit: int,
    empty_copy: str,
    counts: Mapping[str, int] | None = None,
    progress_counts: Mapping[str, int] | None = None,
    now: datetime | None = None,
) -> ConsoleConversationBrowserSection:
    collapsed = preference_collapsed and not (query_active and bool(rows))
    visible_rows, hidden_count = _visible_rows(
        rows, collapsed, group_row_limit, counts, progress_counts
    )
    # TASK-18924: date dividers address the VISIBLE row tuple, so they are
    # computed over the same slice `_visible_rows` shows (post-cap, and
    # nothing while collapsed). Chats-only: the Starred section pins rows
    # across workspaces and Workspaces groups own their rows, so date
    # headers would mislead there.
    date_dividers: tuple[tuple[int, str], ...] = ()
    if section_id == "chats" and not collapsed and visible_rows:
        reference_now = now or datetime.now(timezone.utc)
        visible_input = rows[:group_row_limit] if group_row_limit else rows
        date_dividers = console_conversation_date_dividers(
            visible_input, now=reference_now
        )
    return ConsoleConversationBrowserSection(
        section_id=section_id,
        label=label,
        collapsed=collapsed,
        rows=visible_rows,
        count=len(rows),
        hidden_count=hidden_count,
        empty_copy=empty_copy,
        # TASK-912 AC#1: computed from `rows` -- the full pre-cap set --
        # so a marker on a row hidden by collapse or capping is never lost.
        run_marker=_most_urgent_run_marker(rows),
        attention=tuple(fact for row in rows for fact in row.attention),
        # TASK-912 review fix round 1: mirrors the group fix exactly -- same
        # helper, same `rows[group_row_limit:]` slice source `_visible_rows`
        # uses, computed unconditionally regardless of collapse state.
        capped_run_marker=_capped_run_marker(rows, group_row_limit),
        date_dividers=date_dividers,
    )


# PA-T8 review fix round 1 (IMPORTANT 2): urgency order for the single
# glyph a collapsed workspace group's header borrows from its hidden rows.
# A kept-as-glyph-strings table (not `ConsoleRunMarker`) so this module
# stays free of a Chat-layer model import -- `run_marker` is threaded as an
# already-resolved string end to end (see `ConsoleConversationBrowserRow.
# run_marker`'s docstring), so the glyph strings are the only vocabulary
# this layer needs. TASK-2154.19 (AC-01): the pipeline carries whichever
# vocabulary the producer resolved, so the ASCII-safe substitutes
# (`Widgets/glyph_fallback.py`) are mirrored here as literals under the
# same no-import discipline -- in ASCII mode a group header must still
# borrow its most urgent marker rather than fall to the bottom of the sort.
_RUN_MARKER_URGENCY = {
    "◆": 0,
    "●": 1,
    "✗": 2,
    "✓": 3,
    # PR3a-2 Task 4: unseen background sub-agent completion -- news, but
    # below every live/turn-outcome marker (matches `run_marker_for`'s
    # screen-side precedence for SUBAGENT_UNSEEN).
    "◈": 4,
    "[!]": 0,
    "[*]": 1,
    "[X]": 2,
    "[x]": 3,
    "[s]": 4,
}


class RunMarkerBearer(Protocol):
    """Structural type for anything exposing a resolved ``run_marker`` glyph.

    TASK-912 review fix round 1 (MINOR): `_most_urgent_run_marker` is called
    both over input/browser rows AND over `ConsoleConversationBrowserGroup`
    (the section-level aggregate borrows each group's already-computed
    `run_marker` instead of re-walking every row) -- a `rows: Iterable[
    ConsoleConversationBrowserInputRow]` hint stopped matching the second
    call site. This Protocol names the actual constraint (a plain
    `.run_marker: str` attribute) instead of an artificial union of the
    two-or-more concrete types that happen to satisfy it today.

    Rider (Qodo finding 1, TASK-1050): renamed from ``_RunMarkerBearer`` --
    a leading underscore on a class name is not PascalCase.
    """

    run_marker: str


def _most_urgent_run_marker(rows: Iterable[RunMarkerBearer]) -> str:
    """Return the single most-urgent non-empty ``run_marker`` glyph among ``rows``.

    Urgency (most to least): NEEDS_APPROVAL ("◆") > RUNNING ("●") >
    FINISHED_FAILED ("✗") > FINISHED_OK ("✓") -- a human decision blocked on
    approval outranks "still working", which outranks a finished outcome,
    and a failure outranks a plain success. Returns ``""`` when nothing in
    ``rows`` carries a marker. ``rows`` may be input rows, browser rows, or
    `ConsoleConversationBrowserGroup`s -- anything with a `.run_marker: str`.
    """
    rows = tuple(rows)
    facts = tuple(fact for row in rows for fact in getattr(row, "attention", ()))
    if facts:
        from ..Widgets.glyph_fallback import ascii_glyph_mode

        return present_conversation_attention(facts, ascii_mode=ascii_glyph_mode()).icon
    markers = {str(row.run_marker or "").strip() for row in rows}
    markers.discard("")
    if not markers:
        return ""
    return min(markers, key=lambda glyph: _RUN_MARKER_URGENCY.get(glyph, 99))


def _capped_run_marker(
    rows: tuple[ConsoleConversationBrowserInputRow, ...], group_row_limit: int
) -> str:
    """Return the most-urgent ``run_marker`` among rows beyond the row cap.

    TASK-912 AC#2: unlike `_most_urgent_run_marker` applied to a full row
    set (the aggregate an already-collapsed header borrows), this looks only
    at the rows an EXPANDED group/section's cap still hides -- a visible
    marked row already shows its own glyph and must not also echo on the
    header. ``rows[group_row_limit:]`` is the same slice source
    `_visible_rows` uses to decide what is hidden, so the two can never
    disagree about which rows are "capped out". Same urgency table via the
    shared `_most_urgent_run_marker`, so ordering can never disagree
    between the two call sites either.
    """
    return _most_urgent_run_marker(rows[group_row_limit:])


def _build_workspace_groups(
    *,
    rows_by_group: Mapping[str, list[ConsoleConversationBrowserInputRow]],
    labels: Mapping[str, str],
    active_workspace_id: str | None,
    preferences: Mapping[str, bool],
    query_active: bool,
    group_row_limit: int,
    counts: Mapping[str, int] | None = None,
    progress_counts: Mapping[str, int] | None = None,
) -> tuple[ConsoleConversationBrowserGroup, ...]:
    groups: list[
        tuple[str, str, str, tuple[ConsoleConversationBrowserInputRow, ...]]
    ] = []
    for group_id, group_rows in rows_by_group.items():
        deduped_rows = _sort_normal_rows(_dedupe_rows(group_rows))
        latest_sort = max((row.updated_sort for row in deduped_rows), default="")
        groups.append(
            (group_id, str(labels.get(group_id) or group_id), latest_sort, deduped_rows)
        )

    groups.sort(key=lambda group: _workspace_group_sort_key(group, active_workspace_id))

    browser_groups: list[ConsoleConversationBrowserGroup] = []
    for group_id, label, _latest_sort, group_rows in groups:
        workspace_id = group_id.removeprefix("workspace:")
        default_collapsed = workspace_id != active_workspace_id
        preference_collapsed = _resolve_collapsed(
            preferences,
            group_id,
            default_collapsed=default_collapsed,
        )
        collapsed = preference_collapsed and not (query_active and bool(group_rows))
        visible_rows, hidden_count = _visible_rows(
            group_rows, collapsed, group_row_limit, counts, progress_counts
        )
        browser_groups.append(
            ConsoleConversationBrowserGroup(
                group_id=group_id,
                label=label,
                collapsed=collapsed,
                rows=visible_rows,
                count=len(group_rows),
                workspace_id=workspace_id,
                hidden_count=hidden_count,
                preference_collapsed=preference_collapsed,
                empty_copy="No workspace conversations.",
                # IMPORTANT 2: computed from `group_rows` -- the FULL row
                # set, before `_visible_rows` empties it out for a
                # collapsed group -- so a marker on a hidden row is never
                # lost.
                run_marker=_most_urgent_run_marker(group_rows),
                attention=tuple(fact for row in group_rows for fact in row.attention),
                # TASK-912 AC#2: computed from the same FULL `group_rows`
                # regardless of collapse state -- cheap, and it is the
                # rendering layer's job to pick which of `run_marker` /
                # `capped_run_marker` applies (collapsed vs expanded-and-
                # capped), same split as `run_marker` itself.
                capped_run_marker=_capped_run_marker(group_rows, group_row_limit),
            )
        )
    return tuple(browser_groups)


def _visible_rows(
    rows: tuple[ConsoleConversationBrowserInputRow, ...],
    collapsed: bool,
    group_row_limit: int,
    counts: Mapping[str, int] | None = None,
    progress_counts: Mapping[str, int] | None = None,
) -> tuple[tuple[ConsoleConversationBrowserRow, ...], int]:
    if collapsed:
        return (), 0
    visible_input_rows = rows[:group_row_limit] if group_row_limit else ()
    hidden_count = max(0, len(rows) - len(visible_input_rows))
    return tuple(
        _to_browser_row(row, counts, progress_counts) for row in visible_input_rows
    ), hidden_count


def _dedupe_rows(
    rows: Iterable[ConsoleConversationBrowserInputRow],
) -> tuple[ConsoleConversationBrowserInputRow, ...]:
    seen: set[str] = set()
    deduped: list[ConsoleConversationBrowserInputRow] = []
    for row in rows:
        stable_id = str(row.conversation_id or row.row_key or "")
        if stable_id in seen:
            continue
        seen.add(stable_id)
        deduped.append(row)
    return tuple(deduped)


def _sort_normal_rows(
    rows: tuple[ConsoleConversationBrowserInputRow, ...],
) -> tuple[ConsoleConversationBrowserInputRow, ...]:
    return tuple(sorted(rows, key=console_conversation_starred_recency_sort_key))


def console_conversation_starred_recency_sort_key(
    row: object,
) -> tuple[bool, "ReverseKey", str, str]:
    """Return the one starred-first, recency-descending conversation key."""
    stable_id = str(
        getattr(row, "conversation_id", "") or getattr(row, "row_key", "") or ""
    )
    return (
        not bool(getattr(row, "starred", False)),
        ReverseKey(str(getattr(row, "updated_sort", "") or "")),
        str(getattr(row, "title", "") or "").casefold(),
        stable_id,
    )


def overlay_console_conversation_markers(
    rows: Iterable[ConsoleConversationBrowserInputRow],
    *,
    starred_ids: Iterable[str],
    selected_conversation_id: str | None,
    run_markers: Mapping[str, str],
) -> tuple[ConsoleConversationBrowserInputRow, ...]:
    """Overlay current keyed markers while retaining every unchanged row object."""
    starred = {str(conversation_id) for conversation_id in starred_ids}
    selected_id = str(selected_conversation_id or "").strip()
    markers = {str(key): str(value or "") for key, value in run_markers.items()}
    overlaid: list[ConsoleConversationBrowserInputRow] = []
    for row in rows:
        conversation_id = str(row.conversation_id or "").strip()
        if not conversation_id:
            overlaid.append(row)
            continue
        values = (
            conversation_id in starred,
            conversation_id == selected_id,
            (
                markers[conversation_id]
                if conversation_id in markers
                else row.run_marker
            ),
        )
        if values == (row.starred, row.selected, row.run_marker):
            overlaid.append(row)
            continue
        overlaid.append(
            replace(
                row,
                starred=values[0],
                selected=values[1],
                run_marker=values[2],
            )
        )
    return tuple(overlaid)


def _sort_starred_rows(
    rows: tuple[ConsoleConversationBrowserInputRow, ...],
) -> tuple[ConsoleConversationBrowserInputRow, ...]:
    return tuple(
        sorted(
            rows,
            key=lambda row: (
                ReverseKey(row.starred_sort),
                ReverseKey(row.updated_sort),
                row.title.casefold(),
                row.row_key,
            ),
        )
    )


def _workspace_group_sort_key(
    group: tuple[str, str, str, tuple[ConsoleConversationBrowserInputRow, ...]],
    active_workspace_id: str | None,
) -> tuple[bool, "ReverseKey", str, str]:
    group_id, label, latest_sort, _rows = group
    is_active = (
        group_id == f"workspace:{active_workspace_id}" if active_workspace_id else False
    )
    return (not is_active, ReverseKey(latest_sort), label.casefold(), group_id)


def console_conversation_title_matches_query(title: str, query: str) -> bool:
    """Return whether the rail's 'Filter visible titles' text matches ``title``.

    TASK-33622.6 (owner decision 2026-10-27): the filter matches titles only,
    as a case-insensitive literal substring of the trimmed query -- the rule
    its result count follows too (``title_only`` on the conversation search).
    Message-content search stays in 'Search all chats…' / Ctrl+K.

    Args:
        title: The conversation title.
        query: The filter text as typed; blank matches everything.

    Returns:
        True when ``title`` contains the trimmed query, ignoring case.
    """
    needle = str(query or "").strip().lower()
    return not needle or needle in str(title or "").lower()


def _row_matches(
    row: ConsoleConversationBrowserInputRow, normalized_query: str
) -> bool:
    return console_conversation_title_matches_query(row.title, normalized_query)


def _belongs_to_chats(row: ConsoleConversationBrowserInputRow) -> bool:
    # TASK-32309: character conversations are owned by the Character rail
    # section (or their workspace Tree node when workspace-scoped), never the
    # flat Conversations lane -- the same one-owner-per-conversation rule the
    # workspace Tree already follows.
    if _text_or_none(row.character_id) is not None:
        return False
    return row.scope_type == "global" or row.workspace_id in (
        None,
        DEFAULT_WORKSPACE_ID,
    )


def _resolve_collapsed(
    preferences: Mapping[str, bool],
    key: str,
    *,
    default_collapsed: bool,
) -> bool:
    if key in preferences:
        return bool(preferences[key])
    return bool(default_collapsed)


def _selected_summary(rows: tuple[ConsoleConversationBrowserInputRow, ...]) -> str:
    selected = next((row for row in rows if row.selected), None)
    if selected is None:
        return ""
    # TASK-2154.3 (LY-05): the synthetic "Chats" bucket label (global/default
    # rows) made the summary read "<title> - Chats" directly above the
    # collapsible "Chats" group listing the same row -- two list metaphors
    # for one thing. Real workspace labels still disambiguate; the bucket
    # label only repeats what the group header already says.
    if (
        selected.title
        and selected.workspace_label
        and selected.workspace_label != _CHATS_BUCKET_LABEL
    ):
        return f"{selected.title} - {selected.workspace_label}"
    return selected.title or selected.workspace_label


def _capped_hidden_count(
    sections: tuple[ConsoleConversationBrowserSection, ...],
) -> int:
    """Return the rows hidden by the per-group cap in the current render.

    TASK-354: excludes collapsed sections — their rows are hidden by an explicit
    user collapse (reversible by expanding the section, which the toggle in the
    section header invites), not by the silent cap, so they are not "silently"
    lost and must not inflate the disclosure. A non-collapsed section's
    ``hidden_count`` is pure cap overflow (``_visible_rows`` reports 0 for
    collapsed groups), so summing it across expanded sections yields exactly the
    silently-dropped total.
    """
    return sum(section.hidden_count for section in sections if not section.collapsed)


def _build_status_copy(
    *,
    query_active: bool,
    total_count: int,
    displayed_count: int,
    capped_hidden_count: int = 0,
) -> str:
    if query_active:
        match_label = "match" if total_count == 1 else "matches"
        status = f"{total_count} {match_label}"
        shown_count = min(total_count, displayed_count)
        if total_count > shown_count:
            status = f"{status}. Showing {shown_count} of {total_count}"
        return status
    # TASK-354: with no search active the per-group cap can silently drop the
    # oldest conversations, so they read as deleted. Disclose the count and point
    # at the search that reaches them (Ctrl+K fuzzy-finds capped rows).
    if capped_hidden_count > 0:
        row_label = "conversation" if capped_hidden_count == 1 else "conversations"
        return f"{capped_hidden_count} more {row_label} — search with Ctrl+K"
    return ""


def _displayed_row_count(
    sections: tuple[ConsoleConversationBrowserSection, ...],
) -> int:
    total = 0
    for section in sections:
        if section.collapsed:
            continue
        total += len(section.rows)
        total += sum(len(group.rows) for group in section.groups)
    return total


def _text_or_none(value: str | None) -> str | None:
    normalized = str(value or "").strip()
    return normalized or None


def _safe_non_negative_int(value: int | None) -> int:
    return max(0, int(value or 0))


@total_ordering
@dataclass(frozen=True)
class ReverseKey:
    """Sort key wrapper that compares text values in descending order."""

    value: str

    def __lt__(self, other: object) -> bool:
        if not isinstance(other, ReverseKey):
            return NotImplemented
        return self.value > other.value

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ReverseKey):
            return NotImplemented
        return self.value == other.value
