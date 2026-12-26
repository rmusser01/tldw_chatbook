"""Console-native workspace context tray."""

from __future__ import annotations

import asyncio
import dataclasses
from collections.abc import Callable
from functools import partial

from typing import Any, Literal

from rich.cells import cell_len
from tldw_chatbook.Utils.input_validation import escape_markup as _escape_markup
from rich.text import Text
from textual.app import ComposeResult
from textual.compose import compose
from textual.containers import Horizontal, Vertical
from textual.css.query import NoMatches
from textual.message import Message
from textual.widget import Widget
from textual.widgets import Button, Input, Static

from tldw_chatbook.Chat.console_chat_models import (
    CONSOLE_RUN_MARKER_GLYPHS,
    CONSOLE_RUN_MARKER_MEANINGS_BY_GLYPH,
)
from tldw_chatbook.Chat.console_glyphs import (
    GLYPH_APPEARANCE_ASCII_SET,
    GLYPH_APPEARANCE_ASCII_UNSET,
    GLYPH_APPEARANCE_PLACEHOLDER,
    GLYPH_COLLAPSED,
    GLYPH_EXPANDED,
)
from tldw_chatbook.Widgets.glyph_fallback import ascii_glyph_mode, resolve_glyph
from tldw_chatbook.Workspaces.conversation_browser_state import (
    console_conversation_status_detail,
    CONSOLE_DEFAULT_CONVERSATION_DETAIL,
    ConsoleConversationBrowserGroup,
    ConsoleConversationBrowserRow,
    ConsoleConversationBrowserSection,
    ConsoleConversationBrowserState,
)
from tldw_chatbook.Workspaces.display_state import (
    ConsoleWorkspaceContextState,
)
from tldw_chatbook.Workspaces.models import DEFAULT_WORKSPACE_ID
from tldw_chatbook.Widgets.recompose_capture_guard import RecomposeCaptureGuard
from tldw_chatbook.Utils.character_display_text import sanitize_character_display_label
from tldw_chatbook.Workspaces.conversation_attention import (
    present_conversation_attention,
)
from .compose_delta import ComposeReadView, box_ignores_content, same_visual
from .console_bounded_section import ConsoleBoundedSection
from .conversation_row_presentation import (
    conversation_action_width,
    conversation_title_cells,
)


class ConsoleBrowserSearchInput(Input):
    """Search input whose initial value never echoes as a user edit.

    TASK-1900. `ConsoleWorkspaceContextTray.sync_state` used to re-mount a
    fresh search input on every sync that changed anything -- which, while
    the user was typing, was every one of them. Textual's
    `Input._watch_value` posts `Changed` for a constructor-set value
    unconditionally -- its `_initial_value` flag only positions the cursor --
    and that echo travels the message pump, so on a busy machine it lands
    AFTER the user typed a newer query. The screen's `Changed` handler
    cannot tell an echo from typing: it overwrote the newer query with the
    older one and bumped the search token, silently discarding the fresh
    in-flight search. Symptom at user level: type "alpha", then quickly
    "beta" -- the search reverts to "alpha".

    The fix removes the echo at the source instead of teaching the handler
    to guess: the value is applied in `on_mount` inside
    `self.prevent(Input.Changed)`, Textual's documented mechanism for a
    programmatic set without a message. The invariant the handler relies on
    -- every `Changed` from this box is a real edit -- becomes true.

    TASK-33622.6 / TASK-38010: neither rail search box is re-mounted by those
    syncs any more -- the tray keeps its mounted box across a rebuild (see
    `_KeepsSearchBox`) -- so this mount path now runs only for a fresh tray.
    """

    def __init__(
        self, *args: object, initial_value: str = "", **kwargs: object
    ) -> None:
        """Store the display value without arming the reactive.

        Args:
            *args: Forwarded to `Input` unchanged.
            initial_value: Query text to display once mounted. Deliberately
                NOT passed to `Input(value=...)` -- that is the echo path.
            **kwargs: Forwarded to `Input` unchanged.
        """
        super().__init__(*args, **kwargs)
        self._initial_display_value = initial_value

    def on_mount(self) -> None:
        """Apply the initial value silently, then behave like any Input."""
        if self._initial_display_value:
            with self.prevent(Input.Changed):
                self.value = self._initial_display_value


# One vocabulary for persisted-but-not-archived chats across surfaces:
# "saved chat". Rows reach this map with either a workspace-membership role
# ("workspace-thread"/"workspace") or a persisted conversation state
# ("in-progress" is the default state normalize_conversation_row assigns) --
# all of them mean the same thing to the user: a chat that is saved locally
# and not currently open in a tab. Library Browse ▸ Conversations lists the
# same records, so these labels must not contradict its copy.
_STATUS_LABELS = {
    "workspace-thread": "saved",
    "workspace": "saved",
    "in-progress": "saved",
    "active": "active",
    "open": "open",
}
# TASK-356: the "saved chat"/"active session"/"open session" detail vocabulary
# now lives once in conversation_browser_state.console_conversation_status_detail
# (which `_conversation_detail_status` below delegates to); the former local
# `_STATUS_DETAIL_LABELS` copy was removed to keep a single source of truth.
_CONVERSATION_BROWSER_HEADER_HEIGHT = 1
_CONVERSATION_BROWSER_EMPTY_COPY_HEIGHT = 1

_TITLE_WRAP_MAX_LINES = 2
_MIN_TITLE_WRAP_BUDGET = 10
_ROW_ELLIPSIS = "…"
# Shared fallback for a conversation with no usable title. Used by both the
# wrap helper and ``ConsoleWorkspaceContextTray._conversation_title`` so the
# two normalizations cannot drift.
_UNTITLED_CONVERSATION = "Untitled conversation"


def _cut_prefix_cells(text: str, budget: int) -> str:
    """Return the longest prefix of ``text`` that fits within ``budget`` cells."""
    used = 0
    for index, char in enumerate(text):
        width = cell_len(char)
        if used + width > budget:
            return text[:index]
        used += width
    return text


def truncate_console_row_cells(text: str, budget: int) -> str:
    """Truncate raw row text to at most ``budget`` terminal cells.

    Cell-aware (CJK/emoji safe). Appends an ellipsis only when truncation
    actually occurred. Operates on raw text -- markup escaping happens later
    in ``format_console_conversation_row_label``.

    Args:
        text: Raw (unescaped) row text to fit.
        budget: Maximum width in terminal cells; clamped to a floor of 1.

    Returns:
        The text unchanged when it already fits, otherwise the longest
        cell-measured prefix that leaves room for a trailing ellipsis, with
        the ellipsis appended.
    """
    budget = max(1, int(budget))
    text = str(text)
    if cell_len(text) <= budget:
        return text
    keep = _cut_prefix_cells(text, budget - cell_len(_ROW_ELLIPSIS))
    return f"{keep.rstrip()}{_ROW_ELLIPSIS}"


def wrap_console_conversation_title(title: str, budget: int) -> tuple[str, ...]:
    """Word-wrap a raw conversation title into at most two budget-width lines.

    Widths are measured in terminal cells, not characters. Spaceless tokens
    longer than one line hard-break at the budget. When two lines are still
    insufficient the second line is ellipsized. The budget is clamped to
    ``_MIN_TITLE_WRAP_BUDGET`` to avoid degenerate wraps on absurdly narrow
    rails. Blank titles normalize to ``_UNTITLED_CONVERSATION`` (the shared
    fallback ``ConsoleWorkspaceContextTray._conversation_title`` also uses).

    Args:
        title: Raw (unescaped) conversation title to wrap.
        budget: Target line width in terminal cells; clamped up to a floor of
            ``_MIN_TITLE_WRAP_BUDGET``.

    Returns:
        A tuple of one or two raw text lines, each at most ``budget`` cells
        wide; the second line carries a trailing ellipsis when the title
        still overflows two lines.
    """
    budget = max(_MIN_TITLE_WRAP_BUDGET, int(budget))
    remaining = (
        sanitize_character_display_label(
            title,
            max_characters=1_000,
        )
        or _UNTITLED_CONVERSATION
    )
    lines: list[str] = []
    while remaining:
        if len(lines) == _TITLE_WRAP_MAX_LINES - 1:
            lines.append(truncate_console_row_cells(remaining, budget))
            break
        if cell_len(remaining) <= budget:
            lines.append(remaining)
            break
        head = _cut_prefix_cells(remaining, budget)
        on_boundary = head.endswith(" ") or (
            len(head) < len(remaining) and remaining[len(head)] == " "
        )
        if on_boundary:
            lines.append(head.rstrip())
            remaining = remaining[len(head) :].lstrip()
            continue
        break_at = head.rfind(" ")
        if break_at > 0:
            lines.append(remaining[:break_at].rstrip())
            remaining = remaining[break_at + 1 :].lstrip()
        else:
            lines.append(head)
            remaining = remaining[len(head) :].lstrip()
    return tuple(lines)


def wrap_console_plain_text_uncapped(text: str, budget: int) -> tuple[str, ...]:
    """Word-wrap ``text`` into budget-width lines with NO cap on line count
    and no ellipsis.

    TASK-1142 round-2 review (Qodo, PR #1050): ``_empty_copy_line_count``
    used to call ``wrap_console_conversation_title``, which intentionally
    hard-caps at ``_TITLE_WRAP_MAX_LINES`` (2) and ellipsizes the remainder
    -- correct for a row TITLE (which really is rendered that way), but an
    empty-copy ``Static`` has no such cap: Rich wraps it to as many lines
    as it needs. Any empty-copy string that legitimately needs 3+ lines
    (a narrower rail, longer copy, a future localization) would silently
    undercount again through the capped helper, re-opening the exact
    clipping bug TASK-1142 round 1 fixed (a later section's header pushed
    out of the tray's own visible bounds). This is the SAME greedy
    word-wrap rule ``wrap_console_conversation_title`` uses per line
    (word-boundary wrap; a single token longer than one line hard-breaks
    at the budget) with the two-line cap removed, so it cannot disagree
    with that helper for text that already fits within the cap -- this is
    strictly what it would compute with the cap lifted.

    Args:
        text: Raw text to wrap (already-rendered plain copy, not a title --
            no blank-text fallback is applied).
        budget: Target line width in terminal cells; clamped up to a floor
            of ``_MIN_TITLE_WRAP_BUDGET``.

    Returns:
        A tuple of one or more raw text lines, each at most ``budget``
        cells wide (an over-length spaceless token is the sole exception,
        hard-broken at the budget instead). Empty for blank/whitespace-only
        input.
    """
    budget = max(_MIN_TITLE_WRAP_BUDGET, int(budget))
    remaining = str(text).strip()
    if not remaining:
        return ()
    lines: list[str] = []
    while remaining:
        if cell_len(remaining) <= budget:
            lines.append(remaining)
            break
        head = _cut_prefix_cells(remaining, budget)
        on_boundary = head.endswith(" ") or (
            len(head) < len(remaining) and remaining[len(head)] == " "
        )
        if on_boundary:
            lines.append(head.rstrip())
            remaining = remaining[len(head) :].lstrip()
            continue
        break_at = head.rfind(" ")
        if break_at > 0:
            lines.append(remaining[:break_at].rstrip())
            remaining = remaining[break_at + 1 :].lstrip()
        else:
            lines.append(head)
            remaining = remaining[len(head) :].lstrip()
    return tuple(lines)


#: TASK-31429: resolved fleet glyph -> the row colour class for that run
#: state (`.console-workspace-conversation-row-<ConsoleRunMarker.value>`).
#: The browser pipeline threads glyph strings, not the enum, so this is the
#: same glyph-keyed shape as `CONSOLE_RUN_MARKER_MEANINGS_BY_GLYPH`.
_ROW_STATE_CLASS_BY_GLYPH: dict[str, str] = {
    glyph: f"console-workspace-conversation-row-{marker.value}"
    for marker, glyph in CONSOLE_RUN_MARKER_GLYPHS.items()
    if glyph
}


def _selected_conversation_active_class(selected_summary: str | None) -> str:
    """Class suffix that paints the active-chat line in the active hue.

    TASK-31429: the same Static also carries the "No active …" placeholder,
    which must stay muted -- so the hue rides a class that is present only
    when a real summary is being named.
    """
    return " console-workspace-selected-conversation-active" if selected_summary else ""


def _row_marker(run_marker: str, starred: bool) -> str:
    """Return the glyph prefix for a conversation row's first name line.

    TASK-23200: favourite state used to live in a separate full-height star
    column. That column became the action-menu asterisk, which is one row
    tall, so the favourite marker moved here -- beside the title, where it
    costs no extra vertical space and reads as a property of the chat rather
    than as a control.

    Args:
        run_marker: The resolved fleet run-marker glyph, possibly empty.
        starred: Whether the conversation is locally favourited.

    Returns:
        The combined prefix, empty for an unmarked, unfavourited row so it
        still wraps exactly as a bare title.
    """
    marker = str(run_marker or "").strip()
    if not starred:
        return marker
    return f"*{marker}" if marker else "*"


def _marker_prefixed_name_lines(
    title: str, run_marker: str, budget: int
) -> tuple[str, ...]:
    """Wrap ``title`` and prefix the first line with its fleet run-marker glyph.

    Parallel-agents spec PA-T8: ``run_marker`` is already the resolved glyph
    string (``ConsoleConversationBrowserRow.run_marker``, empty for the
    steady state), so an unmarked row wraps exactly as it did before this
    helper existed -- no stray leading space. When a marker is present, the
    wrap budget is reduced by the glyph's cell width *before* wrapping (not
    prefixed after) so the first rendered line still fits the row's actual
    width, and the blank-title fallback in ``wrap_console_conversation_title``
    still triggers off the raw (unprefixed) title.

    This is the SAME helper both ``_compose_conversation_browser_row``
    (render) and ``_conversation_browser_rows_height`` (height precompute)
    call, so the two can never disagree about rendered line count -- the
    same invariant ``_conversation_browser_rows_height``'s docstring already
    documents for the un-marked case.
    """
    marker = str(run_marker or "").strip()
    if not marker:
        return wrap_console_conversation_title(title, budget)
    prefix = f"{marker} "
    adjusted_budget = max(_MIN_TITLE_WRAP_BUDGET, budget - cell_len(prefix))
    lines = wrap_console_conversation_title(title, adjusted_budget)
    if not lines:
        return lines
    return (f"{prefix}{lines[0]}", *lines[1:])


def _marker_meaning_tooltip_suffix(marker_glyph: str) -> str:
    """Return `" — <meaning>"` for a non-empty fleet run-marker glyph, else "".

    Fleet-UX expert review F4 (task-1233): sidebar row and header tooltips
    decode whichever marker glyph they carry in context, same as Console
    session tab tooltips (``ConsoleSessionSurface._session_tab_tooltip``).
    An unrecognized or empty glyph (the steady state) adds no suffix, so a
    caller can always append this unconditionally.
    """
    semantic_meanings = {
        "✋": "Approval required",
        "[approve]": "Approval required",
        "⛔": "Blocked",
        "[blocked]": "Blocked",
        "[failed]": "Failed",
        "⟳": "Running",
        "[running]": "Running",
        "⏸": "Paused",
        "[paused]": "Paused",
        "⏹": "Stopped",
        "[stopped]": "Stopped",
        "✉": "Unread",
        "[unread]": "Unread",
        "[ready]": "New result ready",
        "🔔": "Background activity ended — outcome unavailable",
        "[new]": "Background activity ended — outcome unavailable",
    }
    meaning = semantic_meanings.get(
        str(marker_glyph or "").strip()
    ) or CONSOLE_RUN_MARKER_MEANINGS_BY_GLYPH.get(str(marker_glyph or "").strip(), "")
    return f" — {meaning}" if meaning else ""


def _marker_aware_tooltip(text: str, marker_glyph: str) -> str:
    """Return an escaped, period-terminated tooltip sentence for ``text``.

    Single assembly point for every sidebar tooltip this module builds
    (conversation rows, section headers, group headers), so all three
    agree on both the escaping discipline and the trailing-period
    convention (task-1233 review round 1):

    * ``text`` is the sentence so far -- e.g. a title plus a bracket-
      wrapped status badge ("Alpha [saved]"), or "Expand Workspaces" --
      with the marker meaning (if any) and final period NOT yet applied.
      The whole assembled sentence is escaped exactly once, HERE, after
      every raw fragment (title, status badge, marker meaning) has been
      concatenated. An earlier round escaped only the title fragment and
      left a literal ``"[saved]"`` status badge un-escaped: Rich/Textual
      markup parsing reads an unescaped ``"["`` as a style-tag start, and
      an *unrecognized* tag name like ``"saved"`` is silently DROPPED from
      the rendered text rather than shown literally -- confirmed via
      ``Content.from_markup("...[saved]...").plain`` in this venv, which
      loses the word entirely. Escaping fragment-by-fragment is fragile
      (it is easy to add a new bracket-bearing fragment and forget it);
      escaping the fully-assembled sentence once, here, is not.
    * Every tooltip this module builds ends in a period, matching Console
      session tab tooltips' existing, already-pinned convention
      (``ConsoleSessionSurface._session_tab_tooltip``), whether or not a
      marker is present.
    """
    return _escape_markup(f"{text}{_marker_meaning_tooltip_suffix(marker_glyph)}.")


# Pre-measurement fallback for the tray's usable row width. Only the first
# frame before `_fit_height_to_content` measures the real width renders with
# it; the guarded relabel pass corrects it immediately (see
# `_maybe_relabel_for_width`).
_FALLBACK_ROW_CONTENT_WIDTH = 20
# Grouped-browser rows share their line with the appearance icon control
# (width 4 + 1 margin, task-31207) and the star control (width 3 + 1 margin),
# and carry 1 cell of button padding per side.
_BROWSER_ROW_CHROME_WIDTH = 11
# Every row button carries a 1-line bottom margin (see the row CSS).
_ROW_BOTTOM_MARGIN = 1
# Minimum measured-width change (in cells) that triggers a relabel recompose
# after the first measurement. The rail body scrollbar is one cell wide
# (`scrollbar-size: 1 1`), so adding or removing rows -- e.g. collapsing a
# browser section -- toggles the scrollbar and shifts `content_region.width`
# by exactly one cell. `scrollbar-gutter: stable` reserves that cell in the
# real app, but a one-cell change never alters two-line wrapping and must not
# provoke a recompose regardless: recomposing on it would race an in-progress
# state-change recompose (observed as a collapse failing to render) and, in
# any environment where the gutter CSS is absent, oscillate the relabel.
_RELABEL_MIN_WIDTH_DELTA = 2


def _conversation_activity_text(row) -> str:
    parts = [
        fact.label
        for fact in row.attention
        if fact.kind in {"approval", "blocked", "failed", "paused"}
    ]
    if row.queued_count:
        parts.append(f"Queue {row.queued_count}")
    return " · ".join(dict.fromkeys(parts))


#: Browser row, group and section fields a run's start or end changes
#: without moving a box: its marker, attention facts, icon and colour.
_PATCHABLE_BROWSER_FIELDS = frozenset(
    {"attention", "run_marker", "capped_run_marker", "icon", "color"}
)


def _browser_delta_may_patch(old: Any, new: Any) -> bool:
    """Return False when a browser delta is sure to need the tray rebuilt.

    TASK-36012 review: a delta the in-place patch refuses must cost nothing
    before the rebuild composes (when the patch decided by composing, a
    refused conversation switch at 40 rows went from 203 to 382 ms of CPU).
    This state check admits only a delta confined to
    ``_PATCHABLE_BROWSER_FIELDS`` that leaves every row's activity line as it
    was (that line adds a row of height): every other field compose reads is
    equal, so no row changes its box. What the admitted delta changes on the
    composed rows is then decided from the same data
    (``_BrowserRowPaint``, ``_browser_header_marker``).

    Args:
        old: The browser state (or a value inside it) the tray shows.
        new: The incoming value at the same place.

    Returns:
        True when the two differ only in patchable fields.
    """
    if old == new:
        return True
    if type(old) is not type(new):
        return False
    if isinstance(old, tuple):
        return len(old) == len(new) and all(map(_browser_delta_may_patch, old, new))
    if not dataclasses.is_dataclass(old):
        return False
    if isinstance(old, ConsoleConversationBrowserRow) and (
        _conversation_activity_text(old) != _conversation_activity_text(new)
    ):
        return False
    return all(
        field.name in _PATCHABLE_BROWSER_FIELDS
        or _browser_delta_may_patch(getattr(old, field.name), getattr(new, field.name))
        for field in dataclasses.fields(old)
    )


def _browser_header_marker(
    header: ConsoleConversationBrowserSection | ConsoleConversationBrowserGroup,
) -> str:
    """Return the aggregate run marker a section or group header shows, or "".

    A collapsed header echoes the most urgent marker among all of its rows;
    an expanded one only the marker among rows its cap hides (TASK-912), since
    every visible row shows its own.

    Args:
        header: The section or group whose header is composed.

    Returns:
        The marker glyph appended to the header title and decoded in its
        toggle's tooltip, or "" for none.
    """
    return header.run_marker if header.collapsed else header.capped_run_marker


@dataclasses.dataclass(frozen=True, eq=False)
class _BrowserRowPaint:
    """The values on a composed browser row that its run state decides.

    TASK-33620.15.20. ``_compose_conversation_browser_row`` writes these onto
    the row's two buttons, and the tray's in-place patch compares the record
    of what was written with the paint the incoming row gives. Compare with
    ``same_visual``: ``Text`` equality ignores the glyph's colour.

    Attributes:
        row_tooltip: The row button's tooltip.
        menu_label: The action button's glyph, in the row's colour when no
            attention fact owns the slot.
        menu_class: The action button's attention class, or "".
        menu_tooltip: The action button's tooltip.
    """

    row_tooltip: Text | str
    menu_label: Text
    menu_class: str
    menu_tooltip: Text


@dataclasses.dataclass(frozen=True)
class _ComposedBrowserRow:
    """One browser row as compose built it.

    Attributes:
        path: ``(section index, group index or None, row index)`` of the row
            in the browser state.
        paint: The run-dependent values last written onto the row.
        row_button: The row's title button.
        menu_button: The row's action button.
    """

    path: tuple[int, int | None, int]
    paint: _BrowserRowPaint
    row_button: Button
    menu_button: Button


@dataclasses.dataclass
class _BrowserPaintRecord:
    """What a completed compose wrote that a run's start or end can change.

    Attributes:
        ascii_mode: The glyph mode the compose ran in; the paint depends on it.
        headers: Each composed header's path (``(section,)`` or
            ``(section, group)``) -> the marker it shows.
        rows: Every composed browser row, in compose order.
    """

    ascii_mode: bool
    headers: dict[tuple[int, ...], str] = dataclasses.field(default_factory=dict)
    rows: list[_ComposedBrowserRow] = dataclasses.field(default_factory=list)


def _browser_header_at(
    browser: ConsoleConversationBrowserState, path: tuple[int, ...]
) -> ConsoleConversationBrowserSection | ConsoleConversationBrowserGroup:
    section = browser.sections[path[0]]
    return section if len(path) == 1 else section.groups[path[1]]


def _browser_row_at(
    browser: ConsoleConversationBrowserState, path: tuple[int, int | None, int]
) -> ConsoleConversationBrowserRow:
    section_index, group_index, row_index = path
    section = browser.sections[section_index]
    rows = section.rows if group_index is None else section.groups[group_index].rows
    return rows[row_index]


def _write_button_label(button: Button, label: Text) -> None:
    """Show ``label`` on a mounted Button, even when only its style changed.

    Textual's reactive compares ``Content`` by text alone, so a plain
    ``button.label = label`` drops a colour-only change (a conversation's
    new colour on an unchanged glyph): TASK-36012's patch did, and the glyph
    kept its old colour until the next rebuild.

    Args:
        button: The mounted button.
        label: The label to show.
    """
    button.set_reactive(Button.label, button.validate_label(label))
    button.mutate_reactive(Button.label)


def _row_paint_writes(
    composed: _ComposedBrowserRow, paint: _BrowserRowPaint
) -> list[Callable[[], None]] | None:
    """Return the writes that make a composed row show ``paint``.

    The mounted buttons are checked against the record only when ``paint``
    differs from it. A row whose incoming paint equals the record is left as
    it is, even if its buttons drifted; the compose diff this replaced checked
    mounted values only on the nodes it changed, too.

    Args:
        composed: The row as compose (or the last patch) left it.
        paint: The values the incoming row data gives.

    Returns:
        The writes, empty when nothing differs; ``None`` when the row must be
        rebuilt instead: its buttons left the DOM or no longer show the
        recorded values (a row that drifted from its record is not patched),
        or the glyph would change inside a content-sized box.
    """
    was = composed.paint
    row_tooltip = not same_visual(paint.row_tooltip, was.row_tooltip)
    menu_label = not same_visual(paint.menu_label, was.menu_label)
    menu_class = paint.menu_class != was.menu_class
    menu_tooltip = not same_visual(paint.menu_tooltip, was.menu_tooltip)
    if not (row_tooltip or menu_label or menu_class or menu_tooltip):
        return []
    row_button, menu = composed.row_button, composed.menu_button
    if (
        row_button.parent is None
        or menu.parent is None
        or not same_visual(row_button.tooltip, was.row_tooltip)
        or not same_visual(menu.tooltip, was.menu_tooltip)
        or not same_visual(menu.label, menu.validate_label(was.menu_label))
        or (was.menu_class and not menu.has_class(was.menu_class))
    ):
        return None
    writes: list[Callable[[], None]] = []
    if row_tooltip:
        writes.append(partial(setattr, row_button, "tooltip", paint.row_tooltip))
    if menu_label:
        if not box_ignores_content(menu):
            return None
        writes.append(partial(_write_button_label, menu, paint.menu_label))
    if menu_class:
        if paint.menu_class and menu.has_class(paint.menu_class):
            return None
        swap = {was.menu_class: False, paint.menu_class: True}
        swap.pop("", None)
        writes.append(partial(menu.update_classes, swap))
    if menu_tooltip:
        writes.append(partial(setattr, menu, "tooltip", paint.menu_tooltip))
    return writes


def _conversation_row_render_height(
    name_line_count: int, subagent_count: int, progress_count: int = 0
) -> int:
    """Return the button height for a row: name lines + metadata line,
    plus a dedicated badge line when this conversation has historical
    sub-agent runs (see `format_console_conversation_row_label`)."""
    height = max(1, int(name_line_count)) + 1
    if subagent_count > 0:
        height += 1
    if progress_count > 0:
        height += 1
    return height


def format_console_conversation_row_label(
    title: str, *, subagent_count: int = 0, progress_count: int = 0
) -> str:
    """Return a markup-safe conversation-row label with an optional badge.

    The badge renders on its own trailing line rather than being appended to
    whatever line ``title`` already ends on. Conversation rows already pack a
    marker, a (possibly ellipsized) title, and a secondary detail line
    (workspace / status / age) whose combined length is unbounded -- if the
    badge shared that last line, a long secondary line could push the badge
    past the rail's rendered width and clip it (observed as a bare ``[1`` in
    the agent-runtime live gate; see task-226). Giving the badge its own
    short, fixed-length line decouples its visibility from how long the
    other lines happen to be.

    Args:
        title: Raw row label text (escaped before any markup is appended).
            May already contain newlines (e.g. a title line plus a secondary
            detail line); the badge is appended as one further line.
        subagent_count: Historical sub-agent run count for this conversation.
            When greater than zero, a dim ``[N Sub-Agents]`` badge is
            appended on its own line.

    Returns:
        Rich-markup text safe to render via ``Text.from_markup``.
    """
    base = _escape_markup(str(title))
    if subagent_count > 0:
        base += f"\n[dim]\\[{subagent_count} Sub-Agents][/dim]"
    if progress_count > 0:
        base += f"\nProgress: {progress_count}"
    return base


class ConsoleWorkspaceStatusPair(Horizontal):
    """Render workspace authority metadata as a structured status row.

    Attributes:
        label: User-facing row label.
        value: User-facing row value.
        label_id: Textual widget id for the label cell.
        value_id: Textual widget id for the value cell.
    """

    def __init__(
        self,
        label: str,
        value: str,
        *,
        label_id: str,
        value_id: str,
        label_width_floor: int = 13,
        **kwargs: Any,
    ) -> None:
        """Initialize the label/value status row.

        Args:
            label: User-facing row label.
            value: User-facing row value.
            label_id: Textual widget id for the label cell.
            value_id: Textual widget id for the value cell.
            label_width_floor: Minimum label-column width in terminal cells.
            **kwargs: Additional keyword arguments passed to ``Horizontal``.
        """
        super().__init__(classes="console-workspace-status-pair", **kwargs)
        self.label = label
        self.value = value
        self.label_id = label_id
        self.value_id = value_id
        self.label_width_floor = max(1, int(label_width_floor))
        self.remove_class(*(name for name in self.classes if name.startswith("h-")))
        self.set_styles(height=None)
        self.add_class("h-auto")
        self.styles.min_height = 1

    def compose(self) -> ComposeResult:
        """Render the row as queryable Textual widgets.

        Returns:
            ComposeResult containing the label and value widgets.
        """
        label_widget = Static(
            self.label,
            id=self.label_id,
            classes="console-workspace-status-label",
            markup=False,
        )
        # Keep one gutter cell after the label. Most status rows retain the
        # original 13-cell floor; a caller may lower it for a deliberately
        # concise label when the security-relevant value needs the extra cell.
        label_width = max(
            self.label_width_floor,
            min(17, cell_len(self.label) + 1),
        )
        label_widget.remove_class(
            *(name for name in label_widget.classes if name.startswith("w-"))
        )
        # ds-runtime: The field label text is measured in terminal cells within its width budget.
        label_widget.set_styles(width=label_width)
        label_widget.styles.min_width = label_width
        yield label_widget

        value_widget = Static(
            self.value,
            id=self.value_id,
            classes="console-workspace-status-value",
            markup=False,
        )
        value_widget.remove_class(
            *(name for name in value_widget.classes if name.startswith("w-"))
        )
        value_widget.set_styles(width=None)
        value_widget.add_class("w-fill")
        # Preserve the established 23-cell combined floor. Longer labels may
        # shrink the value to 6 cells and use the existing ellipsis + tooltip
        # behavior instead of widening the whole rail.
        value_widget.styles.min_width = max(6, 23 - label_width)
        # TASK-384: at narrow rail widths the value column shrinks to a few cells
        # and a value like "Default" word-wrapped into a "Def / aul / t" letter
        # stack. Truncate the whole token with an ellipsis on one line instead,
        # and keep the full value reachable on hover.
        value_widget.styles.text_wrap = "nowrap"
        value_widget.styles.text_overflow = "ellipsis"
        if self.value:
            # Tooltips render Rich markup (unlike the markup=False value above),
            # so escape the raw value or bracket tokens in a workspace name would
            # be interpreted/styled instead of shown literally (Qodo #821).
            value_widget.tooltip = _escape_markup(self.value)
        yield value_widget


_CONVERSATION_FILTER_ROW_ID = "console-workspace-conversation-search-row"
_CONVERSATION_FILTER_INPUT_ID = "console-workspace-conversation-search"
_CONVERSATION_FILTER_CLEAR_ID = "console-workspace-conversation-search-clear"
_WORKSPACE_SEARCH_ID = "console-workspace-search"


def _sync_kept_search(search: Input, query: str) -> None:
    """Show the state's query in a kept search box, unless it has focus.

    While the input has focus its text is the user's and is never written:
    a sync can be built before the latest keystrokes reached the screen, so
    its query may be behind what the field shows. Unfocused, it shows the
    state's (raw) query -- silently, since a `Changed` echo would read as an
    edit. A state built before the user's last key can shorten the text until
    the next sync restores it, so the caret goes back to the end each time.

    Args:
        search: The mounted search box the rebuild keeps.
        query: The raw query of the state being composed.
    """
    if not search.has_focus and search.value != query:
        with search.prevent(Input.Changed):
            search.value = query
        search.cursor_position = len(query)


def _sync_retained_filter_row(row: Widget, query: str) -> None:
    """Refresh a kept filter row from state without fighting the user's typing.

    The input follows `_sync_kept_search`; Clear's enabled state follows the
    field's own text.

    Args:
        row: The mounted filter row the rebuild keeps.
        query: The raw query of the state being composed.
    """
    try:
        search = row.query_one(f"#{_CONVERSATION_FILTER_INPUT_ID}", Input)
        clear = row.query_one(f"#{_CONVERSATION_FILTER_CLEAR_ID}", Button)
    except NoMatches:
        return
    _sync_kept_search(search, query)
    clear.disabled = not search.value.strip()


def _clear_conversation_filter_input(row: Widget) -> None:
    """Empty a kept filter input without posting a `Changed` for it.

    The rebuild never writes state into a kept input, so Clear must empty
    it here; the screen's Clear handler resets the search state itself, and
    a `Changed("")` echo would clear it a second time.

    Args:
        row: The filter row (or any ancestor of its input).
    """
    try:
        search = row.query_one(f"#{_CONVERSATION_FILTER_INPUT_ID}", Input)
    except NoMatches:
        return
    with search.prevent(Input.Changed):
        search.value = ""


class _KeepsSearchBox:
    """Rebuild the tray's children around its mounted search box (TASK-33622.6).

    The tray rebuilds every child on a sync that changes what it shows, and a
    rail search changes the rows on every debounced pass -- so it used to
    replace the 'Filter visible titles' input under the user's fingers. The
    replacement was seeded from state (lowercased, until the same task kept
    the raw text), focus went wherever Textual's reset sent it, and the
    restore that brought it back selected the text, so the next key replaced
    the query, landed on a button, or reached a screen binding ('y' opened
    Trace).

    A rebuild now removes every child except the mounted search box (the
    Conversations filter row with its Clear button, or since TASK-38010 the
    'Search workspaces' input), composes with that box offered back to
    ``compose`` (``_retained_search``), and mounts the new children around
    it. The input keeps its instance, value, cursor and focus; the state's
    query is never written into it while it has focus (see
    `_sync_kept_search`). Sits between ``RecomposeCaptureGuard`` and
    ``Vertical`` so the guard's mouse-capture release and focus keeping
    still wrap the rebuild.
    """

    #: The mounted search box the running rebuild keeps, else None. Read while
    #: composing; set only inside ``recompose``.
    _retained_search: Widget | None = None

    async def recompose(self) -> None:
        """Rebuild every child except a mounted search box, which stays put."""
        kept = self._search_to_keep()
        if kept is None:
            await super().recompose()  # type: ignore[misc]
            return
        tray: Any = self
        if not tray.is_attached or tray._pruning:
            return
        # The kept box stays laid out while the new children are not, so a
        # fit before the next layout would pin a short height (TASK-37160's
        # mechanism, made routine by this rebuild): make it wait.
        tray._fit_waits_for_layout = True
        async with tray.batch():
            doomed = [
                child
                for child in tray.children
                if child is not kept and not child.has_class("-textual-system")
            ]
            if doomed:
                await tray.remove_children(doomed)
            if not tray.is_attached:
                return
            self._retained_search = kept
            try:
                nodes = compose(tray)
            finally:
                self._retained_search = None
            index = next(
                (position for position, node in enumerate(nodes) if node is kept),
                None,
            )
            if index is None:
                # This state renders no search box.
                await kept.remove()
                await tray.mount_all(nodes)
                return
            if index:
                await tray.mount_all(nodes[:index], before=kept)
            if index + 1 < len(nodes):
                await tray.mount_all(nodes[index + 1 :], after=kept)

    def _recompose_kept_child(self) -> Widget | None:
        """Name the kept box to ``RecomposeCaptureGuard``'s focus prediction.

        Textual's reset lands on the kept search input when a focused row
        control is torn down; counted as removed, the guard missed that and
        left focus in the search box, where the next key started a search.
        """
        return self._search_to_keep()

    def _search_to_keep(self) -> Widget | None:
        """The tray's own mounted search box, when a rebuild can keep it.

        One child at most: the combined ``"all"`` tray keeps its filter row.
        """
        tray: Any = self
        for kept_id in (_CONVERSATION_FILTER_ROW_ID, _WORKSPACE_SEARCH_ID):
            for child in tray.children:
                if child.id == kept_id:
                    if child.is_attached and not child._pruning:
                        return child
                    return None
        return None


class ConsoleWorkspaceContextTray(RecomposeCaptureGuard, _KeepsSearchBox, Vertical):
    """Render workspace selection, conversation scope, and recovery copy."""

    #: TASK-33621.12: a state sync (e.g. the one that follows closing a row
    #: menu's Save .md… prompt) rebuilds every row; keep a focused row's
    #: control focused across that rebuild instead of letting Textual's reset
    #: strand it on a neighbour.
    RECOMPOSE_KEEPS_FOCUS = True

    #: (row id, row key) pairs for the grouped-browser rows the last COMPLETED
    #: `compose()` built, or None when `compose` has not finished for this
    #: instance (never started, or abandoned part-way). Only
    #: `_can_skip_recompose` reads it; None means "no proof, recompose".
    #: Class attribute so an instance that never composed still answers None.
    _composed_row_signature: tuple[tuple[str, str], ...] | None = None
    #: Live collector for the compose pass currently running, or None.
    _composing_row_signature: list[tuple[str, str]] | None = None
    #: Ordered ids of the FIXED (non-row) controls the last completed
    #: `compose()` built. The Sessions and Workspaces projections build no
    #: rows at all, so the row signature above is empty for them and proves
    #: nothing -- this is what carries their DOM evidence (task-15454 review
    #: round 1). Populated through `_record_composed_node`; the pin in
    #: `Tests/UI/test_console_workspace_tray_recompose_guard.py` reds if a
    #: control is ever added to those two projections without recording it.
    _composed_fixed_signature: tuple[str, ...] | None = None
    #: Live collector for the compose pass currently running, or None.
    _composing_fixed_signature: list[str] | None = None
    #: TASK-33620.15.20: the run-dependent values the last COMPLETED
    #: `compose()` wrote onto the browser rows and headers (kept current by
    #: `_patch_in_place`), or None when no compose has finished. Only the
    #: in-place patch reads it; None means "no record, rebuild".
    _composed_browser_paint: _BrowserPaintRecord | None = None
    #: Live collector for the compose pass currently running, or None.
    _composing_browser_paint: _BrowserPaintRecord | None = None
    #: TASK-33622.6: set when a rebuild kept the search box; the height fit
    #: waits for the screen's next layout (see `_fit_height_to_content`).
    _fit_waits_for_layout: bool = False

    class WorkspaceFilesRequested(Message):
        """Typed request to inspect one stable workspace without activation."""

        def __init__(
            self, workspace_id: str, *, expected_available: bool = False
        ) -> None:
            super().__init__()
            self.workspace_id = str(workspace_id or "").strip()
            self.expected_available = bool(expected_available)

    class Recomposed(Message):
        """Posted once any rebuild of the tray's children has finished.

        A rebuild (a width relabel, a state change, or any other recompose)
        discards the controls the screen mounted out-of-band (the
        transitional legacy "New conversation" alias). The screen listens
        for this message and re-applies them. Phase 8 round 2 finding 8: it
        used to be posted only for a relabel, and before that rebuild ran,
        so "New conversation" could vanish after setup or a Settings return.
        """

    def __init__(
        self,
        state: ConsoleWorkspaceContextState,
        *,
        show_heading: bool = True,
        content: Literal["all", "session", "workspace", "conversations"] = "all",
        **kwargs: Any,
    ) -> None:
        """Initialize a scoped Console workspace-context projection.

        Args:
            state: Shared workspace context snapshot rendered by the tray.
            show_heading: Whether the tray should render its own heading.
            content: Portion of the shared snapshot to render. ``all`` keeps
                the legacy combined layout; the other values render one peer
                rail section.
            **kwargs: Additional arguments forwarded to Textual's ``Vertical``.
        """
        super().__init__(**kwargs)
        # TASK-26836: `state` is a property. `_state_field_reads` is a live
        # set only while compose runs; `_composed_state_reads` is the frozen
        # record of which top-level fields the LAST completed compose read.
        self._state: Any = None
        self._state_field_reads: set[str] | None = None
        self._composed_state_reads: frozenset[str] | None = None
        self._composed_publication_state: Any = None
        self.state = state
        self.show_heading = show_heading
        self.content = content
        self._row_content_width = _FALLBACK_ROW_CONTENT_WIDTH
        self._row_owner_width = 0
        # False until the first real content-width measurement is adopted.
        # The first measurement always relabels (to replace the pre-measure
        # fallback budget); later ones apply the hysteresis threshold.
        self._row_width_measured = False
        self._height_fit_layout_signal: Any | None = None
        self._workspace_tree_context_data: Any | None = None
        self.remove_class(*(name for name in self.classes if name.startswith("h-")))
        self.set_styles(height=None)
        self.add_class("h-auto")
        self.styles.min_height = 0

    def on_mount(self) -> None:
        """Fit the tray to content after Textual has measured child widgets.

        Returns:
            None.
        """

        self.call_after_refresh(self._fit_height_to_content)

    def on_unmount(self) -> None:
        """Release a pending layout wake when the tray leaves its screen."""
        if self._height_fit_layout_signal is not None:
            self._height_fit_layout_signal.unsubscribe(self)
            self._height_fit_layout_signal = None

    def on_resize(self, event: Any) -> None:
        """Refit wrapped status rows when the rail width changes.

        Args:
            event: Textual resize event emitted for this tray.

        Returns:
            None.
        """

        self.call_after_refresh(self._fit_height_to_content)

    @property
    def state(self) -> Any:
        """The tray's display state; records field reads during compose."""
        reads = self._state_field_reads
        if reads is None or self._state is None:
            return self._state
        return ComposeReadView(self._state, reads)

    @state.setter
    def state(self, value: Any) -> None:
        self._state = value

    def sync_state(self, state: ConsoleWorkspaceContextState) -> None:
        """Refresh the mounted workspace context tray from new display state.

        Args:
            state: Latest workspace context display state.

        Returns:
            None.
        """
        # TASK-251 -- DEVIATION FROM THE BRIEF, documented in the task-251
        # report: the brief's Change 2 asked for the same
        # `if state == self.state: return` guard `ConsoleRunInspector` uses.
        # Measured against the real test suite, that guard broke click
        # targeting on grouped browser rows (workspace-conversation search
        # + resume flows) -- skipping `refresh(recompose=True)` also skips
        # rebuilding the row children, and this widget's own scroll/fit-pass
        # (`_schedule_recomposed_content_fit`) alone does not settle correct
        # on-screen regions for the (unrebuilt) existing children.
        #
        # TASK-15454 re-guards this, NARROWLY. The lesson from the revert is
        # that state equality alone is not evidence the DOM shows that
        # state: the tray can hold state X while its children say something
        # else, and the unconditional recompose was what healed that. So
        # `_can_skip_recompose` skips only when the mounted DOM is *proved*
        # to be the DOM this state produced -- see its docstring. Every case
        # the revert was about (fresh instance, unsettled/emptied children,
        # a recompose already latched) fails that proof and recomposes
        # exactly as before.
        if self._can_skip_recompose(state):
            # TASK-26836: adopt the state even when the DOM needs no rebuild
            # (the delta may live entirely in fields this tray never
            # renders); otherwise the same unread delta re-diffs forever and
            # the screen-side equality skip never re-arms.
            self.state = state
            return
        if self._patch_in_place(state):
            return
        self.state = state
        self.styles.min_height = 0
        scroll_parent = self._nearest_scroll_parent()
        parent_scroll_y = getattr(scroll_parent, "scroll_y", None)
        restore_scroll_y = int(parent_scroll_y) if parent_scroll_y is not None else None
        self.refresh(recompose=True)
        if self.is_mounted:
            self._schedule_recomposed_content_fit(restore_scroll_y=restore_scroll_y)

    def _patch_in_place(self, state: ConsoleWorkspaceContextState) -> bool:
        """Apply a delta that moves no box to the mounted rows, without a rebuild.

        TASK-36012. A send's start and end flip one row's "Running"
        attention: its action icon (a fixed-width slot), a colour class and
        two tooltips. The recompose that used to follow re-mounted every row,
        and each mount cost a whole-screen layout (plus the legacy alias
        re-mount and two section reconciles): three extra full reflows at a
        send's start, two at its end. The patch takes only a browser delta
        ``_browser_delta_may_patch`` admits, on a tray whose DOM is proved to
        show its current state (the same proof ``_can_skip_recompose``
        uses); anything else rebuilds as before.

        TASK-33620.15.20. It decides from the row data. Compose records the
        run-dependent values it wrote on each browser row
        (``_BrowserRowPaint``) and the marker each header shows, and the patch
        compares that record with what the incoming state gives. It used to
        compose the tray twice off the DOM and diff the two trees, which built
        and restyled every widget of both only to drop them (live, 21-34 ms
        of a send's first poll tick). A header whose marker changes would need
        new copy in a content-sized title, so that delta rebuilds, as it did
        under the compose diff.

        Args:
            state: The incoming display state.

        Returns:
            True when the mounted rows now show ``state``.
        """
        record = self._composed_browser_paint
        if (
            record is None
            or not getattr(self, "_console_workspace_context_synced", False)
            or self._composed_row_signature is None
            # Every row the signature proves mounted has a record entry.
            or len(record.rows) != len(self._composed_row_signature)
            or self._composed_fixed_signature is None
            or getattr(self, "_recompose_required", False)
            or self.recompose_in_flight
            or not self.is_mounted
            or not self.children
        ):
            return False
        if self._mounted_signatures(self._composed_fixed_signature) != (
            self._composed_row_signature,
            self._composed_fixed_signature,
        ):
            return False
        # Only a run-shaped browser delta can be patched. A delta that also
        # moves a field this tray does not render (the screen's out-of-band
        # alias reads `new_conversation_enabled`) keeps the rebuild that
        # re-syncs those controls.
        reads = self._composed_state_reads
        changed = {
            field.name
            for field in dataclasses.fields(state)
            if getattr(state, field.name) != getattr(self._state, field.name)
        }
        if (
            reads is None
            or "conversation_browser" not in reads
            or changed != {"conversation_browser"}
            or not _browser_delta_may_patch(
                self._state.conversation_browser, state.conversation_browser
            )
        ):
            return False
        writes = self._plan_browser_paint(
            record, self._state.conversation_browser, state.conversation_browser
        )
        if writes is None:
            return False
        for write in writes:
            write()
        self._state = state
        # What compose would publish for `state`: the rows now show it.
        self._composed_publication_state = state
        return True

    def _plan_browser_paint(
        self,
        record: _BrowserPaintRecord,
        shown: ConsoleConversationBrowserState,
        incoming: ConsoleConversationBrowserState,
    ) -> list[Callable[[], None]] | None:
        """Return the writes that make the composed browser show ``incoming``.

        Args:
            record: What the composed rows and headers show now.
            shown: The browser state they were composed (or patched) from.
            incoming: The browser state to show; ``_browser_delta_may_patch``
                has admitted the delta.

        Returns:
            The writes, the last of which updates ``record``; ``None`` when
            the tray must be rebuilt instead.
        """
        if record.ascii_mode != ascii_glyph_mode():
            return None
        writes: list[Callable[[], None]] = []
        rows = list(record.rows)
        try:
            for path, marker in record.headers.items():
                if _browser_header_marker(_browser_header_at(incoming, path)) != marker:
                    return None
            for index, composed in enumerate(record.rows):
                row = _browser_row_at(incoming, composed.path)
                if row == _browser_row_at(shown, composed.path):
                    continue
                paint = self._conversation_row_paint(row)
                plan = _row_paint_writes(composed, paint)
                if plan is None:
                    return None
                writes.extend(plan)
                rows[index] = dataclasses.replace(composed, paint=paint)
        except IndexError:
            return None
        writes.append(partial(setattr, record, "rows", rows))
        return writes

    async def wait_for_publication(self) -> bool:
        """Await refresh and the existing mounted-DOM proof, not state assignment.

        Returns:
            True once recomposition has settled; False if this tray detaches.
        """
        if not self.is_mounted or not self.is_attached:
            return False
        screen = self.screen
        while self.is_mounted and self.is_attached:
            refreshed = asyncio.get_running_loop().create_future()

            def complete_refresh(future: asyncio.Future[None] = refreshed) -> None:
                if not future.done():
                    future.set_result(None)

            # The screen owns the awaiting rename worker. A rail recompose
            # may retire this tray's message pump before refresh; enqueue on
            # the surviving screen, then refuse a detached tray below.
            if not screen.call_after_refresh(complete_refresh):
                return False
            await refreshed
            if self.has_current_publication():
                return True
        return False

    def has_current_publication(self) -> bool:
        """Check that this tray's current state is still present in the DOM."""
        composed = self._composed_publication_state
        reads = self._composed_state_reads
        return (
            self.is_mounted
            and self.is_attached
            and composed is not None
            and reads is not None
            and all(
                getattr(composed, name) == getattr(self._state, name) for name in reads
            )
            and self._can_skip_recompose(self.state)
        )

    async def recompose(self) -> None:
        """Rebuild, then say so: the screen re-applies its out-of-band controls.

        Not once the app has stopped running (TASK-39072.1). Textual starts
        no message pump for a widget mounted then, and such a widget never
        handles its prune, so the next rebuild could not remove it and
        raised ``DuplicateIds`` beside it. ``App.exit()`` and
        ``TldwCli._shutdown`` fence this already (``_exit`` makes
        ``is_attached`` False); an app stopped without them, as ``run_test``
        teardown does, prunes a top screen such as the archive receipt while
        the Console under it still runs its queued rebuilds.
        """
        if not self.app.is_running:
            return
        await super().recompose()
        if self.is_attached:
            self.post_message(self.Recomposed())

    def _can_skip_recompose(self, state: ConsoleWorkspaceContextState) -> bool:
        """Return True only when the mounted DOM already IS ``state``'s DOM.

        TASK-15454. This is deliberately not the value-equality guard the
        siblings use. The reverted TASK-251 guard failed because
        ``state == self.state`` answers "does the tray remember this state",
        not "is the tray *showing* it" -- and those two came apart (a fresh
        tray from a full-screen recompose, or one whose rows were superseded
        before they settled, remembers rows it is not displaying). Skipping
        there left the grouped-browser rows unbuilt and the click targets
        with them.

        So all six of these must hold before a recompose is skipped:

        1. The rail has pushed at least one state into THIS instance
           (``_console_workspace_context_synced``, set by
           ``ConsoleLeftRail.sync_workspace_context`` after each push, and
           dying with the widget). This is the same per-instance marker the
           screen-side skip already uses, and it is what preserves the
           TASK-344/349 one-time healing push for a fresh instance.
        2. ``compose`` has run to completion for this instance, so there is
           a recorded signature of the rows it built.
        3. No recompose is already latched (``_recompose_required``): the
           DOM is about to change, so it is not evidence of anything.
        4. The tray is mounted and has children at all.
        5. The state is value-equal.
        6. The DOM still matches what ``compose`` recorded building, on BOTH
           halves:
           - the grouped-browser rows, in order, by (row id, row key). That
             pair is exactly the identity Console click routing dispatches on
             (`on_button_pressed` matches the id prefix, then reads `row_key`/
             `conversation_id` off the button), so a match means every dynamic
             click target is present, in place, and pointing at the same
             conversation it did before;
           - the FIXED controls, in order, by id. Without this half the
             evidence would be vacuous for the Sessions and Workspaces
             projections, which build no rows: their row signature is empty
             and would trivially match anything, degenerating the guard back
             toward the reverted full-equality shape (task-15454 review round
             1). Now the Workspaces projection proves its Switch / New / RAG
             Scope buttons and their rows are still mounted, and the Sessions
             projection proves its status pair and summary line are.

        Nodes mounted into the tray from OUTSIDE ``compose`` are ignored
        rather than treated as drift: the screen mounts the transitional
        ``#console-new-workspace-conversation`` alias directly into the
        Conversations tray, and requiring exact DOM equality would make that
        tray permanently unskippable.

        Args:
            state: The incoming display state.

        Returns:
            True when recomposing would rebuild an identical DOM.
        """
        if not getattr(self, "_console_workspace_context_synced", False):
            return False
        composed_rows = self._composed_row_signature
        composed_fixed = self._composed_fixed_signature
        if composed_rows is None or composed_fixed is None:
            return False
        if getattr(self, "_recompose_required", False):
            return False
        if not self.is_mounted or not self.children:
            return False
        if state != self._state:
            # TASK-26836: not value-equal -- but a recompose is only owed if
            # a field the last completed compose actually READ changed. The
            # read set is recorded at compose time (see `compose`), so this
            # cannot go stale against compose edits; with no record, fall
            # back to recomposing, exactly as before.
            reads = self._composed_state_reads
            if reads is None:
                return False
            for field_info in dataclasses.fields(state):
                name = field_info.name
                if name in reads and getattr(state, name) != getattr(self._state, name):
                    return False
            # Only unrendered fields changed: the mounted DOM provably does
            # not depend on this delta. Fall through to the DOM signature
            # proof (condition 6) before skipping.
        mounted_rows, mounted_fixed = self._mounted_signatures(composed_fixed)
        return mounted_rows == composed_rows and mounted_fixed == composed_fixed

    def _mounted_signatures(
        self,
        expected_fixed_ids: tuple[str, ...],
    ) -> tuple[tuple[tuple[str, str], ...], tuple[str, ...]]:
        """Read both DOM signatures out of the live tree in one walk.

        Read from the live DOM rather than from state, so it can contradict
        what the tray believes -- which is the whole point (see
        ``_can_skip_recompose``).

        Args:
            expected_fixed_ids: The fixed-control ids ``compose`` recorded.
                Only these are collected, so an out-of-band mount elsewhere
                in the tray never registers as drift.

        Returns:
            ``(row signature, fixed-id signature)``, each in DOM order.
        """
        wanted = set(expected_fixed_ids)
        rows: list[tuple[str, str]] = []
        fixed: list[str] = []
        for node in self.query("*"):
            node_id = str(getattr(node, "id", "") or "")
            if node.has_class("console-workspace-conversation-row"):
                rows.append((node_id, str(getattr(node, "row_key", "") or "")))
            elif node_id in wanted:
                fixed.append(node_id)
        return tuple(rows), tuple(fixed)

    def _record_composed_node(self, widget: Any) -> Any:
        """Record one fixed (non-row) control built by the running compose pass.

        Returns ``widget`` so a call site stays a single expression
        (``yield self._record_composed_node(Button(...))``). A no-op outside
        a compose pass, and for a widget with no id.

        Args:
            widget: The freshly built control.

        Returns:
            ``widget``, unchanged.
        """
        collector = self._composing_fixed_signature
        if collector is None:
            return widget
        widget_id = str(getattr(widget, "id", "") or "")
        if widget_id:
            collector.append(widget_id)
        return widget

    def _nearest_scroll_parent(self) -> Any | None:
        """Return the nearest ancestor that owns vertical scrolling.

        Returns:
            Scrollable ancestor widget, or ``None`` when unavailable.
        """

        for ancestor in self.ancestors:
            if getattr(ancestor, "id", None) == "console-left-rail-body":
                return ancestor
        for ancestor in self.ancestors:
            if getattr(ancestor, "max_scroll_y", 0) > 0 and callable(
                getattr(ancestor, "scroll_to", None)
            ):
                return ancestor
        return None

    def _schedule_recomposed_content_fit(
        self,
        *,
        restore_scroll_y: int | None = None,
    ) -> None:
        """Schedule a single fit pass after recomposing tray content.

        TASK-1191: this used to fan out into two `call_later` hops plus a
        0.01s scroll-restore timer on every sync, theorized (commit
        1115fa624) as compensating for recompose settling child layout over
        "more than one message turn" in scrolled rails. TASK-1142 investigated
        that theory twice (looking for a click-eating race) and could not
        reproduce it under 15 rapid sync cycles. What TASK-1142 round 1/2
        *did* find, twice, was an actual bug in this area: the grouped
        browser's own auto-height ESTIMATE
        (`_conversation_browser_list_height`) undercounting wrapped
        empty-copy/row lines, silently clipping later siblings out of the
        tray's box. That is a height-computation bug, not a layout-timing
        one, and it is now fixed with wrap-aware, budget-based estimators
        (`_empty_copy_line_count`, `_marker_prefixed_name_lines`) so the
        conversation list's height is set explicitly at compose time
        (`_compose_conversation_browser`) rather than discovered from
        settled geometry.
        `call_after_refresh` -- the same primitive `on_mount`/`on_resize`
        already use for this exact job -- defers the callback until Textual
        has processed the pending refresh (recompose + layout), so
        `virtual_region` is current when `_fit_height_to_content` reads it.
        See `_fit_height_to_content`'s own docstring for why that single
        read is trustworthy (not just deferred-until-current). One deferred
        pass is sufficient; a second pass is still scheduled by
        `_maybe_relabel_for_width` itself, but only on the rare occasions a
        relabel is actually needed (first real width measurement, or a
        multi-cell width change) -- not unconditionally on every sync.

        Args:
            restore_scroll_y: Parent rail scroll offset to restore after fitting.

        Returns:
            None.
        """

        def fit_and_restore_scroll() -> None:
            self._fit_height_to_content()
            self._restore_parent_scroll(restore_scroll_y)

        self.call_after_refresh(fit_and_restore_scroll)

    def _restore_parent_scroll(self, scroll_y: int | None) -> None:
        """Restore the parent rail scroll position after a deferred fit pass.

        Args:
            scroll_y: Parent rail scroll offset to restore.

        Returns:
            None.
        """

        if scroll_y is None:
            return
        scroll_parent = self._nearest_scroll_parent()
        scroll_to = getattr(scroll_parent, "scroll_to", None)
        if callable(scroll_to):
            scroll_to(y=max(0, scroll_y), animate=False)

    def _should_relabel_at_width(self, measured: int) -> bool:
        """Return whether a measured content width warrants a rewrap recompose.

        The first measurement always relabels, replacing the pre-measurement
        fallback budget. Afterwards a change is honored only when it moves at
        least ``_RELABEL_MIN_WIDTH_DELTA`` cells, so a one-cell scrollbar
        toggle (from rows being added or removed) neither races a concurrent
        state-change recompose nor oscillates the relabel.

        Args:
            measured: Freshly measured content-region width in cells.

        Returns:
            True when the tray should recompose to rewrap at ``measured``.
        """
        if not self._row_width_measured:
            return measured != self._row_content_width
        return abs(measured - self._row_content_width) >= _RELABEL_MIN_WIDTH_DELTA

    def _maybe_relabel_for_width(self) -> bool:
        """Rewrap row labels when the measured content width has changed.

        The check lives in the fit pass rather than ``on_resize`` because the
        tray's frame variant (solid <-> none) changes the *content* width
        without changing the outer size, so no resize event fires for it.
        ``_should_relabel_at_width`` is what prevents recompose feedback loops:
        steady-state passes and one-cell scrollbar-toggle flaps are free, so a
        section collapse (which toggles the scrollbar) never spawns a recompose
        that would race its own state-change recompose. Returns True when a
        relabel recompose was scheduled (the caller should skip fitting; the
        scheduled passes re-fit after the recompose).
        """
        region = getattr(self, "content_region", None)
        if region is None or region.width <= 0:
            return False
        measured = int(region.width)
        should_relabel = self._should_relabel_at_width(measured)
        scroll_parent = self._nearest_scroll_parent()
        owner_region = getattr(scroll_parent, "content_region", None)
        owner_width = max(
            0,
            int(getattr(owner_region, "width", 0) or getattr(self.region, "width", 0)),
        )
        prior_owner_width = self._row_owner_width
        owner_width_changed = bool(
            prior_owner_width and owner_width != prior_owner_width
        )
        self._row_owner_width = owner_width
        # Showing/mounting a child can make Textual settle this tray's frame
        # and content region two cells narrower without changing the owning
        # rail viewport. That is not new wrapping space and recomposing for it
        # would discard out-of-band controls. A real two-cell resize changes
        # the owner width too and must retain the established relabel contract.
        if (
            self._row_width_measured
            and should_relabel
            and not owner_width_changed
            and abs(measured - self._row_content_width) == _RELABEL_MIN_WIDTH_DELTA
        ):
            should_relabel = False
        # Latch on the first *real* measurement regardless of whether it
        # relabels: when the measured width coincides with the fallback the
        # decision is a no-op, but the tray has still been measured, so a
        # later one-cell change must be treated as a scrollbar flap (hysteresis
        # branch), not as another first measurement.
        self._row_width_measured = True
        if not should_relabel:
            return False
        self._row_content_width = measured
        scroll_parent = self._nearest_scroll_parent()
        parent_scroll_y = getattr(scroll_parent, "scroll_y", None)
        restore_scroll_y = int(parent_scroll_y) if parent_scroll_y is not None else None
        self.refresh(recompose=True)
        if self.is_mounted:
            self._schedule_recomposed_content_fit(restore_scroll_y=restore_scroll_y)
        return True

    def _fit_height_to_content(self) -> None:
        """Expose the full tray content height to the parent scroll container.

        TASK-1191: called from a single deferred `call_after_refresh` pass
        (see `_schedule_recomposed_content_fit`), not several. One pass is
        trustworthy here, not merely convenient, for two independent
        reasons:

        1. Every child's height is either resolved synchronously within
           Textual's own layout pass or set explicitly before it. The
           grouped conversation list's height is computed up front from
           state at compose time (`_conversation_browser_list_height`,
           wrap-aware since TASK-1142) rather than discovered from settled
           geometry. The remaining top-level children -- free-text
           `Static`s like `console-workspace-recovery` / `recovery_copy`
           included -- are still plain WRAPPING Statics with no explicit
           height, but Textual resolves a `Static`'s wrapped auto-height
           synchronously as part of arranging its parent, in the same
           layout pass `call_after_refresh` waits for; it is not a
           multi-turn process for any of them. Nothing here is
           fixed-height; the point is that "wrapped" and "settles over
           several message turns" are not the same claim, and only the
           first is true.
        2. `#console-left-rail-body`'s CSS pins `scrollbar-gutter: stable`
           (see that rule's own comment) specifically so this tray's
           content width -- and therefore every wrapped child's line
           count -- cannot shift out from under an already-scheduled fit
           pass just because a row was added/removed and the scrollbar
           toggled. Do not remove that CSS without re-auditing this
           single-pass assumption.
        3. TASK-2154.3: when a fit pass lands mid-recompose (its own relabel
           pass just rebuilt the children), every child's virtual height
           still reads 0, so the loop below computes a 1-row "content"
           height. Latching that shrunk the tray to one row until the next
           unrelated fit pass -- observed deterministically at a 30-col
           rail (the left rail's new TASK-2154.3 minimum) as the Details
           section overlapping the conversation list. With two or more
           children a settled layout ALWAYS yields a bottom of at least 2
           (the tray composes four or more children unconditionally), so a
           bottom of exactly 1 means "not laid out yet": wait for the
           owning screen's next layout instead of latching. A retained
           tray below another destination can keep its old positive
           region while recomposed children have no layout. Refresh
           callbacks run on the active screen, so recursively requesting
           one would spin until the owning screen becomes visible again.

        Returns:
            None.
        """

        region = getattr(self, "region", None)
        if region is None or region.height <= 0:
            return

        if self._maybe_relabel_for_width():
            return

        if self._fit_waits_for_layout:
            # TASK-33622.6: a rebuild kept the (laid-out) search box, so the
            # check below cannot tell that the new children are not laid
            # out yet; wait for the layout instead of pinning a short tray.
            if self.recompose_in_flight or any(
                child.display and child.virtual_region.height <= 0
                for child in self.children
            ):
                self._fit_after_screen_layout()
                return
            # TASK-49220: that layout has already run, and no other may follow
            # (a section reopened after a rebuild while it was collapsed).
            self._fit_waits_for_layout = False
            self.call_after_refresh(self._request_owning_section_reconcile)

        browser_unlaid = (
            self.content in {"all", "conversations"}
            and self._state.conversation_browser is not None
        )
        content_top = 0
        content_bottom = 1
        for child in self.children:
            if not getattr(child, "display", True):
                continue
            child_virtual = getattr(child, "virtual_region", None)
            if child_virtual is None or child_virtual.height <= 0:
                continue
            if child.id == "console-workspace-conversations":
                browser_unlaid = False
            content_bottom = max(
                content_bottom,
                child_virtual.y + child_virtual.height,
            )

        if browser_unlaid or (content_bottom == 1 and len(self.children) > 1):
            self._fit_waits_for_layout = browser_unlaid
            self._fit_after_screen_layout()
            return

        target_height = max(1, content_bottom - content_top)
        # When the tray is nested inside a collapsible left-rail section body,
        # size to natural content only. Stretching to the shared scroll parent
        # would push sibling sections (Context/Model/Details) out of the rail
        # viewport.
        if not self._is_inside_rail_section_body():
            scroll_parent = self._nearest_scroll_parent()
            parent_region = getattr(scroll_parent, "region", None)
            if parent_region is not None and parent_region.height > 0:
                target_height = max(target_height, int(parent_region.height))

        if int(region.height) != target_height:
            self.remove_class(*(name for name in self.classes if name.startswith("h-")))
            # ds-runtime: The rail region is measured to retain its viewport height during reflow.
            self.set_styles(height=target_height)

    def _fit_after_screen_layout(self) -> None:
        """Retry the fit once this screen lays out children (coalesced)."""
        if self.is_mounted and self.display and self._height_fit_layout_signal is None:
            signal = self.screen.screen_layout_refresh_signal
            signal.subscribe(self, self._fit_height_after_layout, immediate=True)
            self._height_fit_layout_signal = signal

    def _fit_height_after_layout(self, screen: Any) -> None:
        """Retry once after the owning screen supplies fresh child geometry."""
        screen.screen_layout_refresh_signal.unsubscribe(self)
        self._height_fit_layout_signal = None
        # A layout after a kept-box rebuild finished has laid out its new
        # children (TASK-33622.6).
        settled_rebuild = self._fit_waits_for_layout and not self.recompose_in_flight
        if settled_rebuild:
            self._fit_waits_for_layout = False
        self.call_after_refresh(self._fit_height_to_content)
        if settled_rebuild:
            # The owning section measured this tray while only the kept box
            # was laid out; nothing else re-measures it once the tray settles.
            self.call_after_refresh(self._request_owning_section_reconcile)

    def _request_owning_section_reconcile(self) -> None:
        """Ask the bounded rail section holding this tray to re-measure it.

        Matched by type: the section's own scroll viewport sits between it
        and the tray and carries a ``console-bounded-section-…`` id too.
        """
        for ancestor in self.ancestors:
            if isinstance(ancestor, ConsoleBoundedSection):
                ancestor.request_reconcile()
                return

    def _is_inside_rail_section_body(self) -> bool:
        """Return whether this tray is nested in a collapsible rail section body.

        Returns:
            True when an ancestor carries the ``console-rail-section-body``
            class, meaning the tray shares the left-rail scroll container with
            sibling sections and must not stretch to fill it.
        """

        for ancestor in self.ancestors:
            has_class = getattr(ancestor, "has_class", None)
            if callable(has_class) and has_class("console-rail-section-body"):
                return True
        return False

    @staticmethod
    def _static(text: str, *, id: str, classes: str = "") -> Static:
        """Create a plain Static widget with markup disabled.

        Args:
            text: Text to display.
            id: Textual widget id.
            classes: Optional CSS classes.

        Returns:
            Static widget configured for plain text.
        """
        return Static(str(text), id=id, classes=classes, markup=False)

    @staticmethod
    def _conversation_button(
        text: str,
        *,
        id: str,
        conversation_id: str,
        tooltip_label: str | None = None,
        run_marker: str = "",
        selected: bool = False,
        subagent_count: int = 0,
        progress_count: int = 0,
        name_line_count: int = 1,
    ) -> Button:
        # Escaped-then-markup rendering round-trips plain text unchanged while
        # letting `format_console_conversation_row_label` safely append a dim
        # "[N Sub-Agents]" badge when this conversation has historical runs.
        label = format_console_conversation_row_label(
            text, subagent_count=subagent_count, progress_count=progress_count
        )
        button = Button(
            Text.from_markup(label),
            id=id,
            classes="console-workspace-conversation-row",
            compact=True,
        )
        if progress_count:
            # Names and metadata are already wrapped/truncated to explicit lines.
            # A second Textual wrap can otherwise push the progress badge below
            # the row's allocated height at narrow rail widths.
            button.styles.text_wrap = "nowrap"
            button.styles.text_overflow = "ellipsis"
        button.conversation_id = conversation_id
        fallback_tooltip = text.splitlines()[0].strip() if text else text
        # TASK-1233 AC#1 (review round 1): `_marker_aware_tooltip` escapes
        # the whole "Switch to <tooltip_label or fallback_tooltip>" sentence
        # exactly once (both branches -- neither is pre-escaped here) and
        # appends the marker meaning + trailing period. See its docstring
        # for why per-fragment escaping at the call site missed a literal
        # "[" in a bracket-wrapped status badge; pre-escaping either branch
        # here too would double-escape it instead.
        button.tooltip = _marker_aware_tooltip(
            f"Switch to {tooltip_label or fallback_tooltip}"
            + (
                f" · {progress_count} queued progress reports" if progress_count else ""
            ),
            run_marker,
        )
        button.set_class(selected, "console-workspace-conversation-row-selected")
        # TASK-31429: the fleet glyph's state also colours the row text; the
        # `-selected` rule is ordered after these in the stylesheet so a
        # selected row keeps the active hue.
        state_class = _ROW_STATE_CLASS_BY_GLYPH.get(str(run_marker or "").strip())
        if state_class:
            button.add_class(state_class)
        row_height = _conversation_row_render_height(
            name_line_count, subagent_count, progress_count
        )
        button.remove_class(*(name for name in button.classes if name.startswith("h-")))
        # ds-runtime: Wrapped conversation names and live progress determine each browser row height.
        button.set_styles(height=row_height)
        button.styles.min_height = row_height
        return button

    @staticmethod
    def _conversation_appearance_button(
        row: ConsoleConversationBrowserRow,
        index: int,
        *,
        row_height: int,
    ) -> Button:
        """Build the leftmost icon control for one browser row (task-31207).

        Shows the conversation's custom icon (colored via Rich markup) or a
        dim placeholder when unset; in ASCII-glyph mode a fixed substitute
        stands in for both, since arbitrary user emoji cannot map to ASCII.
        Mirrors the star control: same height math, same identity attributes
        for the press handler, disabled for rows with no persisted
        conversation to carry metadata.
        """
        icon = str(row.icon or "")
        color = str(row.color or "")
        if ascii_glyph_mode():
            glyph = GLYPH_APPEARANCE_ASCII_SET if icon else GLYPH_APPEARANCE_ASCII_UNSET
        elif icon:
            glyph = icon
        else:
            glyph = resolve_glyph(GLYPH_APPEARANCE_PLACEHOLDER)
        label = _escape_markup(glyph)
        # The color tints the glyph only — never the title button — so the
        # row's selected/broken CSS states keep their meaning.
        label = f"[{color}]{label}[/]" if color else f"[dim]{label}[/]"
        conversation_id = str(row.conversation_id or "").strip()
        button = Button(
            Text.from_markup(label),
            id=f"console-conversation-appearance-{index}",
            classes="console-workspace-action console-conversation-appearance",
            compact=True,
            disabled=not conversation_id,
        )
        button.remove_class(*(name for name in button.classes if name.startswith("h-")))
        # ds-runtime: Wrapped conversation names and live progress determine each browser row height.
        button.set_styles(height=row_height)
        button.styles.min_height = row_height
        # Compact Button supplies one cell of internal line padding per
        # side, leaving two cells for a wide icon in the four-cell box.
        button.remove_class(*(name for name in button.classes if name.startswith("w-")))
        button.set_styles(width=None)
        button.add_class("w-4")
        button.styles.min_width = 4
        button.styles.max_width = 4
        button.add_class("console-conversation-appearance-spacing")
        button.styles.text_align = "center"
        button.tooltip = f"Change icon and color for {_escape_markup(row.title or 'this conversation')}."
        button.row_key = row.row_key
        button.conversation_id = row.conversation_id
        button.conversation_title = row.title
        button.icon = icon
        button.color = color
        return button

    @staticmethod
    def _conversation_browser_rows_height(
        rows: tuple[ConsoleConversationBrowserRow, ...],
        budget: int,
    ) -> int:
        """Total height for a row sequence: per-row button height (from the
        same wrap the labels use, so the two cannot disagree) plus margin."""
        return sum(
            1
            + bool(row.subagent_count)
            + bool(row.progress_count)
            + bool(_conversation_activity_text(row))
            for row in rows
        )

    @staticmethod
    def _empty_copy_line_count(text: str, budget: int) -> int:
        """Return the rendered line count for an empty-copy Static at
        ``budget`` cells wide.

        TASK-1142 round 1 review: ``_conversation_browser_list_height`` used
        to assume every empty-copy line ("No starred conversations." etc.)
        always renders as exactly one row. Unlike a row title, this Static
        is NOT reduced by ``_BROWSER_ROW_CHROME_WIDTH`` (there is no star
        column beside it), so at the tray's real content width it can (and
        does) wrap to two lines while the flat-constant heuristic still
        counted one. That single missing row silently undercounted the
        `#console-workspace-conversations` container's explicit height,
        clipping whatever composed after it -- including a LATER section's
        entire header, caret and all -- out of the tray's own visible
        bounds. Confirmed via a coordinate-honest repro: after a real click
        collapsed "Chats", "Chats"'s own re-expand caret vanished from the
        rendered pane entirely (not just off in a click-miss sense -- not
        painted at all), because "No starred conversations." and "No
        workspace conversations." both silently wrapped to two lines above
        it.

        TASK-1142 round-2 review (Qodo, PR #1050): the first fix here called
        ``wrap_console_conversation_title``, which hard-caps at two lines
        and ellipsizes -- correct for a row title, but an empty-copy
        ``Static`` wraps with no such cap. Any empty-copy string that
        legitimately needs 3+ lines would silently undercount again through
        that capped helper. Now uses ``wrap_console_plain_text_uncapped``
        instead, which is the same per-line word-wrap rule with the cap
        removed -- see its docstring for why a dedicated helper (rather
        than reusing the row-title one) is required.
        """
        return max(
            _CONVERSATION_BROWSER_EMPTY_COPY_HEIGHT,
            len(wrap_console_plain_text_uncapped(text, budget)),
        )

    @staticmethod
    def _conversation_browser_list_height(
        browser: ConsoleConversationBrowserState,
        row_title_budget: int,
        empty_copy_budget: int,
    ) -> int:
        """Return the full content height for the grouped browser rows.

        Args:
            browser: The grouped browser state being measured.
            row_title_budget: Wrap budget for row titles (reduced for the
                star column, matches ``_browser_title_budget()``).
            empty_copy_budget: Wrap budget for empty-copy lines, which span
                the tray's full row width with no star-column reduction
                (matches ``_row_content_width``) -- see
                ``_empty_copy_line_count`` for why this must differ from
                ``row_title_budget``.
        """
        height = 0
        for section in browser.sections:
            height += _CONVERSATION_BROWSER_HEADER_HEIGHT
            if section.collapsed:
                continue
            if section.groups:
                for group in section.groups:
                    height += _CONVERSATION_BROWSER_HEADER_HEIGHT
                    if group.collapsed:
                        continue
                    if group.rows:
                        height += ConsoleWorkspaceContextTray._conversation_browser_rows_height(
                            group.rows, row_title_budget
                        )
                    elif group.empty_copy:
                        height += ConsoleWorkspaceContextTray._empty_copy_line_count(
                            group.empty_copy, empty_copy_budget
                        )
                continue
            if section.rows:
                height += ConsoleWorkspaceContextTray._conversation_browser_rows_height(
                    section.rows, row_title_budget
                )
                # TASK-18924: each date divider is a one-line dim Static
                # ("Today"/"Yesterday"/"This week"/"Older" — labels far
                # shorter than any rail width, so never wrapped), adding
                # exactly one row of height. Dividers exist only on an
                # expanded section with visible rows — exactly this branch.
                height += len(section.date_dividers)
            elif section.empty_copy:
                height += ConsoleWorkspaceContextTray._empty_copy_line_count(
                    section.empty_copy, empty_copy_budget
                )
        return max(_CONVERSATION_BROWSER_EMPTY_COPY_HEIGHT, height)

    def compose(self) -> ComposeResult:
        """Compose this tray's projection of the shared workspace snapshot.

        One tray class serves several rail sections; ``self.content`` selects
        which projection is built, so this yields a different subtree in each
        case. ``"all"`` is the combined form used outside the split rail.

        Returns:
            The heading (when ``show_heading``), the workspace-context rows,
            and the grouped conversation browser -- each included only when
            ``content`` selects it. Since TASK-23199 the conversations
            projection also carries the active-chat summary, which the
            retired Sessions projection used to own.
        """
        # TASK-15454: record the row signature of THIS pass so
        # `_can_skip_recompose` can later check the mounted DOM against what
        # was actually built, not against what `self.state` claims. The
        # signature is published only after the generator runs to the end --
        # a pass abandoned part-way (Textual closing the generator) leaves it
        # None, which forbids skipping.
        collected: list[tuple[str, str]] = []
        collected_fixed: list[str] = []
        state_reads: set[str] = set()
        # TASK-33620.15.20: what the in-place patch compares, published (like
        # the signatures) only when the pass completes.
        browser_paint = _BrowserPaintRecord(ascii_mode=ascii_glyph_mode())
        publication_state = self._state
        self._composing_row_signature = collected
        self._composing_fixed_signature = collected_fixed
        self._composing_browser_paint = browser_paint
        self._composed_row_signature = None
        self._composed_fixed_signature = None
        self._composed_browser_paint = None
        self._state_field_reads = state_reads
        self._composed_state_reads = None
        try:
            if self.show_heading:
                yield self._record_composed_node(
                    self._static(
                        self.state.heading,
                        id="console-workspace-context-title",
                        classes="destination-section",
                    )
                )

            if self.content in {"all", "workspace"}:
                yield from self._compose_workspace_context()

            if self.content in {"all", "session"}:
                yield from self._compose_session_context(
                    show_selected_summary=self.content == "session"
                )

            # TASK-26836: read the browser state only when this content mode
            # renders it -- the read set drives the recompose guard, and an
            # unconditional read here made the workspaces tray rebuild for
            # every browser delta (the probe-observed wasted batch).
            browser = (
                self.state.conversation_browser
                if self.content in {"all", "conversations"}
                else None
            )
            if browser is not None:
                yield from self._compose_conversation_browser(
                    browser,
                    show_heading=self.content == "all",
                    # TASK-23199 folded the Sessions section into this one.
                    # The active-chat summary was the only thing Sessions
                    # rendered, so it moves here rather than being dropped:
                    # it carries "<title> - <workspace>", which the grouped
                    # rows below cannot show for the selected chat alone.
                    show_selected_summary=self.content in {"all", "conversations"},
                )
        finally:
            self._composing_row_signature = None
            self._composing_fixed_signature = None
            self._composing_browser_paint = None
            self._state_field_reads = None
        self._composed_row_signature = tuple(collected)
        self._composed_fixed_signature = tuple(collected_fixed)
        self._composed_browser_paint = browser_paint
        self._composed_state_reads = frozenset(state_reads)
        self._composed_publication_state = publication_state

    def _compose_workspace_context(self) -> ComposeResult:
        """Render active workspace identity and workspace-scoped actions.

        TASK-15454 review round 1: every id-carrying control built here goes
        through ``_record_composed_node``, because this projection
        (``#console-workspaces-context``) builds no grouped-browser rows and
        would otherwise contribute NO DOM evidence to ``_can_skip_recompose``.
        Anything added here must be recorded too -- pinned by
        ``test_the_fixed_projections_record_every_control_they_build``, which
        reds on an unrecorded control rather than letting the guard quietly
        lose its evidence. (``ConsoleWorkspaceStatusPair`` composes its own
        label/value Statics; that subtree is its business, not this
        signature's.)
        """

        workspace_value = self.state.workspace_name or self._workspace_selector_label()
        yield self._record_composed_node(
            ConsoleWorkspaceStatusPair(
                "Workspace",
                workspace_value,
                label_id="console-active-workspace-label",
                value_id="console-active-workspace-value",
                id="console-active-workspace",
            )
        )

        with self._record_composed_node(
            Horizontal(
                id="console-workspace-action-row",
                classes="console-workspace-action-row",
            )
        ):
            switch_button = Button(
                "Switch",
                id="console-change-workspace",
                classes="console-workspace-action",
                compact=True,
                disabled=not self.state.change_workspace_enabled,
            )
            switch_button.styles.min_width = 5
            switch_button.remove_class(
                *(name for name in switch_button.classes if name.startswith("w-"))
            )
            switch_button.set_styles(width=None)
            switch_button.add_class("w-auto")
            # TASK-2154.3 (LY-06): the block reason used to render as an
            # always-on Static under the buttons, so "Add another workspace
            # before switching." read as an error before the user had
            # expressed any intent. The reason now lives on the disabled
            # button's tooltip -- visible exactly when the user reaches for
            # the control it justifies (Textual renders tooltips for
            # disabled widgets). Genuine workspace-service failures still
            # surface proactively through `recovery_copy` below.
            if (
                not self.state.change_workspace_enabled
                and self.state.change_workspace_recovery
            ):
                switch_button.tooltip = self.state.change_workspace_recovery
            yield self._record_composed_node(switch_button)
            new_button = Button(
                "New",
                id="console-new-workspace",
                classes="console-workspace-action",
                compact=True,
                disabled=not self.state.new_workspace_enabled,
            )
            new_button.styles.min_width = 5
            new_button.remove_class(
                *(name for name in new_button.classes if name.startswith("w-"))
            )
            new_button.set_styles(width=None)
            new_button.add_class("w-auto")
            yield self._record_composed_node(new_button)
            scope_button = Button(
                "RAG",
                id="console-workspace-rag-scope-open",
                classes="console-workspace-action",
                compact=True,
                disabled=not self.state.rag_scope_enabled,
            )
            scope_button.styles.min_width = 5
            scope_button.remove_class(
                *(name for name in scope_button.classes if name.startswith("w-"))
            )
            scope_button.set_styles(width=None)
            scope_button.add_class("w-auto")
            scope_button.tooltip = "RAG Scope: narrow retrieval to this workspace"
            yield self._record_composed_node(scope_button)
        # TASK-25712: the contextual Star/Unstar button and its
        # selection-context line are retired. The tree's chat rows now open
        # the shared conversation action menu (Favourite lives there), and
        # workspace rows open the workspace action menu -- the same
        # one-asterisk-per-row pattern the grouped browser adopted in
        # TASK-23200. The ``s`` star-toggle binding on the tree remains.

        # This is deliberately its own row: the primary workspace action row
        # is geometry constrained and cannot safely absorb another control.
        # Keep it adjacent to the primary actions so keyboard traversal reaches
        # Show Files before the workspace search/status controls.
        with self._record_composed_node(
            Horizontal(
                id="console-workspace-files-row",
                classes="console-workspace-action-row",
            )
        ):
            files_button = Button(
                "Show Files",
                id="console-workspace-files-open",
                classes="console-workspace-action",
                compact=True,
            )
            files_button.workspace_id = self.state.workspace_id
            files_button.workspace_files_expected_available = bool(
                self.state.workspace_files_available
            )
            files_button.tooltip = (
                "Show files for this workspace"
                if self.state.workspace_files_available
                else "No local folders are attached. Add one in Settings."
            )
            yield self._record_composed_node(files_button)

        workspace_search = self._retained_search
        if workspace_search is not None and workspace_search.id == _WORKSPACE_SEARCH_ID:
            # TASK-38010: a rebuild keeps the mounted input, a top-level child.
            _sync_kept_search(workspace_search, self.state.workspace_query)
        else:
            workspace_search = ConsoleBrowserSearchInput(
                initial_value=self.state.workspace_query,
                placeholder="Search workspaces",
                id=_WORKSPACE_SEARCH_ID,
                classes="console-workspace-search",
                # TASK-38010: focus coming back must not select the text, or
                # the next key replaces the whole query.
                select_on_focus=False,
            )
        yield self._record_composed_node(workspace_search)
        if self.state.workspace_loading:
            yield self._record_composed_node(
                self._static(
                    "Searching…",
                    id="console-workspace-search-status",
                    classes="console-workspace-recovery",
                )
            )
        elif self.state.workspace_error:
            yield self._record_composed_node(
                self._static(
                    self.state.workspace_error,
                    id="console-workspace-search-status",
                    classes="console-workspace-recovery",
                )
            )
            if self.state.workspace_retry_available:
                yield self._record_composed_node(
                    Button(
                        "Retry",
                        id="console-workspace-search-retry",
                        classes="console-workspace-action",
                        compact=True,
                    )
                )

        if self.state.recovery_copy:
            yield self._record_composed_node(
                self._static(
                    self.state.recovery_copy,
                    id="console-workspace-recovery",
                    classes="console-workspace-recovery",
                )
            )

    def sync_workspace_tree_context(self, data: Any | None) -> bool:
        """Record the Tree cursor row; the star seam is retired (TASK-25712).

        The contextual Star/Unstar button this used to drive is gone -- chat
        rows open the shared conversation action menu and workspace rows the
        workspace action menu. The cursor truth is still recorded because
        width relabels rebuild the tray and nothing else owns it. Always
        returns False: no visibility can change any more, and the rail's
        reconcile decision reads that as "nothing to refit".
        """

        self._workspace_tree_context_data = data
        return False

    def _reconcile_workspace_action_owners(self) -> None:
        """Re-fit the bounded owner's local geometry after the action-row fit.

        TASK-22203: this used to also request the rail-wide allocation
        reconcile (``console-left-rail``), so every workspace<->conversation
        cursor crossing ran the full 7-section, ~45-``query_one`` rail
        measure (measured: 45 rail ``query_one`` + 1 allocation pass + 8
        section reconciles per arrow key). The action row's one-row flip only
        needs the owning bounded section to re-fit its fixed chrome against
        its existing allocation, so the request is SCOPED — the bounded
        section runs the same reconcile but skips the demand-change
        escalation into the allocator. Genuine content changes still escalate
        through the ordinary (unscoped) reconcile requests issued by state
        pushes and resizes. The known, bounded trade: while the rail has
        spare space, the section keeps its current allocation until the next
        genuine allocation trigger instead of growing by the flipped row.
        """

        for ancestor in self.ancestors:
            if getattr(ancestor, "id", None) == "console-bounded-section-workspace":
                request_scoped = getattr(ancestor, "request_scoped_reconcile", None)
                if callable(request_scoped):
                    request_scoped()
                    return
                request_reconcile = getattr(ancestor, "request_reconcile", None)
                if callable(request_reconcile):
                    request_reconcile()
                return

    def _compose_session_context(
        self,
        *,
        show_selected_summary: bool,
    ) -> ComposeResult:
        """Render the active session identity without workspace controls.

        TASK-15454 review round 1: like ``_compose_workspace_context``, this
        projection (``#console-session-context``) builds no grouped-browser
        rows, so every id-carrying control it builds is recorded through
        ``_record_composed_node`` to give ``_can_skip_recompose`` real DOM
        evidence. See that method's docstring for the pin that enforces it.
        """

        # TASK-23199: a "Conversation" status pair stood here and was not
        # worth its row in EITHER state. `scope_label` is derived from a
        # PERSISTED conversation id, so an unsaved native session rendered
        # "Conversation  None" directly above that same chat's name -- true,
        # but it reads as a contradiction -- while a saved one rendered
        # "Conversation  This conversation", a tautology. The useful fact,
        # which chat is active, is on the selected-summary row below, which
        # now also carries the durable id as its hover detail.

        if show_selected_summary:
            browser = self.state.conversation_browser
            selected_summary = browser.selected_summary if browser is not None else ""
            active_row = self._static(
                selected_summary or "No active session.",
                id="console-workspace-selected-conversation",
                classes=(
                    "console-workspace-selected-conversation "
                    "console-session-selected-conversation"
                    + _selected_conversation_active_class(selected_summary)
                ),
            )
            if self.state.scope_detail:
                # Inherited from the retired scope pair: the raw durable id
                # stays a hover detail rather than occupying a rail row.
                active_row.tooltip = f"Conversation id: {self.state.scope_detail}"
            yield self._record_composed_node(active_row)

    def _compose_conversation_browser(
        self,
        browser: ConsoleConversationBrowserState,
        *,
        show_heading: bool = True,
        show_selected_summary: bool = True,
    ) -> ComposeResult:
        """Render the grouped all-workspaces conversation browser."""

        if show_heading:
            with Horizontal(
                id="console-workspace-conversations-header",
                classes="console-rail-header console-workspace-conversations-header",
            ):
                title = self._static(
                    "Conversations",
                    id="console-workspace-conversations-title",
                    classes="console-rail-section-title",
                )
                title.remove_class(
                    *(name for name in title.classes if name.startswith("w-"))
                )
                title.set_styles(width=None)
                title.add_class("w-fill")
                yield title
        for label, button_id in (
            ("Archive this chat", "console-archive-chat"),
            ("Archived chats", "console-open-archive"),
            ("Search all chats…", "console-search-all"),
        ):
            action = Button(
                label, id=button_id, compact=True, classes="console-workspace-action"
            )
            action.remove_class(
                *(name for name in action.classes if name.startswith("w-"))
            )
            action.set_styles(width=None)
            action.add_class("w-full")
            yield action
        if show_selected_summary:
            yield self._static(
                browser.selected_summary or "No active conversation.",
                id="console-workspace-selected-conversation",
                classes="console-workspace-selected-conversation"
                + _selected_conversation_active_class(browser.selected_summary),
            )
        retained_row = self._retained_search
        if retained_row is not None and retained_row.id == _CONVERSATION_FILTER_ROW_ID:
            # TASK-33622.6: a rebuild keeps the mounted filter row (see
            # `_KeepsSearchBox`). It must stay a top-level child: the rebuild
            # mounts the other children around it.
            _sync_retained_filter_row(retained_row, str(browser.query or ""))
            yield retained_row
        else:
            with Horizontal(
                id=_CONVERSATION_FILTER_ROW_ID,
                classes="console-workspace-conversation-search-row",
            ):
                search_input = ConsoleBrowserSearchInput(
                    initial_value=browser.query,
                    placeholder="Filter visible titles",
                    id=_CONVERSATION_FILTER_INPUT_ID,
                    classes="console-workspace-conversation-search",
                    # TASK-33622.6: a programmatic refocus (a search's
                    # results landing) must not select the text, or the
                    # next key replaces the whole query.
                    select_on_focus=False,
                )
                search_input.remove_class(
                    *(name for name in search_input.classes if name.startswith("w-"))
                )
                search_input.set_styles(width=None)
                search_input.add_class("w-fill")
                yield search_input
                clear_button = Button(
                    "Clear",
                    id=_CONVERSATION_FILTER_CLEAR_ID,
                    classes=(
                        "console-workspace-action "
                        "console-workspace-conversation-search-clear"
                    ),
                    compact=True,
                    disabled=not bool(str(browser.query or "").strip()),
                )
                clear_button.tooltip = "Clear conversation search"
                yield clear_button
        if browser.status_copy:
            yield self._static(
                browser.status_copy,
                id="console-workspace-conversation-search-status",
                classes="console-workspace-empty-copy",
            )
        if browser.error_copy:
            yield self._static(
                browser.error_copy,
                id="console-workspace-conversation-search-error",
                classes="console-workspace-recovery",
            )

        row_index = 0
        conversation_list = Vertical(id="console-workspace-conversations")
        conversation_list.remove_class(
            *(name for name in conversation_list.classes if name.startswith("h-"))
        )
        # ds-runtime: Visible conversation rows and measured title width determine the list height.
        conversation_list.set_styles(
            height=self._conversation_browser_list_height(
                browser,
                self._browser_title_budget(),
                self._row_content_width,
            )
        )
        conversation_list.styles.min_height = 0
        with conversation_list:
            for section_index, section in enumerate(browser.sections):
                yield from self._compose_conversation_browser_section_header(
                    section, path=(section_index,)
                )
                if section.collapsed:
                    continue
                if section.groups:
                    for group_index, group in enumerate(section.groups):
                        yield from self._compose_conversation_browser_group_header(
                            group,
                            group_index,
                            path=(section_index, group_index),
                        )
                        if group.collapsed:
                            continue
                        if group.rows:
                            for offset, row in enumerate(group.rows):
                                yield from self._compose_conversation_browser_row(
                                    row,
                                    row_index,
                                    marks_available=browser.marks_available,
                                    path=(section_index, group_index, offset),
                                )
                                row_index += 1
                        elif group.empty_copy:
                            yield self._static(
                                group.empty_copy,
                                id=(
                                    "console-conversation-browser-group-empty-"
                                    f"{group_index}"
                                ),
                                classes="console-workspace-empty-copy",
                            )
                    if not section.groups and section.empty_copy:
                        yield self._static(
                            section.empty_copy,
                            id=(
                                "console-conversation-browser-"
                                f"{section.section_id}-empty"
                            ),
                            classes="console-workspace-empty-copy",
                        )
                    continue
                if section.rows:
                    # Flat sections have no workspace group header. The Starred
                    # section pins conversations from multiple workspaces, so the
                    # workspace is the differentiator that keeps same-titled rows
                    # distinguishable; the all-global Chats section does not need
                    # it (Qodo #812).
                    show_workspace = section.section_id == "starred"
                    # TASK-18924: date dividers render before the visible row
                    # at each recorded index. Recorded through
                    # `_record_composed_node` so the recompose guard sees a
                    # divider move (a row aging across a date boundary) as a
                    # structural change instead of skipping it as a no-op.
                    divider_labels = dict(section.date_dividers)
                    for index, row in enumerate(section.rows):
                        divider_label = divider_labels.get(index)
                        if divider_label is not None:
                            yield self._record_composed_node(
                                self._static(
                                    divider_label,
                                    id=(
                                        "console-conversation-browser-divider-"
                                        f"{section.section_id}-{index}"
                                    ),
                                    classes=(
                                        "console-workspace-empty-copy "
                                        "console-conversation-browser-date-divider"
                                    ),
                                )
                            )
                        yield from self._compose_conversation_browser_row(
                            row,
                            row_index,
                            marks_available=browser.marks_available,
                            show_workspace=show_workspace,
                            path=(section_index, None, index),
                        )
                        row_index += 1
                elif section.empty_copy:
                    yield self._static(
                        section.empty_copy,
                        id=f"console-conversation-browser-{section.section_id}-empty",
                        classes="console-workspace-empty-copy",
                    )

    def _compose_conversation_browser_section_header(
        self,
        section: ConsoleConversationBrowserSection,
        *,
        path: tuple[int, ...],
    ) -> ComposeResult:
        """Render one grouped browser section header.

        TASK-912 AC#1: collapsing a top-level section (Starred/Workspaces/
        Chats) hides every row -- and every workspace group -- beneath it,
        so any fleet run-marker glyph among them is otherwise invisible.
        When collapsed AND `section.run_marker` is non-empty (the
        most-urgent glyph across the section's full pre-cap contents,
        computed in `conversation_browser_state`), it is appended to the
        header label -- same plain-string threading and `markup=False`
        Static the group-header marker already uses.

        TASK-912 review fix round 1: an expanded flat section (Starred/
        Chats -- `"workspaces"` never carries its own `rows`, so this is
        always empty there) is subject to the identical per-section row cap
        as a workspace group, and shows every row's own marker just like an
        expanded group does -- UNLESS the section's row count exceeds the
        cap, in which case `section.capped_run_marker` (the most-urgent
        glyph among only the hidden overflow rows) is borrowed onto the
        header instead, mirroring `_compose_conversation_browser_group_
        header` exactly. A visible marked row within the cap needs no
        header echo, which is exactly what `capped_run_marker` excludes.

        ``path`` (``(section index,)``) records the shown marker for the
        in-place patch (TASK-33620.15.20).
        """

        header_marker = self._record_browser_header(path, section)
        label = f"{section.label} {header_marker}" if header_marker else section.label
        with Horizontal(classes="console-conversation-browser-section-header"):
            title = self._static(
                label,
                id=f"console-conversation-browser-{section.section_id}-title",
                classes="console-conversation-browser-section-title",
            )
            yield title
            toggle = Button(
                resolve_glyph(GLYPH_COLLAPSED if section.collapsed else GLYPH_EXPANDED),
                id=f"console-conversation-browser-section-toggle-{section.section_id}",
                classes=(
                    "console-workspace-action console-workspace-conversations-toggle"
                ),
                compact=True,
            )
            toggle.group_id = f"section:{section.section_id}"
            # TASK-1233 AC#1: decode whichever aggregate marker the header
            # itself is currently showing (same collapsed/capped split as
            # the label above) rather than inventing a new tooltip surface.
            action_verb = "Expand" if section.collapsed else "Collapse"
            toggle.tooltip = _marker_aware_tooltip(
                f"{action_verb} {section.label}", header_marker
            )
            yield toggle

    def _compose_conversation_browser_group_header(
        self,
        group: ConsoleConversationBrowserGroup,
        index: int,
        *,
        path: tuple[int, ...],
    ) -> ComposeResult:
        """Render one workspace group header.

        PA-T8 review fix round 1 (IMPORTANT 2): a collapsed group hides its
        rows entirely, so any fleet run-marker glyph on those rows is
        otherwise invisible -- defeating "which workspace's agents are busy
        is visible at a glance" for exactly the user who collapsed the
        group. When collapsed AND at least one hidden row carries a marker,
        the single most-urgent glyph (``group.run_marker``, precomputed in
        ``conversation_browser_state._build_workspace_groups``) is appended
        to the header label, same plain-string threading the row label
        prefix already uses (this Static renders with ``markup=False``, so
        no separate escaping step applies here either). An expanded group
        already shows every row's own marker, so its header stays
        unchanged -- UNLESS the group's row count exceeds
        `CONSOLE_CONVERSATION_BROWSER_GROUP_ROW_LIMIT`: a marked row pushed
        past that cap is hidden despite the group being expanded, so
        `group.capped_run_marker` (the most-urgent glyph among only the
        hidden overflow rows, TASK-912 AC#2) is borrowed onto the header in
        that case instead. A visible marked row within the cap needs no
        header echo, which is exactly what `capped_run_marker` excludes.

        ``path`` (``(section index, group index)``) records the shown marker
        for the in-place patch (TASK-33620.15.20).
        """

        header_marker = self._record_browser_header(path, group)
        with Horizontal(classes="console-conversation-browser-group-header"):
            label = f"{group.label} {header_marker}" if header_marker else group.label
            title = self._static(
                label,
                id=f"console-conversation-browser-group-title-{index}",
                classes="console-conversation-browser-group-title",
            )
            yield title
            toggle = Button(
                resolve_glyph(GLYPH_COLLAPSED if group.collapsed else GLYPH_EXPANDED),
                id=f"console-conversation-browser-group-toggle-{index}",
                classes=(
                    "console-workspace-action console-workspace-conversations-toggle"
                ),
                compact=True,
            )
            toggle.group_id = group.group_id
            toggle.remove_class(
                *(name for name in toggle.classes if name.startswith("w-"))
            )
            toggle.set_styles(width=None)
            toggle.add_class("w-3")
            toggle.styles.min_width = 3
            toggle.styles.max_width = 3
            # TASK-1233 AC#1: same collapsed/capped aggregate-marker split
            # as the label above, decoded into the already-existing toggle
            # tooltip rather than a new tooltip surface.
            action_verb = "Expand" if group.collapsed else "Collapse"
            toggle.tooltip = _marker_aware_tooltip(
                f"{action_verb} {group.label}", header_marker
            )
            yield toggle

    def on_button_pressed(self, event: Button.Pressed) -> None:
        """Translate the active workspace's Show Files control into a typed intent."""
        button_id = str(event.button.id or "")
        if button_id == _CONVERSATION_FILTER_CLEAR_ID:
            # TASK-33622.6: not stopped -- the screen resets the search state.
            _clear_conversation_filter_input(self)
            return
        if button_id != "console-workspace-files-open":
            return
        event.stop()
        workspace_id = str(
            getattr(event.button, "workspace_id", "") or DEFAULT_WORKSPACE_ID
        ).strip()
        self.post_message(
            self.WorkspaceFilesRequested(
                workspace_id,
                expected_available=bool(
                    getattr(event.button, "workspace_files_expected_available", False)
                ),
            )
        )

    def _compose_conversation_browser_row(
        self,
        row: ConsoleConversationBrowserRow,
        index: int,
        *,
        marks_available: bool,
        path: tuple[int, int | None, int],
        show_workspace: bool = False,
    ) -> ComposeResult:
        """Render one grouped browser row plus its local star control.

        ``show_workspace`` carries the owning workspace into the subtitle for rows
        rendered without a workspace group header (the cross-workspace Starred
        section), where it is the disambiguator (Qodo #812).

        Every value the row's run state decides comes from
        ``_conversation_row_paint``; ``path`` (where the row lives in the
        browser state) records them for the in-place patch
        (TASK-33620.15.20).
        """

        with Horizontal(classes="console-conversation-browser-row-line"):
            budget = self._browser_title_budget()
            title = self._conversation_title(row.title)
            prefix = ("* " if ascii_glyph_mode() else "★ ") if row.starred else ""
            name = prefix + conversation_title_cells(title, budget - cell_len(prefix))
            activity = _conversation_activity_text(row)
            text = name + (
                "\n" + conversation_title_cells(activity, budget) if activity else ""
            )
            paint = self._conversation_row_paint(row)
            row_button = self._conversation_button(
                text,
                id=f"console-workspace-conversation-{index}",
                conversation_id=row.conversation_id or row.row_key,
                tooltip_label=title,
                selected=row.selected,
                subagent_count=row.subagent_count,
                progress_count=row.progress_count,
            )
            row_button.add_class("console-conversation-compact-row")
            # ds-runtime: content-dependent row height (base row plus activity, subagent, and progress indicator rows; resting size and spacing are CSS tokens)
            row_button.styles.height = (
                1 + bool(activity) + bool(row.subagent_count) + bool(row.progress_count)
            )
            row_button.styles.min_height = None
            row_button.tooltip = paint.row_tooltip
            row_button.row_key = row.row_key
            # Qodo #2932: the id is positional; a rebuild that reorders the
            # list must hand focus to this chat's row, not to its old slot.
            if row.row_key:
                row_button.focus_identity = f"conversation-row:{row.row_key}"
            # TASK-15454: this pair is the row's click identity; `compose`
            # publishes the collected sequence once it finishes.
            if self._composing_row_signature is not None:
                self._composing_row_signature.append(
                    (str(row_button.id or ""), str(row.row_key or ""))
                )
            row_button.native_session_id = row.native_session_id
            row_button.scope_type = row.scope_type
            row_button.workspace_id = row.workspace_id
            row_button.remove_class(
                *(name for name in row_button.classes if name.startswith("w-"))
            )
            row_button.set_styles(width=None)
            row_button.add_class("w-fill")
            row_button.styles.min_width = 0
            if not row.openable:
                # TASK-717: a prior open proved this record is missing; the
                # row must stop presenting as an openable conversation.
                # Its tooltip says so (`_conversation_row_paint`).
                row_button.disabled = True
                row_button.add_class("console-workspace-conversation-row-broken")
            yield row_button

            menu_button = Button(
                paint.menu_label,
                id=f"console-conversation-actions-{index}",
                classes="console-workspace-action console-conversation-actions "
                + paint.menu_class,
                compact=True,
            )
            menu_button.remove_class(
                *(name for name in menu_button.classes if name.startswith("h-"))
            )
            menu_button.set_styles(height=None)
            menu_button.add_class("h-1")
            menu_button.styles.min_height = 1
            # Textual line padding is not expressible in TCSS. Preserve all
            # nine label cells in the fixed ASCII attention target.
            menu_button.styles.line_pad = 0
            menu_button.set_class(ascii_glyph_mode(), "conversation-actions-ascii")
            menu_button.tooltip = paint.menu_tooltip
            menu_button.row_key = row.row_key
            if row.row_key:
                menu_button.focus_identity = f"conversation-actions:{row.row_key}"
            menu_button.conversation_id = row.conversation_id
            # PR #2262 review: Copy-as-markdown reads open native sessions
            # live; the asterisk needs the same identity the row button
            # carries, or unsaved rows gate Copy as empty.
            menu_button.native_session_id = row.native_session_id
            menu_button.starred = row.starred
            menu_button.marks_available = marks_available
            menu_button.conversation_title = row.title
            menu_button.manual_unread = row.manual_unread
            record = self._composing_browser_paint
            if record is not None:
                record.rows.append(
                    _ComposedBrowserRow(path, paint, row_button, menu_button)
                )
            yield menu_button

    @classmethod
    def _conversation_row_paint(
        cls, row: ConsoleConversationBrowserRow
    ) -> _BrowserRowPaint:
        """Return the values one browser row's run state decides.

        The single source for them: compose writes exactly these, and the
        in-place patch compares two of them (TASK-33620.15.20), so a run's
        start or end is decided from the row data alone.

        Args:
            row: The browser row's display data.

        Returns:
            The row's tooltip and its action button's glyph, attention class
            and tooltip.
        """
        title = cls._conversation_title(row.title)
        presentation = present_conversation_attention(
            row.attention, custom_icon=row.icon, ascii_mode=ascii_glyph_mode()
        )
        if row.openable:
            row_tooltip: Text | str = Text(
                " · ".join(
                    part
                    for part in (
                        title,
                        cls._conversation_status(row.status),
                        row.updated_label,
                        presentation.summary,
                        "m: conversation actions",
                    )
                    if part
                )
            )
        else:
            # TASK-717: a prior open proved this record is missing.
            row_tooltip = "This conversation's record is missing and cannot be opened."
        return _BrowserRowPaint(
            row_tooltip=row_tooltip,
            menu_label=Text(
                presentation.icon, style=row.color if not row.attention else ""
            ),
            menu_class=presentation.css_class,
            menu_tooltip=Text(
                f"{title} · {presentation.summary or 'Conversation'} — conversation actions"
            ),
        )

    def _record_browser_header(
        self,
        path: tuple[int, ...],
        header: ConsoleConversationBrowserSection | ConsoleConversationBrowserGroup,
    ) -> str:
        """Return the marker a header shows, recording it for the patch.

        Args:
            path: ``(section,)`` or ``(section, group)`` in the browser state.
            header: The section or group being composed.

        Returns:
            ``_browser_header_marker(header)``.
        """
        marker = _browser_header_marker(header)
        record = self._composing_browser_paint
        if record is not None:
            record.headers[path] = marker
        return marker

    def _workspace_selector_label(self) -> str:
        """Return the visible active-workspace selector affordance."""
        workspace_label = self.state.workspace_label
        if workspace_label.startswith("Workspace: "):
            workspace_label = workspace_label.removeprefix("Workspace: ").strip()
        return workspace_label

    @staticmethod
    def _conversation_title(title: str) -> str:
        """Return a readable conversation label."""
        return (
            sanitize_character_display_label(
                title,
                max_characters=1_000,
            )
            or _UNTITLED_CONVERSATION
        )

    def _browser_title_budget(self) -> int:
        """Cells available to grouped-browser row text."""
        return max(
            0,
            self._row_content_width
            - conversation_action_width(ascii_mode=ascii_glyph_mode())
            - 2,
        )

    @staticmethod
    def _conversation_status(status: str) -> str:
        """Return a short user-facing conversation status badge."""
        normalized = str(status or "").strip().lower()
        if not normalized:
            return ""
        return _STATUS_LABELS.get(normalized, normalized.replace("-", " "))

    @staticmethod
    def _conversation_detail_status(status: str) -> str:
        """Return second-line row metadata for row disambiguation.

        TASK-356: delegates to the shared vocabulary so the rail and the
        Ctrl+K switcher never disagree on the same conversation's state.
        """
        return console_conversation_status_detail(status)

    @staticmethod
    def _conversation_row_secondary(
        detail: str,
        updated_label: str,
        *,
        workspace_label: str = "",
    ) -> str:
        """Compress the row's second line to just its differentiator.

        TASK-374: the subtitle used to read ``<workspace> - saved chat - <age>``
        on every row, so only the age differed and half the section's vertical
        space carried no information. For a row under a workspace group header the
        workspace is redundant and ``saved chat`` is the common default -- so keep
        the age always and the state only when it is a non-default differentiator.

        ``workspace_label`` is supplied only for rows rendered WITHOUT a workspace
        group header -- the cross-workspace ``Starred`` section -- where the
        workspace is itself the differentiator that keeps same-titled
        conversations from different workspaces distinguishable (Qodo #812).

        Args:
            detail: The friendly state label from ``_conversation_detail_status``.
            updated_label: The compact relative age (e.g. ``2d``).
            workspace_label: The owning workspace, included as the leading
                differentiator only for header-less sections; omitted otherwise.

        Returns:
            The age alone for a default saved grouped row, ``<workspace> - <age>``
            for a starred cross-workspace row, ``<state> - <age>`` when the state
            differentiates, or ``""`` when nothing is present.
        """
        parts = [
            part
            for part in (
                workspace_label,
                detail
                if detail and detail != CONSOLE_DEFAULT_CONVERSATION_DETAIL
                else "",
                updated_label,
            )
            if str(part or "").strip()
        ]
        return " - ".join(parts)
