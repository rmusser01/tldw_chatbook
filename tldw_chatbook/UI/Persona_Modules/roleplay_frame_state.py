"""Pure state for the Roleplay destination frame (spec sections 1.3 and 5.11).

The Roleplay screen gathers inputs and pushes the views computed here into its
widgets. Everything in this module is a plain value or a pure function: no
Textual import, no widget query, no I/O, so every rule is unit-tested without
mounting a screen. Later frame slices extend it (rail state, the work-session
reducer, the keyboard projection); slice B1 brings the one-row header.

Untrusted text (spec R33). Item names and server labels arrive raw. They are
measured and cut as PLAIN text with resolved glyphs, then escaped only on the
way into a markup-on surface: the shared header's status chip and the
footer's Enter chip get ``escape_markup``. The fitted item label and the
chips render literal ``Content`` and are never escaped (a backslash would
paint).
"""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Literal, Protocol, get_args

from rich.cells import cell_len

from tldw_chatbook.UI.Persona_Modules.roleplay_list_window_state import (
    _ELLIPSIS,
    _SEPARATOR,
    DELETE_MODAL_MAX_NAMES,
    ITEM_KINDS,
    KIND_FOR_MODE,
    MODE_FOR_KIND,
    NAME_TAIL_CELLS,
    NEW_BLANK_FOR_MODE,
    PORTRAIT_NEEDS_LOCAL,
    SCENT_MAX_CELLS,
    SERVER_CHARACTERS_READ_ONLY,
    SNIPPET_MAX_CELLS,
    TAG_MAX_CELLS,
    TWO_LINE_MAX_ITEMS,
    TWO_LINE_MIN_WIDTH,
    UNMEASURED_WIDTH,
    DeleteModalCopy,
    ItemPrompt,
    MarksBarView,
    NewChoice,
    _one_line,
    build_item_prompt,
    character_scent,
    delete_modal_copy,
    deleted_toast,
    dictionary_scent,
    ellipsize_cells,
    gutter_mark_columns,
    hidden_mark_count,
    import_landed_toast,
    import_landing,
    imported_toast,
    item_density,
    item_gutter,
    items_border_title,
    loaded_position,
    lore_scent,
    marks_bar_view,
    middle_ellipsize_cells,
    new_chooser_options,
    persona_scent,
    plural,
    relative_age,
    turned_off_toast,
)
from tldw_chatbook.UI.Persona_Modules.roleplay_list_window_state import (
    _LOADED_GLYPH as _LOADED_GLYPH,  # noqa: PLC0414 -- preserve the original import seam.
)
from tldw_chatbook.UI.Persona_Modules.roleplay_list_window_state import (
    _MARK_GLYPH as _MARK_GLYPH,  # noqa: PLC0414 -- preserve the original import seam.
)
from tldw_chatbook.UI.Persona_Modules.roleplay_list_window_state import (
    ListAnchor as ListAnchor,
)
from tldw_chatbook.UI.Persona_Modules.roleplay_list_window_state import (
    ListFence as ListFence,
)
from tldw_chatbook.UI.Persona_Modules.roleplay_list_window_state import (
    ListWindowRequest as ListWindowRequest,
)
from tldw_chatbook.UI.Persona_Modules.roleplay_list_window_state import (
    ListWindowState as ListWindowState,
)
from tldw_chatbook.UI.Persona_Modules.roleplay_list_window_state import (
    WindowIntent as WindowIntent,
)
from tldw_chatbook.UI.Persona_Modules.roleplay_list_window_state import (
    new_option_ids as new_option_ids,
)
from tldw_chatbook.UI.Persona_Modules.roleplay_list_window_state import (
    same_list as same_list,
)
from tldw_chatbook.UI.Persona_Modules.roleplay_list_window_state import (
    window_wants_more as window_wants_more,
)
from tldw_chatbook.UI.Navigation.shortcut_context import ShortcutAction, ShortcutContext
from tldw_chatbook.UI.Workbench.workbench_state import WorkbenchHeaderState
from tldw_chatbook.Utils.input_validation import escape_markup
from tldw_chatbook.Widgets.glyph_fallback import resolve_glyph
from tldw_chatbook.Widgets.Persona_Widgets.personas_state import MODE_LABELS

#: The destination's one public name (F-034: it matches the nav label).
HEADER_TITLE = "Roleplay"

#: Cells the inline header spends around its parts. They mirror
#: ``css/features/_roleplay.tcss``; ``Tests/UI/test_roleplay_header.py`` pins
#: them against the mounted widgets' computed styles, so a CSS edit that
#: forgets these fails there instead of clipping the status chip.
HEADER_PADDING_CELLS = 2  # #personas-header: padding 0 1
KIND_GAP_CELLS = 2  # the kind subtitle: margin-left $ds-space-2
ITEM_GAP_CELLS = 1  # #personas-header-item: margin-left $ds-space-1
CHIP_CHROME_CELLS = 3  # each chip: margin-left 1 + padding 0 1
STATUS_CHROME_CELLS = 3  # the status chip: margin-left 1 + padding 0 1

#: Below this many columns the unsaved chip takes its short form (spec 1.3).
UNSAVED_SHORT_BELOW_COLUMNS = 100
UNSAVED_CHIP = "Unsaved changes"
UNSAVED_CHIP_SHORT = "Unsaved"
#: A server label longer than this is cut (with the resolved ellipsis).
SERVER_LABEL_MAX_CELLS = 32
#: Degrade steps when the chips and the status do not fit (spec 1.3):
#: 0 full forms; 1 the status drops the server label; 2 the blocked chip
#: drops "Settings"; 3 the status reads just "Server".
LAST_DEGRADE_STEP = 3

#: Roleplay's destination classes for the shared adaptive pane shell, in
#: ``AdaptivePaneClasses`` field order (shell, nav, items, work, grip). Each
#: carries a Roleplay split prefix, so the shell rules in
#: ``css/features/_roleplay.tcss`` stay lazy (spec 2.12 item 2). Plain strings,
#: so this module stays free of Textual; frame slice B7 mounts the shell with
#: ``AdaptivePaneClasses(*ROLEPLAY_PANE_CLASS_NAMES)``.
ROLEPLAY_PANE_CLASS_NAMES: tuple[str, str, str, str, str] = (
    "roleplay-shell",
    "roleplay-nav",
    "roleplay-items",
    "roleplay-shell-work",
    "roleplay-shell-grip",
)

_GO = "›"

#: One-line "what this kind is" copy: the purpose line under the header and
#: the mode chips' tooltips, until frame slice B6's rail glosses replace both
#: (spec G8). Moved verbatim from ``personas_screen.py`` in B1.
MODE_DESCRIPTORS: dict[str, str] = {
    "characters": "Characters — who the AI plays.",
    # F-034: the descriptor teaches the genre convention (characters = who
    # the AI plays, personas = who YOU play) instead of the vague "assistant
    # profiles" - without reviving the retired human-identity framing.
    "personas": "Personas — who you play in the chat.",
    "prompts": "Prompts — moving to the Library.",
    "dictionaries": "Dictionaries — text find/replace rules.",
    "lore": "Lore — world facts injected on keywords.",
}


class DraftSnapshotLike(Protocol):
    """The one property of ``RoleplayDraftSnapshot`` the predicate reads.

    A Protocol, not an import: the snapshot's module defines Roleplay's
    navigation dialogs, which the screen imports lazily, and this module must
    not drag them onto the route's pre-import census.
    """

    @property
    def is_clean(self) -> bool:
        """True when no domain is dirty and no save is in flight."""
        ...


def roleplay_has_unsaved_work(snapshot: DraftSnapshotLike) -> bool:
    """The one ADR-046 unsaved predicate (spec R24, section 3.12).

    True while any Roleplay draft domain is dirty OR a save is still in
    flight: ``is_clean`` already counts in-flight saves, so a chip driven by
    this stays on until the save completes, never just ``has_unsaved_changes``.

    Args:
        snapshot: ``PersonasScreen._aggregate_roleplay_draft_snapshot()``.

    Returns:
        Whether the destination holds work that is not yet safely saved.
    """
    return not snapshot.is_clean


def runtime_server_label(app_instance: object) -> str:
    """The active server's display label, read the way the Library reads it.

    Args:
        app_instance: The app (or a test double); only attributes are read.

    Returns:
        ``runtime_policy.state.last_known_server_label``, else its
        ``active_server_id``, else ``""``, on one line (each whitespace
        run as one space). Non-string values count as absent.
    """
    runtime_policy = getattr(app_instance, "runtime_policy", None)
    state = getattr(runtime_policy, "state", None)
    for name in ("last_known_server_label", "active_server_id"):
        value = getattr(state, name, None)
        if isinstance(value, str) and value.strip():
            return _one_line(value)
    return ""


@dataclass(frozen=True)
class RoleplayHeaderInputs:
    """Everything the one-row header shows, gathered by the screen.

    Attributes:
        mode: The active kind (``"characters"``, ``"personas"``,
            ``"dictionaries"`` or ``"lore"``).
        edit_mode: ``"view"``, ``"create"`` or ``"edit"``.
        item_name: The selected item's name, raw (untrusted), or ``""``.
        unsaved: ``roleplay_has_unsaved_work`` of the aggregate snapshot.
        provider_blocked: The destination-wide block: no ready chat provider
            for character chats (``console_handoff_readiness()``, which
            reads no selection).
        runtime_source: ``"local"`` or ``"server"``.
        server_label: ``runtime_server_label`` (raw), or ``""``.
    """

    mode: str
    edit_mode: str = "view"
    item_name: str = ""
    unsaved: bool = False
    provider_blocked: bool = False
    runtime_source: str = "local"
    server_label: str = ""


@dataclass(frozen=True)
class RoleplayHeaderView:
    """The header as it should paint at one width.

    Attributes:
        state: For ``DestinationHeader.sync_state``: the title, the kind as
            the subtitle and the status chip text (escaped: that chip is a
            markup-on ``Static``).
        item: The fitted item label's value, ``(text, editing)``, for
            ``fit_header_item`` (spec 5.3 interim: ``› <item>`` until B5b-2).
        unsaved_chip: ``"Unsaved changes"``, ``"Unsaved"`` or ``""`` (hidden).
        blocked_chip: The blocked-destination chip text, or ``""`` (hidden).
        status_plain: The status chip text before escaping, as it paints.
    """

    state: WorkbenchHeaderState
    item: tuple[str, bool]
    unsaved_chip: str
    blocked_chip: str
    status_plain: str


def mode_descriptor(mode: str) -> str:
    """The kind's one-line descriptor (falls back to its label, then its id)."""
    return MODE_DESCRIPTORS.get(mode, MODE_LABELS.get(mode, mode))


def purpose_line(mode: str, count: int | None) -> str:
    """The descriptor plus the live item count on one line (F-033).

    Args:
        mode: The active kind.
        count: Its item count, or ``None`` for a kind without one.

    Returns:
        ``"Characters — who the AI plays · 2"``, or the bare descriptor.
    """
    descriptor = mode_descriptor(mode)
    if count is None:
        return descriptor
    return f"{descriptor.rstrip('.')} · {count}"


def header_kind(mode: str) -> str:
    """The kind noun the header names (spec 1.3, RP-029); never cut."""
    return MODE_LABELS.get(mode, mode)


def header_item(inputs: RoleplayHeaderInputs) -> str:
    """The interim item text (spec 5.3): the new item's noun while creating.

    The name is put on one line (each whitespace run as one space), so all
    of it paints on the one-row header.
    """
    if inputs.edit_mode == "create":
        return "New persona" if inputs.mode == "personas" else "New character"
    return _one_line(inputs.item_name)


def initial_header_state(mode: str, runtime_source: str) -> WorkbenchHeaderState:
    """The state the header is composed with, before any input is gathered.

    It already names the kind and the data source, so the shared header's
    default "Ready" chip never paints, whatever order the first mount and the
    first ``_update_title`` run in.

    Args:
        mode: The active kind.
        runtime_source: ``"local"`` or ``"server"``.

    Returns:
        The title, the kind as the subtitle and the bare data-source word.
    """
    return WorkbenchHeaderState(
        title=HEADER_TITLE,
        subtitle=header_kind(mode),
        status_label="Server" if runtime_source == "server" else "Local",
    )


def fit_header_item(value: tuple[str, bool], width: int) -> str:
    """Fit ``› <item>[ · editing]`` into ``width`` cells.

    The name is cut first (ending in the resolved ellipsis), then dropped
    with its marker; `` · editing`` survives while it fits, so the header
    still reads ``Characters · editing``. The kind is not in this text: it
    is the header subtitle and is never cut.

    Args:
        value: ``(item, editing)`` from ``RoleplayHeaderView.item``; an empty
            value (``FittedText``'s default, before the first paint) paints
            nothing.
        width: The label's content width in cells.

    Returns:
        The plain text to paint (never markup).
    """
    item, editing = value or ("", False)
    state = f"{resolve_glyph(_SEPARATOR)} editing" if editing else ""
    suffix = f" {state}" if state else ""
    if item:
        marker = f"{resolve_glyph(_GO)} "
        whole = f"{marker}{item}{suffix}"
        if cell_len(whole) <= width:
            return whole
        cut = ellipsize_cells(item, width - cell_len(marker) - cell_len(suffix))
        if cut:
            return f"{marker}{cut}{suffix}"
    return state if cell_len(state) <= width else ""


def _status_text(inputs: RoleplayHeaderInputs, step: int) -> str:
    """The status chip at one degrade step (spec 1.3; DESIGN.md:115)."""
    if inputs.runtime_source != "server":
        return "Local"
    read_only = f"{resolve_glyph(_SEPARATOR)} read-only"
    label = ellipsize_cells(inputs.server_label, SERVER_LABEL_MAX_CELLS)
    if step == 0 and label:
        return f"Server: {label} {read_only}"
    if step < LAST_DEGRADE_STEP:
        return f"Server {read_only}"
    return "Server"


def _blocked_text(step: int) -> str:
    """The blocked-destination chip at one degrade step (never "Ready").

    One copy for every not-ready reason (R11: a missing key, invalid
    settings or an unknown provider, not only "no provider"). The short form
    keeps B1's 65-column floor (``Chat provider not ready ›`` would need 72).
    """
    go = resolve_glyph(_GO)
    if step < 2:
        return f"Chat provider not ready {resolve_glyph(_SEPARATOR)} Settings {go}"
    return f"Chat not ready {go}"


def _required_cells(kind: str, chips: tuple[str, ...], status: str) -> int:
    """Cells the header needs with an empty item label."""
    return (
        HEADER_PADDING_CELLS
        + cell_len(HEADER_TITLE)
        + KIND_GAP_CELLS
        + cell_len(kind)
        + ITEM_GAP_CELLS
        + sum(cell_len(chip) + CHIP_CHROME_CELLS for chip in chips if chip)
        + cell_len(status)
        + STATUS_CHROME_CELLS
    )


def build_header_view(inputs: RoleplayHeaderInputs, width: int) -> RoleplayHeaderView:
    """The header view for ``inputs`` on a ``width``-column header.

    The unsaved chip is short below ``UNSAVED_SHORT_BELOW_COLUMNS``. Then the
    longest forms that fit win, degrading in this order until they fit:
    shorten the unsaved chip, drop the server label, shorten the blocked
    chip, then show the status as ``Server``. The title and the kind never
    change, and the item label takes whatever is left (``fit_header_item``).
    (Frame slice B3: R11's longer blocked chip made the 100-column switch to
    the long unsaved chip shorten the blocked one, so a wider header painted
    less; the unsaved chip now yields first.)

    Args:
        inputs: Gathered by the screen.
        width: The header's outer width in cells.

    Returns:
        The view to paint.
    """
    kind = header_kind(inputs.mode)
    unsaved_forms = ("",)
    if inputs.unsaved:
        unsaved_forms = (UNSAVED_CHIP_SHORT,)
        if width >= UNSAVED_SHORT_BELOW_COLUMNS:
            unsaved_forms = (UNSAVED_CHIP, UNSAVED_CHIP_SHORT)
    ladder = [(unsaved_forms[0], 0)]
    ladder += [(unsaved_forms[-1], step) for step in range(LAST_DEGRADE_STEP + 1)]
    for unsaved, step in ladder:
        blocked = _blocked_text(step) if inputs.provider_blocked else ""
        status = _status_text(inputs, step)
        if _required_cells(kind, (unsaved, blocked), status) <= width:
            break
    return RoleplayHeaderView(
        state=WorkbenchHeaderState(
            title=HEADER_TITLE,
            subtitle=kind,
            status="ready",
            status_label=escape_markup(status),
        ),
        item=(header_item(inputs), inputs.edit_mode != "view"),
        unsaved_chip=unsaved,
        blocked_chip=blocked,
        status_plain=status,
    )


# ---- The items toolbar (frame slice B2b, spec 1.5.1; owner decision D2) ----

#: The search box never gets fewer cells than this (spec 1.5.1).
TOOLBAR_SEARCH_MIN_CELLS = 14
#: Cells the toolbar spends around its parts. They mirror the CSS:
#: ``Tests/UI/test_roleplay_item_list_app.py`` pins them against the mounted
#: widgets, so a CSS edit that forgets these fails there instead of clipping.
SEARCH_CHROME_CELLS = 3  # .settings-compact-input: border-left + padding 0 1
CONTROL_GAP_CELLS = 1  # .roleplay-items-control: margin-left $ds-space-1
RAIL_COLLAPSE_CELLS = 3  # .console-rail-collapse-button: width $ds-size-3
RAIL_TITLE_CHROME_CELLS = 2  # .personas-column-title: padding 0 1
#: The rail title, which yields to the interim Import (spec 5.3) when both
#: do not fit (below about 100 columns).
RAIL_TITLE = "Library"
#: The sort the server's own order shows under (it has no local key).
SERVER_SORT_KEY = "server"
#: Each sort's label, full and short (spec 1.5.1: labels shorten, never wrap).
SORT_LABELS: dict[str, tuple[str, str]] = {
    "relevance": ("Relevance", "Best"),
    "name_asc": ("Name", "Name"),
    "modified_desc": ("Recent edit", "Edited"),
    "created_desc": ("Recent add", "Added"),
    SERVER_SORT_KEY: ("Server order", "Server"),
}
#: The controls each kind's toolbar row shows, left to right (spec 1.5.1);
#: a mode without an items list keeps only ``+ New``.
TOOLBAR_CONTROLS: dict[str, tuple[str, ...]] = {
    "characters": ("sort", "tag", "new"),
    "personas": ("sort", "new"),
    "lore": ("new",),
    "dictionaries": ("new",),
}


def toolbar_controls(mode: str) -> tuple[str, ...]:
    """The controls a mode's toolbar shows (``sort``, ``tag``, ``new``)."""
    return TOOLBAR_CONTROLS.get(mode, ("new",))


def sort_label(sort_key: str, *, short: bool = False) -> str:
    """The sort button's label; an unknown key reads as ``Name`` (as on dev)."""
    full, short_form = SORT_LABELS.get(sort_key, SORT_LABELS["name_asc"])
    return short_form if short else full


def sort_tooltip(sort_key: str) -> str:
    """The sort button's tooltip: the whole sort name and the key (``s``)."""
    return f"Sort: {sort_label(sort_key)}. Click to change the order. (s)"


def search_placeholder(mode: str, *, short: bool) -> str:
    """The search box's placeholder: ``Search characters… /`` or ``Search… /``.

    The ``/`` names the key that focuses the box (spec 1.5.1); owner
    decision D4 kept it off until frame slice B3 bound the key.
    """
    ellipsis = resolve_glyph(_ELLIPSIS)
    kind = KIND_FOR_MODE.get(mode)
    if short or kind is None:
        return f"Search{ellipsis} /"
    return f"Search {ITEM_KINDS[kind][1]}{ellipsis} /"


def import_label(*, short: bool = False) -> str:
    """The interim ``Import…`` on the rail's title row (spec 5.3; owner D2).

    ``short`` drops the ellipsis: the one rung where the header row cannot
    hold ``Import...`` beside the collapse button (12 cells, ASCII mode).
    """
    return "Import" if short else f"Import{resolve_glyph(_ELLIPSIS)}"


@dataclass(frozen=True)
class ToolbarFit:
    """How the items toolbar lays out at one width (spec 1.5.1).

    Attributes:
        rows: The toolbar's rows: 1 (the search beside the controls), 2 (the
            controls on the row under the search) or one more per control
            (stacked).
        labels: The words to paint, by part: the search placeholder
            (``search``), ``import`` and each shown control.
        stacked: Each control takes its own row (only where one row of
            controls does not fit: 80x24).
        title: The rail title shows beside ``Import…``.
    """

    rows: int
    labels: Mapping[str, str]
    stacked: bool
    title: bool


def fit_items_toolbar(mode: str, *, width: int, sort_key: str) -> ToolbarFit:
    """The toolbar's layout at ``width`` cells: a ladder, never a clipped label.

    One row with the full labels, then one row with the short ones, then two
    rows (full, then short), then every control on its own row. The search
    keeps at least ``TOOLBAR_SEARCH_MIN_CELLS`` beside the controls and shows
    its long placeholder only where it fits. On the header row, Import loses
    its ellipsis only where it and the collapse button cannot otherwise fit.

    Args:
        mode: The workbench mode (``toolbar_controls``).
        width: The pane's content width.
        sort_key: The list's sort (``SERVER_SORT_KEY`` for the server's order).

    Returns:
        The rows, the labels to paint, whether the controls stack, and
        whether the rail title shows.
    """
    controls = toolbar_controls(mode)

    def labels_for(short: bool) -> dict[str, str]:
        words = {
            "sort": sort_label(sort_key, short=short),
            "tag": "Tag",
            "new": "+ New",
        }
        return {control: words[control] for control in controls}

    def row_cells(labels: Mapping[str, str]) -> int:
        return sum(CONTROL_GAP_CELLS + cell_len(label) for label in labels.values())

    def placeholder(search_cells: int) -> str:
        full = search_placeholder(mode, short=False)
        fits = cell_len(full) <= search_cells - SEARCH_CHROME_CELLS
        return full if fits else search_placeholder(mode, short=True)

    import_words = import_label()
    if CONTROL_GAP_CELLS + cell_len(import_words) + RAIL_COLLAPSE_CELLS > width:
        # The header row holds Import and the collapse button whole, or the
        # ellipsis goes: at 80x24 (12 cells) ASCII's "Import..." took 9
        # cells and the button spilled one cell past the pane (new with B2b,
        # closed in its final fix wave; the Unicode "Import…" always fit).
        import_words = import_label(short=True)
    beside_title = width - CONTROL_GAP_CELLS - cell_len(import_words)
    title = beside_title - RAIL_COLLAPSE_CELLS >= (
        cell_len(RAIL_TITLE) + RAIL_TITLE_CHROME_CELLS
    )

    def fit(
        rows: int, labels: dict[str, str], search_cells: int, stacked: bool
    ) -> ToolbarFit:
        words = {"search": placeholder(search_cells), "import": import_words}
        return ToolbarFit(rows, {**words, **labels}, stacked, title)

    full, short = labels_for(False), labels_for(True)
    for labels in (full, short):
        if TOOLBAR_SEARCH_MIN_CELLS + row_cells(labels) <= width:
            return fit(1, labels, width - row_cells(labels), False)
    for labels in (full, short):
        if row_cells(labels) <= width:
            return fit(2, labels, width, False)
    widest = max(CONTROL_GAP_CELLS + cell_len(label) for label in full.values())
    labels = full if widest <= width else short
    return fit(1 + len(controls), labels, width, True)


# ---- Empty, no match, loading (frame slice B2b, spec 1.5.4) ----

#: ``Loading <kind>…`` shows only once a kind's read has taken this long.
LOADING_DELAY_SECONDS = 0.25
#: The echoed query or tag is cut to this many cells, on one line (R33).
NO_MATCH_ECHO_MAX_CELLS = 24
#: ``Also in:`` lists the other kinds in the rail's order (spec 1.4.7 item 5).
ALSO_IN_ORDER: tuple[str, ...] = ("character", "persona", "lore", "dictionary")
ALSO_IN_LABEL = "Also in:"
NOT_FOUND_ELSEWHERE = "Not found in other kinds either."


def empty_kind_text(kind: str) -> str:
    """The list's line when the kind holds nothing at all (its unfiltered total is 0).

    It keeps the New/Import hint until frame slice B5b-2's kind empty state
    takes the explanation (spec R25), in the canonical nouns.
    """
    return f"No {ITEM_KINDS[kind][1]} yet - use New or Import to add one."


def loading_text(kind: str) -> str:
    """``Loading characters…`` (spec 1.5.4)."""
    return f"Loading {ITEM_KINDS[kind][1]}{resolve_glyph(_ELLIPSIS)}"


@dataclass(frozen=True)
class AlsoInTarget:
    """One ``Also in:`` target: another kind the search matches (spec 1.5.4).

    Attributes:
        kind: The entity kind (``ITEM_KINDS`` keys).
        count: How many of that kind match.
        label: ``Lore books 1 ›`` (fixed words and a count: nothing untrusted).
    """

    kind: str
    count: int
    label: str


@dataclass(frozen=True)
class NoMatchView:
    """What the list says when a search or tag leaves it empty (spec 1.5.4).

    Attributes:
        lines: What found nothing (``No characters match "kepler".``) and the
            way out (``28 in total · esc clears the search``). Plain text: the
            pane paints it with markup off (the query and tag are untrusted).
        targets: The other kinds the query matches, in rail order.
        none_text: ``Not found in other kinds either.`` once every other
            kind was counted and none matches; None otherwise.
    """

    lines: tuple[str, str]
    targets: tuple[AlsoInTarget, ...] = ()
    none_text: str | None = None


def no_match_view(
    kind: str,
    *,
    query: str,
    tag: str | None,
    total: int | None,
    counts: Mapping[str, int] | None = None,
    failed: Collection[str] = (),
    capped: Collection[str] = (),
) -> NoMatchView:
    """The no-match message for a search, a tag, or both (spec 1.5.4, RP-022).

    Args:
        kind: The list's entity kind (``ITEM_KINDS`` keys).
        query: The search as typed (cut to one line of
            ``NO_MATCH_ECHO_MAX_CELLS`` cells).
        tag: The active tag, if any (cut the same way).
        total: The kind's unfiltered total; None when it is unknown (a
            server search), which leaves ``N in total`` out.
        counts: The other kinds' match counts once they are in (None while
            they are counted, or for a tag alone).
        failed: Kinds whose count failed: never listed, and they keep
            ``Not found in other kinds either.`` from being claimed.
        capped: Kinds whose count is a lower bound (a server character
            search answers at most 100 rows with no total, as its list's
            ``100+`` says; the cap exists on dev): the label reads ``100+``.

    Returns:
        The two lines, the ``Also in:`` targets and the not-found line.
    """
    noun = ITEM_KINDS[kind][1]

    def echo(text: str) -> str:
        return ellipsize_cells(_one_line(text), NO_MATCH_ECHO_MAX_CELLS)

    if query and tag:
        found = f'No {noun} match "{echo(query)}" with the tag "{echo(tag)}".'
        cleared = "the search and tag"
    elif tag:
        found = f'No {noun} have the tag "{echo(tag)}".'
        cleared = "the tag"
    else:
        found = f'No {noun} match "{echo(query)}".'
        cleared = "the search"
    way_out = f"esc clears {cleared}"
    if total is not None:
        way_out = f"{total} in total {resolve_glyph(_SEPARATOR)} {way_out}"
    if counts is None:
        return NoMatchView((found, way_out))
    others = [other for other in ALSO_IN_ORDER if other != kind]
    targets = tuple(
        AlsoInTarget(
            other,
            counts[other],
            f"{ITEM_KINDS[other][2]} {counts[other]}"
            f"{'+' if other in capped else ''} {resolve_glyph(_GO)}",
        )
        for other in others
        if other not in failed and counts.get(other, 0) > 0
    )
    counted = all(other in counts and other not in failed for other in others)
    none_text = NOT_FOUND_ELSEWHERE if counted and not targets else None
    return NoMatchView((found, way_out), targets, none_text)


# ---- Keyboard: arrival and the controls that leave (frame slice B3, spec 4.3) ----

#: The items list: where first paint, a return and Tab-with-nothing-focused
#: land (spec 4.3, AC#1). ``PersonasScreen.AUTO_FOCUS`` and its
#: ``arrival_focus_target()`` both name it through this constant.
ARRIVAL_FOCUS_ID = "personas-library-rows"

#: Every control on today's layout whose Enter leaves Roleplay (spec I2; R13).
#: No arrival, F6 stop or restored focus may land on one, so a stray Enter
#: never changes the screen.
LEAVES_SCREEN_IDS: frozenset[str] = frozenset(
    {
        "personas-start-chat",  # Chat now -> Console
        "personas-attach-to-console",  # Send to Console draft -> Console
        "personas-conversation-resume",  # Resume chat -> Console
        "personas-conversation-continue-console",  # -> Console
        "personas-conversation-back-source",  # -> the source screen
        "personas-conversation-open-library",  # -> Library
        "personas-header-blocked",  # Settings ›
        "personas-preview-configure",  # -> Settings
        "personas-preview-open-console",  # Send to Console draft -> Console
    }
)

#: The character Voice & Speech actions that leave Roleplay carry a class and
#: no id: Create (-> Speech), Preview (-> the Speech playground) and the two
#: dependency recovery actions (-> Settings or Speech).
LEAVES_SCREEN_CLASSES: frozenset[str] = frozenset(
    {
        "personas-character-tts-create",
        "personas-character-tts-preview",
        "personas-character-tts-dependency-primary",
        "personas-character-tts-dependency-advisory",
    }
)


def leaves_screen(widget_id: str | None, classes: Collection[str] = ()) -> bool:
    """Whether Enter on this control leaves Roleplay (``LEAVES_SCREEN_*``).

    Args:
        widget_id: The control's id, or ``None``.
        classes: The control's CSS classes.

    Returns:
        True when the id or one class names a leaving control.
    """
    return widget_id in LEAVES_SCREEN_IDS or not LEAVES_SCREEN_CLASSES.isdisjoint(
        classes
    )


# ---- Keyboard: the projection's contexts and keys (frame slice B3, spec 4.2, 4.6) ----

#: Where focus is, as the projection reads it (spec 4.2). On today's layout
#: ``NAV`` is the mode strip's chips and the two collapsed-pane rail handles
#: (owner decision O2: the chips are navigation until B6 removes the strip),
#: and ``LIST_BTN`` is any other control in the items pane: the toolbar, the
#: title row's Import and collapse, the marks bar, the no-match targets and
#: Retry. ``STRIP``, ``TRY`` and ``LANDING`` arrive with their surfaces (B5b-2,
#: B8, B10). ``NONE`` (nothing focused, the app chrome, or a control in a pane
#: the layout hides) arms no context key; the screen-wide rows (ctrl+f,
#: ctrl+n, ctrl+s, F6, tab) stay armed.
FocusContext = Literal[
    "NAV",
    "LIST_TEXT",
    "LIST",
    "LIST_BTN",
    "ENTRIES",
    "WLIST",
    "WORK_BTN",
    "WORK_TEXT",
    "WORK_FORM",
    "NONE",
]
FOCUS_CONTEXTS: tuple[FocusContext, ...] = get_args(FocusContext)

SCREEN_CONTENT_ID = "screen-content"
ITEMS_PANE_ID = "personas-library-pane"
INSPECTOR_PANE_ID = "personas-inspector-pane"
WORK_AREA_ID = "personas-work-area"
#: The work pane in the key sense (outline 4: Escape from any of them goes to
#: the list): the work area, the Inspector and the header.
WORK_PANE_IDS: frozenset[str] = frozenset(
    {WORK_AREA_ID, INSPECTOR_PANE_ID, "personas-header"}
)
MODE_CHIP_IDS: frozenset[str] = frozenset(f"personas-mode-{m}" for m in KIND_FOR_MODE)
RAIL_HANDLE_IDS: frozenset[str] = frozenset(
    {"personas-library-rail-open", "personas-inspector-rail-open"}
)
ENTRIES_IDS: frozenset[str] = frozenset(
    {"personas-lore-entries-table", "personas-dict-entries-table"}
)
WLIST_IDS: frozenset[str] = frozenset({"personas-conversations-list"})


@dataclass(frozen=True)
class FocusFacts:
    """The focused widget as plain values (``PersonasScreen._focus_facts``).

    Attributes:
        widget_id: Its id, or ``None``.
        ancestor_ids: Its ancestors' ids, nearest first, up to the screen.
        role: ``text`` (Input, TextArea), ``form`` (Select, Switch,
            Checkbox), ``menu`` (a Select's open menu), ``button``, ``list``
            (OptionList, ListView, DataTable), ``other``, or ``none`` when
            nothing is focused.
        label: A button's label as plain text (the footer's Enter chip names
            it); ``""`` for every other control.
    """

    widget_id: str | None
    ancestor_ids: tuple[str, ...] = ()
    role: Literal["none", "list", "text", "form", "menu", "button", "other"] = "none"
    label: str = ""


@dataclass(frozen=True)
class KeyLayout:
    """Which panes show (at 60 columns or fewer one stage shows at a time)."""

    compact: bool = False
    items_shown: bool = True
    inspector_shown: bool = True

    @property
    def work_shown(self) -> bool:
        """The work area shows unless a one-pane layout shows another stage."""
        return not (self.compact and (self.items_shown or self.inspector_shown))


@dataclass(frozen=True)
class KeyState:
    """What the keys read besides focus (``PersonasScreen._key_state``; no I/O).

    Attributes:
        mode: The active kind's mode (``characters``, ``lore``, ...).
        cursor_name: The name of the list's cursor row, or ``None`` when the
            list has no row (Enter, ``m`` and ``space`` then do nothing).
        cursor_marked: The list's cursor row is marked (``m`` unmarks it).
        editing: The editor view open (``character``, ``persona``) or ``""``.
        editor_dirty: Cancelling now asks first (the unsaved guard).
        transcript_open: A conversation transcript shows in the work area.
        resume_opening: A Resume chat is opening and can still be cancelled.
        search_active: A search or a tag narrows the list.
        no_match_showing: The list says nothing matches.
        marked: How many rows of the kind are marked.
        loaded_name: The name of the item the work pane shows, if any.
        save_buttons: The open editor's Save, id -> enabled, while it and
            every container up to its editor view are displayed. It takes
            part in equality but not in the hash (``hash=False``), so the
            frozen state stays hashable with a dict in it.
        stray_chip: The Ctrl+S state chip while it shows (spec 4.8 L6).
        create_allowed: New is offered (``+ New`` is off in server
            Characters, so ``n`` and Ctrl+N say why instead).
        delete_allowed: Delete is offered (server Characters are read-only
            here, so ``del`` says why instead).
    """

    mode: str = "characters"
    cursor_name: str | None = None
    cursor_marked: bool = False
    editing: Literal["", "character", "persona"] = ""
    editor_dirty: bool = False
    transcript_open: bool = False
    resume_opening: bool = False
    search_active: bool = False
    no_match_showing: bool = False
    marked: int = 0
    loaded_name: str | None = None
    save_buttons: Mapping[str, bool] = field(
        default_factory=dict, hash=False, compare=True
    )
    stray_chip: str | None = None
    create_allowed: bool = True
    delete_allowed: bool = True

    @property
    def has_cursor(self) -> bool:
        """The list has a cursor row for Enter and ``m`` to act on."""
        return self.cursor_name is not None

    @property
    def deletable(self) -> bool:
        """``del`` has rows to delete: the marked ones, else the cursor row."""
        return self.marked > 0 or self.has_cursor

    @property
    def sortable(self) -> bool:
        """The kind's toolbar shows Sort, so ``s`` cycles it."""
        return "sort" in toolbar_controls(self.mode)

    @property
    def books(self) -> bool:
        """The kind's items are books (lore books, chat dictionaries)."""
        return KIND_FOR_MODE.get(self.mode) in ("lore", "dictionary")

    @property
    def toggleable(self) -> bool:
        """The cursor row is a book, so ``space`` turns it on or off."""
        return self.has_cursor and self.books


@dataclass(frozen=True)
class KeyHint:
    """One key as the footer and F1 show it."""

    key: str
    label: str
    available: bool = True
    reason: str | None = None


@dataclass(frozen=True)
class KeyRow:
    """One key of the projection (spec I4: the one source for check_action,
    the footer, F1 and the guide).

    Attributes:
        key: The name ``key_armed`` asks about (``kind`` covers c p d l [ ]).
        keys: The key names it is bound to (``test_roleplay_frame_state``
            checks each is bound to one of ``actions``).
        chip: The key as the footer and F1 print it.
        label: What it does (``m`` reads ``unmark`` on a marked row).
        contexts: The focus contexts that arm it.
        available: The ``KeyState`` flag it needs to act; ``None`` = always.
        advertised: A ``KeyState`` flag the footer and F1 also need. While
            it is False the key stays armed and its action says why it does
            nothing (ADR-299 task-1340: bound with guidance).
        group: The F1 group: ``now`` (this surface) or ``find`` (find and move).
        owner: ``screen`` (a PersonasScreen binding, gated by its
            check_action) or ``list`` (bound on the items list itself).
        actions: The binding actions that carry it.
        footer: Its place in the footer line (spec 4.8 item 2: ``verb``,
            ``find``, ``create``, ``kind``, ``list``, then ``pane``), or
            ``""``: then only ``help`` names it, in F1's Now (``del``).
        after_esc: How a text field's ``after esc:`` chip names it where
            Escape lands on a control that arms it; ``""`` leaves it out.
        help: Its F1 rows as ``(keys, what)``; empty: ``(chip, label)``.
        guide: Its rows in the User Guide's key table as ``(key, action)``
            (``guide_key_rows``); empty: ``(chip, label)``, which no guide
            row reads, so a row added without its guide text fails
            ``Tests/UI/test_roleplay_guide_keys.py``.
    """

    key: str
    keys: tuple[str, ...]
    chip: str
    label: str
    contexts: frozenset[FocusContext]
    available: str | None = None
    advertised: str | None = None
    group: Literal["now", "find"] = "now"
    owner: Literal["screen", "list"] = "screen"
    actions: tuple[str, ...] = ()
    footer: Literal["", "verb", "find", "create", "kind", "list", "pane"] = ""
    after_esc: str = ""
    help: tuple[tuple[str, str], ...] = ()
    guide: tuple[tuple[str, str], ...] = ()


_ANYWHERE: frozenset[FocusContext] = frozenset(FOCUS_CONTEXTS)
_LIST: frozenset[FocusContext] = frozenset({"LIST"})
#: The kind keys and ``/`` act on the navigation surfaces and the three lists
#: (spec 4.6; R7: the entries and conversations lists arm the kind keys and
#: ``/`` only), never on a button, a text field or a form control (spec 4.12,
#: G7a).
_KIND_CONTEXTS: frozenset[FocusContext] = frozenset({"NAV", "LIST", "ENTRIES", "WLIST"})
#: New and Import act from the kind strip and the items list (spec 4.6; R7:
#: the entries list's ``n new entry`` waits for B9a/B9b).
_CREATE_CONTEXTS: frozenset[FocusContext] = frozenset({"NAV", "LIST"})

#: Every key B3's projection knows, in the order F1 and the guide list them.
#: Today's letter order is c/p/d/l (R8; B6 reorders it with the rail).
KEY_TABLE: tuple[KeyRow, ...] = (
    KeyRow(
        "kind",
        ("c", "p", "d", "l", "left_square_bracket", "right_square_bracket"),
        "c/p/d/l [ ]",
        "kind",
        _KIND_CONTEXTS,
        group="find",
        actions=("personas_mode", "personas_mode_cycle"),
        footer="kind",
        after_esc="c/p/d/l",
        help=(
            ("c p d l", "Characters, Personas, Chat dictionaries, Lore books"),
            ("[ ]", "previous/next kind"),
        ),
        guide=(
            (
                "c / p / d / l",
                "Switch to Characters / Personas / Dictionaries / Lore, from a "
                "list, a kind chip or a pane handle (a text box types the "
                "letter; a button ignores it)",
            ),
            ("[ / ]", "Previous / next kind, from the same places"),
        ),
    ),
    KeyRow(
        "m",
        ("m",),
        "m",
        "mark",
        _LIST,
        available="has_cursor",
        owner="list",
        actions=("toggle_mark",),
        footer="list",
        guide=(("m", "Mark or unmark the highlighted item (the list)"),),
    ),
    KeyRow(
        "s",
        ("s",),
        "s",
        "sort",
        _LIST,
        available="sortable",
        owner="list",
        actions=("cycle_sort",),
        footer="list",
        guide=(("s", "Cycle the sort (the list; Characters and Personas)"),),
    ),
    KeyRow(
        "space",
        ("space",),
        "space",
        "on/off",
        _LIST,
        available="toggleable",
        owner="list",
        actions=("toggle_highlighted",),
        footer="verb",
        guide=(
            (
                "Space",
                "Turn the highlighted lore book or dictionary on or off (the list)",
            ),
        ),
    ),
    KeyRow(
        "del",
        ("delete",),
        "del",
        "delete",
        _LIST,
        available="deletable",
        advertised="delete_allowed",
        actions=("roleplay_delete",),
        help=(("del", "delete row or marked (asks)"),),
        guide=(
            (
                "Del",
                "Delete the marked items, or the highlighted one when none is "
                "marked; the delete dialog asks first (the list; fn+Delete on "
                "a Mac keyboard)",
            ),
        ),
    ),
    KeyRow(
        "/",
        ("slash",),
        "/",
        "search",
        _KIND_CONTEXTS,
        group="find",
        actions=("roleplay_search",),
        footer="find",
        help=(("/", "search this kind"),),
        guide=(
            (
                "/",
                "Search this kind: focus the Library's search box, opening the "
                "Library first if it is collapsed (from a list, a kind chip or a "
                "pane handle)",
            ),
        ),
    ),
    KeyRow(
        "n",
        ("n",),
        "n",
        "new",
        _CREATE_CONTEXTS,
        advertised="create_allowed",
        actions=("roleplay_new",),
        footer="create",
        after_esc="n",
        guide=(
            (
                "n",
                "Open the **New** chooser, from the list, a kind chip or a pane "
                "handle (server characters say they are read-only)",
            ),
        ),
    ),
    KeyRow(
        "i",
        ("i",),
        "i",
        "import",
        _CREATE_CONTEXTS,
        actions=("roleplay_import",),
        footer="create",
        after_esc="i",
        guide=(
            (
                "i",
                "Open the **Import…** picker, from the list, a kind chip or a "
                "pane handle",
            ),
        ),
    ),
    KeyRow(
        "ctrl+f",
        ("ctrl+f",),
        "ctrl+f",
        "search",
        _ANYWHERE,
        group="find",
        actions=("personas_search",),
        help=(("ctrl+f", "search this kind"),),
        guide=(
            (
                "Ctrl+F",
                "Search this kind from anywhere, a text box included; Enter "
                "there moves into the list and puts the cursor on the first "
                "match once the results appear",
            ),
        ),
    ),
    KeyRow(
        "ctrl+n",
        ("ctrl+n",),
        "ctrl+n",
        "new",
        _ANYWHERE,
        advertised="create_allowed",
        group="find",
        actions=("personas_new",),
        guide=(
            (
                "Ctrl+N",
                "Open the **New** chooser from anywhere (the current kind's "
                "Blank is highlighted)",
            ),
        ),
    ),
    KeyRow(
        "ctrl+s",
        ("ctrl+s",),
        "ctrl+s",
        "save",
        _ANYWHERE,
        actions=("roleplay_save",),
        guide=(
            (
                "Ctrl+S",
                "Save, while focus is in the character or persona editor (it "
                "presses that editor's **Save**); anywhere else it saves "
                'nothing and says "ctrl+s: nothing to save here"',
            ),
        ),
    ),
    KeyRow(
        "f6",
        ("f6", "shift+f6"),
        "F6",
        "next pane",
        _ANYWHERE,
        group="find",
        actions=("focus_next_workbench_pane", "focus_previous_workbench_pane"),
        footer="pane",
        help=(("F6 / shift+F6", "next/previous pane"),),
        guide=(
            (
                "F6 / Shift+F6",
                "Next / previous pane: the Library lands on its list, the "
                "centre pane on an open transcript or the test chat, the "
                "Inspector on a character's conversations (elsewhere on its "
                "collapse button)",
            ),
        ),
    ),
    KeyRow(
        "tab",
        ("tab", "shift+tab"),
        "tab",
        "stays inside Roleplay",
        _ANYWHERE,
        group="find",
        actions=("region_focus_next", "region_focus_previous"),
        help=(("tab / shift+tab", "stays inside Roleplay"),),
        guide=(
            (
                "Tab / Shift+Tab",
                "Next / previous control on this screen; never into the nav bar",
            ),
        ),
    ),
)
_ROWS: dict[str, KeyRow] = {row.key: row for row in KEY_TABLE}
#: The guide rows for the two keys F1 names that are not key-table rows:
#: Enter and Escape, whose footer and F1 labels follow focus (spec 4.5, 4.7).
GUIDE_FOCUS_ROWS: dict[str, tuple[str, str]] = {
    "enter": (
        "Enter",
        "What the footer's **enter** names: open the highlighted item (the "
        "list), go to the list (the search box), switch kind (a kind chip), or "
        "press the focused button",
    ),
    "esc": (
        "Escape",
        "One step back, never off the screen: leave a field (in the character "
        "or persona editor, for its **Cancel**; a search that matches nothing "
        "is cleared first), close a chat transcript, cancel an open editor, go "
        "from the centre pane or Inspector to the list; on the list, clear the "
        "search and tag, then the marks, then go to the kind strip",
    ),
}


def guide_key_rows() -> tuple[tuple[str, str], ...]:
    """The User Guide's key table, in F1's group order (spec 5.8; RC-9).

    Enter and Escape, then the key table's "now" rows, then its "find and
    move" rows, each as ``(key, action)``. The table between the
    ``roleplay-keys`` markers in ``Docs/User_Guide/roleplay-chat-dictionaries.md``
    must equal these rows (``Tests/UI/test_roleplay_guide_keys.py``).
    """
    rows = [GUIDE_FOCUS_ROWS["enter"], GUIDE_FOCUS_ROWS["esc"]]
    for group in ("now", "find"):
        for row in KEY_TABLE:
            if row.group == group:
                rows += row.guide or ((row.chip, row.label),)
    return tuple(rows)


def focus_context(focus: FocusFacts, layout: KeyLayout) -> FocusContext:
    """Where focus is, in the projection's terms (spec 4.2).

    Args:
        focus: The focused widget as plain values.
        layout: Which panes show.

    Returns:
        The focus context; ``NONE`` outside the screen's content and for a
        control in a pane the layout hides (spec I1: no key acts on what the
        user cannot see).
    """
    ancestors = focus.ancestor_ids
    if SCREEN_CONTENT_ID not in ancestors:
        return "NONE"
    if focus.widget_id in MODE_CHIP_IDS or focus.widget_id in RAIL_HANDLE_IDS:
        return "NAV"
    if ITEMS_PANE_ID in ancestors:
        if not layout.items_shown:
            return "NONE"
        if focus.role == "text":
            return "LIST_TEXT"
        return "LIST" if focus.widget_id == ARRIVAL_FOCUS_ID else "LIST_BTN"
    if WORK_PANE_IDS.isdisjoint(ancestors):
        return "NONE"
    if (INSPECTOR_PANE_ID in ancestors and not layout.inspector_shown) or (
        WORK_AREA_ID in ancestors and not layout.work_shown
    ):
        return "NONE"
    if focus.widget_id in ENTRIES_IDS:
        return "ENTRIES"
    if focus.widget_id in WLIST_IDS:
        return "WLIST"
    if focus.role == "text":
        return "WORK_TEXT"
    return "WORK_FORM" if focus.role in ("form", "menu") else "WORK_BTN"


def _flag(name: str | None, state: KeyState) -> bool:
    return name is None or bool(getattr(state, name))


def _hint(row: KeyRow, state: KeyState) -> KeyHint:
    label = row.label
    if row.key == "m" and state.cursor_marked:
        label = "unmark"
    elif row.key == "n" and state.books:
        label = "new book"
    elif row.key == "del" and state.marked:
        label = f"delete {state.marked} marked"
    available = _flag(row.available, state) and _flag(row.advertised, state)
    return KeyHint(row.chip, label, available)


def _offered(row: KeyRow, ctx: FocusContext, state: KeyState) -> bool:
    """Armed here and advertised: what the footer and F1 may name."""
    return ctx in row.contexts and _hint(row, state).available


def armed_keys(ctx: FocusContext, state: KeyState) -> tuple[KeyHint, ...]:
    """The keys this context arms, in ``KEY_TABLE`` order, each with its label
    and whether it can act in this state.

    Args:
        ctx: The focus context.
        state: What the keys read besides focus.

    Returns:
        One hint per row this context arms; ``available`` is False where the
        key cannot act or is not advertised (bound with guidance).
    """
    return tuple(_hint(row, state) for row in KEY_TABLE if ctx in row.contexts)


def key_armed(key: str, ctx: FocusContext, state: KeyState) -> bool:
    """Whether ``key`` acts here (``PersonasScreen.check_action``'s one question).

    Args:
        key: A ``KeyRow.key`` (``kind``, ``m``, ``ctrl+f``, ...).
        ctx: The focus context.
        state: What the keys read besides focus.

    Returns:
        True when the row exists, ``ctx`` arms it and its ``available`` flag
        holds (an unadvertised key stays armed: its action says why).
    """
    row = _ROWS.get(key)
    return row is not None and ctx in row.contexts and _flag(row.available, state)


# ---- Keyboard: the Escape ladder (frame slice B3, spec 4.5) ----


@dataclass(frozen=True)
class EscapeRung:
    """The Escape rung that runs from here (spec 4.5).

    Attributes:
        number: The spec's rung number.
        label: The footer chip's label (``esc <label>``); ``""`` = F1 only.
        target_id: Where focus goes, when the rung moves it.
    """

    number: int
    label: str
    target_id: str | None = None


CONVERSATIONS_SEARCH_ID = "personas-conversations-search"
CONVERSATIONS_LIST_ID = "personas-conversations-list"
#: Rung 3 in a character or persona Edit field lands on that editor's Cancel
#: (owner decision O3), where no letter is armed and a second Escape cancels.
EDITOR_CANCEL_IDS: dict[str, str] = {
    "ccp-character-editor-view": "personas-char-editor-cancel",
    "ccp-persona-editor-view": "personas-editor-cancel",
}
#: Rung 3's "same body" for any other work field (Library's rule,
#: ``LibraryScreen.action_library_blur_text_field``): Escape lands on the first
#: control inside the nearest of these that is not a text field.
FIELD_BODY_IDS: frozenset[str] = frozenset(
    {
        "personas-lore-tab-entries",
        "personas-lore-tab-settings",
        "personas-lore-tab-attachments",
        "personas-dict-tab-entries",
        "personas-dict-tab-settings",
        "personas-dict-tab-stats",
        "personas-dict-tab-versions",
        "personas-dict-tab-attachments",
        "personas-preview-pane",
        *WORK_PANE_IDS,
    }
)
#: The work pane in the Escape sense: rungs 2, 4, 5 and 7 run from here.
_WORK_CONTEXTS: frozenset[FocusContext] = frozenset(
    {"WORK_BTN", "WORK_TEXT", "WORK_FORM", "WLIST", "ENTRIES"}
)
_ITEMS_CONTEXTS: frozenset[FocusContext] = frozenset({"LIST", "LIST_BTN"})


def _field_exit(ctx: FocusContext, focus: FocusFacts) -> str:
    """Where rung 3 sends focus from a text field."""
    if ctx == "LIST_TEXT":
        return ARRIVAL_FOCUS_ID
    if focus.widget_id == CONVERSATIONS_SEARCH_ID:
        return CONVERSATIONS_LIST_ID
    for ancestor in focus.ancestor_ids:
        if ancestor in EDITOR_CANCEL_IDS:
            return EDITOR_CANCEL_IDS[ancestor]
    return next((a for a in focus.ancestor_ids if a in FIELD_BODY_IDS), WORK_AREA_ID)


def escape_rung(
    ctx: FocusContext, focus: FocusFacts, state: KeyState
) -> EscapeRung | None:
    """The one rung Escape runs here; the first match wins (spec 4.5, I3).

    Rungs are read against the pane that holds focus. Rung 0 (a modal's own
    Escape) needs no rung here: the modal is the active screen. Rung 1 is a
    Select's open menu: named for the footer and F1 only, since the menu's
    own Escape binding closes it before the screen's runs. Owner
    decision D9 (R5): in the search box while nothing matches, rung 8 runs
    before rung 3 and focus stays in the box. R4 keeps rung 4 (transcript
    back). Rung 10 lands on the active kind's chip until B6 brings the rail.

    Args:
        ctx: The focus context.
        focus: The focused widget as plain values (rung 3's exit is per field).
        state: What the keys read besides focus.

    Returns:
        The rung, or ``None`` where Escape does nothing (rung 11: the chips
        and the rail grips; nothing focused), so ``check_action`` is False.
    """
    if focus.role == "menu" and ctx != "NONE":
        return EscapeRung(1, "close menu")
    if state.resume_opening and ctx in _WORK_CONTEXTS | {"NONE"}:
        return EscapeRung(2, "cancel")
    if ctx == "LIST_TEXT" and state.search_active and state.no_match_showing:
        return EscapeRung(8, "clear search")
    if ctx in ("LIST_TEXT", "WORK_TEXT"):
        return EscapeRung(3, "leave field", _field_exit(ctx, focus))
    if state.transcript_open and ctx in _WORK_CONTEXTS:
        return EscapeRung(4, "back to chats", CONVERSATIONS_LIST_ID)
    if state.editing and ctx in _WORK_CONTEXTS:
        dots = resolve_glyph(_ELLIPSIS) if state.editor_dirty else ""
        return EscapeRung(5, f"cancel edit{dots}")
    if ctx in _WORK_CONTEXTS:
        return EscapeRung(7, "to list", ARRIVAL_FOCUS_ID)
    if ctx in _ITEMS_CONTEXTS:
        if state.search_active:
            return EscapeRung(8, "clear search", ARRIVAL_FOCUS_ID)
        if state.marked:
            return EscapeRung(9, "clear marks")
        return EscapeRung(10, "", f"personas-mode-{state.mode}")
    return None


def escape_from_field(ctx: FocusContext, rung: EscapeRung | None) -> bool:
    """Whether Escape runs ahead of the field's typing (TASK-33910.53, O-53).

    The screen's priority Escape is armed only here: in a text field where a
    rung runs (2, 3 or 8), so the App leaves the field before it forwards a
    burst's next key. Rung 1 (an open Select menu) is never a text field and
    keeps the menu's own Escape; every other rung stays non-priority.

    Args:
        ctx: The focus context.
        rung: ``escape_rung``'s answer for that focus.

    Returns:
        True where the priority Escape acts.
    """
    return ctx in ("LIST_TEXT", "WORK_TEXT") and rung is not None


def marks_cleared_toast(count: int) -> str:
    """Rung 9's toast (spec 4.5): ``12 marks cleared``, ``1 mark cleared``."""
    return f"{plural(count, 'mark')} cleared"


# ---- Keyboard: Ctrl+S, the editor's visible Save (frame slice B3, spec 4.6; O1) ----

#: Each Ctrl+S editor region (owner decision O1): the editor view, the Save
#: Ctrl+S presses from anywhere inside it, and the sections inside it that
#: save themselves from B11 on and are "elsewhere" until then (R10, spec
#: K22: a section that does not hold focus is never saved).
SAVE_REGIONS: dict[str, tuple[str, frozenset[str]]] = {
    "ccp-character-editor-view": (
        "personas-char-editor-save",
        frozenset(
            {"personas-char-editor-visual-identity-host", "portrait-performance-editor"}
        ),
    ),
    "ccp-persona-editor-view": (
        "personas-editor-save",
        frozenset(
            {
                "personas-editor-shared-visual-identity-host",
                "personas-editor-persona-visual-pack",
                "personas-policy-rules-editor",
            }
        ),
    ),
}
#: The state chips of a press that saves nothing (spec 4.8 L6).
SAVE_NOTHING_CHIP = "ctrl+s: nothing to save here"
SAVE_NO_CHANGES_CHIP = "ctrl+s: no changes"


@dataclass(frozen=True)
class SaveTarget:
    """What Ctrl+S does from here: press ``button_id``, or show ``chip``."""

    button_id: str | None
    chip: str | None = None


def editor_save(focus: FocusFacts, state: KeyState) -> SaveTarget:
    """The Save Ctrl+S presses from where focus is (spec 4.6; O1, R10).

    Inside a character or persona Edit view, outside its self-saving
    sections, it is that editor's Save while the Save and every container
    up to the view are displayed and it is enabled. Anywhere else Ctrl+S
    runs nothing and says so.

    Args:
        focus: The focused widget as plain values.
        state: What the keys read besides focus (``save_buttons``).

    Returns:
        The button to press, or the state chip to show.
    """
    places = {focus.widget_id, *focus.ancestor_ids}
    for view_id, (button_id, sections) in SAVE_REGIONS.items():
        if view_id not in focus.ancestor_ids or not sections.isdisjoint(places):
            continue
        enabled = state.save_buttons.get(button_id)
        if enabled:
            return SaveTarget(button_id)
        if enabled is False:
            return SaveTarget(None, SAVE_NO_CHANGES_CHIP)
    return SaveTarget(None, SAVE_NOTHING_CHIP)


# ---- Keyboard: the footer (frame slice B3, spec 4.8; R23, R35) ----

#: The footer context's owner on the shared footer widget.
FOOTER_SOURCE = "personas"
#: The character and persona Edit views (F1 names them "editor").
EDITOR_VIEW_IDS: frozenset[str] = frozenset(EDITOR_CANCEL_IDS)
#: Enter's verb where a control's own label does not say what Enter does.
ENTER_LABELS: dict[str, str] = {
    "personas-header-blocked": "open Settings",
    "personas-library-sort": "change sort",
    "personas-library-tag": "filter by tag",
    # Its label, "Clear esc", names the Escape key beside the verb.
    "personas-library-marks-clear": "clear marks",
    "personas-library-rail-collapse": "hide pane",
    "personas-inspector-rail-collapse": "hide pane",
    "personas-library-rail-open": "show pane",
    "personas-inspector-rail-open": "show pane",
    "personas-preview-input": "send",
}
#: The no-match block's ``Also in:`` targets switch the kind with the query.
ALSO_IN_ID_PREFIX = "personas-library-also-in-"
#: Button labels are app copy; the cut only keeps a long one from taking the line.
ENTER_LABEL_MAX_CELLS = 24
_LABEL_EDGE_SYMBOLS = " +<>‹›«»▸◂▴▾·|"
_TYPING_CONTEXTS: frozenset[FocusContext] = frozenset({"LIST_TEXT", "WORK_TEXT"})
#: Where rung 3 lands, as the context a text field's ``after esc:`` chip
#: reads. A body's landing is found only at run time, so it gets no chip.
_FIELD_EXIT_CONTEXTS: dict[str, FocusContext] = {
    ARRIVAL_FOCUS_ID: "LIST",
    CONVERSATIONS_LIST_ID: "WLIST",
}


def _button_verb(label: str) -> str:
    """A button's label as Enter's verb: one line, a trailing aside and edge
    symbols dropped, the first letter lowered (``▸ Try a test chat (nothing
    saved)`` -> ``try a test chat``)."""
    words = _one_line(label).split(" (")[0].strip(_LABEL_EDGE_SYMBOLS)
    if not any(character.isalpha() for character in words):
        return ""
    if len(words) < 2 or not words[1].isupper():
        words = words[0].lower() + words[1:]
    return ellipsize_cells(words, ENTER_LABEL_MAX_CELLS)


def _enter_label(ctx: FocusContext, focus: FocusFacts, state: KeyState) -> str:
    """What Enter does on the focused control, or ``""`` where the footer
    names nothing (spec 4.7; the first chip, RP-035)."""
    if ctx == "LIST":
        return "open" if state.has_cursor else ""
    if ctx == "LIST_TEXT":
        return "go to list"
    widget_id = focus.widget_id or ""
    if widget_id in MODE_CHIP_IDS:
        return "" if widget_id == f"personas-mode-{state.mode}" else "switch kind"
    if widget_id in ENTER_LABELS:
        return ENTER_LABELS[widget_id]
    if widget_id.startswith(ALSO_IN_ID_PREFIX):
        return "switch kind"
    return _button_verb(focus.label) if focus.role == "button" else ""


def _row_chip(row: KeyRow, state: KeyState) -> ShortcutAction | None:
    hint = _hint(row, state)
    return ShortcutAction(hint.key, hint.label) if hint.available else None


def _after_esc_chip(rung: EscapeRung | None, state: KeyState) -> ShortcutAction | None:
    """The keys armed where rung 3 lands, named before the user leaves the
    field (spec 4.8 item 3); none when Escape keeps focus in the field."""
    if rung is None or rung.number != 3:
        return None
    landing = _FIELD_EXIT_CONTEXTS.get(rung.target_id or "")
    if landing is None:
        return None
    names = [
        row.after_esc
        for row in KEY_TABLE
        if row.after_esc and _offered(row, landing, state)
    ]
    return ShortcutAction("", f"after esc: {' '.join(names)}") if names else None


def footer_context(
    ctx: FocusContext, focus: FocusFacts, state: KeyState
) -> ShortcutContext:
    """The footer for where focus is (spec 4.8; I3, I4).

    Built from the key table, the Escape rung and Enter's verb, so it names
    only keys that act here, Escape by the rung that will run. The order is
    spec 4.8 item 2's: a state chip, a chip that resolves it, Enter, Escape,
    the context's own verbs, find (``/``), create (``n``, ``i``: no item
    verbs show yet, so they precede the kind keys), the kind keys, the list
    verbs, F6. While typing only non-printable keys show (item 3); with rows
    marked the marks line (L4) leads with what acts on them (``del delete N
    marked``) and what clears them. ``ctrl+s save`` shows where Ctrl+S
    presses a Save (``editor_save``; O1), and a stray press's state chip
    leads the line until the next key or focus move (L6).

    Args:
        ctx: The focus context.
        focus: The focused widget as plain values.
        state: What the keys read besides focus.

    Returns:
        The context for ``AppFooterStatus.set_shortcut_context``; every
        action in it is available.
    """
    rung = escape_rung(ctx, focus, state)
    esc = ShortcutAction("esc", rung.label) if rung is not None and rung.label else None
    enter = _enter_label(ctx, focus, state)
    # The footer paints with markup on and Enter can name a button by its
    # label, so the label is escaped on the way in (TASK-1513); F1, which
    # paints with markup off, reads it plain (help_state).
    enter_chip = ShortcutAction("enter", escape_markup(enter)) if enter else None
    saves = editor_save(focus, state).button_id is not None
    save = ShortcutAction("ctrl+s", "save") if saves else None
    slots: dict[str, list[ShortcutAction]] = {
        slot: [] for slot in ("verb", "find", "create", "kind", "list", "pane")
    }
    for row in KEY_TABLE:
        chip = _row_chip(row, state) if ctx in row.contexts else None
        if row.footer and chip is not None:
            slots[row.footer].append(chip)
    chips: list[ShortcutAction | None]
    if ctx == "NONE":
        chips = [esc, *slots["pane"]]
    elif ctx in _TYPING_CONTEXTS:
        typing = ShortcutAction("", "typing in field")
        after = _after_esc_chip(rung, state)
        chips = [typing, enter_chip, esc, save, after, *slots["pane"]]
    elif ctx == "LIST" and state.marked:
        marked = ShortcutAction("", f"{state.marked} marked")
        delete = _row_chip(_ROWS["del"], state)
        mark = _row_chip(_ROWS["m"], state)
        chips = [marked, delete, mark, esc, enter_chip, *slots["kind"]]
        chips += slots["pane"]
    else:
        chips = [save, enter_chip, esc, *slots["verb"], *slots["find"]]
        chips += [*slots["create"], *slots["kind"], *slots["list"], *slots["pane"]]
    if state.stray_chip:
        chips.insert(0, ShortcutAction("", state.stray_chip))
    return ShortcutContext(
        FOOTER_SOURCE, tuple(chip for chip in chips if chip is not None)
    )


# ---- Keyboard: F1 help (frame slice B3, spec 4.9; RP-036) ----


@dataclass(frozen=True)
class RoleplayHelp:
    """F1's content as plain values; PersonasScreen hands it to the shared
    ``WorkbenchHelpPanel`` (which imports Textual, so this module does not).

    Attributes:
        title: ``Roleplay keys — <Kind> · <surface> (<item> open)``.
        groups: ``(heading, ((keys, what), ...))``: every row is a key that
            acts where F1 was opened.
        notes: Prose: the Escape ladder and the letter scope.
    """

    title: str
    groups: tuple[tuple[str, tuple[tuple[str, str], ...]], ...]
    notes: tuple[str, ...]


#: The loaded item's name in the title, cut to bound the name; the panel
#: wraps a title longer than its row.
HELP_NAME_MAX_CELLS = 24
#: Where focus is, in F1's words (spec 4.9 "<focus surface>").
HELP_SURFACES: dict[FocusContext, str] = {
    "NAV": "kind strip",
    "LIST_TEXT": "search",
    "LIST": "list",
    "LIST_BTN": "items pane",
    "ENTRIES": "entries",
    "WLIST": "chats",
    "NONE": "nothing focused",
}
#: Rung 10 has no footer chip; F1 names it (spec 4.5).
KIND_STRIP_RUNG_HELP = "Kind strip"


def _help_surface(ctx: FocusContext, focus: FocusFacts) -> str:
    if focus.widget_id in RAIL_HANDLE_IDS:
        return "pane grip"
    if ctx in HELP_SURFACES:
        return HELP_SURFACES[ctx]
    if not EDITOR_VIEW_IDS.isdisjoint(focus.ancestor_ids):
        return "editor"
    return "Inspector" if INSPECTOR_PANE_ID in focus.ancestor_ids else "work pane"


def _help_notes() -> tuple[str, ...]:
    """The Escape ladder as prose (spec 4.9: never key rows), the letter
    scope and where Ctrl+S works."""
    dot = f" {resolve_glyph(_SEPARATOR)} "
    ladder = dot.join(
        (
            "a field > leave it (an editor's field > its Cancel)",
            "a chat transcript > back to chats",
            "an open editor > cancel the edit",
            "the work pane > the list",
            "the list > clear the search, then the marks, then the kind strip",
            "the kind strip > nothing",
        )
    )
    return (
        f"Escape never leaves Roleplay: {ladder}.",
        "Letters act on the kind strip, a list or a pane grip only: never "
        "while typing, never on a button. More: User Guide > Roleplay.",
        "ctrl+s saves the character or persona editor you are in; anywhere "
        "else it does nothing.",
    )


def help_state(ctx: FocusContext, focus: FocusFacts, state: KeyState) -> RoleplayHelp:
    """F1's content for where focus is (spec 4.9; I4: F1 includes the footer).

    "Now" is every key chip the footer would show here, the ones its width
    drops included, then the keys the footer leaves to F1 (``del`` on the
    plain list); "Find and move" is the key table's find rows armed and
    advertised here.
    Both come from the projection check_action reads, so every row acts
    where F1 was opened. The Escape ladder is prose, never key rows.

    Args:
        ctx: The focus context.
        focus: The focused widget as plain values.
        state: What the keys read besides focus.

    Returns:
        The title, the key groups and the notes. The loaded name is put on
        one line and cut; the panel paints it with ``markup=False``.
    """
    kind = ITEM_KINDS[KIND_FOR_MODE.get(state.mode, "character")][2]
    surface = _help_surface(ctx, focus)
    title = f"Roleplay keys {resolve_glyph('—')} {kind} {resolve_glyph(_SEPARATOR)} {surface}"
    if state.loaded_name:
        name = ellipsize_cells(_one_line(state.loaded_name), HELP_NAME_MAX_CELLS)
        title += f" ({name} open)"
    find_chips = {row.chip for row in KEY_TABLE if row.group == "find"}
    enter = _enter_label(ctx, focus, state)  # plain: the footer's is escaped
    now = [
        (action.key, enter if action.key == "enter" else action.label)
        for action in footer_context(ctx, focus, state).actions
        if action.key and action.key not in find_chips
    ]
    shown = {key for key, _ in now}
    now += [
        pair
        for row in KEY_TABLE
        if row.group == "now" and not row.footer and row.help
        if row.chip not in shown and _offered(row, ctx, state)
        for pair in row.help
    ]
    rung = escape_rung(ctx, focus, state)
    if rung is not None and rung.number == 10:
        now.append(("esc", KIND_STRIP_RUNG_HELP))
    find = [
        pair
        for row in KEY_TABLE
        if row.group == "find" and _offered(row, ctx, state)
        for pair in (row.help or ((row.chip, row.label),))
    ]
    groups = tuple(
        (heading, tuple(rows))
        for heading, rows in ((f"Now ({kind} {surface})", now), ("Find and move", find))
        if rows
    )
    return RoleplayHelp(title, groups, _help_notes())


__all__ = [
    "ALSO_IN_ID_PREFIX",
    "ALSO_IN_LABEL",
    "ALSO_IN_ORDER",
    "ARRIVAL_FOCUS_ID",
    "CHIP_CHROME_CELLS",
    "CONTROL_GAP_CELLS",
    "CONVERSATIONS_LIST_ID",
    "CONVERSATIONS_SEARCH_ID",
    "DELETE_MODAL_MAX_NAMES",
    "EDITOR_CANCEL_IDS",
    "EDITOR_VIEW_IDS",
    "ENTER_LABELS",
    "ENTER_LABEL_MAX_CELLS",
    "ENTRIES_IDS",
    "FIELD_BODY_IDS",
    "FOCUS_CONTEXTS",
    "FOOTER_SOURCE",
    "GUIDE_FOCUS_ROWS",
    "HEADER_PADDING_CELLS",
    "HEADER_TITLE",
    "HELP_NAME_MAX_CELLS",
    "HELP_SURFACES",
    "INSPECTOR_PANE_ID",
    "ITEMS_PANE_ID",
    "ITEM_GAP_CELLS",
    "ITEM_KINDS",
    "KEY_TABLE",
    "KIND_FOR_MODE",
    "KIND_GAP_CELLS",
    "KIND_STRIP_RUNG_HELP",
    "LAST_DEGRADE_STEP",
    "LEAVES_SCREEN_CLASSES",
    "LEAVES_SCREEN_IDS",
    "LOADING_DELAY_SECONDS",
    "MODE_CHIP_IDS",
    "MODE_DESCRIPTORS",
    "MODE_FOR_KIND",
    "MODE_LABELS",
    "NAME_TAIL_CELLS",
    "NEW_BLANK_FOR_MODE",
    "NOT_FOUND_ELSEWHERE",
    "NO_MATCH_ECHO_MAX_CELLS",
    "PORTRAIT_NEEDS_LOCAL",
    "RAIL_COLLAPSE_CELLS",
    "RAIL_HANDLE_IDS",
    "RAIL_TITLE",
    "RAIL_TITLE_CHROME_CELLS",
    "ROLEPLAY_PANE_CLASS_NAMES",
    "SAVE_NOTHING_CHIP",
    "SAVE_NO_CHANGES_CHIP",
    "SAVE_REGIONS",
    "SCENT_MAX_CELLS",
    "SCREEN_CONTENT_ID",
    "SEARCH_CHROME_CELLS",
    "SERVER_CHARACTERS_READ_ONLY",
    "SERVER_LABEL_MAX_CELLS",
    "SERVER_SORT_KEY",
    "SNIPPET_MAX_CELLS",
    "SORT_LABELS",
    "STATUS_CHROME_CELLS",
    "TAG_MAX_CELLS",
    "TOOLBAR_CONTROLS",
    "TOOLBAR_SEARCH_MIN_CELLS",
    "TWO_LINE_MAX_ITEMS",
    "TWO_LINE_MIN_WIDTH",
    "UNMEASURED_WIDTH",
    "UNSAVED_CHIP",
    "UNSAVED_CHIP_SHORT",
    "UNSAVED_SHORT_BELOW_COLUMNS",
    "WLIST_IDS",
    "WORK_AREA_ID",
    "WORK_PANE_IDS",
    "AlsoInTarget",
    "Collection",
    "DeleteModalCopy",
    "DraftSnapshotLike",
    "EscapeRung",
    "FocusContext",
    "FocusFacts",
    "ItemPrompt",
    "KeyHint",
    "KeyLayout",
    "KeyRow",
    "KeyState",
    "ListAnchor",
    "ListFence",
    "ListWindowRequest",
    "ListWindowState",
    "Literal",
    "Mapping",
    "MarksBarView",
    "NewChoice",
    "NoMatchView",
    "Protocol",
    "RoleplayHeaderInputs",
    "RoleplayHeaderView",
    "RoleplayHelp",
    "SaveTarget",
    "Sequence",
    "ShortcutAction",
    "ShortcutContext",
    "ToolbarFit",
    "WindowIntent",
    "WorkbenchHeaderState",
    "armed_keys",
    "build_header_view",
    "build_item_prompt",
    "cell_len",
    "character_scent",
    "dataclass",
    "datetime",
    "delete_modal_copy",
    "deleted_toast",
    "dictionary_scent",
    "editor_save",
    "ellipsize_cells",
    "empty_kind_text",
    "escape_from_field",
    "escape_markup",
    "escape_rung",
    "field",
    "fit_header_item",
    "fit_items_toolbar",
    "focus_context",
    "footer_context",
    "get_args",
    "guide_key_rows",
    "gutter_mark_columns",
    "header_item",
    "header_kind",
    "help_state",
    "hidden_mark_count",
    "import_label",
    "import_landed_toast",
    "import_landing",
    "imported_toast",
    "initial_header_state",
    "item_density",
    "item_gutter",
    "items_border_title",
    "key_armed",
    "leaves_screen",
    "loaded_position",
    "loading_text",
    "lore_scent",
    "marks_bar_view",
    "marks_cleared_toast",
    "middle_ellipsize_cells",
    "mode_descriptor",
    "new_chooser_options",
    "new_option_ids",
    "no_match_view",
    "persona_scent",
    "plural",
    "purpose_line",
    "relative_age",
    "resolve_glyph",
    "roleplay_has_unsaved_work",
    "runtime_server_label",
    "same_list",
    "search_placeholder",
    "sort_label",
    "sort_tooltip",
    "timezone",
    "toolbar_controls",
    "turned_off_toast",
    "window_wants_more",
]
