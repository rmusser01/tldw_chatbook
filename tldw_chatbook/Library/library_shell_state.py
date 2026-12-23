"""Pure Library shell rail state builders."""

from __future__ import annotations

from dataclasses import dataclass

from rich.cells import cell_len

# task-4023 AC#7: no "on the left" -- at ≤100 columns the shell shows one
# pane at a time (the rail fills the width and this canvas is hidden), so
# spatial copy was width-dependent nonsense. The copy now holds at every
# width the layout can take.
LIBRARY_CANVAS_LANDING_COPY = "Search everything, pick a section, or add something new."

LIBRARY_ROW_BROWSE_CONVERSATIONS = "browse-conversations"
LIBRARY_ROW_BROWSE_MEDIA = "browse-media"
LIBRARY_ROW_BROWSE_NOTES = "browse-notes"
# Value follows the sibling "browse-*" convention: the rail widget renders
# the row's DOM id as LIBRARY_RAIL_ROW_PREFIX ("library-row-") + row_id,
# i.e. "#library-row-browse-prompts" -- the id the task brief names.
LIBRARY_ROW_BROWSE_PROMPTS = "browse-prompts"
# Skills sub-project Task 1: same "browse-*" convention, rendered right after
# Prompts in the Browse section -- "#library-row-browse-skills". Until the
# Skills canvas lands (Task 3), the row is inert-but-selectable: pressing it
# just selects the row and falls through to the shell's generic empty-canvas
# landing path (no ``elif shell.canvas_kind == "skills"`` branch exists yet
# in library_screen.py's compose).
LIBRARY_ROW_BROWSE_SKILLS = "browse-skills"
LIBRARY_ROW_BROWSE_SEARCH = "browse-search"
LIBRARY_ROW_BROWSE_COLLECTIONS = "browse-collections"
LIBRARY_ROW_ARTIFACTS_ALL = "artifacts-all"
LIBRARY_ROW_ARTIFACTS_REPORTS = "artifacts-reports"
LIBRARY_ROW_ARTIFACTS_CHATBOOKS = "artifacts-chatbooks"
LIBRARY_ROW_ARTIFACTS_DREAMS = "artifacts-dreams"
LIBRARY_ROW_CREATE_NOTE = "create-note"
LIBRARY_CANVAS_KIND_NOTES_CREATE = "notes-create"
# The three Study staging (handoff) rows -- consumers that need "is this a
# study handoff row" import these rather than repeating the literals
# (Qodo PR-1488 #2; the study_rows definitions below are the canonical use).
LIBRARY_ROW_CREATE_STUDY = "create-study"
LIBRARY_ROW_CREATE_FLASHCARDS = "create-flashcards"
LIBRARY_ROW_CREATE_QUIZZES = "create-quizzes"
# Task 8b D1: "New prompt" -- unlike LIBRARY_ROW_CREATE_NOTE (its own
# "notes-create" canvas kind, a landing chooser of Blank/template rows),
# this row's target_id is "prompts" itself: it reuses the SAME canvas kind
# Browse > Prompts targets. The screen distinguishes "opened via Browse" vs
# "opened via New prompt" by view/selection state
# (`_prompts_state.view == "editor"` plus a `prompt_id=None` sentinel),
# not by a separate canvas kind -- see library_screen.py's
# `_enter_library_prompt_create_editor`.
LIBRARY_ROW_CREATE_PROMPT = "create-prompt"
# Skills sub-project (skills-200 spec, "Create > New skill"): same shape as
# LIBRARY_ROW_CREATE_PROMPT above -- its target_id is "skills" itself (the
# SAME canvas kind Browse > Skills targets), not a dedicated "skills-create"
# canvas kind. The screen distinguishes "opened via Browse" vs "opened via
# New skill" by ``_selected_skill_name`` being empty (the same sentinel
# ``_save_library_skill``'s ``is_create`` already reads) -- see
# library_screen.py's ``_enter_library_skill_create_editor``.
LIBRARY_ROW_CREATE_SKILL = "create-skill"
LIBRARY_ROW_INGEST_MEDIA = "ingest-import-media"
LIBRARY_ROW_INGEST_EXPORT = "ingest-export"

# Export packages local DB content directly (the chatbook creator reads
# local DBs, never a server) -- when a server source is active, the row
# renders disabled with this tooltip rather than offering a control that
# would silently export nothing (or the wrong content). Mirrors the
# scope-service gating pattern (F4 design spec, "Entry points").
LIBRARY_EXPORT_SERVER_DISABLED_TOOLTIP = "Export packages local content only."

# F-018: every disabled Library action says why. The three canvas
# "Export selected" actions share this pair -- reason while disabled,
# action description once a selection exists (the workspaces handoff
# button's pattern, library_screen.py `_workspace_handoff_action_state`).
LIBRARY_EXPORT_SELECTED_DISABLED_TOOLTIP = "Select one or more items to export them."
LIBRARY_EXPORT_SELECTED_TOOLTIP = "Export the selected items."

# task-2853: the Media canvas's "Delete selected" bulk action follows the
# same disabled/enabled tooltip pair as "Export selected" above.
LIBRARY_DELETE_SELECTED_DISABLED_TOOLTIP = "Select one or more items to delete them."
LIBRARY_DELETE_SELECTED_TOOLTIP = "Move the selected items to trash."

# TASK-34000.29 (N-14): the Notes select strip's Actions… chooser (Move to
# folder / Add keyword / Remove keyword) follows the same pair.
LIBRARY_NOTES_SELECT_ACTIONS_DISABLED_TOOLTIP = (
    "Select one or more notes to move them or change a keyword."
)
LIBRARY_NOTES_SELECT_ACTIONS_TOOLTIP = (
    "Move the selected notes to a folder, or add or remove a keyword on all of them."
)

# task-28242: the Media canvas's "Review selected" bulk action, same pair.
LIBRARY_REVIEW_SELECTED_DISABLED_TOOLTIP = "Select one or more items to review them."
LIBRARY_REVIEW_SELECTED_TOOLTIP = "Review the selected items, one by one."

# task-28007 AC#4: the Media canvas's "Analyze selected" bulk action, same
# pair. The provider-unready reason (from ``analysis_unavailable_reason``)
# replaces the disabled tooltip when there is nothing to dispatch to.
LIBRARY_ANALYZE_SELECTED_DISABLED_TOOLTIP = "Select one or more items to analyze them."
LIBRARY_ANALYZE_SELECTED_TOOLTIP = "Generate an analysis for the selected items."

# TASK-34000.32 (L-19, AC#5): the Media canvas's "Keywords…" bulk action,
# same pair.
LIBRARY_KEYWORDS_SELECTED_DISABLED_TOOLTIP = (
    "Select one or more items to change their keywords."
)
LIBRARY_KEYWORDS_SELECTED_TOOLTIP = "Add or remove one keyword on every selected item."

# task-32045 (critique #7 P2): Export/Review/Delete all gate on the same
# "nothing selected" condition, so unlike Analyze (whose reason varies with
# provider readiness) they share ONE inline reason line rather than one
# per button.
LIBRARY_BULK_ACTIONS_NO_SELECTION_REASON = "Select items to enable."

# task-4023 AC#1 (RC-07): disabled state finally joins the product's
# non-colour vocabulary. Every disabled Library action label carries a
# leading "○" -- the existing ✓/○ pair's neutral glyph (ingest option
# toggles, sync status, RAG scope chips), extended rather than a new
# invention -- so the state survives monochrome rendering, colour-blind
# users, and low-contrast themes. The colour half of the fix (the 3:1
# Legible Disabled floor) is app-tier CSS in css/components/
# _agentic_terminal.tcss; this marker is the structural half.
LIBRARY_DISABLED_ACTION_MARKER = "○"

# task-32235 (critique #9 row 4): one meaning per glyph across every Library
# canvas. "○" used to carry three at once -- a disabled action, an unchecked
# source toggle, and a settled "skipped" outcome -- so the marker above keeps
# the meaning it was invented for (blocked/disabled, the only non-colour cue
# on dozens of tooltip-gated buttons) and the other two move here. The full
# legend, including the ones that already had a home: "█" leading is the
# keyboard cursor, "▸/▾" is disclosure, "✓" leading in a chooser is the
# active value (LIBRARY_CHOICE_ACTIVE_MARKER), "▸ " leading on a rail row is
# the destination you are on.
#: A checkbox the user toggles, checked.
LIBRARY_GLYPH_SELECTED = "☑"
#: The same checkbox, unchecked.
LIBRARY_GLYPH_UNSELECTED = "☐"
#: A settled outcome: this one finished.
LIBRARY_GLYPH_OUTCOME_DONE = "✓"
#: A settled outcome: this one failed.
LIBRARY_GLYPH_OUTCOME_FAILED = "✗"
#: A settled outcome: this one was never attempted.
LIBRARY_GLYPH_OUTCOME_SKIPPED = "–"

# task-32464 (controller's ruling, revisitable): radios are CARVED OUT of the
# checkbox pair rather than folded into it. A radio is a single-choice
# control; painting it "☑/☐" would promise a multi-select it does not offer,
# which is a worse lie than the glyph collision with the disabled marker. So
# the group itself disambiguates: exactly one sibling is "●" at all times,
# which is what tells the reader it is a chooser, while a bare "○" OUTSIDE a
# radio group keeps LIBRARY_DISABLED_ACTION_MARKER's blocked meaning.
#: A radio inside a radio group, chosen.
LIBRARY_GLYPH_RADIO_SELECTED = "●"
#: The same radio, not chosen (inside a radio group only).
LIBRARY_GLYPH_RADIO_UNSELECTED = "○"

# F-018 reason for the list canvases' Select toggle while the rendered
# list is empty -- previously the only disabled Library action with no
# reason anywhere at the control ("click does nothing, says nothing",
# re-critique RC-07).
LIBRARY_SELECT_TOGGLE_DISABLED_TOOLTIP = "Nothing here to select yet."

# task-32172: Sort re-pages the folder tree, but filter results come back
# ranked by the search seam, so the control cannot own their order. Reason
# and next step on the same line.
LIBRARY_NOTES_SORT_FILTERED_TOOLTIP = (
    "Filter results keep their own order. Clear the filter to sort."
)


#: Blank stand-in for the marker prefix, exactly as wide as it renders
#: (task-31635, critique #5 item 4). The marker is part of the LABEL, so an
#: action whose disabled state flips moved two cells under the cursor that
#: had just flipped it -- measured on the select-mode bulk row, where
#: crossing 0 -> 1 selected shifted "Delete" left as it became pressable.
#: Derived from the marker rather than hard-coded so the two can never
#: drift out of alignment.
LIBRARY_ACTION_LABEL_PAD = " " * (cell_len(LIBRARY_DISABLED_ACTION_MARKER) + 1)

#: TASK-34000.40 (N-33): Ctrl+S saves in every Library editor (ADR-299
#: refinement 2026-10-03). Controller ruling T9-g (2026-10-27): ONE sentence
#: for "nothing unsaved" -- the note Save button's answer, which the notes
#: session coordinator gives for a clean explicit save -- said by every
#: editor's Ctrl+S on its own status line, never with a toast.
LIBRARY_EDITOR_SAVE_NO_CHANGES = "Saved — no changes."
#: The key's refusals where an editor's Save is held (rule (c): said at the
#: editor, no focus moved), in ``library_disabled_reason_line``'s grammar.
LIBRARY_EDITOR_SAVE_BUSY_COPY = "Save unavailable — wait for the current update to finish."
LIBRARY_PROMPT_SAVE_BULK_PREVIEW_COPY = (
    "Save unavailable — this prompt is a read-only bulk preview."
)
LIBRARY_PROMPT_SAVE_NOT_LOADED_COPY = (
    "Save unavailable — this prompt's details did not load."
)
LIBRARY_SKILL_SAVE_DELETE_ARMED_COPY = (
    "Save unavailable — finish or cancel the delete first."
)
#: TASK-34000.36 L-28: Reset to built-in holds Save as Delete's confirm does.
LIBRARY_SKILL_SAVE_RESET_ARMED_COPY = (
    "Save unavailable — finish or cancel the reset first."
)
#: PR #3423 review m-6: a plugin-owned skill is read-only package content
#: (no Save; Plugins owns it), so its Ctrl+S says so -- never "no changes".
LIBRARY_SKILL_SAVE_PLUGIN_OWNED_COPY = (
    "Save unavailable — this skill is read-only plugin content."
)
#: The Media forms' answers (painted on the form's own status line): the
#: shared write interlock's existing wording, and the analysis save's own
#: in-flight guard (review I-3: a double or held Ctrl+S wrote two versions).
LIBRARY_MEDIA_CHANGE_IN_PROGRESS_COPY = "Media change in progress."
LIBRARY_MEDIA_ANALYSIS_ALREADY_SAVING_COPY = "Already saving."
#: TASK-34000.40 final review (m-2): the Folder files editor's Ctrl+S refusal
#: marker. Truthy for ``_library_editor_save_refusal``'s "would refuse" test
#: only; never user copy -- ``report_key_save`` owns the words a refused
#: folder-files save shows ("Save refused — …").
LIBRARY_FILE_NOTES_SAVE_REFUSED = "file_notes_save_refused"


def library_disabled_reason_line(label: str, reason: str) -> str:
    """One blocked control's reason, in the grammar this screen already uses.

    task-32549: a disabled Library action carries its "○" marker (the
    Library-wide blocked marker, task-32235) and its reason lives on a
    tooltip, which never renders in a TUI -- so the control said that it was
    unavailable and nothing else. This is the sentence for the shared
    ``.library-disabled-reason`` line that goes with the control, the same
    one "○ Server notes" has carried since task-32257.

    A LINE rather than the label, for all three controls, because every one
    of their rows is measured to the cell: the label spelling was written
    first and painted "○ Sort unavailable — clear the" against the grip on
    the 42-column pane a 100x30 terminal gives the Notes list
    (`wave4-caps/layout/layout-21-100x30-sort-reason`), which is exactly the
    clipping task-32544 and task-32557 fix. task-32261 had already had to
    hide the select strip's own counter to keep "Export selected" on that
    same pane.

    Args:
        label: The blocked control's plain label, without its marker.
        reason: Why it is blocked, with or without a trailing full stop.

    Returns:
        ``"<label> unavailable — <reason>"``.
    """
    return f"{label} unavailable — {reason.rstrip('.')}"


def library_selection_count_line(count: int, action_label: str) -> str:
    """The count under a select strip, naming what a zero count blocks.

    task-32549: "○ Export selected" said that exporting was off and nothing
    about why. Its own row has no cells for the reason -- task-32261 had to
    hide that strip's in-row counter to keep this very action on a
    42-column pane -- and a line of its own costs the tree a row on a
    20-row terminal (pinned by ``test_library_note_60x20_navigator_state_
    allocation``, which caught exactly that). The line directly under the
    strip already exists and already says "0 selected", so the blocked
    action is named there: same row budget, nothing new on screen.

    Args:
        count: Rows currently checked.
        action_label: The blocked action's own label, in whichever
            spelling this width uses ("Export selected" / "Export").

    Returns:
        ``"N selected"``, or ``"0 selected — <action> unavailable"``.
    """
    if count:
        return f"{count} selected"
    return f"0 selected — {action_label} unavailable"


def _resolve_library_glyph(glyph: str) -> str:
    """Resolve Unicode glyph to ASCII using glyph_fallback when loaded, else env fallback."""
    import os
    import sys

    glyph_mod = sys.modules.get("tldw_chatbook.Widgets.glyph_fallback")
    if glyph_mod is not None:
        resolve_fn = getattr(glyph_mod, "resolve_glyph", None)
        if callable(resolve_fn):
            return str(resolve_fn(glyph))
    flag = (
        os.environ.get("TLDW_ASCII_GLYPHS")
        or os.environ.get("ASCII_GLYPHS")
        or ""
    ).strip().lower()
    if flag in {"1", "true", "yes", "on"} and glyph == LIBRARY_DISABLED_ACTION_MARKER:
        return "o"
    return glyph


def library_disabled_action_label(
    label: str, disabled: bool, *, align: bool = False
) -> str:
    """Prefix ``label`` with the non-colour disabled marker when disabled.

    Args:
        label: The action's plain enabled label.
        disabled: Whether the control renders disabled.
        align: Whether the ENABLED label reserves the marker's own width, so
            the word holds its column across a disabled flip. Off by default:
            most Library actions never flip in place, and an unconditional
            two-cell indent would cost every one of them two cells of a pane
            whose floor is 36.

    Returns:
        ``"○ <label>"`` while disabled; ``label`` unchanged otherwise, or
        blank-padded to the same width when ``align``. A blocked control's
        REASON never goes here -- see ``library_disabled_reason_line``
        above for why (task-32549).
    """
    if disabled:
        return f"{_resolve_library_glyph(LIBRARY_DISABLED_ACTION_MARKER)} {label}"
    return f"{LIBRARY_ACTION_LABEL_PAD}{label}" if align else label


#: The one back-cue glyph every Library surface leads with (task-32553).
LIBRARY_BACK_CUE_MARKER = "‹"


def back_cue_label(destination: str) -> str:
    """Return the one "go back" wording: the cue, then where it goes.

    task-32553 (critique #3, assessor A, everyone): the same action had
    three names on three surfaces -- "‹ Notes" in the note editor, "Back to
    Notes" on the import stepper and the Add-from-files chooser, and "Back
    to navigator" on the Session Git panel and the Folder-files work pane.
    task-32139 had already settled the grammar inside the editor; this is
    the same grammar for every other surface, so the cue is recognisable by
    shape and the word after it always names the destination.

    Args:
        destination: Where the control returns to, as the reader would name
            it -- "Notes", "Files", or the editor's compact "Back to list".

    Returns:
        ``"‹ <destination>"``.
    """
    return f"{LIBRARY_BACK_CUE_MARKER} {destination}"


# task-4023 AC#5: "▸" carried three meanings on one screen -- selected-row
# prefix ("▸ Media"), collapsed-disclosure suffix ("Details ▸"), AND the
# silent value-cycler suffix ("type: All ▸"), where it looked like a
# disclosure but silently advanced a hidden option set. Convention after
# that task, extended by task-14902: leading "▸ " marks the selected row
# of a list; a trailing "▸/▾" pair on a section HEADER is disclosure
# state; "⇄" is a cycle control (press to advance -- since task-14902 the
# only surviving cyclers are genuine two-option TOGGLES, and the glyph
# sits BETWEEN the two options with the "✓" marker on the active one:
# "mode: ✓ Search ⇄ RAG Answer"); a plain "name: value" Button with no
# glyph is a CHOOSER-OPENER (the Notes Sort precedent -- press swaps in a
# one-row choice strip, "✓ " prefixing the active option, Escape/second
# press cancels).
LIBRARY_CYCLE_MARKER = "⇄"

#: The non-colour active-option marker shared by every choice strip and
#: kept toggle (extends the product's existing ``✓/○`` vocabulary -- the
#: Notes Sort strip and the sync panel's direction/conflict groups used
#: it first; task-14902 makes it the one marker for "this option is the
#: active one").
LIBRARY_CHOICE_ACTIVE_MARKER = "✓"


def library_choice_label(name: str, value: str) -> str:
    """Build a chooser-opener Button label: ``"{name}: {value}"``.

    task-14902: one source for every Library control whose press OPENS a
    direct-pick surface (the choice strips on media type / prompts sort /
    skills sort / export quality, and the prompt-collection manager
    modal). Deliberately glyph-free: ``⇄`` means "press to advance", and
    these controls no longer advance.

    Args:
        name: The control's subject (e.g. ``"type"``).
        value: The currently active option, already display-safe.

    Returns:
        The chooser Button's label text.
    """
    return f"{name}: {value}"


def library_choice_tooltip(subject: str, options: "tuple[str, ...] | list[str]") -> str:
    """Build a chooser-opener's tooltip naming the pick interaction.

    Replaces ``library_cycle_tooltip``'s "Cycles ..." copy on the
    converged controls -- a press shows the options to pick from, it does
    not cycle, so the tooltip must not claim it does.

    Args:
        subject: What is being picked, e.g. ``"media type"``.
        options: The full option set, in display order.

    Returns:
        ``"Press to pick {subject}: A · B · C."`` (or the generic line
        when the option set is empty/dynamic).
    """
    listing = " · ".join(str(option) for option in options if str(option))
    if not listing:
        return f"Press to pick {subject}."
    return f"Press to pick {subject}: {listing}."


def library_toggle_label(
    name: str, options: "tuple[str, str]", active_index: int
) -> str:
    """Build a kept one-press toggle's label with the FULL option set.

    task-14902 AC#1: the surviving cyclers are genuine two-option toggles
    (Search/RAG mode, the skill editor's yes/no + inline/fork switches) --
    a choice strip would add a press to the most common action for zero
    information, so instead the whole option space moves onto the label:
    both options in stable order, ``✓`` on the active one, ``⇄`` between
    them keeping its press-advances meaning. One press IS a direct pick
    of the only other option.

    Args:
        name: The control's subject (e.g. ``"mode"``).
        options: Both options in canonical order (never reordered by
            activation, so the label stays spatially stable).
        active_index: Index (0 or 1) of the currently active option.

    Returns:
        e.g. ``"mode: ✓ Search ⇄ RAG Answer"``.
    """
    rendered = tuple(
        f"{LIBRARY_CHOICE_ACTIVE_MARKER} {option}" if index == active_index else option
        for index, option in enumerate(options)
    )
    return f"{name}: {rendered[0]} {LIBRARY_CYCLE_MARKER} {rendered[1]}"


@dataclass(frozen=True)
class LibraryRailRow:
    """One selectable row in the Library shell rail.

    Attributes:
        disabled: Whether this row's rail button should render disabled
            (unclickable). Only the Export row uses this today (server-
            mode gating) -- every other row is always enabled.
        disabled_tooltip: The tooltip shown while ``disabled`` is
            ``True``, overriding the row's normal title-as-tooltip.
            Ignored when ``disabled`` is ``False``.
    """

    row_id: str
    section_id: str
    title: str
    target_kind: str
    target_id: str
    count: int | None = None
    count_known: bool = True
    count_display: str = ""
    count_emphasis: str = ""
    disabled: bool = False
    disabled_tooltip: str = ""
    # F-014: one-line plain-language gloss for jargon rows (e.g. "search
    # everything" under "Search / RAG"), rendered by the rail as a dim
    # em-dash suffix on the same line. Empty on already-plain rows so the
    # rail doesn't stutter.
    subtitle: str = ""
    # F-014: True while this row's count is still being fetched -- the
    # rail renders a dim "(…)" placeholder (one count policy: placeholder
    # while loading, count when known, no suffix when the source is off).
    count_loading: bool = False
    # LIB-15: True for a row whose count is not fetched yet but WILL be
    # (e.g. Collections, whose capture count only loads on first visit --
    # see ``count_loading``'s own docstring for why it is NOT used for this
    # row: showing a "(…)" placeholder before any fetch has even started
    # would misrepresent an idle row as actively loading). Distinct from a
    # row like Search/RAG, whose ``count`` is ``None`` FOREVER by design
    # (an "off" source, not a pending one) -- without this flag the two
    # cases are indistinguishable from ``count``/``count_known`` alone.
    # ``_row_label``'s gloss-fit check reserves a stable minimum width for
    # this row's eventual count so the gloss's visibility does not flip the
    # instant the count arrives (the observed "Collections — saved captures" ->
    # "(0)", gloss silently dropping on the SAME terminal width just
    # because the count went from absent to a single digit).
    count_pending: bool = False
    # LIB-18: an abbreviated fallback for a single-word ``title`` that would
    # otherwise need a mid-word ellipsis cut at the rail's real minimum
    # width (120/100/80 columns all pin the rail to the same ~17-cell row
    # budget via its own ``min_width``). Empty for every row whose title
    # already fits comfortably. Used INSTEAD OF ellipsizing the full title
    # when the full title does not fit but ``short_title`` does -- never
    # itself further truncated except as an absolute last resort.
    short_title: str = ""


@dataclass(frozen=True)
class LibraryRailSectionState:
    """One Library shell rail section with its rows."""

    section_id: str
    title: str
    rows: tuple[LibraryRailRow, ...]


@dataclass(frozen=True)
class LibraryShellInput:
    """Adapter-provided input for Library shell state building."""

    media_count: int | None = None
    media_known: bool = True
    conversations_count: int | None = None
    conversations_known: bool = True
    notes_count: int | None = None
    notes_known: bool = True
    prompts_count: int | None = None
    prompts_known: bool = True
    skills_count: int | None = None
    skills_known: bool = True
    collections_count: int | None = None
    collections_known: bool = True
    #: task-32103: True when the count read FAILED or timed out. The row
    #: paints "(—)" instead of nothing, so a broken read is not mistaken for
    #: a source whose count is off by design (Search / RAG). The Details
    #: block carries the deadline sentence that explains it.
    collections_count_unavailable: bool = False
    runtime_source: str = "local"
    server_label: str | None = None
    details_lines: tuple[str, ...] = ()
    study_decks_count: int | None = None
    flashcards_due_count: int | None = None
    quizzes_count: int | None = None
    # F-014: True while the local source snapshot is still in flight --
    # every row whose count rides that snapshot renders the dim "(…)"
    # placeholder instead of a misleading "(0)" or a blank. Collections
    # is excluded (its count is fetched lazily on the first canvas visit).
    counts_loading: bool = False


@dataclass(frozen=True)
class LibraryShellState:
    """Full Library shell display state: header, rail sections, canvas."""

    header_line: str
    sections: tuple[LibraryRailSectionState, ...]
    details_lines: tuple[str, ...]
    selected_row_id: str
    canvas_kind: str
    canvas_target: str
    canvas_empty_copy: str


def build_library_shell_state(
    state: LibraryShellInput, *, selected_row_id: str = ""
) -> LibraryShellState:
    """Build the Library shell rail + canvas display state.

    Args:
        state: Adapter-provided Library shell input.
        selected_row_id: Explicit row selection; defaults to empty (landing canvas).

    Returns:
        Immutable shell state: header line, rail sections, details lines,
        and the canvas for the selected row (or landing canvas when
        nothing is selectable).
    """
    # Build the fixed row table
    browse_rows = (
        LibraryRailRow(
            row_id=LIBRARY_ROW_BROWSE_MEDIA,
            section_id="browse",
            title="Media",
            target_kind="canvas",
            target_id="media",
            count=state.media_count,
            count_known=state.media_known,
            # task-2236 (R2): glosses fit the rail's realistic
            # width budget (<=25 content cells with title+count).
            subtitle="your files",
            count_loading=state.counts_loading,
        ),
        LibraryRailRow(
            row_id=LIBRARY_ROW_BROWSE_CONVERSATIONS,
            section_id="browse",
            title="Conversations",
            target_kind="canvas",
            target_id="conversations",
            count=state.conversations_count,
            count_known=state.conversations_known,
            count_loading=state.counts_loading,
            # LIB-18: "Conversations" (13 cells) does not fit the rail's
            # real ~17-cell row budget alongside a count without ellipsis-
            # cutting mid-word ("Conversa..."). "Chats" is the app's own
            # existing short label for this concept (see workspace.py's
            # DEFAULT_WORKSPACE_ID label and conversation_browser_state.py).
            short_title="Chats",
        ),
        LibraryRailRow(
            row_id=LIBRARY_ROW_BROWSE_NOTES,
            section_id="browse",
            title="Notes",
            target_kind="canvas",
            target_id="notes",
            count=state.notes_count,
            count_known=state.notes_known,
            count_loading=state.counts_loading,
        ),
        LibraryRailRow(
            # Row click resolves target_id "prompts" as its canvas_kind
            # below; the screen's compose_content (Task 3) renders
            # LibraryPromptsListCanvas for that kind -- no registry change
            # needed here, the row -> canvas_kind mapping already existed
            # from Task 1.
            row_id=LIBRARY_ROW_BROWSE_PROMPTS,
            section_id="browse",
            title="Prompts",
            target_kind="canvas",
            target_id="prompts",
            count=state.prompts_count,
            count_known=state.prompts_known,
            # task-2859 item 2: "AI asks" (jargon noun for "the things you
            # ask the AI") read as cryptic in UAT -- "reuse" is plain
            # language. Live-verified at 170x50 (the plan's required
            # verification width): two longer drafts ("saved
            # instructions", then "reuse text") both silently dropped at
            # this exact width even though a hand-computed budget check
            # said they should fit -- "Prompts" is one cell longer than
            # "Skills", and the F-015 "gloss renders whole or not at all"
            # rule is unforgiving of being even one cell over. Kept short
            # with margin rather than re-deriving the rail's exact
            # available width precisely.
            subtitle="reuse",
            count_loading=state.counts_loading,
        ),
        LibraryRailRow(
            # Task 1: row exists and is selectable now; its canvas (Task 3)
            # does not exist yet, so selecting it falls through to the
            # shell's generic empty-canvas landing path -- see
            # ``LIBRARY_ROW_BROWSE_SKILLS``'s comment above.
            row_id=LIBRARY_ROW_BROWSE_SKILLS,
            section_id="browse",
            title="Skills",
            target_kind="canvas",
            target_id="skills",
            count=state.skills_count,
            count_known=state.skills_known,
            subtitle="AI add-ons",
            count_loading=state.counts_loading,
        ),
        LibraryRailRow(
            row_id=LIBRARY_ROW_BROWSE_COLLECTIONS,
            section_id="browse",
            title="Collections",
            target_kind="canvas",
            target_id="collections",
            count=state.collections_count,
            count_known=state.collections_known,
            count_display=" (—)" if state.collections_count_unavailable else "",
            subtitle="captures",
            # Collections' authority-qualified capture count is fetched lazily
            # on first canvas
            # visit), unlike every other counts_loading row -- flagging it
            # pending (rather than "off", Search/RAG's case) lets the
            # gloss-fit check reserve stable width for the count that is
            # coming, so the gloss does not silently drop the instant the
            # count arrives at the same terminal width.
            count_pending=True,
            # "Collections" fits the narrow rail only while its count stays
            # short; "Captures" is the truthful fallback once a
            # longer count would otherwise force a mid-word cut.
            short_title="Captures",
        ),
        LibraryRailRow(
            row_id=LIBRARY_ROW_BROWSE_SEARCH,
            section_id="browse",
            title="Search / RAG",
            target_kind="canvas",
            target_id="search",
            count=None,
            count_known=True,
            subtitle="find all",
        ),
    )

    artifact_rows = (
        LibraryRailRow(
            row_id=LIBRARY_ROW_ARTIFACTS_ALL,
            section_id="artifacts",
            title="All artifacts",
            target_kind="canvas",
            target_id=LIBRARY_ROW_ARTIFACTS_ALL,
        ),
        LibraryRailRow(
            row_id=LIBRARY_ROW_ARTIFACTS_CHATBOOKS,
            section_id="artifacts",
            title="Chatbooks",
            target_kind="canvas",
            target_id=LIBRARY_ROW_ARTIFACTS_CHATBOOKS,
        ),
        LibraryRailRow(
            row_id=LIBRARY_ROW_ARTIFACTS_REPORTS,
            section_id="artifacts",
            title="Reports",
            target_kind="canvas",
            target_id=LIBRARY_ROW_ARTIFACTS_REPORTS,
        ),
        LibraryRailRow(
            row_id=LIBRARY_ROW_ARTIFACTS_DREAMS,
            section_id="artifacts",
            title="Dreams",
            target_kind="canvas",
            target_id=LIBRARY_ROW_ARTIFACTS_DREAMS,
        ),
    )

    create_rows = (
        LibraryRailRow(
            row_id=LIBRARY_ROW_CREATE_NOTE,
            section_id="create",
            title="New note",
            target_kind="canvas",
            target_id=LIBRARY_CANVAS_KIND_NOTES_CREATE,
            count=None,
            count_known=True,
        ),
        LibraryRailRow(
            row_id=LIBRARY_ROW_CREATE_PROMPT,
            section_id="create",
            title="New prompt",
            target_kind="canvas",
            target_id="prompts",
            count=None,
            count_known=True,
        ),
        LibraryRailRow(
            row_id=LIBRARY_ROW_CREATE_SKILL,
            section_id="create",
            title="New skill",
            target_kind="canvas",
            target_id="skills",
            count=None,
            count_known=True,
        ),
    )

    # F-017: the Study rows are handoffs, not creation verbs -- every one
    # opens the Study destination ("Continue in Study" per
    # LIBRARY_STUDY_HANDOFF_MODES), so they group under their own "Study"
    # section between Create and Import / Export. Row ids stay
    # "create-*": they are long-published DOM ids (tests and deep links
    # press them); the section_id carries the regrouping.
    study_rows = (
        LibraryRailRow(
            row_id=LIBRARY_ROW_CREATE_STUDY,
            section_id="study",
            title="Study decks",
            target_kind="handoff",
            target_id="study",
            count=state.study_decks_count,
            count_known=True,
            count_loading=state.counts_loading,
        ),
        LibraryRailRow(
            row_id=LIBRARY_ROW_CREATE_FLASHCARDS,
            section_id="study",
            title="Flashcards",
            target_kind="handoff",
            target_id="flashcards",
            count=None,
            count_known=True,
            count_display=(
                f" due: {state.flashcards_due_count}"
                if state.flashcards_due_count is not None
                else ""
            ),
            count_emphasis=(
                ("bright" if state.flashcards_due_count > 0 else "dim")
                if state.flashcards_due_count is not None
                else ""
            ),
            count_loading=state.counts_loading,
            # LIB-18: "Flashcards" (10 cells) plus its own longer
            # " due: N" count display (vs. the default " (N)") leaves less
            # budget than any other row -- "Cards" is the common shorthand
            # (matches Anki's own terminology) and reads fine paired with
            # the row's own "due: N" suffix for context.
            short_title="Cards",
        ),
        LibraryRailRow(
            row_id=LIBRARY_ROW_CREATE_QUIZZES,
            section_id="study",
            title="Quizzes",
            target_kind="handoff",
            target_id="quizzes",
            count=state.quizzes_count,
            count_known=True,
            count_loading=state.counts_loading,
        ),
    )

    # Computed up front (not just in the header-line block below) since
    # the Export row's server-mode gating also depends on it.
    runtime_source = str(state.runtime_source or "local").strip().lower()
    export_row_disabled = runtime_source == "server"

    ingest_rows = (
        LibraryRailRow(
            row_id=LIBRARY_ROW_INGEST_MEDIA,
            section_id="ingest",
            # task-2857 (Library UAT 2026-08-06, LIB-10): one canonical verb
            # ("Import") across rail, canvas header, empty states, buttons
            # and toasts -- supersedes task-2235 (R2)'s "Add content…",
            # which disagreed with the canvas it opened ("Import media"),
            # the Start button, and the completion toast, all of which
            # already said "ingest"/"import" inconsistently.
            title="Import…",
            target_kind="canvas",
            target_id="ingest-media",
            count=None,
            count_known=True,
        ),
        LibraryRailRow(
            row_id=LIBRARY_ROW_INGEST_EXPORT,
            section_id="ingest",
            title="Export",
            target_kind="canvas",
            target_id="export",
            count=None,
            count_known=True,
            disabled=export_row_disabled,
            disabled_tooltip=(
                LIBRARY_EXPORT_SERVER_DISABLED_TOOLTIP if export_row_disabled else ""
            ),
        ),
    )

    sections = (
        LibraryRailSectionState(section_id="browse", title="Browse", rows=browse_rows),
        LibraryRailSectionState(
            section_id="artifacts", title="Artifacts", rows=artifact_rows
        ),
        LibraryRailSectionState(section_id="create", title="Create", rows=create_rows),
        LibraryRailSectionState(section_id="study", title="Study", rows=study_rows),
        LibraryRailSectionState(
            section_id="ingest", title="Import / Export", rows=ingest_rows
        ),
    )

    # Build header line
    if runtime_source == "server":
        server_label = str(state.server_label or "unknown").strip()
        header_line = f"Library | Server: {server_label}"
    else:
        header_line = "Library | Local"

    # Resolve canvas by selection
    all_rows = {row.row_id: row for section in sections for row in section.rows}
    selected_row = all_rows.get(selected_row_id)

    if selected_row is None:
        # No valid selection; use landing canvas
        canvas_kind = "empty"
        canvas_target = ""
        canvas_empty_copy = LIBRARY_CANVAS_LANDING_COPY
    elif selected_row.target_kind == "canvas":
        # Canvas rows resolve to their target canvas
        canvas_kind = selected_row.target_id
        canvas_target = ""
        canvas_empty_copy = LIBRARY_CANVAS_LANDING_COPY
    elif selected_row.target_kind == "handoff":
        # Handoff rows (study/flashcards/quizzes) resolve to the handoff
        # canvas: a Library-owned trio plus the Study handoff detail widget.
        canvas_kind = "handoff"
        canvas_target = selected_row.target_id
        canvas_empty_copy = LIBRARY_CANVAS_LANDING_COPY
    else:
        # Screen rows and others resolve to empty canvas
        canvas_kind = "empty"
        canvas_target = ""
        canvas_empty_copy = LIBRARY_CANVAS_LANDING_COPY

    return LibraryShellState(
        header_line=header_line,
        sections=sections,
        details_lines=state.details_lines,
        selected_row_id=selected_row_id if selected_row is not None else "",
        canvas_kind=canvas_kind,
        canvas_target=canvas_target,
        canvas_empty_copy=canvas_empty_copy,
    )
