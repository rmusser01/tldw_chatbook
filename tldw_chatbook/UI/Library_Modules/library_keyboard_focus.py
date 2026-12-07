"""Library keyboard save, filter-focus, and entry-focus helpers (LIB-09, LIB-17, LIB-18)."""

from __future__ import annotations

from typing import Any

from textual.css.query import NoMatches, QueryError
from textual.widget import Widget
from textual.widgets import Button, Input

from tldw_chatbook.Library.library_rail_state import LibraryLifecycle
from tldw_chatbook.Library.library_shell_state import (
    LIBRARY_ROW_BROWSE_COLLECTIONS,
    LIBRARY_ROW_BROWSE_CONVERSATIONS,
    LIBRARY_ROW_BROWSE_MEDIA,
    LIBRARY_ROW_BROWSE_PROMPTS,
    LIBRARY_ROW_BROWSE_SEARCH,
    LIBRARY_ROW_BROWSE_SKILLS,
    LIBRARY_ROW_CREATE_PROMPT,
    LIBRARY_ROW_CREATE_SKILL,
    LIBRARY_ROW_INGEST_EXPORT,
    LIBRARY_ROW_INGEST_MEDIA,
)
from tldw_chatbook.UI.Library_Modules.screen_constants import (
    LIBRARY_STUDY_HANDOFF_ROW_IDS,
    _LIBRARY_SLASH_CANVAS_FILTERS,
)


def _query_visible_enabled_button(screen: Any, selector: str) -> Button | None:
    """Return a mounted, visible, enabled Button for ``selector``, or None."""
    try:
        button = screen.query_one(selector, Button)
    except (NoMatches, QueryError):
        return None
    if not button.display or button.disabled:
        return None
    return button


def _widget_has_focus_within(screen: Any, container_selector: str) -> bool:
    """Return True when ``screen.focused`` sits inside ``container_selector``."""
    focused = getattr(screen, "focused", None)
    if focused is None:
        return False
    try:
        container = screen.query_one(container_selector, Widget)
    except (NoMatches, QueryError):
        return False
    return container in getattr(focused, "ancestors_with_self", ())


def active_saveable_editor(screen: Any) -> tuple[str, str] | None:
    """Return ``(editor_kind, footer_label)`` for the active non-skill editor.

    Skills keep their own ``library_skill_save`` binding so existing Skills
    gates and tests stay untouched. Every other Library editor routes through
    this single resolver for both ``Ctrl+S`` execution and footer honesty
    (LIB-09 / ADR-299).
    """
    if not getattr(screen, "is_mounted", False):
        return None

    # 1. File Notes workspace (Folder files mode)
    file_notes_active = getattr(screen, "_file_notes_active", None)
    if callable(file_notes_active) and file_notes_active():
        try:
            workspace = screen.query_one("#library-file-notes-workspace", Widget)
        except (NoMatches, QueryError):
            workspace = None
        if workspace is not None and getattr(workspace, "_active_path", None):
            return ("file_note", "save file")

    # 2. Database Notes editor
    notes_active = getattr(screen, "_library_notes_workflow_active", None)
    if callable(notes_active) and notes_active():
        notes_state = getattr(screen, "_notes_state", None)
        if notes_state is not None and not getattr(
            notes_state, "confirming_delete", False
        ):
            if _query_visible_enabled_button(screen, "#library-note-save") is not None:
                return ("note", "save note")

    # 3. Prompts editor (Basic, Advanced, and Text Mix-in)
    prompt_active = getattr(screen, "_library_prompt_editor_active", None)
    if callable(prompt_active) and prompt_active():
        prompts_state = getattr(screen, "_prompts_state", None)
        if prompts_state is not None and not getattr(
            prompts_state, "mutation_in_flight", False
        ):
            if (
                _query_visible_enabled_button(screen, "#library-prompt-save")
                is not None
            ):
                return ("prompt", "save prompt")

    # 4. Media metadata & analysis editors
    if getattr(screen, "_library_selected_row_id", "") == LIBRARY_ROW_BROWSE_MEDIA:
        if (
            _query_visible_enabled_button(screen, "#library-media-edit-save")
            is not None
        ):
            return ("media_edit", "save media")
        if (
            _query_visible_enabled_button(screen, "#library-media-analysis-save")
            is not None
        ):
            return ("media_analysis", "save analysis")

    return None


def focused_saveable_editor_chip(screen: Any) -> tuple[str, str] | None:
    """Return ``('ctrl+s', label)`` ONLY while a saveable editor holds focus."""
    active = active_saveable_editor(screen)
    if active is None:
        return None
    kind, label = active
    container_map = {
        "file_note": "#library-file-notes-workspace",
        "note": "#library-note-work-pane",
        "prompt": "#library-prompts-canvas",
        "media_edit": "#library-media-viewer",
        "media_analysis": "#library-media-viewer",
    }
    selector = container_map.get(kind)
    if selector is None:
        return None
    if kind == "prompt" and not _widget_has_focus_within(screen, selector):
        # Prompts adaptive reader hosts the editor in #library-prompt-work-pane.
        if not _widget_has_focus_within(screen, "#library-prompt-work-pane"):
            return None
        return ("ctrl+s", label)
    if not _widget_has_focus_within(screen, selector):
        return None
    return ("ctrl+s", label)


def trigger_library_editor_save(screen: Any) -> bool:
    """Execute ``Ctrl+S`` for the active non-skill Library editor (LIB-09)."""
    active = active_saveable_editor(screen)
    if active is None:
        return False
    kind, _label = active
    if kind == "file_note":
        try:
            workspace = screen.query_one("#library-file-notes-workspace", Widget)
        except (NoMatches, QueryError):
            return False
        flush = getattr(workspace, "flush_pending_work", None)
        if callable(flush):
            screen.run_worker(
                flush(),
                exclusive=False,
                group="file-notes-save",
            )
            return True
        return False

    button_by_kind = {
        "note": "#library-note-save",
        "prompt": "#library-prompt-save",
        "media_edit": "#library-media-edit-save",
        "media_analysis": "#library-media-analysis-save",
    }
    selector = button_by_kind.get(kind)
    if selector is None:
        return False
    button = _query_visible_enabled_button(screen, selector)
    if button is None:
        return False
    button.press()
    return True


def _expand_collapsed_items_if_needed(screen: Any, row_id: str) -> None:
    """Ensure the active adaptive reader's Items pane is open before focusing filter."""
    if row_id.startswith("artifacts-"):
        try:
            artifacts_shell = screen.query_one("#library-artifacts-reader-shell", Widget)
        except (NoMatches, QueryError):
            return
        ensure_open = getattr(artifacts_shell, "ensure_items_open", None)
        if callable(ensure_open):
            ensure_open()
            return
        grip = getattr(artifacts_shell, "items_grip", None)
        layout = getattr(artifacts_shell, "effective_layout", None)
        if grip is not None and layout is not None and not getattr(layout, "items_open", True):
            grip.press()
        return

    shell_by_row = {
        LIBRARY_ROW_BROWSE_CONVERSATIONS: "#library-conversations-reader-shell",
        LIBRARY_ROW_BROWSE_MEDIA: "#library-browse-reader-shell",
        LIBRARY_ROW_BROWSE_PROMPTS: "#library-prompts-reader-shell",
        LIBRARY_ROW_BROWSE_SKILLS: "#library-skills-reader-shell",
        LIBRARY_ROW_BROWSE_COLLECTIONS: "#library-collections-reader-shell",
    }
    shell_selector = shell_by_row.get(row_id)
    if shell_selector is None:
        return
    try:
        shell = screen.query_one(shell_selector, Widget)
    except (NoMatches, QueryError):
        return
    layout = getattr(shell, "effective_layout", None)
    grip = getattr(shell, "items_grip", None)
    if grip is not None and layout is not None and not getattr(layout, "items_open", True):
        grip.press()


def focus_library_slash_filter(screen: Any) -> bool:
    """Handle ``/`` across all Library list/search surfaces (LIB-17)."""
    row_id = str(getattr(screen, "_library_selected_row_id", "") or "")
    if row_id == LIBRARY_ROW_BROWSE_CONVERSATIONS:
        _expand_collapsed_items_if_needed(screen, row_id)
        try:
            screen.query_one("#library-conversations-filter", Input).focus()
        except (NoMatches, QueryError):
            return False
        return True

    if row_id.startswith("artifacts-"):
        _expand_collapsed_items_if_needed(screen, row_id)
        try:
            screen.query_one("#library-artifacts-search", Input).focus()
        except (NoMatches, QueryError):
            return False
        return True

    canvas_filter = _LIBRARY_SLASH_CANVAS_FILTERS.get(row_id)
    if canvas_filter is not None:
        _expand_collapsed_items_if_needed(screen, row_id)
        try:
            target = screen.query_one(canvas_filter, Input)
            if target.display:
                target.focus()
                return True
        except (NoMatches, QueryError):
            pass

    return False


def _focus_first_visible(screen: Any, selectors: tuple[str, ...]) -> bool:
    """Focus the first mounted, visible, focusable widget matching ``selectors``."""
    for selector in selectors:
        try:
            matches = screen.query(selector)
        except QueryError:
            continue
        for widget in matches:
            if (
                widget.display
                and widget.can_focus
                and not getattr(widget, "disabled", False)
            ):
                widget.focus()
                return True
    return False


def focus_library_route_entry(screen: Any, *, force: bool = False) -> bool:
    """Land focus on the active Library route's primary control (LIB-18).

    When ``force`` is False, preserves valid focus already inside
    ``#library-shell-grid`` unless it landed on ``#library-rail-collapse`` or
    a collapsed ``.library-pane-grip``.
    """
    if not getattr(screen, "is_mounted", False):
        return False
    try:
        if screen.app.screen is not screen:
            return False
    except Exception:
        return False

    if not force:
        focused = getattr(screen, "focused", None)
        if focused is not None:
            focused_id = str(getattr(focused, "id", "") or "")
            is_bad_landing = focused_id == "library-rail-collapse" or focused.has_class(
                "library-pane-grip"
            )
            try:
                shell_grid = screen.query_one("#library-shell-grid", Widget)
            except (NoMatches, QueryError):
                shell_grid = None
            if (
                shell_grid is not None
                and shell_grid in getattr(focused, "ancestors_with_self", ())
                and not is_bad_landing
            ):
                return False

    emergency_stage = getattr(screen, "_library_emergency_stage", None)
    if emergency_stage == "rail-only":
        return _focus_first_visible(
            screen,
            (
                "#library-search-input",
                ".library-rail-row",
                "#library-rail-explore-all",
            ),
        )

    row_id = str(getattr(screen, "_library_selected_row_id", "") or "")
    if not row_id:
        if getattr(screen, "_library_lifecycle", None) in (
            LibraryLifecycle.UNKNOWN,
            LibraryLifecycle.STARTER,
        ):
            return _focus_first_visible(
                screen,
                (
                    "#library-hub-action-import",
                    "#library-landing-start-import",
                    ".library-hub-action",
                    ".library-rail-row",
                ),
            )
        return _focus_first_visible(
            screen,
            (
                "#library-hub-action-import",
                ".library-hub-action",
                "#library-search-input",
                ".library-rail-row",
            ),
        )

    if row_id.startswith("artifacts-"):
        return _focus_first_visible(
            screen,
            (
                ".library-artifact-row",
                "#library-artifacts-search",
                "#library-artifacts-primary-action",
            ),
        )

    if row_id in LIBRARY_STUDY_HANDOFF_ROW_IDS:
        return _focus_first_visible(
            screen,
            (
                "#library-study-handoff-actions Button",
                "#library-emergency-return",
            ),
        )

    route_selectors: dict[str, tuple[str, ...]] = {
        LIBRARY_ROW_CREATE_PROMPT: (
            "#library-prompt-name",
            "#library-prompt-content",
            "#library-prompt-save",
        ),
        LIBRARY_ROW_CREATE_SKILL: (
            "#library-skill-name",
            "#library-skill-save",
        ),
        LIBRARY_ROW_BROWSE_PROMPTS: (
            ".library-prompt-row",
            "#library-prompts-filter",
            "#library-prompts-empty-create",
            "#library-prompts-new",
        ),
        LIBRARY_ROW_BROWSE_SKILLS: (
            ".library-skill-row",
            "#library-skills-filter",
            "#library-skills-new",
        ),
        LIBRARY_ROW_BROWSE_COLLECTIONS: (
            ".library-collections-item-row",
            "#library-collections-filter",
            "#library-collection-name-input",
        ),
        LIBRARY_ROW_BROWSE_SEARCH: (
            "#library-rag-query-input",
            "#library-rag-run-query",
        ),
        LIBRARY_ROW_INGEST_MEDIA: (
            "#library-ingest-path",
            "#library-ingest-url",
            "#library-ingest-start",
        ),
        LIBRARY_ROW_INGEST_EXPORT: (
            "#library-export-name",
            "#library-export-folder",
            "#library-export-run",
        ),
        LIBRARY_ROW_BROWSE_MEDIA: (
            ".library-media-row",
            "#library-media-filter",
            "#library-media-empty-import",
        ),
        LIBRARY_ROW_BROWSE_CONVERSATIONS: (
            ".library-conversation-row",
            "#library-conversations-filter",
        ),
    }
    selectors = route_selectors.get(row_id)
    if selectors and _focus_first_visible(screen, selectors):
        return True
    return _focus_first_visible(
        screen,
        (
            "#library-emergency-return",
            "#library-search-input",
            ".library-rail-row",
        ),
    )


def handle_library_rag_jk_key(screen: Any, key: str) -> bool:
    """Move focus between Search/RAG result cards on ``j``/``k`` (LIB-08)."""
    if (
        key not in ("j", "k")
        or getattr(screen, "_library_selected_row_id", "") != LIBRARY_ROW_BROWSE_SEARCH
        or not getattr(getattr(screen, "_rag_search_state", None), "results", None)
    ):
        return False
    cards = list(screen.query(".library-rag-result-card"))
    if not cards:
        return False
    try:
        idx = cards.index(screen.focused)
    except ValueError:
        idx = -1 if key == "j" else 0
    cards[(idx + (1 if key == "j" else -1)) % len(cards)].focus()
    return True


def conversation_find_available(screen: Any) -> bool:
    """Return True when the active Conversations reader can open Find (LIB-08)."""
    from tldw_chatbook.Widgets.Library.library_conversation_reader import (
        LibraryConversationReader,
    )

    readers = screen.query("#library-conversation-reader")
    return bool(readers) and readers.first(LibraryConversationReader).state.mode == "read"


def toggle_conversation_find(screen: Any) -> None:
    """Toggle the active Conversations reader's Find bar if mounted (LIB-08)."""
    from tldw_chatbook.Widgets.Library.library_conversation_reader import (
        LibraryConversationReader,
    )

    readers = screen.query("#library-conversation-reader")
    if readers:
        readers.first(LibraryConversationReader).toggle_find_bar()


def cancel_collections_hard_delete_on_escape(screen: Any) -> bool:
    """Cancel armed Collections hard-delete confirmation on Escape (LIB-21)."""
    collections_state = getattr(screen, "_collections_state", None)
    if collections_state is None or not getattr(
        collections_state, "confirming_hard_delete", False
    ):
        return False
    collections_state.confirming_hard_delete = False
    controller = getattr(screen, "_collections_controller", None)
    refresh = getattr(
        controller, "_refresh_library_collections_capture_reader", None
    )
    if callable(refresh):
        refresh()
    return True


def handle_library_escape_or_save_key(screen: Any, key: str) -> bool:
    """Handle Escape (Collections hard-delete cancel) or Ctrl+S editor save."""
    if key == "escape":
        return cancel_collections_hard_delete_on_escape(screen)
    if key == "ctrl+s" and not screen._library_skill_save_available():
        return trigger_library_editor_save(screen)
    return False
