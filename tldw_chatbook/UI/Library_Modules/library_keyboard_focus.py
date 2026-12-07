"""Library keyboard filter-focus, result-card, and Find-bar helpers (LIB-08, LIB-17)."""

from __future__ import annotations

from typing import Any

from textual.css.query import NoMatches, QueryError
from textual.widget import Widget
from textual.widgets import Input

from tldw_chatbook.Library.library_shell_state import (
    LIBRARY_ROW_BROWSE_COLLECTIONS,
    LIBRARY_ROW_BROWSE_CONVERSATIONS,
    LIBRARY_ROW_BROWSE_MEDIA,
    LIBRARY_ROW_BROWSE_PROMPTS,
    LIBRARY_ROW_BROWSE_SEARCH,
    LIBRARY_ROW_BROWSE_SKILLS,
)
from tldw_chatbook.UI.Library_Modules.screen_constants import (
    _LIBRARY_SLASH_CANVAS_FILTERS,
)


def _expand_collapsed_items_if_needed(screen: Any, row_id: str) -> bool:
    """Reopen a collapsed Items pane before focusing its filter; return True if reopened."""
    shell_by_row = {
        LIBRARY_ROW_BROWSE_CONVERSATIONS: "#library-conversations-reader-shell",
        LIBRARY_ROW_BROWSE_MEDIA: "#library-browse-reader-shell",
        LIBRARY_ROW_BROWSE_PROMPTS: "#library-prompts-reader-shell",
        LIBRARY_ROW_BROWSE_SKILLS: "#library-skills-reader-shell",
        LIBRARY_ROW_BROWSE_COLLECTIONS: "#library-collections-reader-shell",
    }
    shell_selector = shell_by_row.get(row_id)
    if shell_selector is None:
        return False
    try:
        shell = screen.query_one(shell_selector, Widget)
    except (NoMatches, QueryError):
        return False
    layout = getattr(shell, "effective_layout", None)
    grip = getattr(shell, "items_grip", None)
    if grip is not None and layout is not None and not getattr(layout, "items_open", True):
        grip.press()
        return True
    return False


def _focus_filter_input(screen: Any, selector: str, *, reopened: bool) -> bool:
    """Focus ``selector`` now or after a reopened Items pane finishes its layout sync."""
    try:
        target = screen.query_one(selector, Input)
    except (NoMatches, QueryError):
        return False
    if not reopened:
        if not target.display:
            return False
        target.focus()
        return True

    def _finish_focus(attempts_left: int = 2) -> None:
        if not getattr(screen, "is_mounted", False):
            return
        try:
            current = screen.query_one(selector, Input)
        except (NoMatches, QueryError):
            return
        parent_disabled = any(
            getattr(anc, "disabled", False) or not getattr(anc, "display", True)
            for anc in getattr(current, "ancestors_with_self", ())
        )
        if parent_disabled and attempts_left > 0:
            screen.call_after_refresh(lambda: _finish_focus(attempts_left - 1))
            return
        if current.display and not current.disabled:
            current.focus()

    call_after = getattr(screen, "call_after_refresh", None)
    if callable(call_after):
        call_after(lambda: call_after(_finish_focus))
    else:
        target.focus()
    return True


def focus_library_slash_filter(screen: Any) -> bool:
    """Handle ``/`` across all Library list/search surfaces (LIB-17)."""
    row_id = str(getattr(screen, "_library_selected_row_id", "") or "")
    if row_id == LIBRARY_ROW_BROWSE_CONVERSATIONS:
        reopened = _expand_collapsed_items_if_needed(screen, row_id)
        return _focus_filter_input(
            screen, "#library-conversations-filter", reopened=reopened
        )

    if row_id.startswith("artifacts-"):
        try:
            artifacts_shell = screen.query_one("#library-artifacts-reader-shell", Widget)
        except (NoMatches, QueryError):
            return False
        controller = getattr(artifacts_shell, "controller", None)
        focus_items = getattr(controller, "focus_items", None)
        if callable(focus_items):
            focus_items(search=True)
            return True
        layout = getattr(artifacts_shell, "effective_layout", None)
        grip = getattr(artifacts_shell, "items_grip", None)
        reopened = False
        if (
            grip is not None
            and layout is not None
            and not getattr(layout, "items_open", True)
        ):
            grip.press()
            reopened = True
        return _focus_filter_input(
            screen, "#library-artifacts-search", reopened=reopened
        )

    canvas_filter = _LIBRARY_SLASH_CANVAS_FILTERS.get(row_id)
    if canvas_filter is not None:
        reopened = _expand_collapsed_items_if_needed(screen, row_id)
        return _focus_filter_input(screen, canvas_filter, reopened=reopened)

    return False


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
    focused = getattr(screen, "focused", None)
    ancestors = set(getattr(focused, "ancestors_with_self", ())) if focused is not None else set()
    idx = next((i for i, card in enumerate(cards) if card in ancestors), -1 if key == "j" else 0)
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


def library_skill_preview_active(screen: Any) -> bool:
    """True while the built-in skill preview is the live Skills view (LIB-14)."""
    skills_state = getattr(screen, "_skills_state", None)
    return (
        getattr(screen, "_library_selected_row_id", "") == LIBRARY_ROW_BROWSE_SKILLS
        and getattr(skills_state, "view", None) == "preview"
    )


def focus_library_artifact_entry(screen: Any) -> bool:
    """Focus the first available Artifacts canvas entry control (LIB-07)."""
    for selector in (
        ".library-artifact-row",
        "#library-artifacts-search",
        "#library-artifacts-primary-action",
    ):
        matches = screen.query(selector)
        if matches:
            matches.first().focus()
            return True
    return False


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
