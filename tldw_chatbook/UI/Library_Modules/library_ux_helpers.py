"""Shared UX helpers for Library screen, Notes controller, and Notes canvas."""

from __future__ import annotations

from typing import Any

from textual.css.query import NoMatches, QueryError
from textual.widgets import Static

from ...Library.library_shell_state import (
    LIBRARY_ROW_INGEST_EXPORT,
    library_disabled_action_label,
)
from ...Widgets.Library.library_canvas_sync import repaints


def sync_library_skill_editor_hints(screen: Any) -> None:
    """Keep the Skill editor's inline shortcut hint in sync with Ctrl+S."""
    if not screen.is_mounted or not screen._library_skill_editor_active():
        return
    from ...Widgets.Library.library_skills_canvas import (
        skill_editor_shortcut_hints,
    )

    expected = skill_editor_shortcut_hints(
        ctrl_s_available=bool(screen._library_ctrl_s_chip("skill"))
    )
    for hint in screen.query("#library-skill-editor-hints").results(Static):
        if str(hint.content) != expected:
            hint.update(expected)


def focus_library_export_initial_control(screen: Any) -> None:
    """Focus the export form's primary field when landing on Export."""
    if (
        not screen.is_mounted
        or screen._library_selected_row_id != LIBRARY_ROW_INGEST_EXPORT
    ):
        return
    canvases = screen.query("#library-export-canvas")
    if not canvases:
        return
    canvas = canvases.first()
    focused = screen.focused
    if focused is not None and (focused is canvas or canvas in focused.ancestors):
        return
    for selector in (
        "#library-export-name",
        "#library-export-destination",
        "#library-export-back",
    ):
        for widget in canvas.query(selector):
            if widget.is_mounted and widget.display and not widget.disabled:
                screen.set_focus(widget)
                return


def focus_notes_sync_roots_control(owner: Any) -> None:
    """Focus the primary control after a Manage sync folders recompose."""
    from ...Widgets.Library.library_notes_sync_roots_canvas import (
        LibraryNotesSyncRootsCanvas,
    )

    try:
        owner.query_one(LibraryNotesSyncRootsCanvas).focus_first_safe_control()
    except (NoMatches, QueryError):
        pass


def clear_notes_filter_draft(owner: Any) -> None:
    """Unconditionally clear any unsubmitted filter draft on the Notes canvas."""
    for notes_canvas in owner.query("#library-notes-canvas"):
        clear_draft = getattr(notes_canvas, "clear_filter_draft", None)
        if callable(clear_draft):
            clear_draft()


def sync_mounted_notes_subcanvas(
    canvas: Any,
    selector: str,
    widget_cls: type[Any],
    snapshot: Any,
    *,
    compact: bool | None = None,
) -> bool:
    """Delegate same-route snapshot sync to a mounted child subcanvas.

    Installs any explicit caller post-recompose callback BEFORE ``child.sync_state``
    so explicit caller focus handoffs always take precedence over child default
    focus restoration (matching ``import_canvases``). A canvas that is about to
    repaint keeps its callback: it replaces the child, and the callback with it
    (TASK-49587).
    """
    # Here, not at the top: the Library's widgets import this module.
    from ...Widgets.Library.library_canvas_sync import repaints

    children = canvas.query(selector)
    if snapshot is None or not children:
        return False
    try:
        canvas.query_one(f"#{canvas.authority_id}", Static).update(
            canvas._authority_copy()
        )
    except NoMatches:
        pass
    child = children.first(widget_cls)
    if compact is not None:
        child.compact = compact
    callback = canvas._post_recompose_callback
    if callback is not None and repaints(canvas):
        callback = None
    if callback is not None:
        canvas._post_recompose_callback = None
        child.queue_after_recompose(callback)
    child.sync_state(snapshot)
    if not getattr(child, "_recompose_required", False):
        if callback is not None:
            child.queue_after_recompose(None)
            canvas.call_after_refresh(callback)
    return True


def build_notes_transfer_action_specs(
    list_state: Any,
    import_snapshot: Any,
    *,
    rendered_count: int,
    filter_value: str,
    tree_rows_loading: bool,
    running_tooltip: str,
) -> tuple[bool, tuple[tuple[str, str, bool, str | None], ...]]:
    """Build ``(export_empty, ((label, button_id, disabled, tooltip), ...))``."""
    import_label = (
        import_snapshot.reopen_label
        or ("View import" if import_snapshot.phase == "importing" else "")
        if import_snapshot is not None
        else ""
    )
    export_empty = (
        rendered_count == 0
        and list_state.total_count == 0
        and not filter_value
        and not tree_rows_loading
    )
    specs: list[tuple[str, str, bool, str | None]] = []
    for base_label, button_id in (
        ("Add from files…", "library-notes-add-from-files"),
        ("Export", "library-notes-export"),
    ):
        view_import = button_id == "library-notes-add-from-files" and bool(import_label)
        is_empty_export = button_id == "library-notes-export" and export_empty
        disabled = (list_state.operation_running and not view_import) or is_empty_export
        tooltip = (
            running_tooltip
            if list_state.operation_running and not view_import
            else "No notes to export yet."
            if is_empty_export
            else None
        )
        label = library_disabled_action_label(
            import_label if view_import else base_label, disabled
        )
        specs.append((label, button_id, disabled, tooltip))
    return export_empty, tuple(specs)


def focus_initial_notes_subcanvas(canvas: Any, mode: str) -> None:
    """Focus the initial safe control when a lasting-sync wrapper mounts."""
    if mode == "lasting_add":
        from ...Widgets.Library.library_notes_add_from_files_canvas import (
            LibraryNotesAddFromFilesCanvas,
        )

        canvases = canvas.query("#library-notes-lasting-add-canvas")
        if canvases:
            canvases.first(LibraryNotesAddFromFilesCanvas).focus_first_safe_control()
    elif mode == "lasting_roots":
        from ...Widgets.Library.library_notes_sync_roots_canvas import (
            LibraryNotesSyncRootsCanvas,
        )

        canvases = canvas.query("#library-notes-lasting-roots-canvas")
        if canvases:
            canvases.first(LibraryNotesSyncRootsCanvas).focus_first_safe_control()


def sync_library_rail_state(screen: Any, rail: Any, shell: Any = None) -> None:
    """Re-sync ``rail`` from ``shell`` (default: a fresh one) and hide reader collapse."""
    from ...Library.library_shell_state import build_library_shell_state

    rail.sync_state(
        shell
        or build_library_shell_state(
            screen._build_library_shell_input(),
            selected_row_id=screen._library_selected_row_id,
        ),
        screen._library_rail_preferences(),
        query=screen._library_rail_search_value(),
        lifecycle=screen._library_lifecycle,
        onboarding_all_empty=screen._library_onboarding_all_empty,
    )
    if screen._library_adaptive_reader_shell_active():
        screen._hide_library_adaptive_reader_rail_collapse()
        screen.call_after_refresh(screen._hide_library_adaptive_reader_rail_collapse)


def record_ingest_index_status_notice(app: Any, message: str) -> None:
    """Publish post-ingest semantic indexing status onto the Import canvas (WF3-01)."""
    try:
        setter = getattr(app.library_ingest_jobs, "set_index_status_notice", None)
    except AttributeError:
        return
    if not callable(setter):
        return
    text = " ".join(str(message or "").split())
    setter(f"{text.rstrip('.')} — keyword search is ready." if text and "keyword" not in text.lower() else text)


def note_ingest_index_status_notice_queued(app: Any) -> None:
    """Synchronously bump the notice sequence before queueing UI updates."""
    try:
        note_queued = getattr(app.library_ingest_jobs, "note_index_status_notice_queued", None)
    except AttributeError:
        return
    if callable(note_queued):
        note_queued()


def notify_rag_indexing_event(app: Any, message: str, *, severity: str, timeout: int, label: str) -> None:
    """Surface a background RAG-indexing failure/guidance toast and canvas notice."""
    from loguru import logger

    app._note_ingest_index_status_notice_queued()
    try:
        app.call_from_thread(app.notify, message, severity=severity, timeout=timeout)
        app.call_from_thread(app._record_ingest_index_status_notice, message)
    except Exception as exc:
        logger.debug(f"Could not surface RAG indexing {label} in UI: {exc}")
