"""Source-editor leases and captured transfers for the Library Notes controller."""

from __future__ import annotations

from typing import TYPE_CHECKING

from . import library_notes_controller as owner
from ..Screens import library_screen as screen_owner

if TYPE_CHECKING:
    from .library_notes_controller import LibraryNotesController


def document_snapshot(self: LibraryNotesController):
    from ...Document_Editing.models import DocumentRequest, RequestKey

    snapshot = self._library_note_session.snapshot
    authority = self._document_authority_accessor()
    if (
        snapshot is None
        or authority is None
        or not self._library_note_editor_active()
        or self._notes_state.preview
        or self._notes_state.context
        or getattr(self._screen, "_library_screen_suspended", False)
        or not self._screen.is_attached
    ):
        return None
    try:
        editor = self.query_one("#library-note-body", owner.TextArea)
    except (owner.NoMatches, owner.QueryError):
        return None
    if not editor.is_attached or any(
        not node.display or not node.visible for node in editor.ancestors
    ):
        return None
    return DocumentRequest(
        RequestKey(
            authority,
            snapshot.note_id,
            snapshot.session_generation,
            snapshot.draft_revision,
            snapshot.draft_revision,
            0,
        ),
        snapshot.body,
        snapshot.draft.content_language,
    )


def document_source_exact(self: LibraryNotesController) -> bool:
    from ...Widgets.Library.library_notes_canvas import native_note_source_is_exact

    snapshot = self._library_note_session.snapshot
    return snapshot is not None and native_note_source_is_exact(snapshot.body)


def document_editable(self: LibraryNotesController) -> bool:
    snapshot = self._library_note_session.snapshot
    try:
        editor = self.query_one("#library-note-body", owner.TextArea)
    except (owner.NoMatches, owner.QueryError):
        return False
    return bool(
        self._document_snapshot() is not None
        and snapshot is not None
        and self._document_source_exact()
        and not snapshot.in_conflict
        and not self._notes_state.select_mode
        and not self._library_note_session.destructive_running
        and not self._notes_state.confirming_delete
        and self._notes_state.editor_armed
        and not editor.read_only
        and not editor.is_disabled
    )


def synchronize_document_editor(self: LibraryNotesController) -> None:
    """Use the canonical draft and retained widget; never a parallel body."""
    from ...Widgets.document_editor_controller import DocumentEditorController
    from ...Widgets.document_diagnostics import DocumentDiagnostics

    if self._document_snapshot() is None:
        self.retire_document_editor()
        return
    try:
        editor = self.query_one("#library-note-body", owner.TextArea)
        controls = self.query_one("#library-note-document-tools", DocumentDiagnostics)
        check_button = controls.query_one(".document-check", owner.Button)
    except (owner.NoMatches, owner.QueryError):
        self.retire_document_editor()
        return
    if not self._document_source_exact():
        self.retire_document_editor()
        controls.present(
            self._document_snapshot(),
            None,
            "Unsupported native representation — exact source only",
            False,
        )
        check_button.disabled = True
        return
    check_button.disabled = False
    if not self._document_editable():
        self.retire_document_editor()
        controls.present(self._document_snapshot(), None, "Read-only", False)
        return
    try:
        worker = self.app_instance.document_worker
    except AttributeError:
        worker = None
    if worker is None:
        return
    if self._document_editor is None or self._document_editor.editor is not editor:
        self.retire_document_editor()
        self._document_editor = DocumentEditorController(
            worker,
            editor,
            snapshot=self._document_snapshot,
            editable=self._document_editable,
            publish=controls.present,
        )
    self._document_editor.synchronize()
    if self._document_editor.retired:
        self._document_editor = None


async def handle_document_action(self: LibraryNotesController, event) -> None:
    """Route source actions into canonical metadata and native edit history."""
    event.stop()
    if event.control.id != "library-note-document-tools":
        return
    self.synchronize_document_editor()
    controller = self._document_editor
    snapshot = self._library_note_session.snapshot
    metadata_editable = bool(
        self._document_snapshot() is not None
        and snapshot
        and not snapshot.in_conflict
        and not self._notes_state.select_mode
        and not self._library_note_session.destructive_running
        and not self._notes_state.confirming_delete
        and self._notes_state.editor_armed
    )
    if event.action == "language" and metadata_editable:
        if self._library_note_session.mutate(content_language=event.value):
            self._library_note_pending_blank_gc_id = None
            self._schedule_library_note_autosave()
            self._apply_library_note_presentation_state()
    elif controller is None:
        return
    elif event.action == "check":
        controller.check()
    elif event.action == "format":
        await controller.format()
    elif event.action == "navigate":
        controller.navigate(event.value)


async def export_library_note(self: LibraryNotesController, export_format: str) -> None:
    """Push the Export dialog for the open Library note.

    Mirrors the retired standalone Notes screen's export dialog flow --
    a ``FileSave`` prompt pre-filled with a sanitized default filename,
    whose callback writes the built export content once a path is
    chosen. The export captures the canonical coordinator snapshot,
    including retained source behind native representation fences.
    Source and language travel together; there is nothing to flush first.

    Note: the real ``Third_Party.textual_fspicker.FileSave`` dialog
    only accepts ``location``/``title``/``default_file`` (not the
    ``default_filename``/``context`` kwargs the retired screen passed
    it, which would have raised ``TypeError`` if that path ever
    actually ran) -- this uses the dialog's real constructor shape.

    Args:
        export_format: ``"markdown"`` for the frontmatter export
            (Export .md), or ``"text"`` for the plain-text export
            (Export .txt); "source" downloads the exact body and "portable"
            exports its existing versioned envelope.
    """

    if self._library_notes_view != "editor" or not self._selected_note_id:
        return
    fields = self._read_library_note_editor_fields()
    if fields is None:
        return
    operation = self._begin_library_notes_operation("export")
    if operation is None:
        return
    title, content, keywords_text = fields
    note_id = self._selected_note_id
    content_language = self._library_note_session.snapshot.draft.content_language
    safe_title = (
        "".join(
            char
            for char in (title.strip() or "note")
            if char.isalnum() or char in (" ", "-", "_")
        ).rstrip()
        or "note"
    )
    extension = {
        "text": "txt",
        "markdown": "md",
        "yaml": "yaml",
        "json": "json",
        "jsonl": "jsonl",
    }.get(content_language, "txt")
    suffix = {
        "markdown": "md",
        "text": "txt",
        "portable": "note.json",
        "source": extension,
    }[export_format]
    default_filename = f"{safe_title}.{suffix}"
    dialog_title = {
        "markdown": "Export Note as Markdown",
        "text": "Export Note as Text",
        "source": "Download source",
        "portable": "Export note",
    }[export_format]
    from .library_file_export import (
        library_export_picker_location,
    )  # lazy, TASK-34000.3

    await self.app.push_screen(
        owner.FileSave(
            location=library_export_picker_location(self.app),
            title=dialog_title,
            default_file=default_filename,
        ),
        callback=lambda path: self.call_after_refresh(
            self._write_library_note_export_file,
            path,
            export_format,
            title,
            content,
            keywords_text,
            note_id,
            operation,
            content_language=content_language,
        ),
    )


def copy_library_note(
    self: LibraryNotesController, event: owner.Button.Pressed
) -> None:
    """Copy the open Library note to the clipboard as markdown.

    Uses the app's ``copy_to_clipboard`` seam (the same
    ``getattr``-gated pattern every other Library handoff/action in
    this screen already uses) rather than importing ``pyperclip``
    directly the way the retired standalone Notes screen's copy action
    did -- that makes this testable via a recorded fake the way the
    rest of this screen's actions are, and doesn't add a hard runtime
    dependency on a package that isn't always installed/working.

    Args:
        event: Button press event emitted by the editor's Copy action.
    """
    event.stop()
    notify = getattr(self.app_instance, "notify", None)
    if self._library_notes_view != "editor" or not self._selected_note_id:
        return
    fields = self._read_library_note_editor_fields()
    if fields is None:
        return
    operation = self._begin_library_notes_operation("copy")
    if operation is None:
        return
    title, content, keywords_text = fields
    note_id = self._selected_note_id
    export_content = owner.build_note_export_content(
        title, content, keywords_text, note_id, "markdown"
    )
    copy_to_clipboard = getattr(self.app_instance, "copy_to_clipboard", None)
    if not callable(copy_to_clipboard):
        if callable(notify):
            notify("Clipboard copy is unavailable in this runtime.", severity="warning")
        self._finish_library_notes_operation(
            operation,
            success=False,
            failure_next_action="enable clipboard access and try again",
        )
        return
    try:
        copy_to_clipboard(export_content)
    except Exception as exc:
        owner.logger.opt(exception=True).warning(
            f"Failed to copy Library note {note_id!r} to clipboard."
        )
        if callable(notify):
            notify(f"Error copying note: {type(exc).__name__}", severity="error")
        self._finish_library_notes_operation(
            operation,
            success=False,
            failure_next_action="check clipboard access and try again",
        )
        return
    if callable(notify):
        notify("Note copied to clipboard as markdown!", severity="information")
    self._finish_library_notes_operation(operation, success=True)


def write_library_note_export_file(
    self,
    selected_path: screen_owner.Path | None,
    export_format: str,
    title: str,
    content: str,
    keywords_text: str,
    note_id: str,
    operation: screen_owner.LibraryNotesOperationState | None = None,
    *,
    content_language: str | None = None,
) -> None:
    """Write the exported note content to the path chosen via ``FileSave``.

    Runs the dialog-returned path through ``screen_owner.validate_path_simple``
    before writing: ``FileSave`` lets the user pick any absolute
    destination, so there is no fixed base directory to constrain it
    to the way ``validate_path``/``safe_join_path`` require -- this is
    the same base-directory-free validator the rest of this codebase
    already uses for user-chosen save/output paths (e.g. this screen's
    note import path, ``settings_screen``'s
    storage-location fields). It rejects null bytes and traversal
    patterns (shell metacharacters are legal file-name characters and
    pass since TASK-38227); a rejected path is a quiet
    warning notice with no write and no crash, same as any other
    failure in this method. The write itself is
    ``library_file_export.export_library_note_file`` (TASK-34000.3): it
    asks before replacing an existing file, writes atomically, and
    reports the full path. This method awaits nothing, so it is a plain
    method rather than a coroutine -- Textual's ``call_after_refresh``
    (its only caller, via ``_export_library_note``'s ``FileSave``
    callback) accepts either.

    Args:
        selected_path: The chosen destination, or ``None`` if the
            dialog was cancelled.
        export_format: Source, portable note, Markdown, or text (see
            ``build_note_export_content``).
        title: The note title captured when Export was pressed.
        content: The note body captured when Export was pressed.
        keywords_text: The note's keywords, as a comma-separated string.
        note_id: The note's id.
    """
    active_operation = operation or self._begin_library_notes_operation("export")
    if active_operation is None:
        return
    notify = getattr(self.app_instance, "notify", None)
    if not selected_path:
        # TASK-34000.29 (N-12): a dismissed dialog is the user's cancel,
        # not a failure -- the toast is its one signal.
        if callable(notify):
            notify("Note export cancelled.", severity="information", markup=False)
        self._notes_controller._cancel_library_notes_operation(active_operation)
        return
    try:
        validated_path = screen_owner.validate_path_simple(
            selected_path, require_exists=False
        )
    except ValueError as exc:
        screen_owner.logger.warning(
            f"Rejected Library note export path {selected_path!r} for {note_id!r}: {exc}"
        )
        if callable(notify):
            notify(f"Rejected export path: {exc}", severity="warning")
        self._finish_library_notes_operation(
            active_operation,
            success=False,
            failure_next_action="choose another destination and try again",
        )
        return
    # Lazy: keeps the export seam off the Library preimport closure.
    from ..Library_Modules.library_file_export import export_library_note_file

    export_library_note_file(
        self,
        validated_path,
        export_format,
        title,
        content,
        keywords_text,
        note_id,
        active_operation,
        content_language=content_language,
    )
