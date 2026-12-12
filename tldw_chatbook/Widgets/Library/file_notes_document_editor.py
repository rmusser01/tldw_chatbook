"""Retained File Notes work view and structured editor adaptation."""

from __future__ import annotations

import hashlib

from tldw_chatbook.Document_Editing.models import (
    DocumentRequest,
    FormatResult,
    RequestKey,
)
from tldw_chatbook.Widgets.document_diagnostics import DocumentDiagnostics
from .library_file_notes_workspace import (
    Button,
    Horizontal,
    Input,
    Static,
    Vertical,
    Widget,
    FOLDER_FILES_EMPTY_COPY,
    _SAVE_STATE_COPY,
    back_cue_label,
)


def build_reader_work_pane(self) -> Widget:
    """Build the retained incumbent Folder work role once."""
    back = Button(
        back_cue_label("Files"),
        id="file-notes-back",
        compact=True,
    )
    back.display = False
    preview_status = Static(
        "",
        id="file-notes-preview-status",
        markup=False,
    )
    preview_status.display = False
    keep = Button(
        "Keep editing",
        id="file-notes-resolution-keep",
        compact=True,
    )
    keep.tooltip = "Close these choices and leave the conflict open"
    save_new = Button(
        "Save draft as new note",
        id="file-notes-resolution-save-new",
        compact=True,
    )
    save_new.tooltip = (
        "Write the complete draft to the Target path without replacing an existing file"
    )
    discard = Button(
        "Discard draft and load disk",
        id="file-notes-resolution-discard",
        compact=True,
    )
    discard.tooltip = (
        "Open a separate confirmation before replacing the editor with "
        "the current disk file"
    )
    path_task = Vertical(
        Static(
            self._path_field_label_copy(),
            id="file-notes-path-label",
            classes="file-notes-field-label",
            markup=False,
        ),
        Input(
            placeholder="relative/path.md",
            id="file-notes-path",
            value="",
        ),
        Horizontal(
            Button("Continue", id="file-notes-path-submit", compact=True),
            Button("Cancel", id="file-notes-path-cancel", compact=True),
            classes="file-notes-toolbar",
        ),
        id="file-notes-path-task",
    )
    path_task.display = False
    editor_pane = Vertical(
        back,
        Horizontal(
            Static(
                "No file selected",
                id="file-notes-breadcrumb",
                markup=False,
            ),
            Horizontal(
                Button("Edit", id="file-notes-edit", compact=True),
                Button("Manage", id="file-notes-manage", compact=True),
                id="file-notes-mode-controls",
                classes="file-notes-toolbar",
            ),
            id="file-notes-work-header",
        ),
        Static(
            _SAVE_STATE_COPY["idle"],
            id="file-notes-save-status",
            markup=False,
        ),
        # task-32615 AC#3: this is where an action RECEIPT belongs -- it
        # was the pane's last child, so "Committed 1 session note as
        # c1db79e…; unrelated changes untouched." and "Commit review
        # ready." both painted directly under the Manage region's
        # "Danger" heading (B caps 44/47/48). Under the breadcrumb and
        # the save state, above both regions, it reads as what it is at
        # every one of the three sizes.
        Static("", id="file-notes-action-status", markup=False),
        preview_status,
        Vertical(
            DocumentDiagnostics(temporary=True, id="file-notes-document-tools"),
            self._editor_widget,
            Horizontal(
                Button("Restore", id="file-notes-restore", compact=True),
                Button(
                    "Export deleted copy",
                    id="file-notes-export-deleted",
                    compact=True,
                ),
                Button("Compare", id="file-notes-compare", compact=True),
                Button(
                    "Resolve conflict",
                    id="file-notes-resolve-conflict",
                    compact=True,
                ),
                Button(
                    "Retry save",
                    id="file-notes-recovery-retry",
                    compact=True,
                ),
                Button(
                    "Reload from disk",
                    id="file-notes-recovery-reload",
                    compact=True,
                ),
                Button(
                    "Save Copy",
                    id="file-notes-recovery-save-copy",
                    compact=True,
                ),
                id="file-notes-contextual-actions",
                classes="file-notes-toolbar",
            ),
            Static(
                "Choose a safe next step. No option overwrites the disk file.",
                id="file-notes-resolution-copy",
                markup=False,
            ),
            Horizontal(
                keep,
                save_new,
                discard,
                id="file-notes-resolution-actions",
                classes="file-notes-toolbar",
            ),
            Static(
                (
                    self._reload_confirmation_copy()
                    if self.reload_confirmation_active
                    else ""
                ),
                id="file-notes-reload-confirm-copy",
                markup=False,
            ),
            Horizontal(
                Button("Cancel", id="file-notes-reload-cancel", compact=True),
                Button(
                    "Discard draft and load disk",
                    id="file-notes-reload-confirm",
                    compact=True,
                ),
                id="file-notes-reload-confirm-actions",
                classes="file-notes-toolbar",
            ),
            id="file-notes-edit-region",
        ),
        Vertical(
            Static("File details & path", classes="destination-section", markup=False),
            Static("No file selected", id="file-notes-exact-path", markup=False),
            Static("", id="file-notes-save-detail", markup=False),
            Static("File actions", classes="destination-section", markup=False),
            Horizontal(
                Button("Move", id="file-notes-move", compact=True),
                Button("Reload", id="file-notes-reload", compact=True),
                Button("Save copy", id="file-notes-save-copy", compact=True),
                Button(
                    "More file actions",
                    id="file-notes-maintenance-toggle",
                    compact=True,
                ),
                id="file-notes-file-actions",
                classes="file-notes-toolbar",
            ),
            Horizontal(
                Button("Protect", id="file-notes-protect", compact=True),
                Button("History", id="file-notes-history", compact=True),
                Button("Refresh", id="file-notes-refresh", compact=True),
                id="file-notes-maintenance-actions",
                classes="file-notes-toolbar",
            ),
            Static("Session Git", classes="destination-section", markup=False),
            Button(
                "Review session changes (0)",
                id="file-notes-session-changes",
                compact=True,
            ),
            self._git_panel_widget,
            Static("Danger", classes="destination-section", markup=False),
            Horizontal(
                Static("", id="file-notes-delete-spacer"),
                Button("Delete", id="file-notes-delete", compact=True),
                classes="file-notes-toolbar",
            ),
            id="file-notes-manage-region",
        ),
        path_task,
        id="file-notes-editor-pane",
    )
    # TASK-34000.30 (N-37, owner approval 2026-12-03, scope A): before a
    # folder is linked the work column holds one centred empty state in
    # place of the editor, beside the Library rail.
    editor_pane.display = self._root is not None
    self._unlinked_choose = Button(
        "Choose folder…",
        id="file-notes-empty-choose",
        classes="console-action-primary",
        compact=True,
    )
    use_configured = Button(
        "Use folder", id="file-notes-empty-use-sync-folder", compact=True
    )
    use_configured.display = False
    reason = Static("", id="file-notes-unlinked-reason", markup=False)
    reason.display = False
    unlinked = Vertical(
        Static("No folder linked", id="file-notes-unlinked-title", markup=False),
        Static(
            FOLDER_FILES_EMPTY_COPY,
            id="file-notes-unlinked-copy",
            classes="destination-purpose",
            markup=False,
        ),
        reason,
        Horizontal(
            self._unlinked_choose,
            use_configured,
            id="file-notes-unlinked-actions",
        ),
        id="file-notes-unlinked-empty",
    )
    unlinked.display = self._root is None
    return Vertical(editor_pane, unlinked, id="file-notes-work")


def document_snapshot(self) -> DocumentRequest | None:
    opened, binding = self._opened, self._session_binding
    suspended = getattr(self.screen, "_library_screen_suspended", False)
    if (
        not self._active
        or not self.is_attached
        or any(
            not node.display or not node.visible
            for node in self._editor_widget.ancestors_with_self
        )
        or not self._editor_widget.is_attached
        or suspended
        or opened is None
        or binding is None
        or binding != self._session_owner.current_binding()
        or self._root_transitioning
        or self._path_transitioning
        or self._save_state == "conflict"
        or (
            opened.editable
            and (self._editor_widget.read_only or self._editor_widget.is_disabled)
        )
    ):
        return None
    return DocumentRequest(
        RequestKey(
            hashlib.sha256(binding.root_key.encode()).hexdigest(),
            self._session_key,
            binding.generation,
            self._document_revision,
            self._document_language_revision,
            0,
        ),
        self._editor_widget.text,
        self._document_language,
        newline=opened.newline,
        has_bom=opened.preserved_prefix.startswith(b"\xef\xbb\xbf"),
        is_excerpt=opened.is_excerpt,
    )


def document_editable(self) -> bool:
    return bool(
        self._document_snapshot() is not None
        and self._save_state != "conflict"
        and not self._editor_widget.read_only
        and not self._editor_widget.is_disabled
    )


def synchronize_document_editor(self) -> None:
    """Use original representation facts and the incumbent file draft."""
    from tldw_chatbook.Widgets.document_editor_controller import (
        DocumentEditorController,
    )

    if self._document_snapshot() is None:
        self.retire_document_editor()
        return
    try:
        app_owner = self.app.app_instance
    except AttributeError:
        app_owner = self.app
    try:
        worker = app_owner.document_worker
    except AttributeError:
        worker = None
    if worker is None:
        return
    controls = self.query_one("#file-notes-document-tools", DocumentDiagnostics)
    if self._document_editor is None:
        self._document_editor = DocumentEditorController(
            worker,
            self._editor_widget,
            snapshot=self._document_snapshot,
            editable=self._document_editable,
            publish=controls.present,
            map_format=self._map_document_format,
        )
    self._document_editor.synchronize()
    if self._document_editor.retired:
        self._document_editor = None


def map_document_format(result: FormatResult, request: DocumentRequest) -> FormatResult:
    """Map only the incumbent File LF view; disk facts stay request-owned."""
    if result.replacement is None or request.newline != "\r\n" or "\r" in request.text:
        return result
    replacement = result.replacement.replace("\r\n", "\n")
    if replacement == request.text:
        return FormatResult(result.key, "unchanged", None, result.check)
    return FormatResult(result.key, "formatted", replacement, result.check)


async def document_action(self, event: DocumentDiagnostics.Action) -> None:
    event.stop()
    self.synchronize_document_editor()
    controller = self._document_editor
    if controller is None:
        return
    if event.action == "language" and self._document_editable():
        self._document_language = event.value
        self._document_language_revision += 1
        controller.check()
    elif event.action == "check":
        controller.check()
    elif event.action == "format":
        await controller.format()
    elif event.action == "navigate":
        controller.navigate(event.value)


def sync_work_mode(self) -> None:
    """Toggle retained Edit and Manage presentations without remounting."""
    if not self._active or not self.is_mounted:
        return
    edit = self.query_one("#file-notes-edit-region")
    manage = self.query_one("#file-notes-manage-region")
    edit.display = self._work_mode == "edit"
    manage.display = self._work_mode == "manage"
    edit_button = self.query_one("#file-notes-edit", Button)
    manage_button = self.query_one("#file-notes-manage", Button)
    edit_button.set_class(self._work_mode == "edit", "is-active")
    manage_button.set_class(self._work_mode == "manage", "is-active")
    for button in (edit_button, manage_button):
        # The app-wide active-state rule adds a physical border. These
        # compact mode chips are deliberately one row tall, so keep the
        # semantic class while preventing a selected chip from growing
        # to two rows and clipping its label.
        button.add_class("border-none")
    self._fit_path_surfaces()
    self._sync_editor_action_visibility()
    self._sync_navigator_mode()
    self.synchronize_document_editor()
