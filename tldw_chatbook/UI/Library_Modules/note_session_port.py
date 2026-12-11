"""Adapter binding the Library's note services to the portable session port.

Moved verbatim out of ``tldw_chatbook/UI/Screens/library_screen.py`` by PR 0a
of the Library screen decomposition
(``.superpowers/sdd/2026-09-01-library-decomposition-foundation``; see
``Docs/superpowers/specs/2026-09-01-library-screen-decomposition-design.md``).
``library_screen.py`` re-exports every name here so its import surface is
unchanged; later decomposition tasks import directly from this module.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

from loguru import logger

from ...DB.ChaChaNotes_DB import ConflictError
from ...Library.library_notes_session import (
    DatabaseNotePortLoadReply,
    DatabaseNotePortSaveReply,
    PortSaveKind,
)
from ...Library.library_notes_state import (
    DatabaseNoteSavePayload,
    NormalizedDatabaseNote,
)
from .screen_helpers import library_note_persisted_title


class _LibraryDatabaseNoteSessionPort:
    """Adapt the existing Library note services to the portable session port."""

    def __init__(
        self,
        *,
        run_service_call: Any,
        notes_scope_service: Any,
        notes_service: Any,
        user_id: str,
        clock: Any,
        notes_sync_runtime: Any = None,
        is_current: Callable[[], bool] = lambda: True,
    ) -> None:
        self._run_service_call = run_service_call
        self._notes_scope_service = notes_scope_service
        self._notes_service = notes_service
        self._user_id = user_id
        self._clock = clock
        #: task-32604: a zero-argument accessor for the app-owned lasting-sync
        #: runtime, or None in a harness that has no runtime at all.
        self._notes_sync_runtime = notes_sync_runtime
        self._is_current = is_current

    @staticmethod
    def _keyword_strings(records: Any) -> tuple[str, ...]:
        """Return semantic keyword strings in their service-provided order."""
        if records is None:
            return ()
        if isinstance(records, (str, bytes)) or not isinstance(records, Sequence):
            raise TypeError("Keyword detail was not a sequence.")
        keywords: list[str] = []
        for record in records:
            value = record.get("keyword") if isinstance(record, Mapping) else record
            if value is None:
                continue
            keyword = value if isinstance(value, str) else str(value)
            if keyword:
                keywords.append(keyword)
        return tuple(keywords)

    async def load_note(self, note_id: str) -> DatabaseNotePortLoadReply:
        """Fetch detail plus keywords and return one coherent typed reply."""
        if not self._is_current():
            return DatabaseNotePortLoadReply.failed(
                "Local note owner changed. Reopen the note."
            )
        get_note_detail = getattr(self._notes_scope_service, "get_note_detail", None)
        if not callable(get_note_detail):
            return DatabaseNotePortLoadReply.failed("Note loading is unavailable.")
        try:
            detail = await self._run_service_call(
                get_note_detail,
                scope="local_note",
                note_id=note_id,
                user_id=self._user_id,
                isolate_in_worker=True,
            )
            if detail is None:
                return DatabaseNotePortLoadReply.missing()
            if not isinstance(detail, Mapping):
                return DatabaseNotePortLoadReply.failed(
                    "Note detail was incomplete. Press Retry."
                )

            get_keywords = getattr(self._notes_service, "get_keywords_for_note", None)
            if callable(get_keywords):
                keyword_records = await self._run_service_call(
                    get_keywords,
                    self._user_id,
                    note_id,
                    isolate_in_worker=True,
                )
            elif "keywords" in detail:
                keyword_records = detail["keywords"]
            else:
                return DatabaseNotePortLoadReply.failed(
                    "Keyword loading is unavailable. Press Retry."
                )
            keywords = self._keyword_strings(keyword_records)
            raw_note_id = detail.get("id", detail.get("note_id", note_id))
            raw_title = detail.get("title", "")
            raw_body = detail.get("content", detail.get("body", ""))
            created_at = detail.get("created_at", "")
            modified_at = detail.get(
                "last_modified", detail.get("updated_at", created_at)
            )
            normalized = NormalizedDatabaseNote(
                note_id=str(raw_note_id),
                title=raw_title if isinstance(raw_title, str) else str(raw_title or ""),
                body=raw_body if isinstance(raw_body, str) else str(raw_body or ""),
                keywords=keywords,
                content_language=detail.get("content_language"),
                version=int(detail.get("version", 0)),
                created_at=(
                    created_at if isinstance(created_at, str) else str(created_at or "")
                ),
                modified_at=(
                    modified_at
                    if isinstance(modified_at, str)
                    else str(modified_at or "")
                ),
            )
        except Exception as error:
            logger.opt(exception=True).warning(
                f"Failed to load Library note session for {note_id!r}."
            )
            failure_detail = str(error).strip()
            return DatabaseNotePortLoadReply.failed(
                (
                    f"Unable to load note — {failure_detail.rstrip('.')}. Press Retry."
                    if failure_detail
                    else "Unable to load note. Press Retry."
                )
            )
        if not self._is_current():
            return DatabaseNotePortLoadReply.failed(
                "Local note owner changed. Reopen the note."
            )
        return DatabaseNotePortLoadReply.loaded(normalized)

    async def save_note(
        self,
        note_id: str,
        expected_version: int,
        payload: DatabaseNoteSavePayload,
    ) -> DatabaseNotePortSaveReply:
        """Persist one versioned payload, then signal lasting sync (task-32604).

        A saved note inside an active sync root has to reach its file on the
        same terms a disk-side edit reaches the note. The watcher signs
        filesystem metadata only, so this -- the editor's write seam for an
        already-bound note -- is where the note side hands the runtime its
        hint.

        This is the ONLY covered write path. At least a dozen others --
        18 live seams when task-32604 enumerated them on 2026-09-15, of
        which this is the one -- still produce no signal at all. Do not
        trust that number from here: it moved three times inside one task
        as the search method improved. task-32604's Implementation Notes
        carry the enumerated list AND the derivation method; re-derive
        before relying on a count.

        The shape is stable even though the count is not. The update paths
        (Research quick notes, note-import's in-place replace, the built-in
        ``update_note`` tool, the ``library_save_note`` agent tool, delete
        and restore) are one ``note_changed`` call away each. The CREATE
        paths -- the Library's own New note included -- are not, because
        ``note_changed`` keys on an existing binding and a new note has
        none. Covering those needs a folder-membership predicate, not a
        binding one. Owned by task-32633.

        A refusal is also silent here: ``note_changed`` returns () when the
        runtime is not active. The row no longer lies about it (the roots
        list wears "⚠ Sync stopped" then, task-32604 fix round 2), but this
        seam still reports nothing to the editor.
        """
        reply = await self._persist_note(note_id, expected_version, payload)
        if reply.kind is PortSaveKind.SAVED:
            await self._signal_lasting_sync(note_id)
        return reply

    async def _signal_lasting_sync(self, note_id: str) -> None:
        """Hint the app-owned sync runtime without ever failing the save.

        A save never waits for the pass a previous save hinted: wave 1a's
        bounded wait (final review I1) was removed by TASK-34000.51, whose
        runtime settles a pass fenced only because the note moved on and
        re-plans it. That wait joined every folder's in-flight work, so a
        save, a note switch, Back and a rail switch could stall on another
        folder's pass; nothing on the save path joins the runtime now.
        """
        accessor = self._notes_sync_runtime
        if not callable(accessor):
            return
        try:
            runtime = accessor()
            note_changed = getattr(runtime, "note_changed", None)
            if callable(note_changed):
                await note_changed(note_id)
        except Exception as error:  # noqa: BLE001 - bounded, metadata only
            logger.warning(
                "Lasting sync was not signalled for a saved note; error_type={}",
                type(error).__name__,
            )

    async def _persist_note(
        self,
        note_id: str,
        expected_version: int,
        payload: DatabaseNoteSavePayload,
    ) -> DatabaseNotePortSaveReply:
        """Persist one exact versioned payload and normalize the service reply."""
        if not self._is_current():
            return DatabaseNotePortSaveReply.failed(
                "Local note owner changed; draft kept locally."
            )
        save_note = getattr(self._notes_scope_service, "save_note", None)
        if not callable(save_note):
            return DatabaseNotePortSaveReply.failed("Note saving is unavailable.")
        try:
            result = await self._run_service_call(
                save_note,
                scope="local_note",
                # task-3315: restore the LIB-14 save-seam fallback the
                # coordinator refactor (13cf08f90, notes-adaptive PR #1439)
                # silently dropped -- an emptied-out title persists as the
                # same "Untitled" default the create seam uses, never as a
                # blank row title (task-2858's reviewed decision).
                # (P0) The substitution rule lives in ONE helper now --
                # ``_patch_library_note_list_from_session`` applies the
                # same one to the snapshot, so the row name the session
                # reports and the row name on disk can no longer disagree.
                # (rebase note: task-4021's untouched-blank GC gate depends
                # on this same fallback -- both features now share the one
                # helper instead of two independently-typed literals.)
                title=library_note_persisted_title(payload.title),
                content=payload.body,
                content_language=payload.content_language,
                note_id=note_id,
                version=expected_version,
                user_id=self._user_id,
                keywords=list(payload.keywords),
                isolate_in_worker=True,
            )
        except ConflictError:
            return DatabaseNotePortSaveReply.conflict()
        except Exception as error:
            logger.opt(exception=True).warning(
                f"Library note save failed for {note_id!r}."
            )
            return DatabaseNotePortSaveReply.failed(str(error))

        if not self._is_current():
            return DatabaseNotePortSaveReply.failed(
                "Local note owner changed; draft kept locally."
            )
        if result is False:
            return DatabaseNotePortSaveReply.conflict()
        modified_at = self._clock().isoformat()
        if result is True:
            return DatabaseNotePortSaveReply.saved(
                version=expected_version + 1,
                modified_at=modified_at,
                keywords=payload.keywords,
            )
        if isinstance(result, Mapping):
            try:
                version = int(result.get("version", expected_version + 1))
                keywords = (
                    self._keyword_strings(result["keywords"])
                    if "keywords" in result
                    else payload.keywords
                )
            except (TypeError, ValueError) as error:
                return DatabaseNotePortSaveReply.failed(
                    f"Save returned invalid note metadata: {error}"
                )
            returned_modified = result.get(
                "last_modified", result.get("updated_at", modified_at)
            )
            return DatabaseNotePortSaveReply.saved(
                version=version,
                modified_at=(
                    returned_modified
                    if isinstance(returned_modified, str)
                    else str(returned_modified or modified_at)
                ),
                keywords=keywords,
            )
        return DatabaseNotePortSaveReply.failed(
            "Save returned an unexpected result — edits kept. Press Save to retry."
        )


class _LibraryDraftRecovery:
    """Forward private draft operations to the lazily prepared app runtime."""

    def __init__(self, screen):
        self._screen = screen

    async def _owner(self):
        screen = self._screen
        if not screen._notes_sync_runtime_prepared:
            await screen._prepare_notes_sync_runtime()
        app = screen.app_instance
        state = vars(app)
        runtime = state.get("_notes_sync_runtime_owner", state.get("notes_sync_runtime_owner"))
        if runtime is None:
            raise RuntimeError("Local draft recovery is unavailable.")
        return runtime.draft_recovery

    async def load(self, *args):
        return await (await self._owner()).load(*args)

    async def save(self, *args):
        return await (await self._owner()).save(*args)

    async def acknowledge(self, *args):
        return await (await self._owner()).acknowledge(*args)


def capture_note_session_authority(screen, app):
    """Capture source authority without constructing the app's lazy runtime."""
    from ...Notes.note_draft_recovery import NoteDraftScope

    try:
        service = app.notes_service
    except AttributeError:
        service = None
    try:
        principal = app.notes_user_id or "default_user"
    except AttributeError:
        principal = "default_user"
    path = getattr(getattr(service, "unified_db_template", None), "db_path_str", None)

    def is_current():
        try:
            current_service = app.notes_service
        except AttributeError:
            current_service = None
        try:
            current_principal = app.notes_user_id or "default_user"
        except AttributeError:
            current_principal = "default_user"
        return (
            current_service is service
            and current_principal == principal
            and getattr(getattr(service, "unified_db_template", None), "db_path_str", None) == path
        )

    scope = None
    if isinstance(path, str):
        try:
            scope = NoteDraftScope.local(path, principal)
        except ValueError:
            pass
    screen._library_document_authority = lambda: scope.key() if scope is not None and is_current() else None
    return is_current, _LibraryDraftRecovery(screen) if scope is not None else None, scope


from textual import on
from textual.message_pump import MessagePump
from textual.widgets import Button
from ...Widgets.Library.library_file_notes_events import DocumentAction
from ...Widgets.Library.library_note_import_canvas import LibraryNoteImportCanvas


class LibraryDocumentActionsMixin(MessagePump):
    """Source actions delegated to the existing Notes controller owner."""

    def _read_library_document_authority(self):
        return self._library_document_authority()

    @on(DocumentAction)
    async def handle_document_action(self, event: DocumentAction) -> None:
        await self._notes_controller.handle_document_action(event)

    @on(Button.Pressed, "#library-note-context-export-source")
    @on(Button.Pressed, "#library-note-export-source")
    async def handle_library_note_download_source(self, event: Button.Pressed) -> None:
        return await self._notes_controller.handle_library_note_download_source(event)

    @on(Button.Pressed, "#library-note-context-export-portable")
    @on(Button.Pressed, "#library-note-export-portable")
    async def handle_library_note_export_portable(self, event: Button.Pressed) -> None:
        return await self._notes_controller.handle_library_note_export_portable(event)

    @on(LibraryNoteImportCanvas.SourceModeToggled)
    def handle_library_note_import_source_mode(
        self, event: LibraryNoteImportCanvas.SourceModeToggled
    ) -> None:
        return self._notes_controller.handle_library_note_import_source_mode(event)
