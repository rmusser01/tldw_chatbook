"""Lazy app-session composition for reviewed local Notes import."""

from __future__ import annotations

from ...DB.ChaChaNotes_DB import CharactersRAGDB
from ...Notes.note_folder_repository import LocalNoteFolderRepository
from ...Notes.note_import_discovery import discover_import_sources
from ...Notes.note_import_execution_models import approve_note_import_plan
from ...Notes.note_import_executor import LocalNoteImportTarget, NoteImportExecutor
from ...Notes.note_import_parsers import parse_import_sources
from ...Notes.note_import_plan_models import ImportBounds
from ...Notes.note_import_planner import (
    analyze_root_collision,
    apply_item_override,
    classify_import_batch,
    confirm_uncertain_match,
    resolve_root_collision,
)
from ...Notes.note_import_receipts import NoteImportReceiptRepository
from ...config import get_notes_sync_state_db_path
from .library_note_import_controller import LibraryNoteImportController


def build_library_note_import_controller(app) -> LibraryNoteImportController:
    """Bind providers to the app, without opening files or capturing a screen."""

    def database() -> CharactersRAGDB:
        try:
            selected = app.chachanotes_db
        except AttributeError:
            selected = None
        if not isinstance(selected, CharactersRAGDB):
            raise RuntimeError("Local Database Notes are unavailable.")
        return selected

    def folders() -> LocalNoteFolderRepository:
        scope = getattr(app, "notes_scope_service", None)
        repository = getattr(scope, "folder_repository", None)
        if not isinstance(repository, LocalNoteFolderRepository):
            raise RuntimeError("Local Database Notes folders are unavailable.")
        if repository.db is not database():
            raise RuntimeError("Local Database Notes authority changed.")
        return repository

    def executor(db, repository, receipts) -> NoteImportExecutor:
        return NoteImportExecutor(
            target=LocalNoteImportTarget(db=db, folder_repository=repository),
            receipt_repository=receipts,
        )

    return LibraryNoteImportController(
        bounds=ImportBounds(
            max_files=1_000,
            max_file_bytes=16 * 1024 * 1024,
            max_total_bytes=256 * 1024 * 1024,
            max_depth=32,
        ),
        database=database,
        folder_repository=folders,
        receipt_repository=lambda: NoteImportReceiptRepository(
            get_notes_sync_state_db_path()
        ),
        discover_import_sources=discover_import_sources,
        parse_import_sources=parse_import_sources,
        classify_import_batch=classify_import_batch,
        analyze_root_collision=analyze_root_collision,
        resolve_root_collision=resolve_root_collision,
        confirm_uncertain_match=confirm_uncertain_match,
        apply_item_override=apply_item_override,
        approve_note_import_plan=approve_note_import_plan,
        executor_factory=executor,
    )


def _app_closing(app) -> bool:
    try:
        if app._exit:
            return True
    except AttributeError:
        pass
    try:
        return bool(app._shutting_down)
    except AttributeError:
        return False


def get_library_note_import_controller(app) -> LibraryNoteImportController:
    """Get the one app-owned import authority on the app thread."""
    owner = vars(app).get("_library_note_import_controller")
    if owner is None:
        if _app_closing(app):
            raise RuntimeError("Notes import is closed.")
        owner = build_library_note_import_controller(app)
        app._library_note_import_controller = owner
    return owner
