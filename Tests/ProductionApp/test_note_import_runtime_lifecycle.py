"""Mounted production navigation and SQLite ownership for reviewed import."""

from __future__ import annotations

import asyncio
import sqlite3
import threading
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

import pytest
from textual.widgets import Button, Static

from Tests.ProductionApp.test_personas_library_root_state import (
    _production_app,
    _wait_for_screen,
)
from Tests.UI.test_library_shell import _wait_for_condition, _wait_for_selector
from Tests.UI.test_library_notes_w4_import_keyboard import _press_until_focused
from Tests.private_profile import private_profile_test
from tldw_chatbook.Constants import TAB_LIBRARY, TAB_PERSONAS
from tldw_chatbook.Library.library_note_import_state import NoteImportPhase
from tldw_chatbook.Notes.note_import_executor import LocalNoteImportTarget
from tldw_chatbook.Notes.note_import_plan_models import ParsedNotePayload
from tldw_chatbook.UI.Library_Modules import library_note_import_wiring
from tldw_chatbook.UI.Navigation.main_navigation import NavigateToScreen
from tldw_chatbook.UI.Navigation.screen_registry import _SCREEN_ROUTES
from tldw_chatbook.UI.Screens.library_screen import LibraryScreen
from tldw_chatbook.UI.Screens.personas_screen import PersonasScreen


def _seed_notes(app) -> None:
    target = LocalNoteImportTarget(
        db=app.chachanotes_db,
        folder_repository=app.notes_scope_service.folder_repository,
    )
    target.create_note(
        note_id="lifecycle-fixture-note",
        payload=ParsedNotePayload(
            title="Existing note", content="Already in the library."
        ),
    )


async def _open_notes(app, pilot):
    app.post_message(NavigateToScreen("library"))
    screen = await _wait_for_screen(app, pilot, LibraryScreen, TAB_LIBRARY)
    rail = await _wait_for_selector(
        screen, pilot, "#library-row-browse-notes", timeout=10
    )
    rail.press()
    await _wait_for_selector(screen, pilot, "#library-notes-add-from-files", timeout=10)
    return screen


async def _prepared_import(app, pilot, folder: Path):
    screen = await _open_notes(app, pilot)
    owner = app._get_library_note_import_controller()
    screen._notes_state.view = "import"
    owner.begin_selection()
    owner.accept_selected_path(folder, is_folder=True)
    await owner.check()
    assert owner.snapshot.phase is NoteImportPhase.REVIEW
    return screen, owner


@pytest.mark.asyncio
@private_profile_test
@pytest.mark.parametrize("columns", [60, 120])
async def test_import_authority_survives_fresh_library_visit(
    request: pytest.FixtureRequest,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    columns: int,
) -> None:
    # Use the normal navigation route; exercise real removal rather than a
    # reusable route's ordinary suspend/resume.
    monkeypatch.setitem(
        _SCREEN_ROUTES,
        TAB_LIBRARY,
        replace(_SCREEN_ROUTES[TAB_LIBRARY], reusable=False),
    )
    ledger = tmp_path / "receipt.sqlite"
    monkeypatch.setattr(
        library_note_import_wiring, "get_notes_sync_state_db_path", lambda: ledger
    )
    folder = tmp_path / "Review folder"
    folder.mkdir()
    (folder / "entry.md").write_text("# Recovered note\n\nBody", encoding="utf-8")
    app = _production_app(monkeypatch)
    _seed_notes(app)
    reached = threading.Event()
    release = threading.Event()
    real_create = LocalNoteImportTarget.create_note
    created_ids: list[str] = []

    def interrupt_after_effect(target, *, note_id, payload):
        created = real_create(target, note_id=note_id, payload=payload)
        created_ids.append(note_id)
        if not reached.is_set():
            reached.set()
            if not release.wait(15):
                raise TimeoutError(
                    "The mounted navigation test did not release the worker."
                )
            raise RuntimeError("Test interruption after note commit")
        return created

    monkeypatch.setattr(LocalNoteImportTarget, "create_note", interrupt_after_effect)
    async with app.run_test(size=(columns, 40)) as pilot:
        try:
            first, owner = await _prepared_import(app, pilot, folder)
            delayed_paths = []

            def capture_picker(dialog, callback):
                delayed_paths.append(callback)

            with monkeypatch.context() as picker_patch:
                picker_patch.setattr(app, "push_screen", capture_picker)
                first._push_library_note_import_picker(replace=True)
            assert len(delayed_paths) == 1
            persist = Mock()
            monkeypatch.setattr(first, "_persist_library_note_import_location", persist)
            execution = owner.admit_execution(retry=False)
            assert execution is not None
            approved = owner.snapshot.approved_plan
            assert await asyncio.to_thread(reached.wait, 8)
            await pilot.press("ctrl+4")
            await _wait_for_screen(app, pilot, PersonasScreen, TAB_PERSONAS)
            await _wait_for_condition(
                pilot,
                lambda: not first.is_attached,
                message="old Library still attached",
            )
            retired_projection = first._notes_state.import_snapshot
            await delayed_paths[0](folder / "entry.md")
            persist.assert_not_called()
            assert not owner.snapshot.cancel_requested
            release.set()
            await execution
            assert owner.snapshot.phase is NoteImportPhase.INTERRUPTED
            assert owner.snapshot.approved_plan is approved
            assert first._notes_state.import_snapshot is retired_projection

            await pilot.press("ctrl+3")
            second = await _wait_for_screen(app, pilot, LibraryScreen, TAB_LIBRARY)
            (
                await _wait_for_selector(second, pilot, "#library-row-browse-notes")
            ).press()
            assert second is not first
            assert second._library_note_import_controller is owner
            await _wait_for_selector(second, pilot, "#library-notes-add-from-files")
            assert (
                second.query_one("#library-notes-add-from-files", Button).label.plain
                == "Recover import"
            )
            await _press_until_focused(pilot, "library-notes-add-from-files")
            await pilot.press("enter")
            await _wait_for_selector(second, pilot, "#note-import-retry")
            await _wait_for_condition(
                pilot,
                lambda: getattr(second.focused, "id", None) == "note-import-body",
                message="recovery did not focus the safe scroll body",
            )
            assert second.query_one("#note-import-status", Static).has_class(
                "ds-text-warning"
            )
            await pilot.press("tab")
            assert getattr(second.focused, "id", None) == "note-import-retry"
            await pilot.press("enter")
            await _wait_for_selector(second, pilot, "#note-import-view-notes")
            assert owner.snapshot.approved_plan is approved
            assert owner.snapshot.receipt.imported == 1
            assert len(set(created_ids)) == 1
            second.query_one("#note-import-view-notes", Button).press()
            await _wait_for_selector(second, pilot, "#library-notes-import-receipt")
            repository = app.notes_scope_service.folder_repository
            root = repository.get_folder_by_path((folder.name,))
            assert root is not None
            memberships = repository.list_memberships(note_ids=(created_ids[0],))
            assert {membership.folder_id for membership in memberships} == {
                root.folder_id
            }
        finally:
            release.set()


@pytest.mark.asyncio
@private_profile_test
async def test_repeat_import_review_reads_only_existing_note_metadata(
    request: pytest.FixtureRequest,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ledger = tmp_path / "receipt.sqlite"
    monkeypatch.setattr(
        library_note_import_wiring, "get_notes_sync_state_db_path", lambda: ledger
    )
    folder = tmp_path / "Review folder"
    folder.mkdir()
    source = folder / "entry.md"
    source.write_text("# Original title\n\nFirst body.", encoding="utf-8")
    app = _production_app(monkeypatch)
    _seed_notes(app)

    async with app.run_test(size=(116, 35)) as pilot:
        _screen, owner = await _prepared_import(app, pilot, folder)
        await owner.approve_and_execute()
        assert owner.snapshot.receipt.imported == 1
        source.write_text("# Changed title\n\nDifferent body.", encoding="utf-8")
        owner.begin_selection()
        owner.accept_selected_path(folder, is_folder=True)
        real_plan = owner._plan_selection

        def forbid_body(action, table, column, _database, _trigger):
            if action == sqlite3.SQLITE_READ and (table, column) == (
                "notes",
                "content",
            ):
                return sqlite3.SQLITE_DENY
            return sqlite3.SQLITE_OK

        def plan_without_existing_bodies(selection):
            connection = app.chachanotes_db.get_connection()
            connection.set_authorizer(forbid_body)
            try:
                return real_plan(selection)
            finally:
                connection.set_authorizer(None)

        monkeypatch.setattr(owner, "_plan_selection", plan_without_existing_bodies)
        await owner.check()
        item = owner.presentation_snapshot.preview_items[0]
        assert item.target_label == "Existing note: Original title (version 1)."
        assert item.action == "create_new"


@pytest.mark.asyncio
@private_profile_test
async def test_library_mount_after_import_shutdown_does_not_attach(
    request: pytest.FixtureRequest,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app = _production_app(monkeypatch)
    mount_waiting = asyncio.Event()
    owner_drained = asyncio.Event()
    mounted_without_import = asyncio.Event()
    real_mount = LibraryScreen.on_mount
    real_drain = app._shutdown_app_owned_lifecycles

    async def delayed_mount(screen):
        mount_waiting.set()
        await asyncio.wait_for(owner_drained.wait(), 15)
        owner = screen._library_note_import_controller
        assert owner.selection_locked
        real_mount(screen)
        assert screen._library_note_import_view is None
        assert not owner.is_current_view(screen._library_note_import_view)
        mounted_without_import.set()

    async def drain():
        try:
            await real_drain()
        finally:
            owner_drained.set()

    monkeypatch.setattr(LibraryScreen, "on_mount", delayed_mount)
    monkeypatch.setattr(app, "_shutdown_app_owned_lifecycles", drain)
    async with app.run_test(size=(116, 35)) as pilot:
        await _wait_for_condition(
            pilot,
            lambda: app._initial_screen_pushed,
            message="initial route did not mount",
        )
        app.post_message(NavigateToScreen("search"))
        await asyncio.wait_for(mount_waiting.wait(), 10)

    assert mounted_without_import.is_set()


@pytest.mark.asyncio
@private_profile_test
@pytest.mark.parametrize("start_import", [False, True])
async def test_app_shutdown_drains_import_before_sqlite_retirement(
    request: pytest.FixtureRequest,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    start_import: bool,
) -> None:
    ledger = tmp_path / "receipt.sqlite"
    monkeypatch.setattr(
        library_note_import_wiring, "get_notes_sync_state_db_path", lambda: ledger
    )
    folder = tmp_path / "Review folder"
    folder.mkdir()
    (folder / "entry.md").write_text("# One\n\nBody", encoding="utf-8")
    app = _production_app(monkeypatch)
    if start_import:
        _seed_notes(app)
    entered, release, retired = (threading.Event() for _ in range(3))
    real_create = LocalNoteImportTarget.create_note
    real_retire = app._retire_app_sqlite_handles

    def hold_effect(target, **kwargs):
        entered.set()
        if not release.wait(15):
            raise TimeoutError("The mounted shutdown test did not release the worker.")
        return real_create(target, **kwargs)

    async def retire():
        if start_import:
            assert release.is_set()
        retired.set()
        await real_retire()

    monkeypatch.setattr(app, "_retire_app_sqlite_handles", retire)
    monkeypatch.setattr(LocalNoteImportTarget, "create_note", hold_effect)
    waiter = None
    try:
        async with app.run_test(size=(116, 35)) as pilot:
            if not start_import:
                assert "_library_note_import_controller" not in vars(app)
            else:
                _screen, owner = await _prepared_import(app, pilot, folder)
                assert owner.admit_execution(retry=False) is not None
                assert await asyncio.to_thread(entered.wait, 8)
                stop = owner._attempt.stop

                async def observe_shutdown():
                    try:
                        assert await asyncio.to_thread(stop.wait, 8)
                        assert not retired.is_set()
                    finally:
                        release.set()

                waiter = asyncio.create_task(observe_shutdown())
        if waiter is not None:
            await waiter
        assert retired.is_set()
        assert ledger.exists() is start_import
    finally:
        release.set()
