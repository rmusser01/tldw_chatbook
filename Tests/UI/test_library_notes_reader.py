"""Mounted Database Notes journeys through the shared adaptive reader.

The app-building tests are ``private_profile_test`` cases (TASK-43600): they
write reader preferences into ``app.app_config``, the dict ``load_settings()``
caches, so each needs a profile of its own. Run on their own under the
per-test redirect they were refused with
``RecoveryRequired: raw_source_selection_changed``.
"""

from __future__ import annotations

import asyncio
import threading
from dataclasses import replace
from types import SimpleNamespace
from typing import get_args
from unittest.mock import Mock
import pytest
from textual.widgets import Button, Input, Static, TextArea

from Tests.app_module_patches import patch_app_global
from Tests.private_profile import private_profile_test
from Tests.UI.library_quit_guard_support import _no_autosave
from Tests.UI.test_library_shell import (
    LIBRARY_TEST_SIZE,
    LibraryGlobalKeyProductionCSSHarness,
    LibraryHarness,
    LibraryProductionCSSHarness,
    _active_library_screen,
    _build_test_app,
    _open_note_editor,
    _press_note_back,
    _seed_conversations,
    _two_conversations,
    _two_notes,
    _wait_for_library_shell,
    _wait_for_condition,
    _wait_for_selector,
)
from tldw_chatbook.Library.library_notes_tree_state import LibraryNotesTreeRow
from tldw_chatbook.UI.Screens import library_screen as library_screen_module
from tldw_chatbook.UI.Screens.library_screen import LibraryScreen
from tldw_chatbook.UI.Library_Modules.library_notes_work_session import (
    NotesWorkSessionEvent,
    NotesWorkSessionPhase,
)
from tldw_chatbook.Widgets.Library import (
    LibraryAdaptiveReaderShell,
    LibraryNoteWorkPane,
    LibraryNotesCanvas,
)


@private_profile_test
def test_folder_files_reader_authority_scaffold_is_distinct(request) -> None:
    app = _build_test_app()
    library = app.app_config.setdefault("library", {})
    library["reader"] = {
        "library_open": False,
        "custom_widths_enabled": True,
        "library_width": 31,
    }
    library["notes_reader"] = {
        "items_open": False,
        "items_width": 33,
        "files_tree_open": True,
        "files_tree_width": 44,
    }

    screen = LibraryScreen(app)

    assert set(get_args(library_screen_module.LibraryReaderDestination)) == {
        "media",
        # task-32294: Collections became a reader destination of its own
        # (screen_support_types.LibraryReaderDestination); this inventory is
        # the list of destinations that own reader preferences, so it grew
        # with it.
        "collections",
        "conversations",
        "notes",
        "notes_files",
        "prompts",
        "skills",
    }
    database = screen._notes_state.reader_preferences
    folder = screen._notes_state.file_notes_reader_preferences
    assert database is not folder
    assert database.library_open is folder.library_open is False
    assert database.library_width == folder.library_width == 31
    assert (database.items_open, database.items_width) == (False, 33)
    assert (folder.items_open, folder.items_width) == (True, 44)
    assert screen._notes_state.reader_layout is not (
        screen._notes_state.file_notes_reader_layout
    )
    assert screen._library_reader_durable_preferences["notes_items"] is False
    assert screen._library_reader_durable_preferences["notes_file_items"] is True
    assert "notes_file_items" in screen._library_reader_persistence_generations
    assert "notes_file_items" in screen._library_reader_durable_generations
    assert (
        screen._notes_state.reader_persistence_locks["library"]
        is screen._notes_state.file_notes_reader_persistence_locks["library"]
    )
    assert (
        screen._notes_state.reader_persistence_locks["items"]
        is not screen._notes_state.file_notes_reader_persistence_locks["items"]
    )


@pytest.mark.asyncio
@private_profile_test
async def test_database_notes_capability_inventory_and_modes(
    monkeypatch: pytest.MonkeyPatch,
    request,
) -> None:
    """Database Notes keeps its full inventory behind three explicit modes."""
    app = _build_test_app(configured_default="library")
    _seed_conversations(app, _two_conversations(), notes=_two_notes())

    def settings_without_splash(section, key=None, default=None):
        if section == "splash_screen" and key == "enabled":
            return False
        return default

    with patch_app_global(
        "get_cli_setting",
        side_effect=settings_without_splash,
    ):
        async with app.run_test(size=LIBRARY_TEST_SIZE) as pilot:
            await _wait_for_condition(
                pilot,
                lambda: isinstance(app.screen, LibraryScreen),
                message="production app did not mount Library",
            )
            screen = app.screen
            assert isinstance(screen, LibraryScreen)
            await _wait_for_library_shell(screen, pilot)
            screen.query_one("#library-row-browse-notes", Button).press()
            await _wait_for_selector(screen, pilot, ".library-notes-row")

            # The navigator capability inventory remains on the incumbent
            # controls, Sort among them: task-32128 took it off the folder
            # tree and task-32172 put it back, because the tree's order is
            # a pager parameter now rather than a fixed repository contract.
            for selector in (
                "#library-notes-filter",
                "#library-notes-sort",
                "#library-notes-select-toggle",
                "#library-notes-new",
                "#library-notes-add-from-files",
                "#library-notes-export",
            ):
                assert screen.query_one(selector)
            assert not screen.query("#library-notes-delete-selected")
            filter_input = screen.query_one("#library-notes-filter", Input)
            filter_input.value = "alpha"
            screen.set_focus(filter_input)  # at once, as a click does
            await pilot.press("enter")
            await _wait_for_selector(screen, pilot, "#library-notes-filter-clear")
            screen.query_one("#library-notes-filter-clear", Button).press()
            await _wait_for_selector(screen, pilot, ".library-notes-row")
            screen.query_one("#library-notes-select-toggle", Button).press()
            await _wait_for_selector(screen, pilot, "#library-notes-export-selected")
            export_selected = screen.query_one("#library-notes-export-selected", Button)
            assert export_selected.disabled and export_selected.tooltip
            screen.query_one("#library-notes-select-toggle", Button).press()
            row = await _wait_for_selector(screen, pilot, ".library-notes-row")

            row.press()
            await _wait_for_selector(screen, pilot, "#library-note-body")
            body = screen.query_one("#library-note-body", TextArea)
            body.text = "retained mode draft"
            await pilot.pause()
            selected_title = screen._library_note_session.snapshot.title
            edit_title = screen.query_one("#library-note-editor-title", Static)
            assert edit_title.display
            assert str(edit_title.renderable) == selected_title

            assert tuple(
                str(button.label)
                for button in screen.query_one("#library-note-mode-controls").query(
                    Button
                )
            ) == ("Edit", "Preview", "Info")
            assert screen.query_one("#library-note-edit", Button).has_class("is-active")
            save = screen.query_one("#library-note-save", Button)
            use = screen.query_one("#library-note-use-in-console", Button)
            assert save.display and use.display
            assert use.parent is screen.query_one("#library-note-task-actions")
            title_input = screen.query_one("#library-note-title", Input)
            title_input.focus()
            await pilot.pause()
            assert title_input.has_focus
            for _ in range(len(screen.focus_chain) + 1):
                if save.has_focus:
                    break
                await pilot.press("tab")
            assert save.has_focus

            screen.query_one("#library-note-preview", Button).press()
            await pilot.pause()
            assert screen.query_one("#library-note-preview-region").display
            assert screen.query_one("#library-note-preview", Button).has_class(
                "is-active"
            )
            screen.query_one("#library-note-context", Button).press()
            await pilot.pause()
            info = screen.query_one("#library-note-context-region")
            assert info.display
            assert screen.query_one("#library-note-context", Button).has_class(
                "is-active"
            )
            assert tuple(
                str(section.renderable)
                for section in info.query(".destination-section")
            ) == ("Properties", "Reuse & Export", "Danger")
            for selector in (
                "#library-note-context-keywords",
                "#library-note-context-meta",
                "#library-note-context-copy",
                "#library-note-context-export-md",
                "#library-note-context-export-txt",
                "#library-note-context-delete",
            ):
                assert info.query_one(selector)
            screen.query_one("#library-note-edit", Button).press()
            await pilot.pause()
            assert screen.query_one("#library-note-editor-region").display
            assert screen.query_one("#library-note-body", TextArea) is body
            assert body.text == "retained mode draft"

    # Exercise the conditional inventory through the incumbent handlers and
    # assert their service/guard arguments. A method-existence check would let
    # broken event dispatch or a silently changed mutation contract pass.
    with monkeypatch.context() as patcher:
        sync_calls: list[tuple[str, tuple[object, ...], dict[str, object]]] = []
        patcher.setattr(
            library_screen_module,
            "_sync_library_canvas",
            lambda *args, **kwargs: sync_calls.append(("sync", args, kwargs)),
        )

        stopped = Mock()
        event = SimpleNamespace(stop=stopped)
        permitted = SimpleNamespace(
            kind=library_screen_module.NoteFlushOutcomeKind.PERMITTED
        )

        async def flush() -> object:
            return permitted

        refresh_roots = Mock()
        return_to_roots = Mock()
        revisit_receipt = Mock()
        read_receipts = Mock()
        task_screen = SimpleNamespace(
            _library_notes_mutation_fenced=lambda: False,
            _flush_library_note_save=flush,
            _library_notes_sync_controller=SimpleNamespace(
                refresh_roots=refresh_roots, return_to_roots=return_to_roots
            ),
            _library_note_import_controller=SimpleNamespace(
                revisit_receipt=revisit_receipt
            ),
            _notes_state=SimpleNamespace(
                lasting_origin="setup",
                view="list",
            ),
            _apply_library_notes_footer_context=Mock(),
            _notes_controller=SimpleNamespace(
                _library_notes_sync_controller=object(),
                _library_notes_view="lasting_roots",
                run_worker=read_receipts,
            ),
        )
        # TASK-34000.17 extracted the body behind both roots doors into
        # ``_open_library_notes_sync_roots`` (named through ``self`` by the
        # handler) and made it name its step through ``return_to_roots``.
        task_screen._open_library_notes_sync_roots = lambda: (
            LibraryScreen._open_library_notes_sync_roots(task_screen)
        )
        await LibraryScreen.handle_library_notes_manage_sync_folders(task_screen, event)
        return_to_roots.assert_called_once_with()
        refresh_roots.assert_not_called()
        # TASK-34000.72: the Receipts are read in a worker, off the screen's pump.
        read_receipts.assert_called_once()
        assert callable(read_receipts.call_args.args[0])
        assert read_receipts.call_args.kwargs == {
            "exclusive": True,
            "group": "library_notes_sync_receipts",
        }
        assert task_screen._notes_state.view == "lasting_roots"
        assert len(sync_calls) == 1
        await LibraryScreen.handle_library_notes_import_receipt(task_screen, event)
        revisit_receipt.assert_called_once_with()
        assert task_screen._notes_state.view == "import"
        assert len(sync_calls) == 2

        mutations: list[tuple[str, dict[str, object]]] = []
        pushed: list[tuple[object, object]] = []
        # task-32185: the REAL projection row, not a SimpleNamespace. The
        # hand-rolled stand-in went stale the moment the move mutation
        # started carrying ``source_placement_id`` -- it raised
        # AttributeError deep inside the production handler instead of
        # failing where the contract changed. A dataclass cannot drift.
        folder = LibraryNotesTreeRow(
            placement_id="folder:folder-1",
            kind="folder",
            label="Projects",
            depth=0,
            folder_id="folder-1",
            protected=False,
            version=7,
        )
        note = LibraryNotesTreeRow(
            placement_id="placement-1",
            kind="note",
            label="Note one",
            depth=1,
            note_id="note-1",
            folder_id="folder-1",
            membership_id="member-1",
            protected=False,
            version=11,
        )
        tree_screen = SimpleNamespace(
            app=SimpleNamespace(
                push_screen=lambda modal, callback: pushed.append((modal, callback))
            ),
            _selected_library_notes_tree_row=lambda: folder,
            _page_library_notes_folder_targets=lambda query, offset, **kwargs: None,
            _schedule_library_notes_tree_mutation=lambda action, **kwargs: (
                mutations.append((action, kwargs))
            ),
            _notes_state=SimpleNamespace(
                deleted_folder_receipt=SimpleNamespace(
                    folder_id="folder-deleted", expected_version=13
                ),
            ),
        )
        LibraryScreen.handle_library_notes_folder_new(tree_screen, event)
        pushed.pop()[1]("Inbox")
        assert mutations.pop() == (
            "create_folder",
            {"name": "Inbox", "parent_id": "folder-1"},
        )
        LibraryScreen.handle_library_notes_folder_rename(tree_screen, event)
        pushed.pop()[1]("Renamed")
        assert mutations.pop() == (
            "rename_folder",
            {
                "folder_id": "folder-1",
                "name": "Renamed",
                "expected_version": 7,
                "protected": False,
            },
        )
        LibraryScreen.handle_library_notes_folder_move(tree_screen, event)
        pushed.pop()[1]("folder-2")
        assert mutations.pop() == (
            "move_folder",
            {
                "folder_id": "folder-1",
                "parent_id": "folder-2",
                "expected_version": 7,
                "protected": False,
            },
        )
        LibraryScreen.handle_library_notes_folder_remove(tree_screen, event)
        pushed.pop()[1](True)
        assert mutations.pop() == (
            "delete_folder",
            {
                "folder_id": "folder-1",
                "expected_version": 7,
                "protected": False,
            },
        )
        LibraryScreen.handle_library_notes_folder_restore(tree_screen, event)
        assert mutations.pop() == (
            "restore_folder",
            {"folder_id": "folder-deleted", "expected_version": 13},
        )

        tree_screen._selected_library_notes_tree_row = lambda: note
        tree_screen._choose_library_notes_placement_target = lambda *, move: (
            LibraryScreen._choose_library_notes_placement_target(tree_screen, move=move)
        )
        LibraryScreen.handle_library_notes_placement_add(tree_screen, event)
        pushed.pop()[1]("folder-2")
        assert mutations.pop() == (
            "add_placement",
            {"folder_id": "folder-2", "note_id": "note-1"},
        )
        LibraryScreen.handle_library_notes_placement_move(tree_screen, event)
        pushed.pop()[1]("folder-2")
        assert mutations.pop() == (
            "move_placement",
            {
                "note_id": "note-1",
                "destination_folder_id": "folder-2",
                "source_folder_id": "folder-1",
                "source_membership_id": "member-1",
                "source_placement_id": "placement-1",
                "membership_version": 11,
                "protected": False,
            },
        )
        LibraryScreen.handle_library_notes_placement_remove(tree_screen, event)
        assert mutations.pop() == (
            "detach_placement",
            {
                "folder_id": "folder-1",
                "note_id": "note-1",
                "source_membership_id": "member-1",
                "source_placement_id": "placement-1",
                "expected_version": 11,
                "protected": False,
            },
        )

        export_scope = object()
        opened_exports: list[object] = []

        async def open_export(scope: object) -> None:
            opened_exports.append(scope)

        export_screen = SimpleNamespace(
            _library_notes_mutation_fenced=lambda: False,
            _notes_state=SimpleNamespace(
                row_selection=SimpleNamespace(
                    count=1, export_scope=lambda: export_scope
                ),
            ),
            _open_library_export_canvas=open_export,
        )
        await LibraryScreen.handle_library_notes_export_selected(export_screen, event)
        assert opened_exports == [export_scope]

        receipt = object()
        undo_receipts: list[object] = []
        workers: list[tuple[object, bool, str]] = []

        def undo(selected_receipt: object) -> object:
            undo_receipts.append(selected_receipt)

            async def settle() -> None:
                return None

            return settle()

        undo_screen = SimpleNamespace(
            _library_notes_mutation_fenced=lambda: False,
            _notes_state=SimpleNamespace(
                delete_receipt=receipt,
                mutation_in_flight=False,
            ),
            is_mounted=False,
            _undo_library_note_delete=undo,
            run_worker=lambda coroutine, *, exclusive, group: workers.append(
                (coroutine, exclusive, group)
            ),
        )
        LibraryScreen.handle_library_note_delete_undo(undo_screen, event)
        assert undo_screen._notes_state.mutation_in_flight
        assert undo_receipts == [receipt]
        assert [(exclusive, group) for _, exclusive, group in workers] == [
            (True, "library_note_mutation")
        ]
        workers[0][0].close()
        assert stopped.call_count == 12


@pytest.mark.parametrize(
    ("authority", "state", "expected_content", "expected_authority", "safe"),
    (
        # task-32218: one noun per source -- "Database Notes" and
        # "Folder Files" are retired spellings of these two.
        ("database", "conflict", "Conflict", "Library notes", "Review recovery"),
        ("database", "read_only", "Read-only", "Library notes", "Keep the draft"),
        ("database", "failed", "Save failed", "Library notes", "Retry Save"),
        ("database", "saving", "Saving", "Library notes", None),
        ("database", "dirty", "Unsaved changes", "Library notes", None),
        ("database", "clean", "Saved", "Library notes", None),
        ("folder", "conflict", "Conflict", "Folder files", "Save Copy"),
        ("folder", "read_only", "Read-only", "Folder files", "Open Manage"),
        ("folder", "failed", "Save failed", "Folder files", "Save Copy"),
        ("folder", "saving", "Saving", "Folder files", None),
        ("folder", "dirty", "Unsaved changes", "Folder files", None),
        ("folder", "clean", "Saved", "Folder files", None),
    ),
)
def test_notes_header_status_channels_follow_approved_precedence(
    authority: str,
    state: str,
    expected_content: str,
    expected_authority: str,
    safe: str | None,
) -> None:
    """Pure status channels keep content recovery ahead of Git detail."""
    if authority == "database":
        from tldw_chatbook.Widgets.Library.library_notes_canvas import (
            resolve_database_note_status_channels,
        )

        channels = resolve_database_note_status_channels(
            conflict=state == "conflict",
            read_only=state == "read_only",
            save_failed=state == "failed",
            saving=state == "saving",
            dirty=state == "dirty",
        )
    else:
        from tldw_chatbook.Widgets.Library.library_file_notes_workspace import (
            resolve_file_note_status_channels,
        )

        channels = resolve_file_note_status_channels(
            root="/notes/project",
            conflict=state == "conflict",
            read_only=state == "read_only",
            save_failed=state == "failed",
            saving=state == "saving",
            dirty=state == "dirty",
            git_failure="Push failed",
            git_running="Pushing",
            git_changes=3,
        )

    assert channels.content_recovery.startswith(expected_content)
    assert channels.authority_git.startswith(expected_authority)
    assert (channels.safe_next_action or None) == safe
    if authority == "folder":
        # Git failure wins only inside its own channel; it cannot replace the
        # content/recovery decision or its safe next action.
        assert "Push failed" in channels.authority_git
        assert "Pushing" not in channels.authority_git
        assert "3 changes" not in channels.authority_git
    assert "\n" not in channels.content_recovery
    assert "\n" not in channels.authority_git


@pytest.mark.asyncio
@private_profile_test
async def test_discard_new_note_appearing_never_shifts_the_mode_row(request) -> None:
    """task-32623: Edit/Preview/Info must not move under the pointer.

    ``#library-note-mode-controls`` and ``#library-note-task-actions`` are
    sibling ``Horizontal`` rows inside one ``width: auto``
    ``#library-note-primary-actions`` -- Discard new note used to be
    ``display``-toggled, so hiding it shrank the task-actions box, shrank
    the auto width, and moved mode-controls (its left sibling) under the
    cursor the instant an untouched new note gained its first character.
    ``#library-note-task-actions`` now reserves its widest (Discard-shown)
    width unconditionally, so the row's position no longer depends on
    which buttons within it happen to be visible.

    235 columns, not this suite's usual ``LIBRARY_TEST_SIZE`` (170): at 170
    the row's own excess space happens to be exhausted before Discard's
    width matters, so the shift this pins does not reproduce there --
    checked by hand against a reverted copy of the CSS fix before landing.

    TASK-34000.8: the reservation is now made by construction -- Discard
    new note stays IN LAYOUT (``visible``, not ``display``), so the task
    row is always its Discard-shown width -- and the hand-measured
    ``min-width: 61`` is gone (it applied from the shell's 120-column
    breakpoint up, where it pushed Save off a 48-cell pane). The review
    round 1 F9 pin on that constant asserted the implementation (a CSS
    number), not the promise; its behavioural half is kept here: the mode
    row's x AND the task row's width are the same with and without Discard,
    and the hidden Discard is not Tab-reachable.
    """
    app = _build_test_app()
    _seed_conversations(app, _two_conversations(), notes=_two_notes())
    host = LibraryHarness(app)

    async with host.run_test(size=(235, 52)) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        screen.query_one("#library-row-browse-notes", Button).press()
        await _wait_for_selector(screen, pilot, "#library-notes-new")
        screen.query_one("#library-notes-new", Button).press()
        await _wait_for_selector(screen, pilot, "#library-notes-create-blank")
        screen.query_one("#library-notes-create-blank", Button).press()
        await _wait_for_selector(screen, pilot, "#library-note-title")
        await pilot.pause()

        discard = screen.query_one("#library-note-discard-new", Button)
        mode_controls = screen.query_one("#library-note-mode-controls")
        task_actions = screen.query_one("#library-note-task-actions")
        assert discard.display is True and discard.visible is True, (
            "untouched new note should offer Discard"
        )
        assert discard in screen.focus_chain
        x_with_discard = mode_controls.region.x
        width_with_discard = task_actions.region.width
        assert width_with_discard >= discard.region.right - task_actions.region.x, (
            "sanity: the task row does not even hold Discard"
        )

        body = screen.query_one("#library-note-body", TextArea)
        body.text = "typed content"
        await pilot.pause()
        await _wait_for_condition(
            pilot,
            lambda: (
                screen.query_one("#library-note-discard-new", Button).visible is False
            ),
            message="Discard new note never disappeared after typing.",
        )
        await pilot.pause()
        x_without_discard = mode_controls.region.x

        assert x_without_discard == x_with_discard, (
            f"Edit/Preview/Info moved from x={x_with_discard} to "
            f"x={x_without_discard} when Discard new note disappeared."
        )
        assert task_actions.region.width == width_with_discard, (
            f"The task row shrank from {width_with_discard} to "
            f"{task_actions.region.width} when Discard new note disappeared."
        )
        assert discard.display is True, "Discard must keep its cells (visibility, not display)"
        assert discard not in screen.focus_chain, "a hidden Discard is Tab-reachable"
        assert discard not in screen._compositor.visible_widgets


@pytest.mark.asyncio
@private_profile_test
async def test_database_note_status_header_paints_actionable_detail(request) -> None:
    """Detailed failure/recovery copy survives the pure status projection."""
    app = _build_test_app()
    _seed_conversations(app, _two_conversations(), notes=_two_notes())
    host = LibraryHarness(app)

    async with host.run_test(size=(240, 48)) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        # task-32175: _open_note_editor already presses browse-notes and
        # waits for the row itself -- a redundant press here re-kicks the
        # tree's async reload (task-32126) and can race the row it presses
        # next, so it is dropped rather than merely reselectored.
        await _open_note_editor(screen, pilot)
        snapshot = screen._library_note_session.snapshot
        assert snapshot is not None
        cases = (
            # TASK-34000.10 (M-4): a standing veto names its fix on the status
            # line and drops the meta row's "Next: Retry Save.", so the header
            # gives one instruction (test_library_note_autosave_veto_in_place).
            (
                "validation",
                False,
                False,
                "",
                "Title is required before saving.",
                "",
            ),
            (
                "error",
                False,
                False,
                "",
                "Save failed — database busy. Edits kept. Press Save to retry.",
                "Next: Retry Save.",
            ),
            (
                "conflict",
                True,
                False,
                "",
                "Draft changed — Reload not applied. Choose again.",
                "Next: Review recovery.",
            ),
            (
                "idle",
                False,
                True,
                "Save unavailable — finish bulk selection first.",
                "Saved",
                "",
            ),
        )
        missing: list[str] = []

        for (
            autosave_state,
            in_conflict,
            read_only,
            shortcut_status,
            status_message,
            expected_next,
        ) in cases:
            screen._notes_state.autosave_state = autosave_state
            screen._notes_state.shortcut_status = shortcut_status
            screen._notes_state.select_mode = read_only
            screen._library_note_session._snapshot = replace(
                snapshot,
                dirty=autosave_state != "idle",
                saving=False,
                in_conflict=in_conflict,
                status_message=status_message,
            )
            screen._apply_library_note_presentation_state()
            await pilot.pause()
            expected = shortcut_status or status_message
            status = screen.query_one("#library-note-status", Static)
            rendered = " ".join(
                status.render_line(row).text.strip()
                for row in range(status.region.height)
            )
            painted = "\n".join(
                strip.text for strip in screen._compositor.render_strips()
            )
            next_is_honest = (
                expected_next in rendered if expected_next else "Next:" not in rendered
            )
            if (
                expected not in rendered
                or expected not in painted
                or not next_is_honest
            ):
                missing.append(
                    f"{autosave_state}: expected {expected!r}, rendered {rendered!r}, "
                    f"status_region={status.region!r}, "
                    f"actions_region={screen.query_one('#library-note-primary-actions').region!r}"
                )

        assert missing == []


def test_folder_status_projects_reachable_read_only_recovery_and_bounds_git() -> None:
    """Folder header copy stays truthful, semantic, and bounded."""
    from rich.cells import cell_len

    from tldw_chatbook.Widgets.Library.library_file_notes_workspace import (
        resolve_file_note_status_channels,
    )

    ordinary = resolve_file_note_status_channels(
        root="/notes/project",
        read_only=True,
    )
    excerpt = resolve_file_note_status_channels(
        root="/notes/project",
        read_only=True,
        exact_export_available=True,
    )
    git_states = (
        resolve_file_note_status_channels(
            root="/notes/project",
            git_failure="FAILED — Git action failed: " + "private detail " * 30,
        ),
        resolve_file_note_status_channels(
            root="/notes/project",
            git_uncertain="Outcome uncertain: " + "private detail " * 30,
        ),
        resolve_file_note_status_channels(
            root="/notes/project",
            git_running="Checking: " + "private detail " * 30,
        ),
        resolve_file_note_status_channels(
            root=None,
            git_running="Checking: " + "private detail " * 30,
        ),
    )

    assert ordinary.safe_next_action == "Open Manage"
    assert excerpt.safe_next_action == "Export exact copy"
    assert all(cell_len(channels.authority_git) <= 60 for channels in git_states)
    assert all(
        "private detail" not in channels.authority_git for channels in git_states
    )
    assert "Git action failed" in git_states[0].authority_git


@pytest.mark.asyncio
@private_profile_test
async def test_notes_reader_persistence_authorities_reconcile_independently(
    monkeypatch: pytest.MonkeyPatch,
    request,
) -> None:
    """Database and Folder Items writes cannot supersede or roll back each other."""
    app = _build_test_app()
    app.app_config.setdefault("library", {}).setdefault("notes_reader", {}).update(
        {
            "items_open": True,
            "items_width": 33,
            "files_tree_open": True,
            "files_tree_width": 44,
        }
    )
    notifications: list[tuple[str, dict[str, object]]] = []
    app.notify = lambda message, **kwargs: notifications.append((message, kwargs))
    screen = LibraryScreen(app)
    writes: list[tuple[str, str, bool]] = []

    def save(section: str, key: str, value: bool) -> bool:
        writes.append((section, key, value))
        return key != "items_open"

    monkeypatch.setattr(library_screen_module, "save_setting_to_cli_config", save)

    database_generation = screen._claim_library_reader_persistence("notes", "items")
    screen._replace_library_reader_preference("notes", "items_open", False)
    screen._mirror_library_notes_reader_preference("items_open", False)
    assert screen._notes_state.reader_preferences.items_open is False
    assert app.app_config["library"]["notes_reader"]["items_open"] is False

    folder_generation = screen._claim_library_reader_persistence("notes_files", "items")
    screen._replace_library_reader_preference("notes_files", "items_open", False)
    screen._mirror_library_file_notes_reader_preference("items_open", False)
    assert screen._notes_state.file_notes_reader_preferences.items_open is False
    assert app.app_config["library"]["notes_reader"]["files_tree_open"] is False

    await screen._persist_library_reader_preference(
        "notes_files", "items", False, folder_generation
    )
    await screen._persist_library_reader_preference(
        "notes", "items", False, database_generation
    )

    assert writes == [
        ("library.notes_reader", "files_tree_open", False),
        ("library.notes_reader", "items_open", False),
    ]
    assert screen._notes_state.file_notes_reader_preferences.items_open is False
    assert screen._notes_state.reader_preferences.items_open is True
    assert app.app_config["library"]["notes_reader"] == {
        "items_open": True,
        "items_width": 33,
        "files_tree_open": False,
        "files_tree_width": 44,
    }
    assert all(key not in {"items_width", "files_tree_width"} for _, key, _ in writes)
    assert notifications == [
        (
            "Library reader layout could not be saved; the previous pane choice was restored.",
            {"severity": "warning"},
        )
    ]

    notifications.clear()
    monkeypatch.setattr(
        screen,
        "_read_library_reader_persisted_preference",
        lambda *_args, **_kwargs: asyncio.sleep(0, result=None),
    )
    verify_generation = screen._claim_library_reader_persistence("notes", "items")
    screen._replace_library_reader_preference("notes", "items_open", False)
    screen._mirror_library_notes_reader_preference("items_open", False)
    await screen._persist_library_reader_preference(
        "notes",
        "items",
        False,
        verify_generation,
        verify_failure_from_config=True,
    )

    assert screen._notes_state.reader_preferences.items_open is False
    assert screen._notes_state.file_notes_reader_preferences.items_open is False
    assert notifications == [
        (
            "Library reader layout could not be verified from configuration; the current pane choice was kept.",
            {"severity": "warning"},
        )
    ]


@pytest.mark.asyncio
@private_profile_test
async def test_notes_reader_opposite_generation_races_stay_authority_local(
    monkeypatch: pytest.MonkeyPatch,
    request,
) -> None:
    """Opposite completion order converges each Items authority independently."""
    app = _build_test_app()
    app.app_config.setdefault("library", {}).setdefault("notes_reader", {}).update(
        {"items_open": True, "files_tree_open": True}
    )
    screen = LibraryScreen(app)
    notes_reader = app.app_config["library"]["notes_reader"]
    initial_items_width = notes_reader["items_width"]
    initial_files_tree_width = notes_reader["files_tree_width"]
    database_started = threading.Event()
    folder_started = threading.Event()
    release_database = threading.Event()
    release_folder = threading.Event()
    writes: list[tuple[str, bool]] = []

    def save(_section: str, key: str, value: bool) -> bool:
        writes.append((key, value))
        if value is False and key == "items_open":
            database_started.set()
            assert release_database.wait(5)
        elif value is False and key == "files_tree_open":
            folder_started.set()
            assert release_folder.wait(5)
        return True

    monkeypatch.setattr(library_screen_module, "save_setting_to_cli_config", save)

    database_old = screen._claim_library_reader_persistence("notes", "items")
    screen._replace_library_reader_preference("notes", "items_open", False)
    screen._mirror_library_notes_reader_preference("items_open", False)
    folder_old = screen._claim_library_reader_persistence("notes_files", "items")
    screen._replace_library_reader_preference("notes_files", "items_open", False)
    screen._mirror_library_file_notes_reader_preference("items_open", False)
    database_task = asyncio.create_task(
        screen._persist_library_reader_preference("notes", "items", False, database_old)
    )
    folder_task = asyncio.create_task(
        screen._persist_library_reader_preference(
            "notes_files", "items", False, folder_old
        )
    )
    assert await asyncio.to_thread(database_started.wait, 5)
    assert await asyncio.to_thread(folder_started.wait, 5)

    database_new = screen._claim_library_reader_persistence("notes", "items")
    screen._replace_library_reader_preference("notes", "items_open", True)
    screen._mirror_library_notes_reader_preference("items_open", True)
    folder_new = screen._claim_library_reader_persistence("notes_files", "items")
    screen._replace_library_reader_preference("notes_files", "items_open", True)
    screen._mirror_library_file_notes_reader_preference("items_open", True)
    database_new_task = asyncio.create_task(
        screen._persist_library_reader_preference("notes", "items", True, database_new)
    )
    folder_new_task = asyncio.create_task(
        screen._persist_library_reader_preference(
            "notes_files", "items", True, folder_new
        )
    )

    release_folder.set()
    await folder_task
    await folder_new_task
    assert screen._library_reader_durable_preferences["notes_file_items"] is True
    assert screen._library_reader_durable_preferences["notes_items"] is True

    release_database.set()
    await database_task
    await database_new_task

    assert set(writes[:2]) == {
        ("items_open", False),
        ("files_tree_open", False),
    }
    assert writes[2:] == [("files_tree_open", True), ("items_open", True)]
    assert screen._notes_state.reader_preferences.items_open is True
    assert screen._notes_state.file_notes_reader_preferences.items_open is True
    assert screen._library_reader_durable_preferences["notes_items"] is True
    assert screen._library_reader_durable_preferences["notes_file_items"] is True
    assert notes_reader["items_open"] is True
    assert notes_reader["files_tree_open"] is True
    assert notes_reader["items_width"] == initial_items_width
    assert notes_reader["files_tree_width"] == initial_files_tree_width


@pytest.mark.asyncio
@private_profile_test
async def test_database_notes_work_session_activates_once_and_resets_exactly(
    monkeypatch: pytest.MonkeyPatch,
    request,
) -> None:
    app = _build_test_app()
    app.app_config.setdefault("library", {}).setdefault("reader", {})[
        "library_open"
    ] = True
    _seed_conversations(app, _two_conversations(), notes=_two_notes())
    writes: list[tuple[str, str, bool]] = []
    monkeypatch.setattr(
        library_screen_module,
        "save_setting_to_cli_config",
        lambda section, key, value: (writes.append((section, key, value)), True)[1],
    )
    host = LibraryHarness(app)

    async with host.run_test(size=(160, 45)) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        screen.query_one("#library-row-browse-notes", Button).press()
        row = await _wait_for_selector(screen, pilot, ".library-notes-row")
        shell = screen.query_one(".library-notes-route", LibraryAdaptiveReaderShell)

        assert screen._notes_state.work_session_phase is NotesWorkSessionPhase.INACTIVE
        assert shell.effective_layout.library_open is True
        assert writes == []

        row.press()
        await _wait_for_selector(screen, pilot, "#library-note-body")
        await _wait_for_condition(
            pilot,
            lambda: (
                screen._notes_state.work_session_phase is NotesWorkSessionPhase.ACTIVE
                and not shell.effective_layout.library_open
            ),
            message="Database editable open did not activate work-first layout",
        )
        assert screen._notes_state.reader_preferences.library_open is True
        assert writes == []

        shell.library_grip.press()
        await _wait_for_condition(
            pilot,
            lambda: (
                screen._notes_state.work_session_phase
                is NotesWorkSessionPhase.MANUALLY_CANCELLED
                and shell.effective_layout.library_open
            ),
            message="Saved-open manual expansion did not cancel work-first",
        )
        assert writes == []

        for event in (
            NotesWorkSessionEvent.SELECTION_CHANGED,
            NotesWorkSessionEvent.ITEM_CHANGED,
            NotesWorkSessionEvent.EDIT_MODE_CHANGED,
            NotesWorkSessionEvent.PREVIEW_MODE_CHANGED,
            NotesWorkSessionEvent.INFO_MODE_CHANGED,
            NotesWorkSessionEvent.MANAGE_MODE_CHANGED,
            NotesWorkSessionEvent.SAVE,
            NotesWorkSessionEvent.CONFLICT,
            NotesWorkSessionEvent.RECOVERY,
            NotesWorkSessionEvent.RESIZE,
        ):
            screen._dispatch_library_notes_work_session(event)
        assert (
            screen._notes_state.work_session_phase
            is NotesWorkSessionPhase.MANUALLY_CANCELLED
        )
        assert shell.effective_layout.library_open is True
        assert writes == []

        _press_note_back(screen)
        await _wait_for_condition(
            pilot,
            lambda: (
                screen._notes_state.work_session_phase is NotesWorkSessionPhase.INACTIVE
            ),
            message="Database identity clear did not reset work session",
        )
        shell.library_grip.press()
        await _wait_for_condition(
            pilot,
            lambda: writes == [("library.reader", "library_open", False)],
            message="Explicit saved-closed Library request did not persist",
        )
        assert screen._notes_state.reader_preferences.library_open is False

        writes.clear()
        # task-32175: select "n-2" by identity, not row position -- the
        # folder tree orders rows by title (task-32128), not the flat
        # list's row-1 this test used to lean on to find it.
        other_row = next(
            candidate
            for candidate in screen.query(".library-notes-row").results(Button)
            if candidate.note_id != row.note_id
        )
        other_row.press()
        await _wait_for_condition(
            pilot,
            lambda: (
                screen._notes_state.work_session_phase is NotesWorkSessionPhase.ACTIVE
            ),
            message="A new Database work session did not activate",
        )
        assert writes == []
        shell.library_grip.press()
        await _wait_for_condition(
            pilot,
            lambda: writes == [("library.reader", "library_open", True)],
            message="Saved-closed manual expansion did not persist exactly once",
        )
        assert (
            screen._notes_state.work_session_phase
            is NotesWorkSessionPhase.MANUALLY_CANCELLED
        )
        assert screen._notes_state.reader_preferences.library_open is True

        await screen._select_library_rail_row("browse-media")
        assert screen._notes_state.work_session_phase is NotesWorkSessionPhase.INACTIVE


@pytest.mark.asyncio
@private_profile_test
async def test_notes_global_f6_cycles_only_visible_regions_when_library_collapsed(
    request,
) -> None:
    """At 120 columns F6 stops at the grip of the hidden Library region (#4023)."""
    app = _build_test_app()
    _seed_conversations(app, _two_conversations(), notes=_two_notes())
    host = LibraryGlobalKeyProductionCSSHarness(app)

    async with host.run_test(size=(120, 35)) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        # task-32175: _open_note_editor already presses browse-notes and
        # waits for the row itself -- a redundant press here re-kicks the
        # tree's async reload (task-32126) and can race the row it presses
        # next.
        await _open_note_editor(screen, pilot)
        shell = screen.query_one(".library-notes-route", LibraryAdaptiveReaderShell)
        assert shell.effective_layout.library_open is False
        screen.query_one("#library-note-title", Input).focus()
        await pilot.pause()

        await pilot.press("f6")
        await pilot.pause()

        assert shell.library_grip.has_focus

        await pilot.press("f6")
        await pilot.pause()

        assert screen.query_one("#library-notes-filter", Input).has_focus

        await pilot.press("f6")
        await pilot.pause()

        assert screen.query_one("#library-note-save", Button).has_focus


@pytest.mark.asyncio
@private_profile_test
async def test_database_notes_mount_three_retained_roles_once(request) -> None:
    app = _build_test_app()
    _seed_conversations(app, _two_conversations(), notes=_two_notes())
    host = LibraryHarness(app)

    async with host.run_test(size=LIBRARY_TEST_SIZE) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        screen.query_one("#library-row-browse-notes", Button).press()
        await _wait_for_selector(screen, pilot, ".library-notes-route")

        shell = screen.query_one(".library-notes-route", LibraryAdaptiveReaderShell)
        rail = shell.query_one("#library-rail")
        items = shell.query_one("#library-notes-canvas", LibraryNotesCanvas)
        work = shell.query_one("#library-note-work-pane", LibraryNoteWorkPane)
        identities = (id(shell), id(rail), id(items), id(work))

        shell.library_grip.press()
        await pilot.pause()
        shell.library_grip.press()
        await pilot.pause()
        shell.items_grip.press()
        await pilot.pause()
        shell.items_grip.press()
        await pilot.pause()

        assert (id(shell), id(rail), id(items), id(work)) == identities
        assert shell.work is work and work.is_mounted and work.display
        assert len(shell.query(".library-adaptive-reader-pane-grip")) == 2


@pytest.mark.asyncio
@private_profile_test
async def test_list_and_work_identity_survive_open_preview_info_and_edit(
    request,
) -> None:
    app = _build_test_app()
    _seed_conversations(app, _two_conversations(), notes=_two_notes())
    host = LibraryHarness(app)

    async with host.run_test(size=LIBRARY_TEST_SIZE) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        screen.query_one("#library-row-browse-notes", Button).press()
        row = await _wait_for_selector(screen, pilot, ".library-notes-row")
        notes_list = screen.query_one("#library-notes-canvas", LibraryNotesCanvas)
        work = screen.query_one("#library-note-work-pane", LibraryNoteWorkPane)

        row.press()
        await _wait_for_selector(screen, pilot, "#library-note-title")
        body = screen.query_one("#library-note-body", TextArea)
        body.text = "current unsaved preview body"
        await pilot.pause()
        screen.query_one("#library-note-preview", Button).press()
        await pilot.pause()
        screen.query_one("#library-note-context", Button).press()
        await pilot.pause()
        screen.query_one("#library-note-context-back", Button).press()
        await pilot.pause()

        assert screen.query_one("#library-notes-canvas") is notes_list
        assert screen.query_one("#library-note-work-pane") is work
        assert screen.query_one("#library-note-body") is body
        assert (
            "current unsaved preview body"
            in screen.query_one("#library-note-preview-body").source
        )


def _fire_autosave_timer(screen: LibraryScreen) -> None:
    """Run the armed autosave timer's own callback now, in place of its delay."""
    timer = screen._notes_state.autosave_timer
    assert timer is not None
    callback = getattr(timer._callback, "args", (None,))[0]
    assert callable(callback)
    timer.stop()
    callback()


@pytest.mark.asyncio
@private_profile_test
async def test_reader_route_parks_dirty_note_selection_and_preview_without_saving(
    monkeypatch: pytest.MonkeyPatch,
    request,
) -> None:
    """Reader-to-reader routing retains the Notes-owned working session."""
    # Both delays: the burst's max wait caps the debounce, so with the debounce
    # alone held, a timer still fired at 10 s (TASK-41763).
    _no_autosave(monkeypatch)
    app = _build_test_app()
    _seed_conversations(app, _two_conversations(), notes=_two_notes())
    host = LibraryHarness(app)

    async with host.run_test(size=LIBRARY_TEST_SIZE) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        screen.query_one("#library-row-browse-notes", Button).press()
        # task-32175: open "n-2" by identity -- the folder tree orders rows
        # by title (task-32128), not the flat list's row-1 this test used
        # to lean on to find it.
        await _wait_for_condition(
            pilot,
            lambda: len(screen.query(".library-notes-row")) >= 2,
            message="Both note rows never mounted.",
        )
        n2_row = next(
            candidate
            for candidate in screen.query(".library-notes-row").results(Button)
            if candidate.note_id == "n-2"
        )
        n2_row.press()
        body = await _wait_for_selector(screen, pilot, "#library-note-body")
        body.text = "parked reader-route draft"
        await pilot.pause()
        assert screen._notes_state.autosave_timer is not None
        screen.query_one("#library-note-preview", Button).press()
        await pilot.pause()

        screen.query_one("#library-row-browse-media", Button).press()
        await _wait_for_selector(screen, pilot, ".library-media-route")

        screen.query_one("#library-row-browse-media", Button).press()
        await _wait_for_selector(screen, pilot, ".library-media-route")

        snapshot = screen._library_note_session.snapshot
        assert snapshot is not None
        assert (snapshot.note_id, snapshot.body, snapshot.dirty) == (
            "n-2",
            "parked reader-route draft",
            True,
        )
        assert screen._notes_state.selected_note_id == "n-2"
        assert screen._notes_state.preview is True
        assert screen._notes_state.autosave_timer is None
        assert app.notes_scope_service.save_calls == []

        screen.query_one("#library-row-browse-notes", Button).press()
        await _wait_for_selector(screen, pilot, "#library-note-preview-body")

        assert screen._notes_state.selected_note_id == "n-2"
        assert screen._notes_state.preview is True
        assert screen.query_one("#library-note-body", TextArea).text == (
            "parked reader-route draft"
        )
        assert screen._notes_state.autosave_timer is not None
        assert app.notes_scope_service.save_calls == []

        _fire_autosave_timer(screen)
        await _wait_for_condition(
            pilot,
            lambda: (
                len(app.notes_scope_service.save_calls) == 1
                and screen._library_note_session.snapshot is not None
                and not screen._library_note_session.snapshot.dirty
            ),
            message="Revisited dirty Notes draft did not resume autosave.",
        )

        snapshot = screen._library_note_session.snapshot
        assert snapshot is not None
        assert snapshot.dirty is False
        assert app.notes_scope_service.save_calls[0]["content"] == (
            "parked reader-route draft"
        )


@pytest.mark.asyncio
@private_profile_test
async def test_reader_route_invalidates_autosave_queued_before_park(
    monkeypatch: pytest.MonkeyPatch,
    request,
) -> None:
    """A timer-fired autosave cannot begin persistence after Notes is hidden."""
    _no_autosave(monkeypatch)
    app = _build_test_app()
    _seed_conversations(app, _two_conversations(), notes=_two_notes())
    host = LibraryHarness(app)

    async with host.run_test(size=LIBRARY_TEST_SIZE) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        # task-32175: dropped a redundant browse-notes press+wait here --
        # _open_note_editor already does both, and repeating it re-kicks
        # the tree's async reload (task-32126), racing the row it presses.
        await _open_note_editor(screen, pilot)
        body = screen.query_one("#library-note-body", TextArea)
        body.text = "queued autosave draft"
        await pilot.pause()

        queued_autosaves = []
        original_run_worker = screen.run_worker

        def queue_without_start(awaitable, **_kwargs):
            queued_autosaves.append(awaitable)

        monkeypatch.setattr(screen, "run_worker", queue_without_start)
        _fire_autosave_timer(screen)
        monkeypatch.setattr(screen, "run_worker", original_run_worker)

        assert len(queued_autosaves) == 1
        assert screen._notes_state.autosave_timer is None
        assert app.notes_scope_service.save_calls == []

        screen.query_one("#library-row-browse-media", Button).press()
        await _wait_for_selector(screen, pilot, ".library-media-route")
        await queued_autosaves[0]

        snapshot = screen._library_note_session.snapshot
        assert snapshot is not None
        assert snapshot.dirty is True
        assert app.notes_scope_service.save_calls == []

        rearm_calls = 0
        original_schedule = screen._schedule_library_note_autosave

        def count_rearm() -> None:
            nonlocal rearm_calls
            rearm_calls += 1
            original_schedule()

        monkeypatch.setattr(screen, "_schedule_library_note_autosave", count_rearm)
        screen.query_one("#library-row-browse-notes", Button).press()
        await _wait_for_selector(screen, pilot, "#library-note-body")

        assert rearm_calls == 1
        assert screen._notes_state.autosave_timer is not None
        assert screen.query_one("#library-note-body", TextArea).text == (
            "queued autosave draft"
        )

        _fire_autosave_timer(screen)
        await _wait_for_condition(
            pilot,
            lambda: (
                len(app.notes_scope_service.save_calls) == 1
                and screen._library_note_session.snapshot is not None
                and not screen._library_note_session.snapshot.dirty
            ),
            message="Rearmed autosave did not settle exactly once.",
        )

        assert len(app.notes_scope_service.save_calls) == 1
        assert app.notes_scope_service.save_calls[0]["content"] == (
            "queued autosave draft"
        )


@pytest.mark.asyncio
@private_profile_test
async def test_work_pane_focus_is_classified_as_notes_stage(request) -> None:
    app = _build_test_app()
    _seed_conversations(app, _two_conversations(), notes=_two_notes())
    host = LibraryHarness(app)

    async with host.run_test(size=LIBRARY_TEST_SIZE) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        # task-32175: dropped a redundant browse-notes press+wait here --
        # _open_note_editor already does both, and repeating it re-kicks
        # the tree's async reload (task-32126), racing the row it presses.
        await _open_note_editor(screen, pilot)
        body = screen.query_one("#library-note-body", TextArea)
        screen._notes_state.stage = "rail"
        body.focus()
        await pilot.pause()

        identity = screen._capture_library_notes_focus_identity(stage_from_focus=True)

        assert identity.stage == "notes"
        assert identity.semantic_role == "body"


@pytest.mark.asyncio
@private_profile_test
async def test_create_replaces_only_work_content_and_keeps_list_mounted(
    request,
) -> None:
    app = _build_test_app()
    _seed_conversations(app, _two_conversations(), notes=_two_notes())
    host = LibraryHarness(app)

    async with host.run_test(size=LIBRARY_TEST_SIZE) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        screen.query_one("#library-row-browse-notes", Button).press()
        await _wait_for_selector(screen, pilot, "#library-notes-new")
        notes_list = screen.query_one("#library-notes-canvas", LibraryNotesCanvas)

        screen.query_one("#library-notes-new", Button).press()
        await _wait_for_selector(screen, pilot, "#library-notes-create-blank")

        assert screen.query_one("#library-notes-canvas") is notes_list
        assert notes_list.is_mounted and notes_list.display
        assert screen.query_one("#library-notes-create-blank").is_mounted


@pytest.mark.asyncio
@private_profile_test
async def test_editor_back_preserves_shell_list_and_work_owners(request) -> None:
    app = _build_test_app()
    _seed_conversations(app, _two_conversations(), notes=_two_notes())
    host = LibraryHarness(app)

    async with host.run_test(size=LIBRARY_TEST_SIZE) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        # task-32175: a second press of browse-notes (as calling
        # _open_note_editor here would add) re-kicks the tree's async
        # reload (task-32126) and strands the row press that follows --
        # confirmed by reproduction, not merely a selector swap. Inlined
        # below instead of reusing the helper, one press only.
        screen.query_one("#library-row-browse-notes", Button).press()
        row = await _wait_for_selector(screen, pilot, ".library-notes-row")
        shell = screen.query_one(".library-notes-route")
        notes_list = screen.query_one("#library-notes-canvas")
        work = screen.query_one("#library-note-work-pane")
        row.press()
        await _wait_for_selector(screen, pilot, "#library-note-title")
        await pilot.pause()
        await pilot.pause()
        assert screen.query_one("#library-notes-canvas") is notes_list

        screen.query_one("#library-note-back", Button).press()
        await _wait_for_selector(screen, pilot, "#library-note-work-empty")

        assert screen.query_one(".library-notes-route") is shell
        assert screen.query_one("#library-notes-canvas") is notes_list
        assert screen.query_one("#library-note-work-pane") is work


@pytest.mark.asyncio
@private_profile_test
async def test_create_back_preserves_shell_list_and_work_owners(request) -> None:
    app = _build_test_app()
    _seed_conversations(app, _two_conversations(), notes=_two_notes())
    host = LibraryHarness(app)

    async with host.run_test(size=LIBRARY_TEST_SIZE) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        screen.query_one("#library-row-browse-notes", Button).press()
        await _wait_for_selector(screen, pilot, "#library-notes-new")
        shell = screen.query_one(".library-notes-route")
        notes_list = screen.query_one("#library-notes-canvas")
        work = screen.query_one("#library-note-work-pane")
        screen.query_one("#library-notes-new", Button).press()
        await _wait_for_selector(screen, pilot, "#library-notes-create-back")

        screen.query_one("#library-notes-create-back", Button).press()
        await _wait_for_selector(screen, pilot, "#library-note-work-empty")

        assert screen.query_one(".library-notes-route") is shell
        assert screen.query_one("#library-notes-canvas") is notes_list
        assert screen.query_one("#library-note-work-pane") is work


@pytest.mark.asyncio
@private_profile_test
async def test_create_success_preserves_shell_list_and_work_owners(request) -> None:
    app = _build_test_app()
    _seed_conversations(app, _two_conversations(), notes=_two_notes())
    host = LibraryHarness(app)

    async with host.run_test(size=LIBRARY_TEST_SIZE) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        screen.query_one("#library-row-browse-notes", Button).press()
        await _wait_for_selector(screen, pilot, "#library-notes-new")
        shell = screen.query_one(".library-notes-route")
        notes_list = screen.query_one("#library-notes-canvas")
        work = screen.query_one("#library-note-work-pane")

        screen.query_one("#library-notes-new", Button).press()
        await _wait_for_selector(screen, pilot, "#library-notes-create-blank")
        screen.query_one("#library-notes-create-blank", Button).press()
        await _wait_for_selector(screen, pilot, "#library-note-title")

        assert screen.query_one(".library-notes-route") is shell
        assert screen.query_one("#library-notes-canvas") is notes_list
        assert screen.query_one("#library-note-work-pane") is work


@pytest.mark.asyncio
@private_profile_test
async def test_delete_and_receipt_preserve_shell_list_and_work_owners(request) -> None:
    app = _build_test_app()
    _seed_conversations(app, _two_conversations(), notes=_two_notes())
    host = LibraryHarness(app)

    async with host.run_test(size=LIBRARY_TEST_SIZE) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        screen.query_one("#library-row-browse-notes", Button).press()
        row = await _wait_for_selector(screen, pilot, ".library-notes-row")
        shell = screen.query_one(".library-notes-route")
        notes_list = screen.query_one("#library-notes-canvas")
        work = screen.query_one("#library-note-work-pane")
        row.press()
        await _wait_for_selector(screen, pilot, "#library-note-delete")

        screen.query_one("#library-note-delete", Button).press()
        await _wait_for_selector(screen, pilot, "#library-note-delete-confirm")
        screen.query_one("#library-note-delete-confirm", Button).press()
        await _wait_for_selector(screen, pilot, "#library-notes-delete-receipt-copy")

        assert screen.query_one(".library-notes-route") is shell
        assert screen.query_one("#library-notes-canvas") is notes_list
        assert screen.query_one("#library-note-work-pane") is work


@pytest.mark.asyncio
@private_profile_test
async def test_eighty_columns_protect_editor_and_keep_both_restore_grips(
    request,
) -> None:
    app = _build_test_app()
    _seed_conversations(app, _two_conversations(), notes=_two_notes())
    host = LibraryHarness(app)

    async with host.run_test(size=(80, 24)) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        # task-32175: one press only -- a second press of browse-notes
        # (as this redundant press+wait would add before the helper's
        # own) re-kicks the tree's async reload and strands the row press
        # that follows (task-32126, confirmed by reproduction).
        await _open_note_editor(screen, pilot)
        shell = screen.query_one(".library-notes-route", LibraryAdaptiveReaderShell)
        await pilot.pause()

        assert shell.work.region.width >= 48
        assert shell.library_grip.region.width == 5
        assert shell.items_grip.region.width == 5
        assert shell.library_grip.region.x + shell.library_grip.region.width <= 80
        assert shell.items_grip.region.x + shell.items_grip.region.width <= 80


@pytest.mark.asyncio
@private_profile_test
async def test_emergency_width_preserves_manual_collapse_and_notes_adaptive_owner(
    request,
) -> None:
    """Ordinary emergency geometry never mutates requested/adaptive state."""
    app = _build_test_app()
    _seed_conversations(app, _two_conversations(), notes=_two_notes())
    host = LibraryProductionCSSHarness(app)

    async with host.run_test(size=(80, 30)) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        screen.query_one("#library-hub-action-import").focus()
        screen._library_rail_collapsed = True
        screen._apply_library_notes_stage_visibility()

        await pilot.resize_terminal(63, 30)
        await pilot.pause()
        assert screen._library_emergency_stage == "canvas-only"
        assert screen._library_rail_collapsed is True

        await pilot.resize_terminal(64, 30)
        await pilot.pause()
        assert screen._library_emergency_stage is None
        assert screen._library_rail_collapsed is True
        assert screen.query_one("#library-rail").display is False
        assert screen.query_one("#library-canvas").display is True

        await pilot.resize_terminal(63, 30)
        await screen._select_library_rail_row("browse-notes")
        shell = await _wait_for_selector(screen, pilot, ".library-notes-route")
        await _wait_for_condition(
            pilot,
            lambda: screen._library_emergency_stage is None,
            message="Adaptive Notes did not release ordinary emergency ownership.",
        )

        assert screen._notes_state.stage == "notes"
        assert screen._library_rail_collapsed is True
        assert isinstance(shell, LibraryAdaptiveReaderShell)
        # The list has the stage: no note is open (TASK-38981).
        assert shell.items.display is True
        assert shell.work.display is False


@pytest.mark.asyncio
@private_profile_test
async def test_wide_editor_deep_link_keeps_reader_navigation_and_local_back(
    request,
) -> None:
    """A first-paint editor uses the adaptive shell, never legacy task mode."""
    app = _build_test_app()
    _seed_conversations(app, _two_conversations(), notes=_two_notes())
    screen = LibraryScreen(app)
    screen.apply_navigation_context({"note_id": "n-1"})
    host = LibraryHarness(app, screen=screen)

    async with host.run_test(size=(170, 48)) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        await _wait_for_selector(screen, pilot, "#library-note-body")
        await _wait_for_condition(
            pilot,
            lambda: (
                screen._notes_state.work_session_phase is NotesWorkSessionPhase.ACTIVE
            ),
            message=lambda: (
                "Deep-linked Database editor did not settle work-first: "
                f"phase={screen._notes_state.work_session_phase!r}, "
                f"pending={screen._notes_state.work_session_activation_pending!r}, "
                f"selected={screen._notes_state.selected_note_id!r}, "
                f"view={screen._notes_state.view!r}, "
                f"source={screen._notes_state.source!r}, "
                f"snapshot={screen._library_note_session.snapshot is not None!r}, "
                f"reader_width={screen._library_notes_work_session_reader_width()!r}"
            ),
        )

        assert screen.query_one("#library-rail").display is False
        assert screen.query_one("#library-canvas").display is True
        assert screen.query_one("#library-notes-task-return", Button).display is False
        assert screen.query_one("#library-note-back", Button).display is True

        heading = screen.query_one("#library-note-heading")
        second_row = screen.query_one("#library-note-header-second-row")
        editor = screen.query_one("#library-note-editor-region")
        # Textual's wide controls use a three-cell physical button height;
        # each wrapper must still remain one logical header row.
        assert heading.region.height <= 3
        assert second_row.region.height <= 3, (
            second_row.styles.height,
            second_row.styles.min_height,
            second_row.styles.max_height,
            second_row.styles.layout,
        )
        assert editor.region.y <= second_row.region.y + 3

        await pilot.resize_terminal(60, 20)
        await pilot.pause()
        canvas = screen.query_one("#library-note-work-pane", LibraryNoteWorkPane)
        from tldw_chatbook.Widgets.Library.library_notes_canvas import (
            resolve_database_note_status_channels,
        )

        canvas.apply_session_state(
            replace(
                screen._library_note_presentation_state(),
                compact=True,
                status_channels=resolve_database_note_status_channels(conflict=True),
            )
        )
        await pilot.pause()
        status = screen.query_one("#library-note-status", Static)
        rendered = " ".join(
            status.render_line(row).text.strip() for row in range(status.region.height)
        )
        assert "Next: Review recovery." in rendered
        selected_title = screen._library_note_session.snapshot.title
        primary = screen.query_one("#library-note-primary-actions")
        compact_controls = (
            screen.query_one("#library-note-editor-title", Static),
            screen.query_one("#library-note-save", Button),
            screen.query_one("#library-note-use-in-console", Button),
        )
        assert all(
            control in screen._compositor.visible_widgets
            for control in compact_controls
        )
        assert all(
            primary.region.contains_region(control.region)
            for control in compact_controls[1:]
        )
        painted = "\n".join(strip.text for strip in screen._compositor.render_strips())
        assert selected_title in painted
        assert "Save" in painted
        assert "Use in Console" in painted


@pytest.mark.asyncio
@private_profile_test
async def test_bulk_mode_keeps_last_note_as_labelled_read_only_preview(request) -> None:
    app = _build_test_app()
    _seed_conversations(app, _two_conversations(), notes=_two_notes())
    host = LibraryHarness(app)

    async with host.run_test(size=LIBRARY_TEST_SIZE) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        # task-32175: one press only -- _open_note_editor presses
        # browse-notes itself, and a second press here re-kicks the
        # tree's async reload (task-32126), racing the row it then
        # presses (confirmed by reproduction).
        await _open_note_editor(screen, pilot)

        screen.query_one("#library-notes-select-toggle", Button).press()
        await pilot.pause()

        bulk_status = screen.query_one("#library-note-bulk-status", Static)
        assert bulk_status.display is True
        assert "Read-only preview" in str(bulk_status.renderable)
        assert "Not included" in str(bulk_status.renderable)
        assert screen.query_one("#library-note-preview-region").display is True
        assert screen.query_one("#library-note-editor-region").display is False
        assert screen.query_one("#library-note-back", Button).display is False
        assert screen.check_action("library_notes_save", ()) is False
        assert screen.check_action("library_note_editor_back", ()) is False
        for selector in (
            "#library-note-save",
            "#library-note-context",
            "#library-note-use-in-console",
            "#library-note-export-md",
            "#library-note-copy",
            "#library-note-delete",
        ):
            assert screen.query_one(selector, Button).disabled is True

        loaded_note_id = screen._notes_state.selected_note_id
        loaded_row = next(
            row
            for row in screen.query(".library-notes-row")
            if getattr(row, "note_id", "") == loaded_note_id
        )
        loaded_row.press()
        await pilot.pause()

        assert str(bulk_status.renderable).endswith("Included in bulk selection")
        assert "Not included" not in str(bulk_status.renderable)

        save_calls = 0

        async def save_note(*, explicit: bool) -> None:
            nonlocal save_calls
            save_calls += 1

        screen._save_library_note = save_note
        await screen.action_library_notes_save()
        assert save_calls == 0
        assert await screen._exit_library_note_editor_guarded() is False
        assert screen._notes_state.select_mode is True
        assert screen._notes_state.view == "editor"

        await screen.action_library_notes_escape()
        await pilot.pause()

        assert screen._notes_state.select_mode is False
        assert screen._notes_state.view == "editor"


@pytest.mark.asyncio
@pytest.mark.parametrize("exit_route", ["escape", "filter-submit", "filter-clear"])
@private_profile_test
async def test_leaving_select_mode_beside_an_open_note_restores_its_editor(
    exit_route: str,
    request,
) -> None:
    """task-32185 AC#5 (fix round 1): every select-mode EXIT repaints the pane.

    Entering select mode is one handler; leaving it from the UI is three more
    -- Escape, a filter submit, a filter clear -- each of which flips the flag
    and syncs the list canvas with no re-apply of its own. They repaint all
    the same: select mode hides the editor fields, so the reader no longer
    owns one and ``LibraryNoteWorkPane.sync_state`` recomposes with the
    stored state (measured: all three green before any product change). This
    pins that, so the exit path cannot regress to the entry path's bug. The
    fourth flag-clearing site, ``handle_library_notes_sort_choice``, is not
    reachable from select mode at all: the sort control and its choice strip
    compose only in browse mode.
    """
    app = _build_test_app()
    _seed_conversations(app, _two_conversations(), notes=_two_notes())
    host = LibraryHarness(app)

    async def _submit_filter(value: str) -> None:
        filter_input = screen.query_one("#library-notes-filter", Input)
        filter_input.value = value
        screen.set_focus(filter_input)  # at once, as a click does
        await pilot.press("enter")
        await _wait_for_selector(screen, pilot, "#library-notes-filter-clear")

    async with host.run_test(size=LIBRARY_TEST_SIZE) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        await _open_note_editor(screen, pilot)
        if exit_route == "filter-clear":
            await _submit_filter("alpha")

        screen.query_one("#library-notes-select-toggle", Button).press()
        await pilot.pause()
        assert screen._notes_state.select_mode is True
        # The list and the note pane are in select mode.
        await _wait_for_selector(screen, pilot, "#library-notes-export-selected")
        await _wait_for_condition(
            pilot,
            lambda: screen.query_one("#library-note-save", Button).disabled is True,
            message="Select mode never turned Save off",
        )
        assert screen.query_one("#library-note-bulk-status", Static).display is True

        if exit_route == "escape":
            await screen.action_library_notes_escape()
        elif exit_route == "filter-submit":
            await _submit_filter("alpha")
        else:
            screen.query_one("#library-notes-filter-clear", Button).press()
            await _wait_for_selector(screen, pilot, ".library-notes-row")
        await _wait_for_condition(
            pilot,
            lambda: screen._notes_state.select_mode is False,
            message=f"{exit_route} never left select mode",
        )
        await pilot.pause()
        await pilot.pause()

        assert screen._notes_state.view == "editor"
        assert screen.query_one("#library-note-bulk-status", Static).display is False
        assert screen.query_one("#library-note-preview-region").display is False
        assert screen.query_one("#library-note-editor-region").display is True
        assert screen.query_one("#library-note-save", Button).disabled is False
        assert screen.check_action("library_notes_save", ()) is True
