"""TASK-56601: a second action must not leave part of a view blank.

An exclusive worker that is restarted while it swaps widgets is cancelled
between the removal and the mount. The app stays open (TASK-55021), but the
area stays empty unless the second action draws it again. Each test holds an
old widget in its exit, repeats the user's action, lets go, and expects the
area to be filled.
"""

from __future__ import annotations

import asyncio
import dataclasses
from contextlib import asynccontextmanager
from types import SimpleNamespace

import pytest
from textual.app import App
from textual.widgets import Button, Input, Label, ListView, Static

import tldw_chatbook.app  # noqa: F401 - imported at collection, as the app does
from Tests.private_profile import private_profile_test
from Tests.UI.removal_window import hold_exit, until
from tldw_chatbook.Utils.text_selection_crash_guard import TextualAppGuards

pytestmark = [pytest.mark.asyncio, pytest.mark.bootstrap_profile]


def guarded(app_class: type[App]) -> type[App]:
    """``app_class`` with the real app's guards: without them it closes instead."""
    return type(f"Guarded{app_class.__name__}", (TextualAppGuards, app_class), {})


@asynccontextmanager
async def leaving(widget, first):
    """Run ``first`` and stay inside the removal of ``widget`` that it starts."""
    gate = asyncio.Event()
    hold_exit(widget, gate)
    first()
    try:
        await until(lambda: widget._pruning, "the removal never started", 15)
        yield
        await asyncio.sleep(0.05)  # Let a cancel reach the worker.
    finally:
        gate.set()


async def handled(widget) -> None:
    """Wait until ``widget`` has handled every message sent to it so far."""
    done = asyncio.Event()
    widget.call_next(done.set)
    await until(done.is_set, "the second action was never handled")


# -- Study ---------------------------------------------------------------------


@private_profile_test
async def test_create_card_pressed_twice_lists_the_card(request, monkeypatch):
    from Tests.UI import test_study_flashcard_create_drafts as study

    monkeypatch.setattr(study, "_StudyHost", guarded(study._StudyHost))
    async with study._mounted_form("create_flashcard") as state:
        app, pilot, db, deck_id, scope, fields, values, button = state
        scope.release.set()
        study._seed(fields, values)
        await pilot.pause()
        cards = app.query_one("#card-list", ListView)
        async with leaving(cards.children[0], button.press):
            button.press()
            await handled(button)
            await handled(app.query_one("StudyWindow"))
        await study._settle(app, pilot)

        assert len(study._stored(db, deck_id, "create_flashcard")) == 1
        shown = [str(label.render()) for label in cards.query(Label)]
        assert shown == ["Submitted front [new]"]


@private_profile_test
async def test_create_question_pressed_twice_lists_the_question(request, monkeypatch):
    from Tests.UI import test_study_quiz_create_drafts as study

    monkeypatch.setattr(study, "_StudyHost", guarded(study._StudyHost))
    async with study._mounted_form("create_question") as state:
        app, pilot, db, quiz_id, scope, first, second, button = state
        scope.release.set()
        study._seed(first, second)
        await pilot.pause()
        questions = app.query_one("#quiz-question-list", ListView)
        async with leaving(questions.children[0], button.press):
            button.press()
            await handled(button)
            await handled(app.query_one("StudyWindow"))
        await study._settle(app, pilot)

        assert len(study._stored(db, quiz_id, "create_question")) == 1
        shown = [str(label.render()) for label in questions.query(Label)]
        assert shown == ["Submitted question"]


@pytest.mark.parametrize("kind", ["flashcard", "question"])
@private_profile_test
async def test_a_different_item_pressed_during_a_save_is_not_lost(
    request, monkeypatch, kind
):
    """The second press is refused: queued, it would read a changed form."""
    from Tests.UI import test_study_flashcard_create_drafts as cards
    from Tests.UI import test_study_quiz_create_drafts as quizzes

    study = cards if kind == "flashcard" else quizzes
    monkeypatch.setattr(study, "_StudyHost", guarded(study._StudyHost))
    async with study._mounted_form(f"create_{kind}") as state:
        app, pilot, db, parent_id, scope, *form, button = state
        form = form if study is quizzes else form[0]
        if study is quizzes:
            study._seed(*form)
        else:
            study._seed(form, state[6])
        await pilot.pause()
        button.press()
        await until(scope.entered.is_set, "the first save never started")
        form[0].load_text("Another one")
        await handled(form[0])
        button.press()
        await handled(button)
        await handled(app.query_one("StudyWindow"))
        await asyncio.sleep(0.05)
        scope.release.set()
        await study._settle(app, pilot)

        assert len(study._stored(db, parent_id, f"create_{kind}")) == 1
        assert form[0].text == "Another one"


# -- MCP hub -------------------------------------------------------------------


@pytest.mark.parametrize("area", ["tool", "permission"])
@pytest.mark.parametrize("available", ["changed", "gone"])
async def test_refreshing_mcp_twice_keeps_the_selected_tool_current(area, available):
    from Tests.UI.test_mcp_inspector import InspectorApp, _tool
    from tldw_chatbook.MCP.permission_store import EffectiveToolState
    from tldw_chatbook.UI.MCP_Modules.mcp_inspector import MCPInspector
    from tldw_chatbook.UI.MCP_Modules.mcp_permissions_mode import (
        PermissionProfileContext,
    )
    from tldw_chatbook.UI.MCP_Modules.mcp_workbench import MCPWorkbench

    app = guarded(InspectorApp)()
    async with app.run_test(size=(100, 60)) as pilot:
        inspector = app.query_one(MCPInspector)
        context = PermissionProfileContext("default", 1, "policy", 1)
        effective = EffectiveToolState(state="ask", origin="server_default")
        await inspector.show_tool(_tool(), effective=effective, profile_context=context)
        await pilot.pause()
        fresh = _tool(description="Changed") if available == "changed" else None
        workbench = SimpleNamespace(
            query_one=lambda _: inspector,
            _tool_policy_profile_context=context,
            _validate_profile_context=lambda _: context,
            _tool_for=lambda *_: fresh,
            _effective_for_display=lambda _: effective,
            _arg_rules_for_row=lambda *_: (),
            _session_approvals_for_row=lambda _: (),
        )

        def refresh() -> None:
            app.run_worker(
                MCPWorkbench._refresh_selected_tool(workbench),
                group="settings-tools-hub-reload",
                exclusive=True,
            )

        old = app.query_one(f"#mcp-inspector-{area}").children[0]
        async with leaving(old, refresh):
            refresh()
        await app.workers.wait_for_complete()
        await until(lambda: not inspector._refresh_lock.locked())
        await pilot.pause()

        details = app.query_one("#mcp-inspector-tool")
        permission = app.query_one("#mcp-inspector-permission")
        if available == "gone":
            assert not details.children and not details.display
            assert not permission.children and not permission.display
            return
        description = app.query_one("#mcp-inspector-tool-description", Static)
        assert str(description.render()) == "Changed"
        assert len(app.query("#mcp-inspector-test-tool")) == 1
        assert len(app.query("#mcp-inspector-permission-state")) == 1


async def test_an_mcp_redraw_cancelled_before_its_turn_never_runs():
    from Tests.UI.test_mcp_inspector import InspectorApp, _tool
    from tldw_chatbook.UI.MCP_Modules.mcp_inspector import MCPInspector

    app = guarded(InspectorApp)()
    async with app.run_test(size=(100, 60)) as pilot:
        inspector = app.query_one(MCPInspector)
        await inspector.show_tool(_tool(description="Current"))
        async with inspector._refresh_lock:
            waiting = asyncio.create_task(inspector.show_tool(_tool(description="Old")))
            await asyncio.sleep(0.01)
            waiting.cancel()
            await asyncio.gather(waiting, return_exceptions=True)
        await until(lambda: not inspector._refresh_lock.locked())
        await pilot.pause()

        description = app.query_one("#mcp-inspector-tool-description", Static)
        assert str(description.render()) == "Current"


@pytest.mark.parametrize(
    "control", ["#mcp-tools-local-enabled", "#mcp-tools-workspace-save"]
)
@private_profile_test
async def test_a_failed_second_mcp_save_keeps_the_hub_filled(
    request, monkeypatch, tmp_path, control
):
    from Tests.UI import test_mcp_master_settings as master
    from Tests.UI import test_mcp_root_settings as root
    from Tests.UI.test_mcp_workbench import WorkbenchAppWithBundledCSS
    from tldw_chatbook.config import ConfigMutationResult

    results = [
        ConfigMutationResult(True, True, None),
        ConfigMutationResult(False, False, "before_replace"),
    ]
    saves = master if control == "#mcp-tools-local-enabled" else root
    saves._persistence(monkeypatch, lambda _value: results.pop(0))
    app = guarded(WorkbenchAppWithBundledCSS)()
    async with app.run_test() as pilot:
        workbench, canvas = await root._open(pilot)
        workbench._selected_server_key = next(
            s.server_key for s in workbench._snapshots if s.source == "builtin"
        )
        await workbench._sync_children()
        await root._settle(pilot)
        # The server detail is redrawn first, the inspector's buttons after it.
        areas = ["#mcp-detail-tool-gates", "#mcp-inspector-actions"]
        assert all(workbench.query_one(area).children for area in areas)

        field = canvas.query_one("#mcp-tools-workspace-root", Input)
        for name in ("first", "second"):
            (tmp_path / name).mkdir()
        field.value = str(tmp_path / "first")
        await root._settle(pilot)
        button = canvas.query_one(control, Button)
        old = workbench.query_one(areas[0]).children[0]
        async with leaving(old, button.press):
            field.value = str(tmp_path / "second")
            await handled(canvas)
            button.press()
            await until(lambda: not results, "the second save never ran")
        await app.workers.wait_for_complete()
        await until(lambda: not workbench._sync_children_lock.locked(), timeout=15)
        await root._settle(pilot)

        assert [area for area in areas if not workbench.query_one(area).children] == []


# -- Kanban --------------------------------------------------------------------


async def test_a_failed_second_kanban_refresh_keeps_the_board():
    from Tests.Kanban.test_kanban_board import _card, _KanbanHarness, _snapshot
    from tldw_chatbook.UI.Kanban.kanban_board_screen import KanbanBoardScreen
    from tldw_chatbook.UI.Kanban.board_widgets import BoardColumn

    async def loader():
        return _snapshot({"To Do": (_card(1, "first"),)})

    async def fail():
        raise RuntimeError("database is locked")

    app = guarded(_KanbanHarness)(loader)
    async with app.run_test(size=(120, 30)) as pilot:
        await app.workers.wait_for_complete()
        await pilot.pause()
        screen = app.query_one(KanbanBoardScreen)
        old = screen.query_one(BoardColumn)
        async with leaving(old.children[0], screen.refresh_board):
            screen.snapshot_loader = fail
            screen.refresh_board()
        await app.workers.wait_for_complete()
        await until(lambda: old not in screen.query("*"))
        await pilot.pause()

        assert [c.status for c in screen.query(BoardColumn)] == ["To Do"]


async def test_a_refresh_after_a_failed_kanban_refresh_shows_the_new_board():
    """The failed load's repair must not draw its old board over the newer one."""
    from Tests.Kanban.test_kanban_board import _card, _KanbanHarness, _snapshot
    from tldw_chatbook.UI.Kanban.board_widgets import BoardColumn
    from tldw_chatbook.UI.Kanban.kanban_board_screen import KanbanBoardScreen

    title = "first"

    async def loader():
        return _snapshot({"To Do": (_card(1, title),)})

    async def fail():
        raise RuntimeError("database is locked")

    app = guarded(_KanbanHarness)(loader)
    async with app.run_test(size=(120, 30)) as pilot:
        await app.workers.wait_for_complete()
        await pilot.pause()
        screen = app.query_one(KanbanBoardScreen)
        toasts: list[str] = []
        screen.notify = lambda text, **_: toasts.append(text)
        old = screen.query_one(BoardColumn)
        async with leaving(old.children[0], screen.refresh_board):
            screen.snapshot_loader = fail
            screen.refresh_board()
            await until(lambda: toasts, "the second refresh never failed")
            await asyncio.sleep(0.05)  # Let the repair reach the removal.
            title = "second"
            screen.snapshot_loader = loader
            screen.refresh_board()
        await app.workers.wait_for_complete()
        await until(lambda: old not in screen.query("*"))
        await asyncio.sleep(0.05)

        columns = list(screen.query(BoardColumn))
        assert [[card.title for card in c.cards] for c in columns] == [["second"]]
        assert len(toasts) == 1


# -- Console: archived chat recovery -------------------------------------------


@pytest.mark.parametrize("kind", ["results", "receipt"])
async def test_a_recovery_card_dropped_under_a_dialog_comes_back(kind, monkeypatch):
    from Tests.UI.test_console_archive_recovery_cards import confirmation
    from tldw_chatbook.Chat.archive_recovery.contracts import (
        ArchiveSearchRequest,
        RecoveryOperationSnapshot,
    )
    from tldw_chatbook.Chat.archive_recovery.operations import recovery_outcome
    from tldw_chatbook.Chat.archive_recovery.runtime import ArchiveRecoveryPresentation
    from tldw_chatbook.UI.Console_Modules.archive_recovery import (
        ConsoleArchiveRecoverySurface,
        ConsoleArchiveRecoveryView,
    )

    view = ConsoleArchiveRecoveryView(SimpleNamespace())
    view._session_id = "source"
    answerable = True
    view.is_answerable = lambda _: answerable

    class Host(App):
        def compose(self):
            yield ConsoleArchiveRecoverySurface(view)

    if kind == "results":
        show, record = (
            view._mount_results,
            ArchiveRecoveryPresentation(
                "source",
                ArchiveSearchRequest(),
                {"result_set_id": "page", "items": [], "cursor": None},
                False,
                0,
            ),
        )
    else:
        target = confirmation().target
        show, record = (
            view._mount_receipt,
            RecoveryOperationSnapshot(
                "operation",
                "source",
                "settled",
                None,
                recovery_outcome("busy", target, next_action="refresh"),
            ),
        )
    app = guarded(Host)()
    gate = asyncio.Event()
    async with app.run_test(size=(80, 25)):
        surface = app.query_one(ConsoleArchiveRecoverySurface)
        view._surface = lambda: surface
        mount = surface.mount

        async def mount_then_open_a_dialog(card, **kwargs):
            nonlocal answerable
            await mount(card, **kwargs)
            hold_exit(card.children[0], gate)
            answerable = False

        monkeypatch.setattr(surface, "mount", mount_then_open_a_dialog)
        sync = asyncio.create_task(show(record))
        await until(lambda: surface.children and surface.children[0]._pruning)
        dropped = surface.children[0]
        sync.cancel()  # Opening a dialog also stops the poll that runs the sync.
        with pytest.raises(asyncio.CancelledError):
            await sync
        gate.set()
        await until(lambda: dropped not in surface.children)

        answerable = True
        monkeypatch.setattr(surface, "mount", mount)
        await show(record)
        assert len(surface.children) == 1


# -- Library -------------------------------------------------------------------


async def test_a_link_to_a_missing_chat_during_another_link_shows_the_list(monkeypatch):
    from Tests.UI.test_library_media_export_no_freeze import _media_host
    from Tests.UI.test_library_shell import (
        LIBRARY_TEST_SIZE,
        LibraryHarness,
        _active_library_screen,
        _wait_for_library_shell,
        _wait_for_selector,
    )
    from tldw_chatbook.Constants import (
        LIBRARY_NAV_CONTEXT_OPEN_SOURCE_ID,
        LIBRARY_NAV_CONTEXT_OPEN_SOURCE_TYPE,
    )

    host = guarded(LibraryHarness)(_media_host().app_instance)
    async with host.run_test(size=LIBRARY_TEST_SIZE) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        await screen._select_library_rail_row("browse-conversations")
        await _wait_for_selector(screen, pilot, "#library-conversations-canvas")
        await host.workers.wait_for_complete()
        await pilot.pause()

        # The real lookup runs in a thread; an instant one ends inside the first
        # link's swap, which then repairs the canvas itself.
        service = host.app_instance.chat_conversation_scope_service
        look_up = service.locate_conversation_page

        async def look_up_slowly(chat_id, **kwargs):
            if chat_id == "deleted-chat":
                await asyncio.sleep(0.02)
            return await look_up(chat_id, **kwargs)

        monkeypatch.setattr(service, "locate_conversation_page", look_up_slowly)

        def follow(chat_id: str) -> None:
            screen.apply_navigation_context(
                {
                    LIBRARY_NAV_CONTEXT_OPEN_SOURCE_TYPE: "conversations",
                    LIBRARY_NAV_CONTEXT_OPEN_SOURCE_ID: chat_id,
                }
            )

        old = screen.query_one("#library-conversations-canvas")
        async with leaving(old.children[0], lambda: follow("chat-2")):
            assert old._pruning  # The swap, not a repaint inside the canvas.
            follow("deleted-chat")
            await until(
                lambda: (
                    screen._pending_library_source_open
                    == ("conversations", "deleted-chat")
                ),
                "the second link never started",
            )
        await host.workers.wait_for_complete()
        await until(lambda: old not in screen.query("*"))
        await pilot.pause()

        assert len(screen.query("#library-conversations-canvas")) == 1


async def test_a_newer_link_drops_an_interrupted_character_link():
    """Left pending, it stops Conversations from refreshing on the next visit.

    State only: the test sets the field that an interrupted link leaves behind.
    """
    from Tests.UI.test_library_media_export_no_freeze import _media_host
    from Tests.UI.test_library_shell import (
        LIBRARY_TEST_SIZE,
        _active_library_screen,
        _wait_for_library_shell,
    )
    from tldw_chatbook.Constants import LIBRARY_NAV_CONTEXT_MODE

    host = _media_host()
    async with host.run_test(size=LIBRARY_TEST_SIZE) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        screen._pending_library_character_navigation = object()
        screen.apply_navigation_context({LIBRARY_NAV_CONTEXT_MODE: "conversations"})
        await host.workers.wait_for_complete()
        await pilot.pause()

        requested = []
        screen._start_library_conversation_page_request = lambda *args, **kwargs: (
            requested.append(args)
        )
        screen._refresh_library_visit_surfaces()
        assert requested


async def test_filter_text_survives_an_interrupted_collections_repaint(monkeypatch):
    from Tests.UI.test_library_collection_reader_journeys import (
        LibraryProductionCSSHarness,
        _open,
        _seed,
    )
    from tldw_chatbook.Widgets.Library.library_collections_capture_reader import (
        recompose_capture_panes,
    )

    app, _scope, _identities = await _seed()
    host = guarded(LibraryProductionCSSHarness)(app)
    async with host.run_test(size=(170, 48)) as pilot:
        screen = await _open(host, pilot)
        await host.workers.wait_for_complete()
        await pilot.pause()
        field = screen.query_one("#library-collections-filter", Input)
        field.value = "not sent yet"
        await pilot.pause()
        present = (
            screen._collections_controller._library_collections_capture_presentation
        )

        def repaint():
            return host.run_worker(
                recompose_capture_panes(
                    screen, dataclasses.replace(present(), action_status="again")
                ),
                group="library_collections_capture_entry",
                exclusive=True,
            )

        # Stop inside the mount: the new field exists, its text is not back yet.
        pane = next(p for p in field.ancestors if hasattr(p, "presentation"))
        mount_new, mounting = pane.mount_all, asyncio.Event()

        async def mount_slowly(widgets):
            await mount_new(widgets)
            mounting.set()
            await asyncio.Event().wait()

        monkeypatch.setattr(pane, "mount_all", mount_slowly)
        repaint()
        await until(mounting.is_set, "the pane was never mounted again", 15)
        monkeypatch.setattr(pane, "mount_all", mount_new)
        await repaint().wait()
        await pilot.pause()

        shown = screen.query_one("#library-collections-filter", Input)
        assert shown is not field
        assert shown.value == "not sent yet"


# -- Roleplay ------------------------------------------------------------------


@asynccontextmanager
async def _open_character(mock_app_instance, tmp_path, tmp_path_factory):
    """Roleplay with its sixth character open: (pilot, screen, its id, another id)."""
    from Tests.UI.roleplay_frame_harness import (
        StyledRoleplayMockApp,
        open_styled_roleplay,
        open_volume_db,
        select_roleplay_item,
        settle,
        visible_item_ids,
        volume_db_path,
    )

    db = open_volume_db(tmp_path, volume_db_path(tmp_path_factory, 348))
    try:
        async with open_styled_roleplay(
            "mock",
            mock_app_instance,
            size=(120, 36),
            character_db=db,
            app_class=guarded(StyledRoleplayMockApp),
        ) as pilot:
            screen = pilot.app.screen
            other, opened = visible_item_ids(screen)[4:6]
            await select_roleplay_item(pilot, screen, opened)
            await settle(pilot)
            yield pilot, screen, opened.split(":")[1], other.split(":")[1]
    finally:
        with db.quiesce_connections(timeout_seconds=5):
            pass


def _saved_from_console(app, character_id: str) -> None:
    from tldw_chatbook.app import TldwCli
    from tldw_chatbook.Character_Chat.character_events import CharacterCardChanged

    TldwCli.on_character_card_changed(
        SimpleNamespace(screen_stack=app.screen_stack),
        CharacterCardChanged(int(character_id)),
    )


async def test_saving_another_character_keeps_the_open_ones_chats(
    mock_app_instance, tmp_path, tmp_path_factory
):
    from Tests.UI.roleplay_frame_harness import settle

    async with _open_character(mock_app_instance, tmp_path, tmp_path_factory) as (
        pilot,
        screen,
        opened,
        other,
    ):
        app = pilot.app
        chats = screen.query_one("#personas-conversations-list", ListView)
        before = [str(s.render()) for s in chats.query(Static)]
        assert before
        async with leaving(chats.children[0], lambda: _saved_from_console(app, opened)):
            _saved_from_console(app, other)
        # The second coalesced reload spawns a new exclusive ccp-load-character
        # worker, intentionally cancelling the first reload's thread worker.
        from textual.worker import WorkerCancelled

        async with asyncio.timeout(10):
            while active := [w for w in app.workers if not w.is_cancelled]:
                try:
                    await app.workers.wait_for_complete(active)
                except WorkerCancelled:
                    await pilot.pause()
        await settle(pilot)

        assert [str(s.render()) for s in chats.query(Static)] == before
        assert not screen.conversations._conversation_list_attempt


async def test_saving_the_open_character_twice_keeps_the_preview_chat(
    mock_app_instance, tmp_path, tmp_path_factory
):
    from Tests.UI.roleplay_frame_harness import settle

    async with _open_character(mock_app_instance, tmp_path, tmp_path_factory) as (
        pilot,
        screen,
        opened,
        _other,
    ):
        app = pilot.app
        turns = [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "hello"},
        ]
        await screen.preview.restore_conversation(
            greeting="",
            history=turns,
            seeded_for=opened,  # The card has none.
        )
        await settle(pilot)
        transcript = screen.query_one("#personas-preview-transcript")
        reloads: list[str] = []
        select = screen._select_character

        async def counted(character_id, *args, **kwargs):
            reloads.append(character_id)
            await select(character_id, *args, **kwargs)

        screen._select_character = counted
        async with leaving(
            transcript.children[0], lambda: _saved_from_console(app, opened)
        ):
            for _ in range(3):
                _saved_from_console(app, opened)
        # The second coalesced reload spawns a new exclusive ccp-load-character
        # worker, intentionally cancelling the first reload's thread worker.
        from textual.worker import WorkerCancelled

        async with asyncio.timeout(10):
            while active := [w for w in app.workers if not w.is_cancelled]:
                try:
                    await app.workers.wait_for_complete(active)
                except WorkerCancelled:
                    await pilot.pause()
        await settle(pilot)

        assert reloads == [opened, opened]  # Saves that wait together share one.
        assert screen.preview.history == turns
        assert len(transcript.children) == 2


async def test_clearing_a_search_twice_keeps_the_empty_list_message():
    from Tests.UI.test_personas_library_pane import (
        LibraryPaneApp,
        LibraryRow,
        PersonasLibraryPane,
    )

    app = guarded(LibraryPaneApp)()
    async with app.run_test() as pilot:
        pane = app.query_one(PersonasLibraryPane)
        await pane.update_rows((), total=0)
        await pilot.pause()

        def show(*rows) -> None:
            app.run_worker(
                pane.update_rows(rows, total=len(rows)),
                group="personas-library-search",
                exclusive=True,
            )

        row = LibraryRow(item_id="1", kind="character", name="Detective Sam")
        old = app.query_one("#personas-library-empty")
        async with leaving(old, lambda: show(row)):
            show()
        await app.workers.wait_for_complete()
        await until(lambda: old not in app.screen.query("*"))
        await pilot.pause()

        assert len(app.query("#personas-library-empty")) == 1
