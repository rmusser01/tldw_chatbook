"""Explicit rename must publish one durable title across live Console surfaces."""

from __future__ import annotations

import asyncio
import threading

import pytest
from textual._context import active_message_pump
from textual.widgets import Button, Input, Static
from textual.worker import WorkerCancelled

from Tests.UI.test_console_character_activation_presentation import (
    WAIT_SECONDS,
    _until,
    activation_library,  # noqa: F401
    register_activation_database,
)
from Tests.UI.test_console_native_chat_flow import _static_plain_text
from Tests.UI.test_console_workbench_contract import (
    ConsoleHarness,
    _configure_native_ready_console,
)
from Tests.UI.test_library_inspection_admission import library  # noqa: F401
from tldw_chatbook.Chat.chat_conversation_service import ChatConversationService
from tldw_chatbook.UI.Console_Modules.view_workers import (
    capture_console_view_workers,
    drain_console_view_workers,
)
from tldw_chatbook.Widgets.Console.console_session_switcher_modal import (
    ConsoleSessionSwitcherModal,
)
from tldw_chatbook.Widgets.Console.console_workspace_tree import ConsoleWorkspaceTree

pytestmark = pytest.mark.bootstrap_profile


@pytest.mark.asyncio
@pytest.mark.parametrize("entry_point", ["shared", "tab"])
async def test_post_sanitize_blank_rename_leaves_saved_and_live_title_unchanged(
    activation_library,  # noqa: F811
    entry_point: str,
) -> None:
    """Control-only input must be refused before any durable write is admitted.

    Args:
        activation_library: Isolated app and real SQLite lifetime owners.
        entry_point: Shared rename entry point or mounted saved-tab callback.
    """
    owner, _, db = activation_library
    _configure_native_ready_console(owner)
    host = ConsoleHarness(owner)
    async with host.run_test(size=(120, 50)) as pilot:
        chat = host.screen
        assert await chat._workspace._resume_console_workspace_conversation("exact")
        target = chat._ensure_console_chat_store().ensure_session()
        before = db.get_conversation_by_id("exact")
        notes = []
        owner.notify = lambda message, **kwargs: notes.append(str(message))
        if entry_point == "shared":
            chat._workspace._rename_console_conversation("exact", "\x00")
        else:
            chat._session._open_console_session_rename_modal(target.id)
            await _until(
                lambda: (
                    host.screen is not chat
                    and bool(host.screen.query("#console-rename-session-title"))
                )
            )
            host.screen.dismiss("\x00")
        await pilot.pause()
        workers = [
            worker
            for worker in chat.workers
            if worker.group == "console-conversation-rename"
        ]
        if workers:
            await chat.workers.wait_for_complete(workers)
        after = db.get_conversation_by_id("exact")
        assert after["title"] == before["title"]
        assert after["version"] == before["version"]
        assert target.title == before["title"]
        assert any("cannot be used" in note for note in notes)
        assert not any(note.startswith("Renamed to") for note in notes)


@pytest.mark.asyncio
async def test_title_receipt_retires_when_the_tray_is_replaced(
    activation_library,  # noqa: F811
    monkeypatch,
) -> None:
    """The screen, not a retiring tray, must own the refresh callback.

    Args:
        activation_library: Isolated app and SQLite owners.
        monkeypatch: Hold the receipt until the actual tray has been removed.
    """
    owner, _, _ = activation_library
    host = ConsoleHarness(owner)
    async with host.run_test(size=(120, 50)) as pilot:
        chat = host.screen
        await pilot.pause()
        tray = chat.query_one("#console-workspace-context")
        pending = []

        def hold_receipt(original):
            def schedule(callback, *args, **kwargs):
                if getattr(callback, "__name__", "") == "complete_refresh":
                    # The pump that delivered it here, if one did.
                    pending.append((active_message_pump.get(None), callback))
                    return True
                return original(callback, *args, **kwargs)

            return schedule

        monkeypatch.setattr(chat, "_invoke_later", hold_receipt(chat._invoke_later))
        monkeypatch.setattr(
            tray, "call_after_refresh", hold_receipt(tray.call_after_refresh)
        )
        receipt = asyncio.create_task(tray.wait_for_publication())
        try:
            await _until(lambda: bool(pending))
            await tray.remove()
            # A retired message pump drops its queued callbacks. Only the
            # still-running screen can deliver this deferred refresh.
            for node, callback in pending:
                if node is chat:
                    callback()
            assert await asyncio.wait_for(receipt, WAIT_SECONDS) is False
        finally:
            if not receipt.done():
                receipt.cancel()
                await asyncio.gather(receipt, return_exceptions=True)


@pytest.mark.asyncio
@pytest.mark.parametrize("departure", ["cancel", "profile"])
async def test_cancelled_rename_settles_committed_title_before_releasing_worker(
    activation_library,  # noqa: F811
    monkeypatch,
    tmp_path,
    departure: str,
    request,
) -> None:
    """Cancelling an await cannot cancel the SQLite write already in its thread.

    Args:
        activation_library: Isolated app and real SQLite lifetime owners.
        monkeypatch: Hold only the durable write to establish cancellation order.
        tmp_path: Owns the independent database for a profile departure.
        departure: Cancellation or profile change while the write is running.
        request: Registers the exact secondary profile's terminal fixture owner.
    """
    owner, _, db = activation_library
    _configure_native_ready_console(owner)
    entered, release, completed = (
        threading.Event(),
        threading.Event(),
        threading.Event(),
    )
    original_update = db.update_conversation
    second_db = None
    if departure == "profile":
        from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB

        second_db = CharactersRAGDB(
            tmp_path / "departed-profile.sqlite", client_id="rename-departure"
        )
        register_activation_database(request, second_db)
        second_db.add_conversation({"id": "exact", "title": "Independent profile"})

    def held_update(*args, **kwargs):
        entered.set()
        try:
            if not release.wait(WAIT_SECONDS):
                raise TimeoutError("rename test did not release its write")
            return original_update(*args, **kwargs)
        finally:
            completed.set()

    host = ConsoleHarness(owner)
    async with host.run_test(size=(120, 50)):
        chat = host.screen
        assert await chat._workspace._resume_console_workspace_conversation("exact")
        target = chat._ensure_console_chat_store().ensure_session()
        notes = []
        owner.notify = lambda message, **kwargs: notes.append(str(message))
        monkeypatch.setattr(db, "update_conversation", held_update)
        chat._workspace._rename_console_conversation(
            "exact", "Committed while cancelling"
        )
        try:
            await _until(entered.is_set)
            worker = next(
                worker
                for worker in chat.workers
                if worker.group == "console-conversation-rename"
            )
            if departure == "cancel":
                worker.cancel()
            else:
                owner.chachanotes_db = second_db
        finally:
            release.set()
        try:
            await _until(completed.is_set)
            await _until(lambda: worker._task.done())
            assert (
                db.get_conversation_by_id("exact")["title"]
                == "Committed while cancelling"
            )
            assert target.title == "Committed while cancelling"
            assert not any(note.startswith("Renamed to") for note in notes)
            if second_db is not None:
                assert (
                    second_db.get_conversation_by_id("exact")["title"]
                    == "Independent profile"
                )
        finally:
            owner.chachanotes_db = db
            # The mounted harness owns these workers. Join them before
            # Textual shuts it down and the fixture retires AgentRuns.
            chat._console_chat_tearing_down = True
            await drain_console_view_workers(capture_console_view_workers(host))


@pytest.mark.asyncio
@pytest.mark.parametrize("entry_point", ["rail", "tab"])
async def test_rename_modal_rejects_a_changed_profile_before_dispatch(
    activation_library,  # noqa: F811
    tmp_path,
    monkeypatch,
    entry_point: str,
) -> None:
    """An old modal's conversation ID must not be applied in another profile.

    Args:
        activation_library: Original app and SQLite owners.
        tmp_path: Owns the independent second profile database.
        monkeypatch: Route the owner's modal push to the mounted harness.
        entry_point: Existing rail or tab title prompt.
    """
    from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB

    owner, _, db = activation_library
    _configure_native_ready_console(owner)
    second_db = CharactersRAGDB(
        tmp_path / "second-profile.sqlite", client_id="rename-profile"
    )
    second_db.add_conversation({"id": "exact", "title": "Another profile"})
    try:
        host = ConsoleHarness(owner)
        async with host.run_test(size=(120, 50)) as pilot:
            monkeypatch.setattr(owner, "push_screen", host.push_screen)
            chat = host.screen
            assert await chat._workspace._resume_console_workspace_conversation("exact")
            target = chat._ensure_console_chat_store().ensure_session()
            old_title = target.title
            notes = []
            owner.notify = lambda message, **kwargs: notes.append(str(message))
            if entry_point == "rail":
                chat._workspace.open_console_conversation_rename("exact", old_title)
            else:
                chat._session._open_console_session_rename_modal(target.id)
            await _until(
                lambda: (
                    host.screen is not chat
                    and bool(host.screen.query("#console-rename-session-title"))
                )
            )
            await pilot.pause()
            owner.chachanotes_db = second_db
            host.screen.query_one(
                "#console-rename-session-title", Input
            ).value = "Wrong profile rename"
            await pilot.press("enter")
            await pilot.pause()
            # An empty list means "all workers" to Textual, including the
            # refresh workers intentionally cancelled by a profile departure.
            # This guard rejects admission rather than starting a rename.
            assert not [
                worker
                for worker in chat.workers
                if worker.group == "console-conversation-rename"
            ]
            assert db.get_conversation_by_id("exact")["title"] == old_title
            assert (
                second_db.get_conversation_by_id("exact")["title"] == "Another profile"
            )
            assert target.title == old_title
            assert any("profile" in note.lower() for note in notes)
    finally:
        owner.chachanotes_db = db
        from Tests.conftest import _close_database_instance

        _close_database_instance(second_db)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("entry_point", "active", "rebuild_rail"),
    [
        pytest.param("rail", True, False, id="rail-active"),
        pytest.param("rail", False, False, id="rail-inactive"),
        pytest.param("tab", True, False, id="tab-active"),
        pytest.param("tab", False, False, id="tab-inactive"),
        pytest.param("tab", False, True, id="tab-inactive-during-rail-rebuild"),
    ],
)
async def test_rail_rename_publishes_saved_title_to_open_tab_before_confirmation(
    activation_library,  # noqa: F811
    monkeypatch,
    active: bool,
    entry_point: str,
    rebuild_rail: bool,
) -> None:
    """A durable rename cannot leave the bound runtime or switcher stale.

    Args:
        activation_library: Isolated app and real local SQLite lifetime owners.
        monkeypatch: Route the owner's modal push to the mounted harness.
        active: Whether the renamed conversation is the currently selected tab.
        entry_point: Mounted rail menu or bound tab/F2 modal callback.
        rebuild_rail: Recompose Conversations during the Workspaces receipt.
    """
    owner, _, db = activation_library
    _configure_native_ready_console(owner)
    owner.local_chat_conversation_service = ChatConversationService(db)
    db.add_conversation({"id": "rename-other", "title": "Other chat"})
    host = ConsoleHarness(owner)
    async with (
        host.run_test(size=(120, 50)) as pilot,
        asyncio.TaskGroup() as rebuilds,
    ):
        monkeypatch.setattr(owner, "push_screen", host.push_screen)
        chat = host.screen
        await _until(lambda: chat.query("#console-native-composer"))
        assert await chat._workspace._resume_console_workspace_conversation("exact")
        store = chat._ensure_console_chat_store()
        target = next(
            session
            for session in store.sessions()
            if session.id == store.active_session_id
        )
        assert await chat._workspace._resume_console_workspace_conversation(
            "rename-other"
        )
        other = next(
            session
            for session in store.sessions()
            if session.id == store.active_session_id
        )
        if active:
            await chat._session._activate_native_console_session(target.id)
        selected = store.active_session_id
        notes: list[str] = []
        confirmed: list[tuple[str, str, tuple[str, ...], str]] = []

        def observe_notification(message: str, **kwargs) -> None:
            if str(message).startswith("Renamed to"):
                button = chat.query_one(f"#console-session-tab-{target.id}", Button)
                rail_labels = tuple(
                    str(row.label)
                    for row in chat.query_one("#console-workspace-context").query(
                        Button
                    )
                    if (
                        getattr(row, "native_session_id", None) == target.id
                        or getattr(row, "conversation_id", None) == "exact"
                    )
                    and row.has_class("console-workspace-conversation-row")
                )
                header = _static_plain_text(
                    chat.query_one("#console-transcript-title", Static)
                )
                confirmed.append((target.title, str(button.label), rail_labels, header))
            notes.append(str(message))

        owner.notify = observe_notification
        if rebuild_rail:
            conversations = chat.query_one("#console-workspace-context")
            workspaces = chat.query_one("#console-workspaces-context")
            real_mount = conversations.mount_all
            real_receipt = workspaces.wait_for_publication
            mount_held, release = asyncio.Event(), asyncio.Event()
            recompose = None

            def hold_mount(nodes, *args, **kwargs):
                if asyncio.current_task() is not recompose or mount_held.is_set():
                    return real_mount(nodes, *args, **kwargs)

                async def mount_after_release():
                    mount_held.set()
                    await release.wait()
                    return await real_mount(nodes, *args, **kwargs)

                return mount_after_release()

            async def await_workspaces_during_rebuild():
                nonlocal recompose
                if recompose is not None:
                    return await real_receipt()
                recompose = rebuilds.create_task(conversations.recompose())
                try:
                    await _until(mount_held.is_set)
                    return await real_receipt()
                finally:
                    asyncio.get_running_loop().call_soon(release.set)

            monkeypatch.setattr(conversations, "mount_all", hold_mount)
            monkeypatch.setattr(
                workspaces, "wait_for_publication", await_workspaces_during_rebuild
            )
        if entry_point == "rail":
            await pilot.pause()
            opener = next(
                button
                for button in chat.query_one("#console-workspace-context").query(Button)
                if getattr(button, "native_session_id", None) == target.id
                and (button.id or "").startswith("console-conversation-actions-")
            )
            opener.press()
            await _until(
                lambda: bool(chat.query("#console-conversation-action-rename"))
            )
            chat.query_one("#console-conversation-action-rename", Button).press()
        else:
            chat._session._open_console_session_rename_modal(target.id)
        await _until(
            lambda: (
                host.screen is not chat
                and bool(host.screen.query("#console-rename-session-title"))
            )
        )
        await pilot.pause()
        host.screen.query_one(
            "#console-rename-session-title", Input
        ).value = "Renamed Alpha"
        await pilot.press("enter")
        await pilot.pause()
        await asyncio.gather(
            *(
                worker.wait()
                for worker in chat.workers
                if worker.group == "console-conversation-rename"
            )
        )
        await pilot.pause()

        assert db.get_conversation_by_id("exact")["title"] == "Renamed Alpha"
        assert target.title == "Renamed Alpha"
        assert other.title == "Other chat"
        assert store.active_session_id == selected
        assert any(note.startswith("Renamed to") for note in notes)
        assert len(confirmed) == 1
        if rebuild_rail:
            assert mount_held.is_set()
        assert confirmed[0][0] == "Renamed Alpha"
        assert "Renamed Alpha" in confirmed[0][1]
        assert confirmed[0][2], [
            (row.id, str(row.label), getattr(row, "conversation_id", None))
            for row in chat.query_one("#console-workspace-context").query(Button)
        ]
        assert all("Renamed Alpha" in label for label in confirmed[0][2]), confirmed[0][
            2
        ]
        if active:
            assert "Renamed Alpha" in confirmed[0][3]
            assert "Renamed Alpha" in _static_plain_text(
                chat.query_one("#console-transcript-title", Static)
            )
        tray = chat.query_one("#console-workspace-context")
        matching_rows = [
            button
            for button in tray.query(Button)
            if getattr(button, "native_session_id", None) == target.id
            or getattr(button, "conversation_id", None) == "exact"
        ]
        assert matching_rows
        assert any("Renamed Alpha" in str(button.label) for button in matching_rows)
        await chat.action_open_console_session_switcher()
        await _until(lambda: isinstance(host.screen, ConsoleSessionSwitcherModal))
        modal = host.screen
        await _until(lambda: bool(modal._entries))
        entries = [
            entry for entry in modal._entries if entry.native_session_id == target.id
        ]
        assert len(entries) == 1
        assert entries[0].title == "Renamed Alpha"
        await pilot.press("escape")
        if not active:
            # Tab activation may coalesce into this already-running pass.
            # Join its actual publication, not merely the activation request.
            await _until(lambda: not chat._console_sync_in_progress)
            entered, release = asyncio.Event(), asyncio.Event()
            original_warm = chat._retrieval._warm_console_effective_scope_cache_if_stale

            async def held_warm() -> None:
                entered.set()
                await release.wait()
                await original_warm()

            monkeypatch.setattr(
                chat._retrieval,
                "_warm_console_effective_scope_cache_if_stale",
                held_warm,
            )
            sync = asyncio.create_task(chat._sync_native_console_chat_ui())
            try:
                await _until(entered.is_set)
                await chat._session._activate_native_console_session(target.id)
                assert store.active_session_id == target.id
            finally:
                release.set()
                await asyncio.wait_for(sync, WAIT_SECONDS)
            assert "Renamed Alpha" in _static_plain_text(
                chat.query_one("#console-transcript-title", Static)
            )


@pytest.mark.asyncio
async def test_filtered_workspace_tree_publishes_the_committed_title(
    activation_library,  # noqa: F811
) -> None:
    """A filtered named-workspace lane must not retain the old title copy.

    Args:
        activation_library: Isolated app and real SQLite owners.
    """
    owner, _, db = activation_library
    _configure_native_ready_console(owner)
    owner.workspace_registry_service.create_workspace(
        workspace_id="rename-workspace", name="Rename Workspace"
    )
    record = db.get_conversation_by_id("exact")
    assert db.update_conversation(
        "exact",
        {"scope_type": "workspace", "workspace_id": "rename-workspace"},
        record["version"],
    )
    host = ConsoleHarness(owner)
    async with host.run_test(size=(160, 50)) as pilot:
        chat = host.screen
        assert await chat._workspace._resume_console_workspace_conversation("exact")
        await chat._workspace.refresh_workspace_tree_search("inspection")
        await pilot.pause()
        lane = chat._workspace._workspace_tree_search
        assert any(
            row.conversation_id == "exact" and row.title == "Exact local inspection"
            for row in lane.rows
        )
        confirmed = []

        def observe(message, **kwargs):
            if str(message).startswith("Renamed to"):
                tree = chat.query_one(ConsoleWorkspaceTree)
                labels = (
                    (str(tree.conversation_nodes["exact"].label),)
                    if "exact" in tree.conversation_nodes
                    else ()
                )
                confirmed.append(
                    (
                        tuple(
                            row.title
                            for row in lane.rows
                            if row.conversation_id == "exact"
                        ),
                        labels,
                    )
                )

        owner.notify = observe
        chat._workspace._rename_console_conversation("exact", "Inspection Renamed")
        await asyncio.gather(
            *(
                worker.wait()
                for worker in chat.workers
                if worker.group == "console-conversation-rename"
            )
        )
        assert confirmed
        assert confirmed[0][0] == ("Inspection Renamed",)
        assert confirmed[0][1] and all(
            "Inspection Renamed" in label for label in confirmed[0][1]
        ), confirmed


@pytest.mark.asyncio
@pytest.mark.parametrize("entry_point", ["rail", "tab"])
@pytest.mark.parametrize("failure", ["refused", "exception"])
async def test_failed_rename_preserves_both_saved_and_live_title(
    activation_library,  # noqa: F811
    monkeypatch,
    entry_point: str,
    failure: str,
) -> None:
    """A refused optimistic write must never publish a speculative live title.

    Args:
        activation_library: Isolated app and real SQLite lifetime owners.
        monkeypatch: Inject a failure only at the durable update seam.
        entry_point: Rail action or bound tab/F2 modal callback.
        failure: Falsy update result or storage exception.
    """
    owner, _, db = activation_library
    _configure_native_ready_console(owner)
    host = ConsoleHarness(owner)
    async with host.run_test(size=(120, 50)) as pilot:
        chat = host.screen
        assert await chat._workspace._resume_console_workspace_conversation("exact")
        store = chat._ensure_console_chat_store()
        target = store.ensure_session()
        old_title = target.title
        notes: list[str] = []
        owner.notify = lambda message, **kwargs: notes.append(str(message))

        def refuse_update(*args, **kwargs):
            if failure == "exception":
                raise RuntimeError("qualification write refusal")
            return False

        monkeypatch.setattr(db, "update_conversation", refuse_update)
        if entry_point == "rail":
            chat._workspace._rename_console_conversation("exact", "Not saved")
        else:
            chat._session._open_console_session_rename_modal(target.id)
            await _until(
                lambda: (
                    host.screen is not chat
                    and bool(host.screen.query("#console-rename-session-title"))
                )
            )
            await pilot.pause()
            host.screen.query_one(
                "#console-rename-session-title", Input
            ).value = "Not saved"
            await pilot.press("enter")
            await pilot.pause()
        await _until(lambda: any("Could not rename" in note for note in notes))
        await _until(
            lambda: (
                not any(
                    worker.group == "console-conversation-rename"
                    for worker in chat.workers
                )
            )
        )

        async def unrelated_work() -> None:
            await asyncio.Event().wait()

        unrelated = chat.run_worker(
            unrelated_work, group="not-rename", exit_on_error=False
        )
        unrelated.cancel()
        await asyncio.gather(
            *(
                worker.wait()
                for worker in chat.workers
                if worker.group == "console-conversation-rename"
            )
        )
        with pytest.raises(WorkerCancelled):
            await unrelated.wait()
        assert db.get_conversation_by_id("exact")["title"] == old_title
        assert target.title == old_title
        assert not any(note.startswith("Renamed to") for note in notes)
        assert any("Could not rename" in note for note in notes)
