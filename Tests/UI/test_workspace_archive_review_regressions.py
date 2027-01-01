"""Targeted archive lifecycle regressions from PR review."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from tldw_chatbook.UI.Console_Modules.workspace import ConsoleWorkspaceController
from tldw_chatbook.UI.Screens.settings_screen import SettingsScreen


@pytest.mark.asyncio
@pytest.mark.parametrize("matching_receipt", [True, False])
async def test_settings_restore_clears_only_matching_archive_receipt(matching_receipt):
    receipt = SimpleNamespace(workspace_id="restored" if matching_receipt else "other")
    restored = SimpleNamespace(workspace_id="restored", name="Restored")
    controller, tasks = _recovery_host(
        SimpleNamespace(unarchive_workspace=Mock(return_value=restored))
    )
    screen = controller._screen
    screen.app_instance = controller.app_instance
    screen._settings_selected_workspace_id = "restored"
    screen._settings_workspace_archive_receipt = receipt
    screen.query_one = lambda *_: SimpleNamespace(value="Restored")
    screen._set_settings_workspaces_result = Mock()
    screen._refresh_settings_workspaces_pane = Mock()
    SettingsScreen.handle_workspace_unarchive(screen, SimpleNamespace(stop=Mock()))
    for task in tasks:
        await task
    assert screen._settings_workspace_archive_receipt is (
        None if matching_receipt else receipt
    )


@pytest.mark.asyncio
async def test_console_restore_invalidates_cached_rows_before_sync():
    events = []
    registry = SimpleNamespace(
        get_workspace=lambda _: SimpleNamespace(
            archived=True, name="Workspace", archive_revision=1
        ),
        unarchive_workspace=lambda *a, **k: SimpleNamespace(name="Restored"),
    )
    controller, tasks = _recovery_host(registry)
    controller._invalidate_console_persisted_rows_cache = lambda: events.append(
        "invalidate"
    )

    async def sync():
        events.append("sync")

    controller._sync_native_console_chat_ui = sync
    ConsoleWorkspaceController._restore_console_workspace(controller, "w")
    for task in tasks:
        await task
    assert events == ["invalidate", "sync"]


@pytest.mark.asyncio
async def test_console_archive_invalidates_cached_rows_before_sync():
    events = []
    dialogs = []
    record = SimpleNamespace(active=False, name="Archive", archive_revision=0)
    registry = SimpleNamespace(
        get_workspace=lambda _: record, archive_workspace=lambda _, **kwargs: record
    )
    controller, tasks = _recovery_host(registry)
    controller._screen._console_composer_or_none = lambda: None
    controller._screen._console_visible_draft_session_id = None
    controller.push_screen = lambda modal, **kwargs: dialogs.append(modal)
    controller._invalidate_console_persisted_rows_cache = lambda: events.append(
        "invalidate"
    )
    controller._sync_console_chat_core_state = lambda: events.append("sync")
    ConsoleWorkspaceController._confirm_console_workspace_archive(controller, "w")
    for task in tasks:
        await task
    await dialogs[0].confirm_callback()
    assert events == ["invalidate", "sync"]


@pytest.mark.asyncio
@pytest.mark.parametrize("draft_during_confirmation", [False, True])
async def test_settings_archive_checks_live_composer_before_and_after_confirmation(
    draft_during_confirmation,
):
    text = ["" if draft_during_confirmation else "Unsent text"]
    owner = SimpleNamespace(
        id="owner", persisted_conversation_id="c", workspace_id="w", draft=""
    )
    store = SimpleNamespace(
        sessions=lambda: [owner],
        messages_for_session=lambda _: [],
        set_session_draft=lambda _, draft: setattr(owner, "draft", draft),
    )
    console = SimpleNamespace(
        is_mounted=True,
        _console_visible_draft_session_id="owner",
        _console_composer_or_none=lambda: SimpleNamespace(draft_text=lambda: text[0]),
    )
    dialogs = []
    registry = SimpleNamespace(
        get_workspace=lambda _: SimpleNamespace(name="Workspace"),
        archive_workspace=Mock(),
    )
    app = SimpleNamespace(
        workspace_registry_service=registry,
        console_runtime=SimpleNamespace(chat_store=store, chat_controller=None),
        _reusable_screen_instances={"chat": (object(), console)},
        push_screen=lambda modal: dialogs.append(modal),
    )
    import asyncio

    tasks = []
    app.run_worker = lambda coroutine, **_: tasks.append(asyncio.create_task(coroutine))
    settings = SimpleNamespace(
        app_instance=app,
        app=app,
        is_mounted=True,
        _settings_selected_workspace_id="w",
        _settings_workspace_archive_receipt=None,
        _set_settings_workspaces_result=Mock(),
        _refresh_settings_workspaces_pane=Mock(),
    )
    app.screen = settings
    SettingsScreen.handle_workspace_archive(settings, SimpleNamespace(stop=Mock()))
    for task in tasks:
        await task
    if draft_during_confirmation:
        assert len(dialogs) == 1
        text[0] = "Unsent text"
        await dialogs[0].confirm_callback()
    else:
        assert not dialogs
    registry.archive_workspace.assert_not_called()
    assert "draft" in settings._set_settings_workspaces_result.call_args.args[0]
    assert owner.draft == text[0]


def _recovery_host(registry):
    import asyncio

    tasks = []
    app = SimpleNamespace(workspace_registry_service=registry, notify=Mock())

    def run_worker(work, **_):
        # Like Textual's: a coroutine, or an async callable (d043e22438 passes
        # the bound `_sync_native_console_chat_ui` uncalled).
        tasks.append(asyncio.create_task(work() if callable(work) else work))

    app.run_worker = run_worker
    screen = SimpleNamespace(
        is_mounted=True,
        app=app,
        _active_category_id=lambda: None,  # no Workspaces card, so no unsaved text
        _category_pane_swap_pending=False,
    )
    app.screen = screen
    controller = SimpleNamespace(
        app_instance=app,
        _screen=screen,
        run_worker=app.run_worker,
        _invalidate_console_persisted_rows_cache=Mock(),
        _sync_console_workspace_context=Mock(),
        _sync_native_console_chat_ui=Mock(),
        _open_console_workspace_switcher=Mock(),
        push_screen=Mock(),
    )
    return controller, tasks


@pytest.mark.asyncio
@pytest.mark.parametrize("failure_stage", ["get_workspace", "unarchive_workspace"])
async def test_console_restore_reports_storage_failure(failure_stage):
    from tldw_chatbook.Workspaces.registry_service import WorkspaceRegistryServiceError

    registry = SimpleNamespace(
        get_workspace=Mock(
            return_value=SimpleNamespace(
                archived=True, name="Workspace", archive_revision=1
            )
        ),
        unarchive_workspace=Mock(),
    )
    getattr(registry, failure_stage).side_effect = WorkspaceRegistryServiceError(
        "storage unavailable"
    )
    controller, tasks = _recovery_host(registry)
    ConsoleWorkspaceController._restore_console_workspace(controller, "w")
    for task in tasks:
        await task
    assert "retry" in controller.app_instance.notify.call_args.args[0].lower()
    controller._open_console_workspace_switcher.assert_called_once_with(
        show_archived=True
    )
    if failure_stage == "get_workspace":
        registry.unarchive_workspace.assert_not_called()


@pytest.mark.asyncio
async def test_console_restore_storage_does_not_block_ui_loop():
    import asyncio
    import threading

    ui_thread = threading.get_ident()
    loop = asyncio.get_running_loop()
    threads = []
    started = [asyncio.Event(), asyncio.Event()]
    release = [threading.Event(), threading.Event()]

    def block_storage(index):
        threads.append(threading.get_ident())
        assert threads[-1] != ui_thread
        loop.call_soon_threadsafe(started[index].set)
        assert release[index].wait(10), "UI did not release blocked storage"

    def read(_):
        block_storage(0)
        return SimpleNamespace(archived=True, name="Workspace", archive_revision=1)

    def restore(*_, **__):
        block_storage(1)
        return SimpleNamespace(name="Workspace")

    controller, tasks = _recovery_host(
        SimpleNamespace(get_workspace=read, unarchive_workspace=restore)
    )

    async def sync():
        pass

    controller._sync_native_console_chat_ui = sync
    ConsoleWorkspaceController._restore_console_workspace(controller, "w")
    try:
        for index in range(2):
            await asyncio.wait_for(started[index].wait(), timeout=10)
            # This UI-loop callback must run while the storage call is blocked.
            responsive = loop.create_future()
            loop.call_soon(responsive.set_result, True)
            assert await asyncio.wait_for(responsive, timeout=10)
            assert not tasks[0].done()
            assert not release[index].is_set()
            release[index].set()
    finally:
        for gate in release:
            gate.set()
        for task in tasks:
            await task
    assert len(threads) == 2 and all(thread != ui_thread for thread in threads)


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["read", "write", None])
async def test_settings_undo_storage_runs_offloop_and_keeps_receipt_on_failure(failure):
    import threading

    from tldw_chatbook.Workspaces.registry_service import WorkspaceRegistryServiceError

    ui_thread = threading.get_ident()
    threads = []
    receipt = SimpleNamespace(workspace_id="w", name="Workspace", archive_revision=1)

    def read(_):
        threads.append(threading.get_ident())
        if failure == "read":
            raise WorkspaceRegistryServiceError("storage unavailable")
        return receipt

    def restore(_, **kwargs):
        threads.append(threading.get_ident())
        if failure == "write":
            raise WorkspaceRegistryServiceError("storage unavailable")
        return receipt

    controller, tasks = _recovery_host(
        SimpleNamespace(get_workspace=read, unarchive_workspace=restore)
    )
    settings = controller._screen
    settings.app_instance = controller.app_instance
    settings._settings_workspace_archive_receipt = receipt
    settings._settings_selected_workspace_id = "w"
    settings._set_settings_workspaces_result = Mock()
    settings._refresh_settings_workspaces_pane = Mock()
    SettingsScreen.handle_workspace_archive_undo(settings, SimpleNamespace(stop=Mock()))
    for task in tasks:
        await task
    assert threads and all(thread != ui_thread for thread in threads)
    if failure:
        assert settings._settings_workspace_archive_receipt is receipt
        assert (
            "retry"
            in settings._set_settings_workspaces_result.call_args.args[0].lower()
        )
    else:
        assert settings._settings_workspace_archive_receipt is None


@pytest.mark.asyncio
@pytest.mark.parametrize("rebuilding", [False, True])
async def test_settings_undo_keeps_a_card_that_is_being_rebuilt(rebuilding):
    """Its fields cannot tell then whether they hold unsaved text."""
    receipt = SimpleNamespace(workspace_id="back", name="Back", archive_revision=1)
    controller, tasks = _recovery_host(
        SimpleNamespace(
            get_workspace=lambda _: receipt,
            unarchive_workspace=lambda *_, **__: receipt,
        )
    )
    settings = controller._screen
    settings.app_instance = controller.app_instance
    settings._category_pane_swap_pending = rebuilding
    settings._settings_workspace_archive_receipt = receipt
    settings._settings_selected_workspace_id = "open"
    settings._set_settings_workspaces_result = Mock()
    settings._refresh_settings_workspaces_pane = Mock()
    SettingsScreen.handle_workspace_archive_undo(settings, SimpleNamespace(stop=Mock()))
    for task in tasks:
        await task
    shown = settings._settings_selected_workspace_id
    assert shown == ("open" if rebuilding else "back")


@pytest.mark.asyncio
@pytest.mark.parametrize("blocked_operation", ["read", "write"])
async def test_console_restore_fences_publication_after_navigation(blocked_operation):
    import asyncio
    import threading

    entered, release = threading.Event(), threading.Event()

    def block():
        entered.set()
        assert release.wait(2)

    def read(_):
        if blocked_operation == "read":
            block()
        return SimpleNamespace(archived=True, name="Workspace", archive_revision=1)

    def write(*_, **__):
        if blocked_operation == "write":
            block()
        return SimpleNamespace(name="Restored")

    registry = SimpleNamespace(
        get_workspace=read, unarchive_workspace=Mock(side_effect=write)
    )
    controller, tasks = _recovery_host(registry)
    ConsoleWorkspaceController._restore_console_workspace(controller, "w")
    try:
        async with asyncio.timeout(1):
            while not entered.is_set():
                await asyncio.sleep(0.005)
        controller._screen.app.screen = object()
    finally:
        release.set()
        for task in tasks:
            await task
    controller._sync_native_console_chat_ui.assert_not_called()
    controller.app_instance.notify.assert_not_called()
    if blocked_operation == "read":
        registry.unarchive_workspace.assert_not_called()
    else:
        controller._invalidate_console_persisted_rows_cache.assert_called_once()


@pytest.mark.asyncio
async def test_settings_undo_does_not_replace_newer_receipt_after_delayed_write():
    import asyncio
    import threading

    entered, release = threading.Event(), threading.Event()
    receipt = SimpleNamespace(workspace_id="w", name="Old", archive_revision=1)
    newer = SimpleNamespace(workspace_id="new", name="New")

    def restore(_, **kwargs):
        entered.set()
        assert release.wait(2)
        return receipt

    controller, tasks = _recovery_host(
        SimpleNamespace(get_workspace=lambda _: receipt, unarchive_workspace=restore)
    )
    settings = controller._screen
    settings.app_instance = controller.app_instance
    settings._settings_workspace_archive_receipt = receipt
    settings._settings_selected_workspace_id = "w"
    settings._set_settings_workspaces_result = Mock()
    settings._refresh_settings_workspaces_pane = Mock()
    SettingsScreen.handle_workspace_archive_undo(settings, SimpleNamespace(stop=Mock()))
    try:
        async with asyncio.timeout(1):
            while not entered.is_set():
                await asyncio.sleep(0.005)
        settings._settings_workspace_archive_receipt = newer
        settings._settings_selected_workspace_id = "new"
    finally:
        release.set()
        for task in tasks:
            await task
    assert settings._settings_workspace_archive_receipt is newer
    assert settings._settings_selected_workspace_id == "new"
    settings._refresh_settings_workspaces_pane.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("surface", ["console", "settings"])
async def test_cancelled_recovery_worker_completes_started_storage_write(surface):
    import asyncio
    import threading

    entered, release, committed = (
        threading.Event(),
        threading.Event(),
        threading.Event(),
    )
    receipt = SimpleNamespace(
        workspace_id="w", name="Restored", archived=True, archive_revision=1
    )

    def restore(*_, **__):
        entered.set()
        assert release.wait(2)
        committed.set()
        return receipt

    controller, tasks = _recovery_host(
        SimpleNamespace(get_workspace=lambda _: receipt, unarchive_workspace=restore)
    )
    settings = controller._screen
    settings.app_instance = controller.app_instance
    settings._settings_workspace_archive_receipt = receipt
    settings._settings_selected_workspace_id = "w"
    settings._set_settings_workspaces_result = Mock()
    settings._refresh_settings_workspaces_pane = Mock()
    if surface == "console":

        async def sync():
            pass

        controller._sync_native_console_chat_ui = sync
        ConsoleWorkspaceController._restore_console_workspace(controller, "w")
    else:
        SettingsScreen.handle_workspace_archive_undo(
            settings, SimpleNamespace(stop=Mock())
        )
    try:
        async with asyncio.timeout(1):
            while not entered.is_set():
                await asyncio.sleep(0.005)
        tasks[0].cancel()
        with pytest.raises(asyncio.CancelledError):
            await tasks[0]
    finally:
        release.set()
    async with asyncio.timeout(1):
        while not committed.is_set():
            await asyncio.sleep(0.005)
    # Completion runs on the UI loop after the thread commits.
    async with asyncio.timeout(1):
        while (
            not controller._invalidate_console_persisted_rows_cache.called
            if surface == "console"
            else settings._settings_workspace_archive_receipt is not None
        ):
            await asyncio.sleep(0.005)
    if surface == "console":
        controller._invalidate_console_persisted_rows_cache.assert_called_once()
    else:
        assert settings._settings_workspace_archive_receipt is None
        settings._refresh_settings_workspaces_pane.assert_called_once()


@pytest.mark.asyncio
async def test_console_receipt_undo_read_failure_has_async_recovery():
    import asyncio
    from unittest.mock import AsyncMock

    from tldw_chatbook.Workspaces.registry_service import WorkspaceRegistryServiceError

    record = SimpleNamespace(
        workspace_id="w",
        active=False,
        archived=False,
        name="Workspace",
        archive_revision=0,
    )
    receipt = SimpleNamespace(
        workspace_id="w",
        active=False,
        archived=True,
        name="Workspace",
        archive_revision=1,
    )
    registry = SimpleNamespace(
        get_workspace=Mock(return_value=record),
        archive_workspace=Mock(return_value=receipt),
        unarchive_workspace=Mock(),
    )
    controller, tasks = _recovery_host(registry)
    controller._sync_console_chat_core_state = Mock()
    controller._sync_native_console_chat_ui = AsyncMock()
    controller._restore_console_workspace = lambda *a, **kw: (
        ConsoleWorkspaceController._restore_console_workspace(controller, *a, **kw)
    )
    dialogs = []

    def push(modal, **kwargs):
        dialogs.append((modal, kwargs))
        done = asyncio.get_running_loop().create_future()
        done.set_result(None)
        return done

    controller.push_screen = push
    ConsoleWorkspaceController._confirm_console_workspace_archive(controller, "w")
    for task in tasks:
        await task
    await dialogs[0][0].confirm_callback()
    await dialogs[0][1]["callback"](True)
    registry.get_workspace.side_effect = WorkspaceRegistryServiceError(
        "storage unavailable"
    )
    dialogs[1][1]["callback"]("undo")
    for task in tasks:
        await task
    assert "retry" in controller.app_instance.notify.call_args.args[0].lower()
    controller._open_console_workspace_switcher.assert_called_once_with(
        show_archived=True
    )
    registry.unarchive_workspace.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("surface", ["console", "settings-undo", "console-restore-as"])
async def test_workspace_restore_rejects_new_episode_after_read_before_write(
    tmp_path, surface
):
    """A real SQLite cycle at the write barrier cannot consume an earlier selection."""
    import asyncio
    import threading

    from tldw_chatbook.DB.Workspace_DB import WorkspaceDB
    from tldw_chatbook.Workspaces.registry_service import LocalWorkspaceRegistryService

    db = WorkspaceDB(tmp_path / "workspace.sqlite")
    registry = LocalWorkspaceRegistryService(
        db, now_factory=lambda: "2026-09-20T12:00:00+00:00"
    )
    registry.create_workspace(workspace_id="w", name="Workspace")
    receipt = registry.archive_workspace("w")
    loop = asyncio.get_running_loop()
    started = asyncio.Event()
    release = threading.Event()

    def write(*args, **kwargs):
        loop.call_soon_threadsafe(started.set)
        assert release.wait(10)
        return registry.unarchive_workspace(*args, **kwargs)

    controller, tasks = _recovery_host(
        SimpleNamespace(get_workspace=registry.get_workspace, unarchive_workspace=write)
    )
    dialogs = []

    async def sync():
        pass

    controller._sync_native_console_chat_ui = sync
    controller.push_screen = lambda modal, **kwargs: dialogs.append(kwargs["callback"])
    try:
        if surface == "settings-undo":
            settings = controller._screen
            settings.app_instance = controller.app_instance
            settings._settings_workspace_archive_receipt = receipt
            settings._settings_selected_workspace_id = "w"
            settings._set_settings_workspaces_result = Mock()
            settings._refresh_settings_workspaces_pane = Mock()
            SettingsScreen.handle_workspace_archive_undo(
                settings, SimpleNamespace(stop=Mock())
            )
        else:
            ConsoleWorkspaceController._restore_console_workspace(
                controller,
                "w",
                expected_record=receipt,
                rename=surface == "console-restore-as",
            )
            if surface == "console-restore-as":
                await tasks[0]
                dialogs[0]("Replacement")
        await asyncio.wait_for(started.wait(), 10)
        await asyncio.to_thread(registry.unarchive_workspace, "w")
        second = await asyncio.to_thread(registry.archive_workspace, "w")
        release.set()
        for task in tasks:
            await task
        assert registry.get_workspace("w") == second
        if surface == "settings-undo":
            assert settings._settings_workspace_archive_receipt is receipt
            assert (
                "Could not restore"
                in settings._set_settings_workspaces_result.call_args.args[0]
            )
        else:
            controller._invalidate_console_persisted_rows_cache.assert_not_called()
            assert (
                "Could not restore" in controller.app_instance.notify.call_args.args[0]
            )
    finally:
        release.set()
        for task in tasks:
            await task
        db.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("surface", ["console", "settings"])
async def test_workspace_archive_confirmation_rejects_changed_revision(
    tmp_path, surface
):
    import asyncio

    from tldw_chatbook.DB.Workspace_DB import WorkspaceDB
    from tldw_chatbook.Workspaces.registry_service import LocalWorkspaceRegistryService

    db = WorkspaceDB(tmp_path / "workspace.sqlite")
    registry = LocalWorkspaceRegistryService(
        db, now_factory=lambda: "2026-09-20T12:00:00+00:00"
    )
    registry.create_workspace(workspace_id="w", name="Workspace")
    controller, tasks = _recovery_host(registry)
    dialogs = []
    controller._screen._console_composer_or_none = lambda: None
    controller._screen._console_visible_draft_session_id = None
    controller.push_screen = lambda modal, **kwargs: dialogs.append(modal)
    controller.app_instance.push_screen = controller.push_screen
    controller._sync_console_chat_core_state = Mock()
    try:
        if surface == "settings":
            settings = controller._screen
            settings.app_instance = controller.app_instance
            settings._settings_workspace_archive_receipt = None
            settings._settings_selected_workspace_id = "w"
            settings._set_settings_workspaces_result = Mock()
            settings._refresh_settings_workspaces_pane = Mock()
            SettingsScreen.handle_workspace_archive(
                settings, SimpleNamespace(stop=Mock())
            )
        else:
            ConsoleWorkspaceController._confirm_console_workspace_archive(
                controller, "w"
            )
        await tasks[0]
        await asyncio.to_thread(registry.archive_workspace, "w")
        current = await asyncio.to_thread(registry.unarchive_workspace, "w")
        await dialogs[0].confirm_callback()
        assert registry.get_workspace("w") == current
    finally:
        for task in tasks:
            await task
        db.close()
