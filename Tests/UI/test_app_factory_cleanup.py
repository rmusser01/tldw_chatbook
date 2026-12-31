"""Real factory-owned handle retirement without releasing app references."""

import asyncio
import sqlite3

import pytest

pytestmark = pytest.mark.bootstrap_profile


def test_factory_cleanup_closes_constructor_database_handles():
    from Tests.UI import app_factory

    apps = [app_factory._build_test_app() for _ in range(3)]
    locks = [app._instance_lock_status.handle for app in apps]
    assert all(lock is not None and not lock.closed for lock in locks)
    owners = [
        owner
        for app in apps
        for owner in (
            app.local_library_collections_db,
            app.local_workspace_db,
            app.subscriptions_db,
            app.evaluation_orchestrator.db,
        )
    ]
    connections = [
        connection
        for owner in owners
        for connection in owner._maintenance_participant.connections
    ]
    assert len(connections) == 12
    for connection in connections:
        assert connection.execute("SELECT 1").fetchone()[0] == 1

    app_factory.drain_active_service_patches()
    assert app_factory.drain_created_dirs() == 3

    for connection in connections:
        with pytest.raises(sqlite3.ProgrammingError, match="closed database"):
            connection.execute("SELECT 1")
    assert all(not owner._maintenance_participant.connections for owner in owners)
    assert len(apps) == 3
    assert all(lock.closed for lock in locks)


def test_factory_cleanup_keeps_replacement_database_caller_owned():
    from types import SimpleNamespace
    from unittest.mock import Mock

    from Tests.UI import app_factory

    app = app_factory._build_test_app()
    original = app.local_workspace_db
    connection = next(iter(original._maintenance_participant.connections))
    replacement_close = Mock()
    app.local_workspace_db = SimpleNamespace(close=replacement_close)

    assert app_factory.drain_created_dirs() == 1

    with pytest.raises(sqlite3.ProgrammingError, match="closed database"):
        connection.execute("SELECT 1")
    replacement_close.assert_not_called()
    assert app_factory.drain_created_dirs() == 0


@pytest.mark.parametrize("disposed", [False, True])
def test_factory_cleanup_releases_a_console_that_was_never_opened(tmp_path, disposed):
    """Building Console claims the profile; the next test must get it.

    A disposed runtime that still holds its claim could not stop its work.
    """
    from Tests.UI import app_factory
    from tldw_chatbook.Chat.console_runtime import ensure_console_runtime
    from tldw_chatbook.UI.Screens.chat_screen import ChatScreen

    app = app_factory._build_test_app()
    app_factory.attach_chachanotes_db(app, db_path=tmp_path / "chat.db")
    ChatScreen(app)
    runtime = ensure_console_runtime(app)
    owner = runtime._execution_owner
    assert owner is not None and owner in type(owner)._live
    runtime._disposed = disposed

    app_factory.drain_active_service_patches()
    app_factory.drain_created_dirs()

    try:
        assert (owner in type(owner)._live) is disposed
    finally:
        owner.close()


def test_factory_cleanup_propagates_database_close_failure():
    from unittest.mock import patch

    from Tests.UI import app_factory

    app = app_factory._build_test_app()
    database = app.evaluation_orchestrator.db
    directory = app_factory._created_dirs[-1]
    error = RuntimeError("injected constructor-owned database close failure")
    with (
        patch.object(database, "close", side_effect=error),
        pytest.raises(RuntimeError) as raised,
    ):
        app_factory.drain_created_dirs()
    assert raised.value is error
    assert directory.exists()

    assert app_factory.drain_created_dirs() == 1
    assert not directory.exists()


def test_unrelated_sync_cleanup_never_requests_an_async_loop(request):
    assert "retire_test_app_owners" not in request.fixturenames
    assert not any(
        name.endswith("_scoped_runner") or name == "event_loop"
        for name in request.fixturenames
    )
    with pytest.raises(RuntimeError, match="no running event loop"):
        asyncio.get_running_loop()


def test_factory_cleanup_keeps_replacement_instance_lock_caller_owned():
    from types import SimpleNamespace
    from unittest.mock import Mock

    from Tests.UI import app_factory

    app = app_factory._build_test_app()
    original = app._instance_lock_status.handle
    borrowed_close = Mock()
    app._instance_lock_status = SimpleNamespace(
        handle=SimpleNamespace(close=borrowed_close)
    )

    assert app_factory.drain_created_dirs() == 1
    assert original.closed
    borrowed_close.assert_not_called()


async def test_app_owner_finalizer_joins_cancelled_native_worker_before_profile_reset(
    monkeypatch,
):
    import threading

    from textual.worker import Worker

    from Tests import conftest as root_fixtures
    from Tests.UI import app_factory

    app = app_factory._build_test_app()
    entered = threading.Event()
    release = threading.Event()
    finished = threading.Event()
    reset = root_fixtures._shutdown_prompts_interop_if_loaded

    def native_work():
        entered.set()
        try:
            assert release.wait(2.0)
        finally:
            finished.set()

    def reset_after_join():
        assert finished.is_set(), "prompts reset preceded native worker completion"
        reset()

    monkeypatch.setattr(
        root_fixtures, "_shutdown_prompts_interop_if_loaded", reset_after_join
    )
    worker = Worker(app, native_work, thread=True)
    task = asyncio.create_task(worker.run())
    assert await asyncio.to_thread(entered.wait, 2.0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert not finished.is_set()
    asyncio.get_running_loop().call_later(0.02, release.set)


@pytest.mark.parametrize("failure", [RuntimeWarning, asyncio.CancelledError])
async def test_app_owner_executor_timeout_does_not_retire_database_or_lock(
    monkeypatch, failure
):
    import warnings
    from types import SimpleNamespace

    from Tests import conftest as root_fixtures
    from Tests.UI import app_factory

    app = app_factory._build_test_app()
    database = app.local_workspace_db
    connection = next(iter(database._maintenance_participant.connections))
    lock = app._instance_lock_status.handle
    directory = app_factory._created_dirs[-1]

    async def timeout(*, timeout):
        assert timeout == root_fixtures.APP_OWNER_JOIN_SECONDS
        if failure is asyncio.CancelledError:
            raise asyncio.CancelledError("native executor join cancelled")
        warnings.warn("native executor join timed out", RuntimeWarning, stacklevel=2)

    with monkeypatch.context() as scoped:
        scoped.setattr(asyncio.get_running_loop(), "shutdown_default_executor", timeout)
        node = SimpleNamespace()
        cleanup = root_fixtures.retire_test_app_owners.__wrapped__(
            None, SimpleNamespace(node=node)
        )
        await anext(cleanup)
        with pytest.raises(failure, match="native executor join"):
            await anext(cleanup)
        assert node._test_app_native_workers_uncertain is True
        assert connection.execute("SELECT 1").fetchone()[0] == 1
        assert database._maintenance_participant.connections
        assert directory.exists()
        assert not lock.closed


async def test_unrelated_async_cleanup_does_not_shutdown_the_executor(monkeypatch):
    from Tests import conftest as root_fixtures

    loop = asyncio.get_running_loop()
    original = loop.shutdown_default_executor

    async def observed_join(timeout=None):
        assert timeout != root_fixtures.APP_OWNER_JOIN_SECONDS, (
            "unrelated async test attempted app-owner executor shutdown"
        )
        await original(timeout)

    monkeypatch.setattr(loop, "shutdown_default_executor", observed_join)
    assert await asyncio.to_thread(lambda: 42) == 42


@pytest.mark.parametrize("failure", [RuntimeError, asyncio.CancelledError])
async def test_app_owner_runtime_failure_does_not_retire_database_or_lock(
    monkeypatch, failure
):
    from types import SimpleNamespace

    from Tests import conftest as root_fixtures
    from Tests.UI import app_factory

    app = app_factory._build_test_app()
    database = app.local_workspace_db
    connection = next(iter(database._maintenance_participant.connections))
    lock = app._instance_lock_status.handle
    directory = app_factory._created_dirs[-1]

    async def failed_disposal():
        raise failure("runtime retirement interrupted")

    with monkeypatch.context() as scoped:
        scoped.setattr(app_factory, "drain_created_runtimes", failed_disposal)
        node = SimpleNamespace()
        cleanup = root_fixtures.retire_test_app_owners.__wrapped__(
            None, SimpleNamespace(node=node)
        )
        await anext(cleanup)
        with pytest.raises(failure, match="runtime retirement interrupted"):
            await anext(cleanup)
        assert node._test_app_native_workers_uncertain is True
        assert connection.execute("SELECT 1").fetchone()[0] == 1
        assert database._maintenance_participant.connections
        assert directory.exists()
        assert not lock.closed


@pytest.mark.asyncio
@pytest.mark.parametrize("production_shutdown", [False, True])
async def test_canonical_disposal_detaches_before_original_database_retirement(
    tmp_path, production_shutdown
):
    """Repeated app exit reuses its task or sees the detached runtime."""
    from types import SimpleNamespace

    from tldw_chatbook.app_lifecycle import LifecycleMixin
    from tldw_chatbook.Chat.console_runtime import (
        ConsoleRuntime,
        dispose_console_runtime,
    )
    from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB

    database = CharactersRAGDB(tmp_path / "disposal.sqlite", "disposal-control")
    connections = tuple(database._maintenance_participant.connections)
    if production_shutdown:
        from textual.app import App

        app = App()
        app.chachanotes_db = database
        app._console_runtime_shutdown_task = None
        app._plugin_service = None
    else:
        app = SimpleNamespace(
            chachanotes_db=database,
            workers=(),
            _console_runtime_shutdown_task=None,
            _plugin_service=None,
        )
    runtime = ConsoleRuntime(app)
    app.console_runtime = runtime
    runtime.ensure_chat_store().create_session(ephemeral=True)

    async def shutdown():
        if production_shutdown:
            await LifecycleMixin._shutdown_console_runtime(app)
        else:
            await dispose_console_runtime(app)

    try:
        await shutdown()
        assert app.console_runtime is None
        database.close_connection()
        await shutdown()
        assert not database._maintenance_participant.connections
        for connection in connections:
            with pytest.raises(sqlite3.ProgrammingError, match="closed database"):
                connection.execute("SELECT 1")
        assert runtime._disposed
        assert runtime.generation == 1
    finally:
        await shutdown()
        database.close_connection()


def test_console_send_fixture_owns_its_profile_bound_file_database():
    from types import SimpleNamespace
    from unittest.mock import Mock

    from Tests.UI import app_factory
    from Tests.UI.test_console_native_chat_flow import _build_console_send_test_app
    from tldw_chatbook.MCP.console_snapshot import standard_console_sources

    app = _build_console_send_test_app()
    database = app.chachanotes_db
    connection = database.get_connection()
    assert not database.is_memory_db
    assert standard_console_sources(app.unified_mcp_service)
    assert app.app_config["console"]["agent_runtime"] is False
    borrowed_close = Mock()
    app.chachanotes_db = SimpleNamespace(close=borrowed_close)

    app_factory.drain_created_dirs()

    with pytest.raises(sqlite3.ProgrammingError, match="closed database"):
        connection.execute("SELECT 1")
    borrowed_close.assert_not_called()


@pytest.mark.asyncio
async def test_factory_console_skill_discovery_reads_off_the_ui_loop():
    """TASK-40321: the factory's runtime policy takes the shipped skill route.

    Console's stock skill read leaves the UI loop only when ``app.runtime_policy``
    is the real ``RuntimePolicyContext``; the factory used to hand the app a
    ``SimpleNamespace``, so every factory-built Console read skills on the loop.
    """
    import inspect
    import sys
    import threading

    from Tests.UI import app_factory
    from tldw_chatbook.Skills_Interop.local_skills_service import LocalSkillsService
    from tldw_chatbook.UI.Navigation.main_navigation import NavigateToScreen

    app = app_factory._build_test_app()
    main, threads = threading.get_ident(), []
    code = inspect.unwrap(LocalSkillsService.get_context).__code__
    tool = sys.monitoring.PROFILER_ID
    sys.monitoring.use_tool_id(tool, "factory-skill-discovery")
    sys.monitoring.register_callback(
        tool,
        sys.monitoring.events.PY_START,
        lambda _code, _offset: threads.append(threading.get_ident()),
    )
    sys.monitoring.set_local_events(tool, code, sys.monitoring.events.PY_START)
    loop = asyncio.get_running_loop()
    previous = loop.get_task_factory()
    loop.set_task_factory(asyncio.eager_task_factory)  # What App.run_async installs.
    try:
        async with app.run_test(size=(170, 48)):
            async with asyncio.timeout(60):
                while not getattr(app, "_ui_ready", False):
                    await asyncio.sleep(0.02)
                if type(app.screen).__name__ != "ChatScreen":
                    app.post_message(NavigateToScreen("chat"))
                while type(app.screen).__name__ != "ChatScreen":
                    await asyncio.sleep(0.02)
                while not app.screen._skill._console_skill_candidates:
                    await asyncio.sleep(0.02)
    finally:
        loop.set_task_factory(previous)
        sys.monitoring.set_local_events(tool, code, 0)
        sys.monitoring.register_callback(tool, sys.monitoring.events.PY_START, None)
        sys.monitoring.free_tool_id(tool)
    assert threads, "Console never read its skills"
    assert main not in threads, "the factory app read skills on the UI loop"


@pytest.mark.asyncio
async def test_run_on_host_keeps_the_marshal_until_the_host_shutdown_returns():
    """TASK-41948: a view worker drained in the host's shutdown still lands.

    The shipped app reports `is_running` False from the start of `_shutdown`,
    but its `call_from_thread` keeps landing until `_shutdown` returns; the
    Console runtime drain (`LifecycleMixin._shutdown_console_runtime`) relies
    on that. A harness host drains its captured view workers the same way.
    """
    import threading

    from textual.app import App
    from textual.worker import WorkerFailed

    from Tests.UI.app_factory import _build_test_app, run_on_host

    app = _build_test_app()
    release = threading.Event()
    seen_running: list[bool] = []
    landed: list[str] = []

    def view_worker() -> None:
        assert release.wait(10), "the host never drained this worker"
        seen_running.append(app.is_running)
        app.call_from_thread(landed.append, "result")

    class DrainingHost(App):
        async def on_mount(self) -> None:
            run_on_host(app, self)

        async def _shutdown(self) -> None:
            release.set()
            try:
                await self.drained.wait()
            except WorkerFailed:
                pass
            await super()._shutdown()

    host = DrainingHost()
    async with host.run_test():
        assert app.is_running
        host.drained = host.run_worker(view_worker, thread=True, exit_on_error=False)
    assert landed == ["result"], "the drained worker's result never landed"
    assert seen_running == [False]
    assert not app.is_running
    assert "call_from_thread" not in vars(app)


@pytest.mark.asyncio
async def test_runtime_drain_closes_factory_apps_tts_profile_repositories():
    # A harness never runs the factory app's shutdown; an unclosed repository
    # kept one of the process's four retained helper slots, so the fifth
    # Speech test on a worker failed every profile open (operation_failed).
    from Tests.UI import app_factory
    from tldw_chatbook.DB.private_sqlite_process import HELPER_ADMISSION
    from tldw_chatbook.TTS.profile_types import ProfileRepositoryState

    retained = HELPER_ADMISSION._used["retained"]
    app = app_factory._build_test_app()
    repository = await app._ensure_tts_profile_repository()
    assert repository is not None
    assert repository.state is ProfileRepositoryState.OPEN
    assert HELPER_ADMISSION._used["retained"] == retained + 1

    await app_factory.drain_created_runtimes()

    assert repository.state is ProfileRepositoryState.CLOSED
    assert HELPER_ADMISSION._used["retained"] == retained


@pytest.mark.asyncio
async def test_runtime_drain_disposes_every_runtime_and_closes_each_app_in_shutdown_order(
    monkeypatch,
):
    # One app's failed repository close must not strand the later apps'
    # runtimes or closes, and each app closes its voice-bundle service before
    # its repository, as the shipped shutdown does (_close_owned_tts_resources).
    from Tests.UI import app_factory
    from tldw_chatbook.Chat import console_runtime

    first, second = app_factory._build_test_app(), app_factory._build_test_app()
    calls: list[tuple[str, object]] = []

    async def disposed(app) -> None:
        calls.append(("runtime", app))

    monkeypatch.setattr(console_runtime, "dispose_console_runtime", disposed)

    def close(step: str, app, *, fails: bool = False):
        async def closer() -> None:
            calls.append((step, app))
            if fails:
                raise RuntimeError(f"{step} close failed")

        return closer

    for app in (first, second):
        app._close_tts_voice_bundle_service = close("bundle", app)
        app._close_tts_profile_repository = close(
            "repository", app, fails=app is first
        )
    try:
        with pytest.raises(RuntimeError, match="repository close failed"):
            await app_factory.drain_created_runtimes()
    finally:
        for app in (first, second):
            del app._close_tts_voice_bundle_service
            del app._close_tts_profile_repository

    assert calls == [
        ("runtime", first),
        ("runtime", second),
        ("bundle", first),
        ("repository", first),
        ("bundle", second),
        ("repository", second),
    ]
