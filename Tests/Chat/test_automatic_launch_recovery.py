"""Startup discovers saved results without granting uncertain work a replay."""

import asyncio
import sqlite3
import threading
from types import MethodType, SimpleNamespace

import pytest
from loguru import logger

from Tests.agent_runs_owner import owned_agent_runs_db
from Tests.DB.test_automatic_wake_attempts import claim, survivor
from Tests.DB.test_automatic_work_budget import chain
from tldw_chatbook.Chat import console_launch_wake as launch
from tldw_chatbook.Chat.console_runtime import ConsoleRuntime
from tldw_chatbook.DB.private_sqlite import connect_private_sqlite
from tldw_chatbook.Utils.private_paths import PrivatePathError
from Tests.Chat.console_controller_factory import bind_fleet_marks


@pytest.fixture
def native(tmp_path, monkeypatch):
    monkeypatch.setattr(launch, "autowake_enabled", lambda: True)
    db = owned_agent_runs_db(tmp_path / "agent_runs.db")
    from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB
    chacha = CharactersRAGDB(str(tmp_path / "chacha.sqlite"), client_id="launch-test")
    chacha.add_conversation({"id": "conversation", "title": "Saved"})
    app = SimpleNamespace(
        chachanotes_db=chacha,
        app_config={},
    )
    yield app, db
    db.close()
    chacha.close_connection()


def _forbid_runtime(app):
    pytest.fail("startup with no pending native results constructed a runtime")


def _controller(app, db):
    runtime = ConsoleRuntime(app)
    store = runtime.ensure_chat_store()
    controller = runtime.ensure_chat_controller(
        store=store,
        provider_gateway=object(),
        agent_bridge=SimpleNamespace(runs_db=db),
    )
    from Tests.Chat.console_controller_factory import bind_app

    bind_app(controller, runtime._app)
    return runtime, controller


def test_discovery_reads_unmarked_claimed_results_without_recovery(native):
    app, db = native
    chain_id = chain(db)
    run_id = survivor(db, chain_id)
    claim(db, chain_id, [run_id])
    assert db.automatic_work.accept_wake("attempt", owner_id="owner")
    # A fresh read must find the claim while leaving recovery to runtime startup.
    db.close()
    assert launch.marked_conversations_at_launch(app) == ("conversation",)
    assert (
        db.automatic_work.read_attempt("attempt", owner_id="owner").state == "accepted"
    )
    assert db.automatic_work.snapshot(chain_id).status == "active"
    assert not hasattr(app, "_console_runtime")


@pytest.mark.asyncio
@pytest.mark.bootstrap_profile
@pytest.mark.parametrize(
    "outcome", ["current", "new-source", "disabled", "closing", "cancelled"]
)
async def test_app_launch_discovery_retires_on_a_worker_before_delivery(
    native, monkeypatch, outcome
):
    from tldw_chatbook.Backup_Recovery import storage_admission
    from tldw_chatbook.app import TldwCli

    app, db = native
    survivor(db, chain(db))
    db.close()
    app._deferred_startup_tasks = set()
    app.loguru_logger = logger
    app._create_deferred_startup_task = MethodType(
        TldwCli._create_deferred_startup_task, app
    )
    loop_thread = threading.get_ident()
    started, release = threading.Event(), threading.Event()
    discovery_threads = []
    delivery_threads = []

    def held_connect(owner, path, **kwargs):
        thread = threading.get_ident()
        discovery_threads.append(thread)
        assert owner == "chat.launch_wake" and path == db.db_path
        assert kwargs == {"read_only": True, "must_exist": True}
        started.set()
        if thread != loop_thread:
            assert release.wait(5)
        return connect_private_sqlite(owner, path, **kwargs)

    def observe_delivery(current_app):
        assert current_app is app
        delivery_threads.append(threading.get_ident())

    monkeypatch.setattr(launch, "connect_private_sqlite", held_connect)
    monkeypatch.setattr(launch, "_ensure_launch_runtime", observe_delivery)
    try:
        TldwCli._schedule_launch_wake(app)
        assert discovery_threads == [], "scheduling opened SQLite on the app loop"
        (startup,) = app._deferred_startup_tasks
        assert startup.get_name() == launch.LAUNCH_WAKE_TASK_NAME
        assert await asyncio.to_thread(started.wait, 5)
        assert discovery_threads != [loop_thread]
        assert delivery_threads == []
        assert not startup.done()

        if outcome == "new-source":
            app.chachanotes_db = SimpleNamespace(
                db_path=db.db_path.parent / "replacement" / "notes.sqlite"
            )
        elif outcome == "disabled":
            monkeypatch.setattr(launch, "autowake_enabled", lambda: False)
        elif outcome == "closing":
            app._shutting_down = True
        elif outcome == "cancelled":
            startup.cancel()
            await asyncio.sleep(0)
            assert not startup.done()

        release.set()
        if outcome == "cancelled":
            with pytest.raises(asyncio.CancelledError):
                await startup
        else:
            assert await startup == 0
        assert delivery_threads == ([loop_thread] if outcome == "current" else [])
        (worker_thread,) = discovery_threads
        with storage_admission._lock:
            assert not any(
                lease.resource_path == db.db_path
                and lease.resource_thread.ident == worker_thread
                for lease in storage_admission._live_leases
            )
    finally:
        release.set()
        await asyncio.gather(*app._deferred_startup_tasks, return_exceptions=True)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "path", [None, ":memory:", "file::memory:?cache=shared", "file:native?mode=memory"]
)
async def test_memory_and_absent_native_paths_never_build_runtime(
    tmp_path, monkeypatch, path
):
    app = SimpleNamespace(chachanotes_db=SimpleNamespace(db_path=path))
    monkeypatch.setattr(launch, "autowake_enabled", lambda: True)
    monkeypatch.setattr(launch, "_ensure_launch_runtime", _forbid_runtime)
    assert launch.marked_conversations_at_launch(app) == ()
    assert await launch.deliver_launch_wakes(app, ("badge-only",)) == 0
    assert not (tmp_path / "agent_runs.db").exists()


@pytest.mark.asyncio
@pytest.mark.parametrize("existing", [False, True])
async def test_missing_or_empty_ledger_ignores_badges_and_constructs_nothing(
    tmp_path, monkeypatch, existing
):
    db_path = tmp_path / "agent_runs.db"
    if existing:
        owned_agent_runs_db(db_path).close()
    app = SimpleNamespace(
        chachanotes_db=SimpleNamespace(db_path=tmp_path / "chacha.sqlite"),
        conversation_local_marks_service=SimpleNamespace(
            FLEET_UNSEEN="unseen",
            list_marked_conversation_ids=lambda _: ("badge-only",),
        ),
    )
    monkeypatch.setattr(launch, "autowake_enabled", lambda: True)
    monkeypatch.setattr(launch, "_ensure_launch_runtime", _forbid_runtime)
    assert launch.marked_conversations_at_launch(app) == ()
    assert await launch.deliver_launch_wakes(app, ("badge-only",)) == 0
    assert db_path.exists() is existing


def test_discovery_excludes_completed_delivery_and_within_turn_result(native):
    app, db = native
    chain_id = chain(db)
    delivered = survivor(db, chain_id)
    db.mark_wake_delivered([delivered])
    parent = db.create_run(
        conversation_id="conversation", agent_kind="primary", work_chain_id=chain_id
    )
    child = db.create_run(
        conversation_id="conversation", agent_kind="subagent", parent_run_id=parent
    )
    db.set_status(child, "done", "collected in turn")
    db.set_status(parent, "done", "parent")
    assert launch.marked_conversations_at_launch(app) == ()


def test_launch_sqlite_owner_allows_only_existing_private_readonly_files(
    native, tmp_path
):
    _app, db = native
    with pytest.raises(ValueError, match="read-only"):
        connect_private_sqlite("chat.launch_wake", db.db_path)
    connection = connect_private_sqlite(
        "chat.launch_wake", db.db_path, read_only=True, must_exist=True
    )
    try:
        with pytest.raises(sqlite3.OperationalError, match="readonly"):
            connection.execute("CREATE TABLE forbidden (id INTEGER)")
    finally:
        connection.close()
    missing = tmp_path / "missing.db"
    with pytest.raises((PrivatePathError, OSError, sqlite3.OperationalError)):
        connect_private_sqlite(
            "chat.launch_wake", missing, read_only=True, must_exist=True
        )
    assert not missing.exists()
    symlink = tmp_path / "linked.db"
    symlink.symlink_to(db.db_path)
    with pytest.raises(PrivatePathError):
        connect_private_sqlite(
            "chat.launch_wake", symlink, read_only=True, must_exist=True
        )


@pytest.mark.asyncio
async def test_runtime_recovers_once_and_remount_does_not_invalidate_live_owner(
    native, monkeypatch
):
    app, db = native
    old_chain = chain(db)
    claim(db, old_chain, [survivor(db, old_chain)])
    assert db.automatic_work.accept_wake("attempt", owner_id="owner")
    recover = db.automatic_work.recover
    recovered = []

    def record_recovery(**kwargs):
        recovered.append(kwargs["current_owner_id"])
        return recover(**kwargs)

    monkeypatch.setattr(db.automatic_work, "recover", record_recovery)
    runtime, controller = _controller(app, db)
    try:
        assert await controller.fleet_wake.wait_for_recovery()
        assert db.automatic_work.snapshot(old_chain).status == "review_required"
        owner = recovered[0]
        live_chain = chain(db, submission="live")
        claim(db, live_chain, [survivor(db, live_chain)], attempt="live", owner=owner)
        for _ in range(2):
            view = SimpleNamespace(console_view_hooks=dict)
            runtime.attach_view(view)
            runtime.detach_view(view)
            assert runtime.ensure_chat_controller() is controller
            db.close()
            assert db.automatic_work.snapshot(live_chain).status == "active"
        assert recovered == [owner]
        assert (
            db.automatic_work.read_attempt("live", owner_id=owner).state == "prepared"
        )
    finally:
        await runtime.dispose()


@pytest.mark.asyncio
async def test_launch_waits_for_recovery_before_hydrating_unmarked_claim(
    native, monkeypatch
):
    app, db = native
    chain_id = chain(db)
    claim(db, chain_id, [survivor(db, chain_id)])
    assert db.automatic_work.accept_wake("attempt", owner_id="owner")
    started, release = threading.Event(), threading.Event()
    recover = db.automatic_work.recover
    events = []

    def blocked_recovery(**kwargs):
        started.set()
        assert release.wait(5)
        result = recover(**kwargs)
        events.append("recovered")
        return result

    def tree(cid, **kwargs):
        events.append("hydrated")
        return {"conversation": {"id": cid, "title": "Saved"}, "root_threads": []}

    monkeypatch.setattr(db.automatic_work, "recover", blocked_recovery)
    app.chat_conversation_scope_service = SimpleNamespace(get_conversation_tree=tree)
    runtime, controller = _controller(app, db)
    monkeypatch.setattr(launch, "_ensure_launch_runtime", lambda _: controller)
    delivery = asyncio.create_task(launch.deliver_launch_wakes(app, ()))
    try:
        assert await asyncio.to_thread(started.wait, 1)
        await asyncio.sleep(0)
        assert not delivery.done()
        assert not controller.store.sessions()
        assert events == []
        release.set()
        assert await asyncio.wait_for(delivery, 3) == 1
        assert events == ["recovered", "hydrated"]
        assert controller.fleet_wake.pause_reason("conversation")
        assert (
            db.automatic_work.read_attempt("attempt", owner_id="owner").state
            == "review_required"
        )
        assert db.automatic_work.snapshot(chain_id).used["generation"] == 1
    finally:
        release.set()
        await asyncio.gather(delivery, return_exceptions=True)
        await runtime.dispose()


@pytest.mark.asyncio
async def test_failed_recovery_prevents_hydration(native, monkeypatch):
    app, db = native
    chain_id = chain(db)
    survivor(db, chain_id)

    def fail_recovery(**kwargs):
        raise OSError("unavailable ledger")

    monkeypatch.setattr(db.automatic_work, "recover", fail_recovery)
    runtime, controller = _controller(app, db)
    monkeypatch.setattr(launch, "_ensure_launch_runtime", lambda _: controller)
    try:
        assert await launch.deliver_launch_wakes(app, ("conversation",)) == 0
        assert not controller.store.sessions()
        assert not await controller.fleet_wake.wait_for_recovery()
    finally:
        await runtime.dispose()


# Builds the real runtime and store: keep the collection-time profile.
@pytest.mark.bootstrap_profile
@pytest.mark.asyncio
async def test_chat_opened_while_the_wake_loads_its_tree_is_not_opened_twice(
    native, monkeypatch
):
    """TASK-33667: the wake's "already open" check runs before its tree load.

    A rail, switcher or Library open of the same chat can register its session
    during that await. A second session's recovery card can never settle
    (TASK-33662), so the wake must look again before it hydrates.
    """
    app, db = native
    survivor(db, chain(db))
    saved = {"conversation": {"id": "conversation", "title": "Saved"}, "root_threads": []}
    runtime, controller = _controller(app, db)

    async def tree(cid, **kwargs):
        # The other open, landing while this load is pending.
        await launch.hydrate_console_session(
            app=app, store=controller.store, conversation_id=cid, tree=saved,
            settings=None,
        )
        return saved

    app.chat_conversation_scope_service = SimpleNamespace(get_conversation_tree=tree)
    monkeypatch.setattr(launch, "_ensure_launch_runtime", lambda _: controller)
    try:
        assert await launch.deliver_launch_wakes(app, ()) == 0
        assert [
            session.persisted_conversation_id for session in controller.store.sessions()
        ] == ["conversation"]
    finally:
        await runtime.dispose()


def test_remount_rearms_each_concurrent_delivery():
    seen = []
    wake = SimpleNamespace(
        delivering_session_ids=lambda: ("first", "second"), delivery_ui_hook=None
    )
    runtime = ConsoleRuntime(None)
    runtime.set_chat_controller(SimpleNamespace(fleet_wake=wake))
    view = SimpleNamespace(console_view_hooks=lambda: {"delivery_ui_hook": seen.append})
    generation = runtime.attach_view(view)
    assert runtime.finish_view_reconciliation(view, generation)
    assert seen == ["first", "second"]


def test_synchronous_native_construction_defers_one_audit_until_loop_capture(native):
    app, db = native
    chain_id = chain(db)
    claim(db, chain_id, [survivor(db, chain_id)])
    runtime, controller = _controller(app, db)

    async def start_loop():
        try:
            bind_fleet_marks(controller, app)
            controller.fleet_wake.wire()
            assert await controller.fleet_wake.wait_for_recovery()
            assert db.automatic_work.snapshot(chain_id).status == "review_required"
        finally:
            await runtime.dispose()

    asyncio.run(start_loop())


@pytest.mark.asyncio
async def test_recovery_waits_for_first_interactive_frame(native, monkeypatch):
    app, db = native
    app._ui_ready = False
    calls = []
    original = db.automatic_work.recover
    def recover(**kwargs):
        calls.append(kwargs)
        return original(**kwargs)
    monkeypatch.setattr(db.automatic_work, "recover", recover)
    runtime, controller = _controller(app, db)
    try:
        await asyncio.sleep(0.1)
        assert calls == []
        assert not controller.fleet_wake._recovery_ready
        app._ui_ready = True
        assert await controller.fleet_wake.wait_for_recovery()
        assert len(calls) == 1
    finally:
        await runtime.dispose()


@pytest.mark.asyncio
async def test_dispose_before_first_frame_never_audits(native, monkeypatch):
    app, db = native
    app._ui_ready = False
    calls = []
    monkeypatch.setattr(db.automatic_work, "recover", lambda **kwargs: calls.append(kwargs))
    runtime, controller = _controller(app, db)
    await asyncio.sleep(0)
    await runtime.dispose()
    app._ui_ready = True
    await asyncio.sleep(0.06)
    assert calls == []
    assert not controller.fleet_wake._recovery_ready


def _legacy_launch_database(path, *, with_survivor):
    from Tests.DB.test_agent_runs_db import _LEGACY_V1_AGENT_RUNS_DDL

    with sqlite3.connect(path) as connection:
        connection.executescript(_LEGACY_V1_AGENT_RUNS_DDL)
        if with_survivor:
            connection.executemany(
                "INSERT INTO agent_runs "
                "(id,conversation_id,parent_run_id,agent_kind,status,result,created_at,updated_at) "
                "VALUES (?,?,?,?,?,?,?,?)",
                [
                    ("parent", "conversation", None, "primary", "done", "parent result",
                     "2026-01-01T00:00:00Z", "2026-01-01T00:00:01Z"),
                    ("child", "conversation", "parent", "subagent", "done", "saved legacy result",
                     "2026-01-01T00:00:00Z", "2026-01-01T00:00:02Z"),
                ],
            )


@pytest.mark.parametrize("with_survivor", [False, True])
def test_legacy_launch_discovery_preserves_old_schema_and_empty_fast_path(
    tmp_path, monkeypatch, with_survivor
):
    path = tmp_path / "agent_runs.db"
    _legacy_launch_database(path, with_survivor=with_survivor)
    app = SimpleNamespace(chachanotes_db=SimpleNamespace(db_path=tmp_path / "chacha.sqlite"))
    monkeypatch.setattr(launch, "autowake_enabled", lambda: True)
    monkeypatch.setattr(launch, "_ensure_launch_runtime", _forbid_runtime)
    assert launch.pending_conversations_at_launch(app) == (
        ("conversation",) if with_survivor else ()
    )
    with sqlite3.connect(path) as connection:
        columns = {row[1] for row in connection.execute("PRAGMA table_info(agent_runs)")}
        assert "wake_delivered_at" not in columns
        assert connection.execute("SELECT version FROM schema_version").fetchall() == [(1,)]
    assert not hasattr(app, "_console_runtime")


@pytest.mark.asyncio
async def test_launch_upgrades_legacy_survivor_and_preserves_manual_review(
    tmp_path, monkeypatch
):
    from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB

    path = tmp_path / "agent_runs.db"
    _legacy_launch_database(path, with_survivor=True)
    chacha = CharactersRAGDB(str(tmp_path / "chacha.sqlite"), client_id="legacy-launch")
    chacha.add_conversation({"id": "conversation", "title": "Legacy"})
    app = SimpleNamespace(
        chachanotes_db=chacha,
        app_config={},
        chat_conversation_scope_service=SimpleNamespace(
            get_conversation_tree=lambda cid, **kwargs: {
                "conversation": {"id": cid, "title": "Legacy"}, "root_threads": []
            }
        ),
    )
    monkeypatch.setattr(launch, "autowake_enabled", lambda: True)
    opened = []

    def open_runtime(actual_app):
        # Only the normal database owner upgrades and starts recovery, after
        # read-only discovery has identified a real saved survivor.
        db = owned_agent_runs_db(path, client_id="legacy-launch-upgrade")
        runtime, controller = _controller(actual_app, db)
        opened.append((db, runtime, controller))
        return controller

    monkeypatch.setattr(launch, "_ensure_launch_runtime", open_runtime)
    try:
        assert await launch.deliver_launch_wakes(app) == 1
        assert len(opened) == 1
        db, _runtime, controller = opened[0]
        assert await controller.fleet_wake.wait_for_recovery()
        assert controller.fleet_wake.pause_reason("conversation") == "legacy_lineage"
        row = db.get_run("child")
        assert row["result"] == "saved legacy result"
        assert row["wake_delivered_at"] is None
        assert row["work_chain_id"] is None
        with db.connection() as connection:
            assert connection.execute("SELECT count(*) FROM automatic_work_chains").fetchone()[0] == 0
            assert connection.execute("SELECT count(*) FROM automatic_wake_attempts").fetchone()[0] == 0
        assert [session.persisted_conversation_id for session in controller.store.sessions()] == ["conversation"]
    finally:
        for db, runtime, _controller_instance in opened:
            await runtime.dispose()
            db.close()
        chacha.close_connection()


@pytest.mark.asyncio
@pytest.mark.parametrize("legacy_table", [False, True])
async def test_empty_historical_database_never_constructs_launch_runtime(
    tmp_path, monkeypatch, legacy_table
):
    path = tmp_path / "agent_runs.db"
    if legacy_table:
        _legacy_launch_database(path, with_survivor=False)
    else:
        sqlite3.connect(path).close()
    app = SimpleNamespace(chachanotes_db=SimpleNamespace(db_path=tmp_path / "chacha.sqlite"))
    monkeypatch.setattr(launch, "autowake_enabled", lambda: True)
    monkeypatch.setattr(launch, "_ensure_launch_runtime", _forbid_runtime)
    assert await launch.deliver_launch_wakes(app) == 0
    assert not hasattr(app, "_console_runtime")
